// pooja_matmul_rowwise_opt.c
// Usage: mpirun -np <p> ./matmul <n> <seed> <verbose>
// Example: mpirun -np 4 ./matmul 4 42 0

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

static double my_rand(uint64_t *state, double lower, double upper) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    uint64_t x = (*state * 0x2545F4914F6CDD1DULL);
    const double inv = 1.0 / (double)(1ULL << 53);
    double u = (double)(x >> 11) * inv;
    return lower + (upper - lower) * u;
}

static unsigned concatenate(unsigned x, unsigned y) {
    unsigned pow = 10;
    while (y >= pow) pow *= 10;
    return x * pow + y;
}

// Fill a range of rows [row0, row0+rows) of an n×n matrix into a contiguous buffer (rows×n).
// value = 0 for A, 1 for B (matches your reference fillArray)
static void fillArray_rows(double *out, int n, uint64_t seed, int value, int row0, int rows) {
    for (int ii = 0; ii < rows; ii++) {
        int i = row0 + ii; // global row
        for (int j = 0; j < n; j++) {
            uint64_t state = (uint64_t)concatenate((unsigned)i, (unsigned)j) + seed + (uint64_t)value;
            out[(size_t)ii*(size_t)n + (size_t)j] = my_rand(&state, 0.0, 1.0);
        }
    }
}

static void printMatrix(const char *name, const double *M, int n) {
    printf("%s\n", name);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.6f ", M[(size_t)i*(size_t)n + (size_t)j]);
        }
        printf("\n");
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 4) {
        if (rank == 0) printf("Usage: mpirun -np <p> ./matmul n seed verbose\n");
        MPI_Finalize();
        return 1;
    }

    int n = atoi(argv[1]);
    uint64_t seed = (uint64_t)strtoull(argv[2], NULL, 10);
    int verbose = atoi(argv[3]);

    // Timing starts immediately after reading parameters
    double t0 = MPI_Wtime();

    // Block row distribution
    int base = n / size;
    int rem  = n % size;

    int local_rows = base + (rank < rem ? 1 : 0);
    int row_offset = rank * base + (rank < rem ? rank : rem); // global first row

    // Allocate local matrices
    double *A_loc = (double*)malloc((size_t)local_rows * (size_t)n * sizeof(double));
    double *C_loc = (double*)calloc((size_t)local_rows * (size_t)n, sizeof(double));
    double *B     = (double*)malloc((size_t)n * (size_t)n * sizeof(double));
    if (!A_loc || !B || !C_loc) {
        if (rank == 0) printf("Allocation failed.\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    // ---- Distributed initialization (NO Scatter, NO Bcast) ----
    // A: only my rows
    fillArray_rows(A_loc, n, seed, 0, row_offset, local_rows);
    // B: full matrix locally on every rank (removes network bottleneck)
    fillArray_rows(B, n, seed, 1, 0, n);

    // ---- Compute C_loc = A_loc * B (i-k-j loop order) ----
    for (int i = 0; i < local_rows; i++) {
        double *Ci = &C_loc[(size_t)i*(size_t)n];
        const double *Ai = &A_loc[(size_t)i*(size_t)n];
        for (int k = 0; k < n; k++) {
            double aik = Ai[k];
            const double *Bk = &B[(size_t)k*(size_t)n];
            for (int j = 0; j < n; j++) {
                Ci[j] += aik * Bk[j];
            }
        }
    }

    // ---- Checksum in the SAME style as your Fox reference: sum(C) then mod 2^64 ----
    // Important: compute local sum in row-major order
    long double local_sum = 0.0L;
    for (size_t idx = 0; idx < (size_t)local_rows*(size_t)n; idx++) {
        local_sum += (long double)C_loc[idx];
    }

    // Gather local sums to root; root adds in rank order (matches global row order)
    long double *all_sums = NULL;
    if (rank == 0) all_sums = (long double*)malloc((size_t)size * sizeof(long double));

    MPI_Gather(&local_sum, 1, MPI_LONG_DOUBLE,
               all_sums, 1, MPI_LONG_DOUBLE,
               0, MPI_COMM_WORLD);

    // Optional printing for small n: gather A and C to root (only when n<=10)
    double *A_full = NULL, *C_full = NULL, *B_full = NULL;
    int *counts = NULL, *displs = NULL;

    if (verbose == 1 && n <= 10) {
        if (rank == 0) {
            A_full = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
            B_full = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
            C_full = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
            counts = (int*)malloc((size_t)size*sizeof(int));
            displs = (int*)malloc((size_t)size*sizeof(int));

            int disp = 0;
            for (int r = 0; r < size; r++) {
                int rows_r = base + (r < rem ? 1 : 0);
                counts[r] = rows_r * n;
                displs[r] = disp;
                disp += counts[r];
            }
            // regenerate full B for printing (cheap for n<=10)
            fillArray_rows(B_full, n, seed, 1, 0, n);
        }

        MPI_Gatherv(A_loc, local_rows*n, MPI_DOUBLE,
                    A_full, counts, displs, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        MPI_Gatherv(C_loc, local_rows*n, MPI_DOUBLE,
                    C_full, counts, displs, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    double t1 = MPI_Wtime();
    double local_time = t1 - t0;
    double total_time = 0.0;
    MPI_Reduce(&local_time, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        long double sum = 0.0L;
        for (int r = 0; r < size; r++) sum += all_sums[r];

        long double MOD = 18446744073709551616.0L; // 2^64
        double checksum = (double)fmodl(sum, MOD);

        if (verbose == 1 && n <= 10) {
            printMatrix("Matrix A:", A_full, n);
            printMatrix("Matrix B:", B_full, n);
            printMatrix("Matrix C (Result):", C_full, n);
        }

        printf("Checksum: %.6f\n", checksum);
        printf("Execution time with %d ranks: %.2f s\n", size, total_time);

        free(all_sums);
        free(A_full); free(B_full); free(C_full);
        free(counts); free(displs);
    }

    free(A_loc);
    free(B);
    free(C_loc);

    MPI_Finalize();
    return 0;
}
