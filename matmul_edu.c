#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/* ============================================================
   REQUIRED FUNCTIONS (names must not be changed)
   ============================================================ */

double my_rand(uint64_t *state, double lower, double upper)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    uint64_t x = (*state * 0x2545F4914F6CDD1DULL);
    const double inv = 1.0 / (double)(1ULL << 53);
    double u = (double)(x >> 11) * inv;
    return lower + (upper - lower) * u;
}

unsigned concatenate(unsigned x, unsigned y)
{
    unsigned pow = 10;
    while (y >= pow) pow *= 10;
    return x * pow + y;
}

/* Full matrix initialization (same values as required by assignment) */
void fillArray(double *M, int n, uint64_t seed, int value)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            uint64_t state =
                (uint64_t)concatenate((unsigned)i, (unsigned)j)
                + seed + (uint64_t)value;
            M[(size_t)i*(size_t)n + (size_t)j] =
                my_rand(&state, 0.0, 1.0);
        }
}

/* ============================================================ */

static void printMatrix(const char *name, const double *M, int n)
{
    printf("%s\n", name);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            printf("%.6f ", M[(size_t)i*(size_t)n + (size_t)j]);
        printf("\n");
    }
}

/* ============================================================ */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* ------------------------------------------------------------
       DEFAULTS (when no args): n=8000 seed=42 verbose=0
       NORMAL (when args):      ./matmul n seed verbose
       ------------------------------------------------------------ */

    int n;
    uint64_t seed;
    int verbose;

    if (argc == 4) {
        n = atoi(argv[1]);
        seed = (uint64_t)strtoull(argv[2], NULL, 10);
        verbose = atoi(argv[3]);
    } else {
        n = 8000;
        seed = 42;
        verbose = 0;

        if (rank == 0) {
            printf("No args given -> using defaults: n=%d seed=%llu verbose=%d\n",
                   n, (unsigned long long)seed, verbose);
            printf("Normal usage: mpirun -np <p> ./matmul <n> <seed> <verbose>\n");
        }
    }

    if (rank == 0) {
        printf("n=%d seed=%llu verbose=%d ranks=%d\n",
               n, (unsigned long long)seed, verbose, size);
    }

    double t0 = MPI_Wtime();

    /* ---------------- Row distribution (A and C rows) ---------------- */

    int row_base = n / size;
    int row_rem  = n % size;

    int local_rows = row_base + (rank < row_rem ? 1 : 0);
    int row_offset = rank * row_base + (rank < row_rem ? rank : row_rem);

    /* ---------------- Column distribution (B panels) ---------------- */

    int *col_counts  = (int*)malloc((size_t)size * sizeof(int));
    int *col_offsets = (int*)malloc((size_t)size * sizeof(int));

    int col_base = n / size;
    int col_rem  = n % size;

    int offset = 0;
    int max_cols = 0;

    for (int r = 0; r < size; r++) {
        col_counts[r]  = col_base + (r < col_rem ? 1 : 0);
        col_offsets[r] = offset;
        offset += col_counts[r];
        if (col_counts[r] > max_cols) max_cols = col_counts[r];
    }

    /* ---------------- Local allocations ---------------- */

    double *A_loc = (double*)malloc((size_t)local_rows * (size_t)n * sizeof(double));
    double *C_loc = (double*)calloc((size_t)local_rows * (size_t)n, sizeof(double));

    double *B_cur = (double*)malloc((size_t)n * (size_t)max_cols * sizeof(double));
    double *B_nxt = (double*)malloc((size_t)n * (size_t)max_cols * sizeof(double));

    if (!A_loc || !C_loc || !B_cur || !B_nxt) {
        if (rank == 0) printf("Allocation failed\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    /* ---------------- Distributed initialization ---------------- */

    /* Generate only my rows of A */
    for (int ii = 0; ii < local_rows; ii++) {
        int i = row_offset + ii;
        for (int j = 0; j < n; j++) {
            uint64_t state =
                (uint64_t)concatenate((unsigned)i, (unsigned)j)
                + seed + 0ULL;
            A_loc[(size_t)ii*(size_t)n + (size_t)j] =
                my_rand(&state, 0.0, 1.0);
        }
    }

    /* Each rank starts with its own B panel */
    int owner = rank;

    memset(B_cur, 0, (size_t)n * (size_t)max_cols * sizeof(double));
    for (int k = 0; k < n; k++) {
        for (int jj = 0; jj < col_counts[owner]; jj++) {
            int j = col_offsets[owner] + jj;
            uint64_t state =
                (uint64_t)concatenate((unsigned)k, (unsigned)j)
                + seed + 1ULL;
            B_cur[(size_t)k*(size_t)max_cols + (size_t)jj] =
                my_rand(&state, 0.0, 1.0);
        }
    }

    int prev = (rank - 1 + size) % size;
    int next = (rank + 1) % size;

    /* ---------------- Ring multiplication ---------------- */

    for (int step = 0; step < size; step++) {

        int cols = col_counts[owner];
        int col0 = col_offsets[owner];

        for (int i = 0; i < local_rows; i++) {
            double *Ci = &C_loc[(size_t)i*(size_t)n + (size_t)col0];
            double *Ai = &A_loc[(size_t)i*(size_t)n];

            for (int k = 0; k < n; k++) {
                double aik = Ai[k];
                double *Bk = &B_cur[(size_t)k*(size_t)max_cols];
                for (int jj = 0; jj < cols; jj++) {
                    Ci[jj] += aik * Bk[jj];
                }
            }
        }

        MPI_Sendrecv(B_cur, n * max_cols, MPI_DOUBLE, next, 111,
                     B_nxt, n * max_cols, MPI_DOUBLE, prev, 111,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        owner = (owner - 1 + size) % size;

        double *tmp = B_cur;
        B_cur = B_nxt;
        B_nxt = tmp;
    }

    /* ---------------- Checksum (sum then mod 2^64) ---------------- */

    long double local_sum = 0.0L;
    for (size_t i = 0; i < (size_t)local_rows*(size_t)n; i++)
        local_sum += (long double)C_loc[i];

    long double global_sum = 0.0L;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ---------------- Printing matrices when verbose=1 ---------------- */

    if (verbose == 1) {
        int *row_counts = NULL;
        int *row_displs = NULL;

        double *A_full = NULL;
        double *B_full = NULL;
        double *C_full = NULL;

        if (rank == 0) {
            A_full = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
            B_full = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
            C_full = (double*)malloc((size_t)n*(size_t)n*sizeof(double));

            row_counts = (int*)malloc((size_t)size*sizeof(int));
            row_displs = (int*)malloc((size_t)size*sizeof(int));

            int disp2 = 0;
            for (int r = 0; r < size; r++) {
                int rows_r = row_base + (r < row_rem ? 1 : 0);
                row_counts[r] = rows_r * n;
                row_displs[r] = disp2;
                disp2 += row_counts[r];
            }
        }

        MPI_Gatherv(A_loc, local_rows*n, MPI_DOUBLE,
                    A_full, row_counts, row_displs,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        MPI_Gatherv(C_loc, local_rows*n, MPI_DOUBLE,
                    C_full, row_counts, row_displs,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            fillArray(B_full, n, seed, 1);

            printMatrix("Matrix A:", A_full, n);
            printMatrix("Matrix B:", B_full, n);
            printMatrix("Matrix C (Result):", C_full, n);

            free(A_full);
            free(B_full);
            free(C_full);
            free(row_counts);
            free(row_displs);
        }
    }

    /* ---------------- Final timing and required output ---------------- */

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double local_time = t1 - t0;
    double total_time = 0.0;
    MPI_Reduce(&local_time, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        long double MOD = 18446744073709551616.0L; /* 2^64 */
        double checksum = (double)fmodl(global_sum, MOD);

        printf("Checksum: %.6f\n", checksum);
        printf("Execution time with %d ranks: %.2f s\n", size, total_time);
    }

    free(A_loc);
    free(C_loc);
    free(B_cur);
    free(B_nxt);
    free(col_counts);
    free(col_offsets);

    MPI_Finalize();
    return 0;
}
