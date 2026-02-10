#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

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

/* Full-matrix initialization on rank 0 (same values as professor fillArray) */
static void fillArray(double *M, int n, uint64_t seed, int value) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            uint64_t state = (uint64_t)concatenate((unsigned)i, (unsigned)j) + seed + (uint64_t)value;
            M[(size_t)i*(size_t)n + (size_t)j] = my_rand(&state, 0.0, 1.0);
        }
    }
}

static void local_matrix_multiply_add(const double *A, const double *B, double *C, int b) {
    // simple i-k-j for better cache than i-j-k
    for (int i = 0; i < b; i++) {
        for (int k = 0; k < b; k++) {
            double aik = A[i*b + k];
            for (int j = 0; j < b; j++) {
                C[i*b + j] += aik * B[k*b + j];
            }
        }
    }
}

/* Distribute blocks from rank 0 (simple, oral-friendly) */
static void distribute_blocks(const double *global_matrix, double *local_block,
                              int n, int q, int b, int wrank, MPI_Comm comm)
{
    if (wrank == 0) {
        for (int proc = 0; proc < q*q; proc++) {
            int proc_row = proc / q;
            int proc_col = proc % q;

            double *temp = (double*)malloc((size_t)b*(size_t)b*sizeof(double));

            for (int i = 0; i < b; i++) {
                for (int j = 0; j < b; j++) {
                    int gi = proc_row*b + i;
                    int gj = proc_col*b + j;
                    temp[i*b + j] = global_matrix[(size_t)gi*(size_t)n + (size_t)gj];
                }
            }

            if (proc == 0) memcpy(local_block, temp, (size_t)b*(size_t)b*sizeof(double));
            else MPI_Send(temp, b*b, MPI_DOUBLE, proc, 111, comm);

            free(temp);
        }
    } else {
        MPI_Recv(local_block, b*b, MPI_DOUBLE, 0, 111, comm, MPI_STATUS_IGNORE);
    }
}

static void gather_blocks(const double *local_block, double *global_matrix,
                          int n, int q, int b, int wrank, MPI_Comm comm)
{
    if (wrank == 0) {
        for (int proc = 0; proc < q*q; proc++) {
            int proc_row = proc / q;
            int proc_col = proc % q;

            double *temp = (double*)malloc((size_t)b*(size_t)b*sizeof(double));

            if (proc == 0) memcpy(temp, local_block, (size_t)b*(size_t)b*sizeof(double));
            else MPI_Recv(temp, b*b, MPI_DOUBLE, proc, 222, comm, MPI_STATUS_IGNORE);

            for (int i = 0; i < b; i++) {
                for (int j = 0; j < b; j++) {
                    int gi = proc_row*b + i;
                    int gj = proc_col*b + j;
                    global_matrix[(size_t)gi*(size_t)n + (size_t)gj] = temp[i*b + j];
                }
            }
            free(temp);
        }
    } else {
        MPI_Send((void*)local_block, b*b, MPI_DOUBLE, 0, 222, comm);
    }
}

static void printMatrix_exact(const char *name, const double *M, int n) {
    printf("%s\n", name);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            // NOTE: PDF copy may omit spaces; adjust if needed.
            printf("%.6f", M[(size_t)i*(size_t)n + (size_t)j]);
        }
        printf("\n");
    }
}

int main(int argc, char **argv)
{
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

    double t0 = MPI_Wtime();

    // Use a square grid q×q from first q*q ranks (simple Fox)
    int q = (int)floor(sqrt((double)size));
    while (q > 1 && q*q > size) q--;

    int active = (rank < q*q) ? 1 : 0;
    MPI_Comm work_comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, active ? 1 : MPI_UNDEFINED, rank, &work_comm);

    if (!active) { MPI_Finalize(); return 0; }

    int wrank, wsize;
    MPI_Comm_rank(work_comm, &wrank);
    MPI_Comm_size(work_comm, &wsize); // q*q

    if (n % q != 0) {
        if (wrank == 0) printf("Error: n must be divisible by q (q=%d)\n", q);
        MPI_Comm_free(&work_comm);
        MPI_Finalize();
        return 1;
    }
    int b = n / q;

    // Cartesian grid for Fox shifts
    int dims[2] = {q, q};
    int periods[2] = {1, 1};
    MPI_Comm cart_comm;
    MPI_Cart_create(work_comm, 2, dims, periods, 1, &cart_comm);

    int coords[2];
    MPI_Cart_coords(cart_comm, wrank, 2, coords);
    int proc_row = coords[0];
    int proc_col = coords[1];

    MPI_Comm row_comm;
    MPI_Comm_split(cart_comm, proc_row, proc_col, &row_comm);

    // Allocate global matrices only on wrank 0
    double *A = NULL, *Bmat = NULL, *C = NULL;
    if (wrank == 0) {
        A = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
        Bmat = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
        C = (double*)malloc((size_t)n*(size_t)n*sizeof(double));

        fillArray_full(A, n, seed, 0);
        fillArray_full(Bmat, n, seed, 1);
    }

    // Local blocks
    double *Ablk = (double*)malloc((size_t)b*(size_t)b*sizeof(double));
    double *Bblk = (double*)malloc((size_t)b*(size_t)b*sizeof(double));
    double *Cblk = (double*)calloc((size_t)b*(size_t)b, sizeof(double));
    double *Apanel = (double*)malloc((size_t)b*(size_t)b*sizeof(double));

    distribute_blocks(A, Ablk, n, q, b, wrank, work_comm);
    distribute_blocks(Bmat, Bblk, n, q, b, wrank, work_comm);

    // Fox loop
    for (int step = 0; step < q; step++) {
        int broadcast_col = (proc_row + step) % q;

        if (proc_col == broadcast_col)
            memcpy(Apanel, Ablk, (size_t)b*(size_t)b*sizeof(double));

        MPI_Bcast(Apanel, b*b, MPI_DOUBLE, broadcast_col, row_comm);

        local_matrix_multiply_add(Apanel, Bblk, Cblk, b);

        int source, dest;
        MPI_Cart_shift(cart_comm, 0, -1, &source, &dest);
        MPI_Sendrecv_replace(Bblk, b*b, MPI_DOUBLE, dest, 0, source, 0, cart_comm, MPI_STATUS_IGNORE);
    }

    gather_blocks(Cblk, C, n, q, b, wrank, work_comm);

    // checksum (compute on rank 0 for simplicity since it has full C now)
    if (wrank == 0) {
        long double sum = 0.0L;
        for (size_t i = 0; i < (size_t)n*(size_t)n; i++) sum += (long double)C[i];
        long double MOD = 18446744073709551616.0L; // 2^64
        double checksum = (double)fmodl(sum, MOD);

        if (verbose == 1 && n <= 10) {
            printMatrix_exact("Matrix A:", A, n);
            printMatrix_exact("Matrix B:", Bmat, n);
            printMatrix_exact("Matrix C (Result):", C, n);
        }

        printf("Checksum: %.6f\n", checksum);
        double t1 = MPI_Wtime();
        printf("Execution time with %d ranks: %.2f s\n", wsize, (t1 - t0));
        

        free(A); free(Bmat); free(C);
    }

    free(Ablk); free(Bblk); free(Cblk); free(Apanel);
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&cart_comm);
    MPI_Comm_free(&work_comm);
   
    MPI_Finalize();
    return 0;
}
