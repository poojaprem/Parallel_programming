#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

/* ================= Professor-required globals ================= */
int MATRIX_SIZE;
unsigned long SEED;

/* ================= Professor-given functions (keep semantics) ================= */

double my_rand(unsigned long* state, double lower, double upper)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    unsigned long x = (*state * 0x2545F4914F6CDD1DULL);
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

void printMatrix(double** arr)
{
    for (int i = 0; i < MATRIX_SIZE; i++) {
        for (int j = 0; j < MATRIX_SIZE; j++) {
            printf("%.2f ", arr[i][j]);
        }
        printf("\n");
    }
    printf("\n");
}

// fill FULL matrix (required signature)
void fillArray(double** arr, int value)
{
    for (int i = 0; i < MATRIX_SIZE; i++) {
        for (int j = 0; j < MATRIX_SIZE; j++) {
            unsigned long state = concatenate((unsigned)i, (unsigned)j) + SEED + (unsigned long)value;
            arr[i][j] = my_rand(&state, 0.0, 1.0);
        }
    }
}

/* ================= Helpers ================= */

/* near-square grid chooser: picks Pc as factor closest to sqrt(P) */
static void choose_grid_near_square(int P, int* Pr, int* Pc)
{
    int root = (int)(sqrt((double)P) + 1e-9);
    int best_pc = 1;

    for (int pc = root; pc >= 1; pc--) {
        if (P % pc == 0) {
            best_pc = pc;
            break;
        }
    }
    *Pc = best_pc;
    *Pr = P / best_pc;

    /* optional: keep Pr <= Pc for nicer rank->(r,c) mapping */
    if (*Pr > *Pc) {
        int tmp = *Pr;
        *Pr = *Pc;
        *Pc = tmp;
    }
}

/* remainder-safe 1D block decomposition */
static void block_1d(int n, int p, int idx, int* count, int* offset)
{
    int base = n / p;
    int rem  = n % p;
    *count  = base + (idx < rem ? 1 : 0);
    *offset = idx * base + (idx < rem ? idx : rem);
}

/* Build A panel for this process-row: rows x n */
static void fillA_panel(double* A_panel, int rows, int n, int row0)
{
    for (int i = 0; i < rows; i++) {
        int gi = row0 + i;
        for (int j = 0; j < n; j++) {
            unsigned long state = concatenate((unsigned)gi, (unsigned)j) + SEED + 0UL;
            A_panel[i*n + j] = my_rand(&state, 0.0, 1.0);
        }
    }
}

/* Build B panel for this process-col: n x cols */
static void fillB_panel(double* B_panel, int n, int cols, int col0)
{
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < cols; j++) {
            int gj = col0 + j;
            unsigned long state = concatenate((unsigned)i, (unsigned)gj) + SEED + 1UL;
            B_panel[i*cols + j] = my_rand(&state, 0.0, 1.0);
        }
    }
}

/* ================= Fast local multiply ================= */

#define BK 64

static void local_multiply_fast(double* C, const double* A, const double* B,
                                int rows, int n, int cols)
{
    for (int kk = 0; kk < n; kk += BK) {
        int kend = kk + BK;
        if (kend > n) kend = n;

        for (int i = 0; i < rows; i++) {
            const double* Ai = &A[i*n];
            double* Ci = &C[i*cols];

            for (int k = kk; k < kend; k++) {
                double a = Ai[k];
                const double* Bk = &B[k*cols];

                for (int j = 0; j < cols; j++) {
                    Ci[j] += a * Bk[j];
                }
            }
        }
    }
}

/* ================= Main ================= */

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 4) {
        if (rank == 0) printf("Usage: %s n seed verbose\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    MATRIX_SIZE = atoi(argv[1]);
    SEED = atol(argv[2]);
    int verbose = atoi(argv[3]);
    int n = MATRIX_SIZE;

    double t0 = MPI_Wtime();

    /* -------- Forced near-square grid (fixes the 256->92s issue) -------- */
    int Pr, Pc;
    choose_grid_near_square(P, &Pr, &Pc);

    int my_r = rank / Pc;
    int my_c = rank % Pc;

    MPI_Comm row_comm, col_comm;
    MPI_Comm_split(MPI_COMM_WORLD, my_r, my_c, &row_comm);
    MPI_Comm_split(MPI_COMM_WORLD, my_c, my_r, &col_comm);

    /* -------- Remainder-safe block sizes (important for P=384) -------- */
    int rows, row0;
    int cols, col0;
    block_1d(n, Pr, my_r, &rows, &row0);
    block_1d(n, Pc, my_c, &cols, &col0);

    /* -------- Allocate panels and local C block -------- */
    double* A_panel = (double*)malloc((size_t)rows * (size_t)n * sizeof(double));
    double* B_panel = (double*)malloc((size_t)n * (size_t)cols * sizeof(double));
    double* C_block = (double*)calloc((size_t)rows * (size_t)cols, sizeof(double));

    if (!A_panel || !B_panel || !C_block) {
        fprintf(stderr, "Rank %d: allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    /* -------- Build + broadcast A per process-row -------- */
    if (my_c == 0) fillA_panel(A_panel, rows, n, row0);
    MPI_Bcast(A_panel, rows * n, MPI_DOUBLE, 0, row_comm);

    /* -------- Build + broadcast B per process-col -------- */
    if (my_r == 0) fillB_panel(B_panel, n, cols, col0);
    MPI_Bcast(B_panel, n * cols, MPI_DOUBLE, 0, col_comm);

    /* -------- Compute local block -------- */
    local_multiply_fast(C_block, A_panel, B_panel, rows, n, cols);

    /* -------- Deterministic checksum (rank-order gather) -------- */
    double local_sum = 0.0;
    for (int i = 0; i < rows * cols; i++) local_sum += C_block[i];

    double* sums = NULL;
    if (rank == 0) sums = (double*)malloc((size_t)P * sizeof(double));

    MPI_Gather(&local_sum, 1, MPI_DOUBLE,
               sums,      1, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    double checksum = 0.0;
    if (rank == 0) {
        long double acc = 0.0L;
        for (int r = 0; r < P; r++) acc += (long double)sums[r];
        checksum = (double)acc;
        free(sums);
    }

    /* -------- Optional: tiny verbose printing of A/B using professor function -------- */
    if (rank == 0 && verbose == 1 && n <= 10) {
        double* Aflat = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
        double* Bflat = (double*)malloc((size_t)n*(size_t)n*sizeof(double));
        double** A2 = (double**)malloc((size_t)n*sizeof(double*));
        double** B2 = (double**)malloc((size_t)n*sizeof(double*));
        for (int i = 0; i < n; i++) { A2[i] = &Aflat[i*n]; B2[i] = &Bflat[i*n]; }

        fillArray(A2, 0);
        fillArray(B2, 1);

        printf("Matrix A:\n");
        printMatrix(A2);
        printf("Matrix B:\n");
        printMatrix(B2);

        free(A2); free(B2);
        free(Aflat); free(Bflat);
    }

    /* -------- Required output format -------- */
    if (rank == 0) {
        printf("Checksum: %.6f\n", checksum);
        printf("Execution time with %d ranks: %.2f s\n", P, MPI_Wtime() - t0);
    }

    free(A_panel);
    free(B_panel);
    free(C_block);
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);

    MPI_Finalize();
    return 0;
}