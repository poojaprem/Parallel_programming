/************************************************************************************************
 * Fox Algorithm Implementation - Task B
 * Matrix multiplication using Fox's algorithm with submatrices
 * Each process handles a block of matrix elements
 * 
 * References:
 * [1] Course lecture materials on parallel matrix multiplication
 * [2] Gropp, William, et al. "Using MPI: Portable Parallel Programming 
 *     with the Message-Passing Interface." MIT Press, 1999.
 * [3] Matrix initialization functions adapted from row_wise_matrix_mult.c
 *     (provided course material)
 * [4] Instructor guidance (Hints) during lectures and lab sessions, Parallel Programming 2025.
 *     Topics included use of MPI Cartesian topology, collective communication.
 *************************************************************************************************/
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define N 8 // Global matrix size

// Function prototypes
void fill_matrix(double *matrix, int size);
void print_matrix(const double *matrix, const char *name, int size);
void local_matrix_multiply(double *A, double *B, double *C, int block_size);
void distribute_blocks(double *global_matrix, double *local_block, int matrix_size, int sqrt_p, 
                      int block_size, int rank, MPI_Comm comm);
void gather_blocks(double *local_block, double *global_matrix, int matrix_size, int sqrt_p, 
                  int block_size, int rank, MPI_Comm comm);

// Function to initialize matrices with random values
// Adapted from provided row_wise_matrix_mult.c
void fill_matrix(double *matrix, int size) {
    for (int i = 0; i < size; i++) {
        matrix[i] = (double)rand() / RAND_MAX;
    }
}

// Function to print matrix for verification (only small matrices)
void print_matrix(const double *matrix, const char *name, int size) {
    if (size <= 8) {  // Only print small matrices
        printf("%s matrix:\n", name);
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                printf("%6.2f ", matrix[i * size + j]);
            }
            printf("\n");
        }
        printf("\n");
    }
}

// Function to perform local matrix multiplication C = A * B
void local_matrix_multiply(double *A, double *B, double *C, int block_size) {
    for (int i = 0; i < block_size; i++) {
        for (int j = 0; j < block_size; j++) {
            for (int k = 0; k < block_size; k++) {
                C[i * block_size + j] += A[i * block_size + k] * B[k * block_size + j];
            }
        }
    }
}

// Function to distribute matrix blocks to processes
void distribute_blocks(double *global_matrix, double *local_block, int matrix_size, int sqrt_p, 
                      int block_size, int rank, MPI_Comm comm) {
    if (rank == 0) {
        // Root process distributes blocks
        for (int proc = 0; proc < sqrt_p * sqrt_p; proc++) {
            int proc_row = proc / sqrt_p;
            int proc_col = proc % sqrt_p;
            
            double *temp_block = malloc(block_size * block_size * sizeof(double));
            
            // Extract block for this process
            for (int i = 0; i < block_size; i++) {
                for (int j = 0; j < block_size; j++) {
                    int global_row = proc_row * block_size + i;
                    int global_col = proc_col * block_size + j;
                    temp_block[i * block_size + j] = global_matrix[global_row * matrix_size + global_col];
                }
            }
            
            if (proc == 0) {
                // Root keeps its own block
                memcpy(local_block, temp_block, block_size * block_size * sizeof(double));
            } else {
                // Send block to other processes
                MPI_Send(temp_block, block_size * block_size, MPI_DOUBLE, proc, 0, comm);
            }
            
            free(temp_block);
        }
    } else {
        // Non-root processes receive their blocks
        MPI_Recv(local_block, block_size * block_size, MPI_DOUBLE, 0, 0, comm, MPI_STATUS_IGNORE);
    }
}

// Function to gather result blocks back to root
void gather_blocks(double *local_block, double *global_matrix, int matrix_size, int sqrt_p, 
                  int block_size, int rank, MPI_Comm comm) {
    if (rank == 0) {
        // Root process gathers blocks
        for (int proc = 0; proc < sqrt_p * sqrt_p; proc++) {
            int proc_row = proc / sqrt_p;
            int proc_col = proc % sqrt_p;
            
            double *temp_block = malloc(block_size * block_size * sizeof(double));
            
            if (proc == 0) {
                // Root uses its own block
                memcpy(temp_block, local_block, block_size * block_size * sizeof(double));
            } else {
                // Receive block from other processes
                MPI_Recv(temp_block, block_size * block_size, MPI_DOUBLE, proc, 0, comm, MPI_STATUS_IGNORE);
            }
            
            // Place block in global matrix
            for (int i = 0; i < block_size; i++) {
                for (int j = 0; j < block_size; j++) {
                    int global_row = proc_row * block_size + i;
                    int global_col = proc_col * block_size + j;
                    global_matrix[global_row * matrix_size + global_col] = temp_block[i * block_size + j];
                }
            }
            
            free(temp_block);
        }
    } else {
        // Non-root processes send their blocks
        MPI_Send(local_block, block_size * block_size, MPI_DOUBLE, 0, 0, comm);
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    double start_time, end_time;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Calculate sqrt(p) and verify it's a perfect square
    int sqrt_p = (int)sqrt(size);
    if (sqrt_p * sqrt_p != size) {
        if (rank == 0) {
            printf("Error: Number of processes (%d) must be a perfect square\n", size);
        }
        MPI_Finalize();
        return 1;
    }

    // Verify matrix size is divisible by sqrt(p)
    if (N % sqrt_p != 0) {
        if (rank == 0) {
            printf("Error: Matrix size (%d) must be divisible by sqrt(p) (%d)\n", N, sqrt_p);
        }
        MPI_Finalize();
        return 1;
    }

    int block_size = N / sqrt_p;
    srand(time(NULL) + rank);

    // Set up 2D Cartesian topology
    int dims[2] = {sqrt_p, sqrt_p};
    int periods[2] = {1, 1};  // Enable wraparound for both dimensions
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    // Get coordinates in the grid
    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int proc_row = coords[0];
    int proc_col = coords[1];

    // Create row communicator for broadcasting A blocks
    MPI_Comm row_comm;
    MPI_Comm_split(cart_comm, proc_row, proc_col, &row_comm);

    double *matrix_A = NULL;
    double *matrix_B = NULL;
    double *matrix_C = NULL;

    // Local blocks for each process
    double *block_A = malloc(block_size * block_size * sizeof(double));
    double *block_B = malloc(block_size * block_size * sizeof(double));
    double *block_C = calloc(block_size * block_size, sizeof(double));  // Initialize to zero
    double *temp_block_A = malloc(block_size * block_size * sizeof(double));

    // Root process initializes matrices
    if (rank == 0) {
        matrix_A = malloc(N * N * sizeof(double));
        matrix_B = malloc(N * N * sizeof(double));
        matrix_C = malloc(N * N * sizeof(double));

        printf("Fox Algorithm - Task B\n");
        printf("Matrix size: %dx%d, Processes: %d, Block size: %dx%d\n\n", 
               N, N, size, block_size, block_size);

        fill_matrix(matrix_A, N * N);
        fill_matrix(matrix_B, N * N);

        print_matrix(matrix_A, "A", N);
        print_matrix(matrix_B, "B", N);

        start_time = MPI_Wtime();
    }

    // Distribute matrix blocks to processes
    distribute_blocks(matrix_A, block_A, N, sqrt_p, block_size, rank, MPI_COMM_WORLD);
    distribute_blocks(matrix_B, block_B, N, sqrt_p, block_size, rank, MPI_COMM_WORLD);

    // Fox algorithm main loop
    for (int step = 0; step < sqrt_p; step++) {
        // Determine which process in this row should broadcast
        int broadcast_col = (proc_row + step) % sqrt_p;
        
        // Prepare block for broadcasting
        if (proc_col == broadcast_col) {
            memcpy(temp_block_A, block_A, block_size * block_size * sizeof(double));
        }

        // Broadcast A block across the row using collective communication
        MPI_Bcast(temp_block_A, block_size * block_size, MPI_DOUBLE, broadcast_col, row_comm);

        // Perform local block multiplication and accumulation
        local_matrix_multiply(temp_block_A, block_B, block_C, block_size);

        // Shift B blocks up one position (circular shift)
        int source, destination;
        MPI_Cart_shift(cart_comm, 0, -1, &source, &destination);
        MPI_Sendrecv_replace(block_B, block_size * block_size, MPI_DOUBLE, 
                             destination, 0, source, 0, cart_comm, MPI_STATUS_IGNORE);
    }

    // Gather result blocks back to root
    gather_blocks(block_C, matrix_C, N, sqrt_p, block_size, rank, MPI_COMM_WORLD);

    if (rank == 0) {
        end_time = MPI_Wtime();

        print_matrix(matrix_C, "Result C = A × B", N);
        printf("Computation time: %.6f seconds\n", end_time - start_time);
        printf("Bottom-right element: %.2f\n", matrix_C[N * N - 1]);

        free(matrix_A);
        free(matrix_B);
        free(matrix_C);
    }

    // Clean up
    free(block_A);
    free(block_B);
    free(block_C);
    free(temp_block_A);

    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}