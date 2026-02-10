/******************************************************************************************************
 * Fox Algorithm Implementation - Task A
 * Matrix multiplication using Fox's algorithm
 * Each process handles exactly one matrix element
 * 
 * References:
 * [1] Course lecture materials on parallel matrix multiplication
 * [2] Gropp, William, et al. "Using MPI: Portable Parallel Programming 
 *     with the Message-Passing Interface." MIT Press, 1999.
 * [3] Matrix initialization functions adapted from row_wise_matrix_mult.c
 *     (provided course material)
 * [4] Instructor guidance (Hints) during lectures and lab sessions, Parallel Programming 2025.
 *     Topics included MPI collective communication (e.g., MPI_Scatter, MPI_Bcast), use of Cartesian 
 *     topologies.
 ********************************************************************************************************/

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define N 2  // Matrix size - change to 2, 3, 4, 5 for testing different sizes

// Function to initialize matrices with random values
// Adapted from provided row_wise_matrix_mult.c
void fill_matrix(double *matrix, int size) {
    for (int i = 0; i < size; i++) {
        matrix[i] = (double)rand() / RAND_MAX;
    }
}

// Function to print matrix for verification
// Adapted from provided row_wise_matrix_mult.c
void print_matrix(const double *matrix, const char *name) {
    printf("%s matrix:\n", name);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%6.2f ", matrix[i * N + j]);
        }
        printf("\n");
    }
    printf("\n");
}

int main(int argc, char *argv[]) {
    int rank, size;
    double start_time, end_time;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Verify correct number of processes
    if (size != N * N) {
        if (rank == 0) {
            printf("Error: Need exactly %d processes for %dx%d matrices\n", 
                   N * N, N, N);
        }
        MPI_Finalize();
        return 1;
    }

    srand(time(NULL) + rank);

    // Set up 2D Cartesian topology
    int dims[2] = {N, N};
    int periods[2] = {1, 1};  // Enable wraparound for both dimensions
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    // Get coordinates in the grid
    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int proc_row = coords[0];
    int proc_col = coords[1];

    // Create row communicator for broadcasting A elements
    MPI_Comm row_comm;
    MPI_Comm_split(cart_comm, proc_row, proc_col, &row_comm);

    double *matrix_A = NULL;
    double *matrix_B = NULL;
    double *matrix_C = NULL;

    double element_A, element_B;
    double result = 0.0;

    // Root process initializes matrices
    if (rank == 0) {
        matrix_A = (double*)malloc(N * N * sizeof(double));
        matrix_B = (double*)malloc(N * N * sizeof(double));
        matrix_C = (double*)malloc(N * N * sizeof(double));

        printf("Fox Algorithm - Task A\n");
        printf("Matrix size: %dx%d, Processes: %d\n\n", N, N, size);

        fill_matrix(matrix_A, N * N);
        fill_matrix(matrix_B, N * N);

        print_matrix(matrix_A, "A");
        print_matrix(matrix_B, "B");

        start_time = MPI_Wtime();
    }

    // Distribute matrix elements to processes
    // Each process gets exactly one element from A and B
    MPI_Scatter(matrix_A, 1, MPI_DOUBLE, &element_A, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatter(matrix_B, 1, MPI_DOUBLE, &element_B, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Fox algorithm main loop
    double broadcast_element;
    for (int step = 0; step < N; step++) {
        // Determine which process in this row should broadcast
        int broadcast_col = (proc_row + step) % N;
        
        // Prepare element for broadcasting
        if (proc_col == broadcast_col) {
            broadcast_element = element_A;
        }

        // Broadcast A element across the row using collective communication
        MPI_Bcast(&broadcast_element, 1, MPI_DOUBLE, broadcast_col, row_comm);

        // Perform local multiplication and accumulation
        result += broadcast_element * element_B;

        // Shift B elements up one position (circular shift)
        int source, destination;
        MPI_Cart_shift(cart_comm, 0, -1, &source, &destination);
        MPI_Sendrecv_replace(&element_B, 1, MPI_DOUBLE, destination, 0, 
                             source, 0, cart_comm, MPI_STATUS_IGNORE);
    }

    // Collect results using collective communication
    MPI_Gather(&result, 1, MPI_DOUBLE, matrix_C, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        end_time = MPI_Wtime();

        print_matrix(matrix_C, "Result C = A × B");
        printf("Computation time: %.6f seconds\n", end_time - start_time);
        printf("Bottom-right element: %.2f\n", matrix_C[N * N - 1]);

        free(matrix_A);
        free(matrix_B);
        free(matrix_C);
    }

    // Clean up communicators
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}