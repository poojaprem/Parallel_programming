# Parallel Matrix Multiplication (Fox's Algorithm)

## Compilation
To compile the program, use the provided `Makefile`:
```bash
module load mpi  # Load MPI module if required
make
```
This produces the `matmul_fox` executable.

## Running on the HPC Cluster
A submission script `submit_benchmark.sh` is provided to automate the benchmark measurements.
It submits jobs for 1, 2, 4, 6, and 8 nodes (with 64 processes per node).

```bash
chmod +x submit_benchmark.sh
./submit_benchmark.sh
```
This will:
1. Recompile the program.
2. Create a `results/` directory.
3. Submit Slurm jobs for each configuration.
4. Output files will be named `results/output_<N>nodes.txt`.

## Analysis and Plotting
Once all jobs have finished (check with `squeue -u <username>`), generate the speedup plot:


## Code Structure
- `matmul_fox.c`: Main MPI implementation of Fox's Algorithm.
- `Makefile`: Build configuration.
- `submit_benchmark.sh`: Slurm job submission loop.

