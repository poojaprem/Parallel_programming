#!/usr/bin/env bash
#SBATCH --job-name=matmul_ring
#SBATCH --partition=all
#SBATCH --time=0-01:30:00
#SBATCH --exclusive
#SBATCH --nodes=8                 # change this: 1,2,4,6,8
#SBATCH --ntasks-per-node=64
#SBATCH --output=/home/fd0003941/pp-exam2/out2/summa_%j.out
#SBATCH --error=/home/fd0003941/pp-exam2/out2/summa_%j.err

# Problem parameters
N=8000
SEED=42
VERBOSE=0

# Go to your project folder
cd /home/fd0003941/pp-exam2

# Make sure output folder exists
mkdir -p out2

echo "Running on $SLURM_JOB_NUM_NODES nodes"
echo "Total ranks: $((SLURM_JOB_NUM_NODES * 64))"

# Launch MPI program
mpirun -np $((SLURM_JOB_NUM_NODES * 64)) ./summa2 $N $SEED $VERBOSE