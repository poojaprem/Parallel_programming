#!/usr/bin/env bash
####### Mail Notify / Job Name / Comment #######
#SBATCH --job-name="matrix_mul"

####### Partition #######
#SBATCH --partition=all

####### Ressources #######
#SBATCH --time=0-00:05:00

####### Node Info #######
#SBATCH --exclusive
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4

####### Output #######
#SBATCH --output=/home/fd0002023/matrix_mul.out.%j
#SBATCH --error=/home/fd0002023/matrix_mul.err.%j

cd /home/fd0002023 || exit 1
#Run
mpirun ./matrix_mul
