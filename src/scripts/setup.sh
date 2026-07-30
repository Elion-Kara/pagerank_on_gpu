#!/bin/bash
#SBATCH --partition=edu-short
#SBATCH --account=gpu.computing26
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --job-name=setup
#SBATCH --output=../../results/setup-%j.out
#SBATCH --error=../../results/setup-%j.err

cd ..

module load OpenMPI/4.1.5-GCC-12.3.0
module load CUDA/12.1.1
module load NVHPC/nvhpc/24.7
module load UCX-CUDA

# nvidia-smi

make clean
make USE_NCCL=1

