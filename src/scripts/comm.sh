#!/bin/bash
#SBATCH --partition=edu-medium
#SBATCH --account=gpu.computing26
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --nodelist=edu01
#SBATCH --cpus-per-task=2
#SBATCH --job-name=PageRank_GPU
#SBATCH --output=../../results/comm.out
#SBATCH --error=../../results/comm.err


module load OpenMPI/4.1.5-GCC-12.3.0
module load CUDA/12.1.1
module load NVHPC/nvhpc/24.7
module load UCX-CUDA


MATRICES=("indochina-2004.mtx"
            "webbase-2001.mtx"
            "it-2004.mtx"
            "com-Orkut.mtx"
            "europe_osm.mtx"
            "kmer_A2a.mtx"
)
MAT_DIR="../matrices"


# TEST: communication difference between MPI CUDA-Aware Vs NCCL
cd ..

# MPI GPU-Aware
make clean
make USE_NCCL=0
for MATRIX in "${MATRICES[@]}";do
    mpirun -np 4 --bind-to none ./PageRank_GPU CSR both "$MAT_DIR/$MATRIX"
done

# NCCL
make clean
make USE_NCCL=1
for MATRIX in "${MATRICES[@]}";do
    mpirun -np 4 --bind-to none ./PageRank_GPU CSR both "$MAT_DIR/$MATRIX"
done

