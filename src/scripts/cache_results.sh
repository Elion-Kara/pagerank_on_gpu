#!/bin/bash
#SBATCH --partition=edu-medium
#SBATCH --account=gpu.computing26
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --nodelist=edu01
#SBATCH --cpus-per-task=2
#SBATCH --job-name=cache_Res
#SBATCH --output=../../results/cache_results.out
#SBATCH --error=../../results/cache_results.err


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

cd ..
make clean
make USE_NCCL=1
for MATRIX in "${MATRICES[@]}";do

    # CPU Execution + Saving
    mpirun -np 1 --bind-to none ./PageRank_GPU CSR cpu "$MAT_DIR/$MATRIX"

done


