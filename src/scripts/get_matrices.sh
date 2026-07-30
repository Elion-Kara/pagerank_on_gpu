#!/bin/bash
#SBATCH --partition=edu-medium
#SBATCH --account=gpu.computing26
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --job-name=download_matrices
#SBATCH --output=../../results/download-%j.out
#SBATCH --error=../../results/download-%j.err

BASE_URL="https://sparse.tamu.edu/MM/"
MATRICES_URLS=("LAW/indochina-2004.tar.gz"
            "LAW/webbase-2001.tar.gz"
            "LAW/it-2004.tar.gz"
            "SNAP/com-Orkut.tar.gz"
            "DIMACS10/europe_osm.tar.gz"
            "GenBank/kmer_A2a.tar.gz"
)

mkdir -p ../../matrices
cd ../../matrices

for MATRIX in "${MATRICES_URLS[@]}"; do
    FILE_NAME="${MATRIX##*/}"
    MATRIX_NAME="${FILE_NAME%.tar.gz}"
    wget -qO- "${BASE_URL}${MATRIX}" | tar -xzf - --strip-components=1 "${MATRIX_NAME}/${MATRIX_NAME}.mtx"
done