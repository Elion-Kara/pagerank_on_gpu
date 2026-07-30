#!/bin/bash
#SBATCH --partition=edu-short
#SBATCH --account=gpu.computing26
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --mem=8G
#SBATCH --nodelist=edu01
#SBATCH --cpus-per-task=2
#SBATCH --job-name=plot
#SBATCH --output=../../results/plot.out
#SBATCH --error=../../results/plot.err

module load Python/3.12.3-GCCcore-13.3.0 
pip install matplotlib numpy
python plot_comm.py ../../results/comm.out
python plot_scaling.py ../../results/strong_scalability.out
python plot_coo_vs_csr.py ../../results/format.out

