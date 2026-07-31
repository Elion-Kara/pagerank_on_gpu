# PageRank Investigation on Nvidia GPU


Single- and multi-GPU implementation of **PageRank** on **Nvidia Ampere GPUs**, comparing COO (edge-parallel / push) and CSR (vertex-parallel / pull) sparse representations, with a degree-aware hybrid CSR kernel, a cuSPARSE baseline for both formats, and a distributed-memory extension (1D partitioning, GPU-aware MPI and NCCL backends).

_Course project for *GPU Computing* (MSc in Computer Science at University of Trento)._



## Environmental setup

The study is done on a HPC Cluster with Slurm job scheduler, using a node with 4 NVIDIA A30 GPU.

### Libraries
- CUDA 12.1.1 
- OpenMPI 4.1.5
- cuSPARSE (bundled with the CUDA Toolkit)
- UCX-CUDA
- NCCL



## Run
In  ```/src/script``` there are the test to run so:
```bash
cd src/script
```
### 0. Get Matrices
We need to populate ```/matrices/``` with data:
```bash
sbatch get_matrices.sh
```
### 1. Cache validation
Save the CPU results of dataset on Disk, to reduce execution times while validating (CSR) GPU execution results: 
```bash
sbatch cache_results.sh
```
### 2. Tests
Run all tests:
```bash
# COO & CSR (Single-GPU)
sbatch format.sh

# CUDA-Aware MPI vs NCCL 
sbatch comm.sh

# STRONG SCALING
sbatch strong_scaling.sh

# PLOT GRAPHS
sbatch plot.sh
```

