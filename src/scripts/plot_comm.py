import sys
import re
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def parse_log_file(filepath, target_kernel="CSR Hybrid"):
    # Struttura: data[matrix][mode] = time_per_iter
    data = defaultdict(dict)
    
    current_mode = "MPI"
    current_matrix = None
    current_kernel = None
    
    with open(filepath, 'r') as f:
        for line in f:
            # Rileva il passaggio a NCCL (basato sul make nello script bash)
            if "make USE_NCCL=1" in line or "NCCL Communicator initialized" in line:
                current_mode = "NCCL"
                
            # Cattura il nome della matrice
            mat_match = re.search(r'==== Matrix: .*/(.*\.mtx) ====', line)
            if mat_match:
                current_matrix = mat_match.group(1).replace('.mtx', '')
                
            # Cattura il kernel in esecuzione
            kernel_match = re.search(r'––– Running GPU Benchmark: (.*) –––', line)
            if kernel_match:
                current_kernel = kernel_match.group(1).strip()
                
            # Cattura il tempo per iterazione
            time_match = re.search(r'Time per Iter:\s+([0-9.]+) ms', line)
            if time_match and current_matrix and current_kernel == target_kernel:
                time_ms = float(time_match.group(1))
                data[current_matrix][current_mode] = time_ms
                
    return data

def plot_mpi_vs_nccl(data, target_kernel):
    matrices = list(data.keys())
    if not matrices:
        print("Nessun dato trovato nel file di log.")
        return

    mpi_times = [data[m].get("MPI", 0) for m in matrices]
    nccl_times = [data[m].get("NCCL", 0) for m in matrices]

    x = np.arange(len(matrices))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, mpi_times, width, label='MPI GPU-Aware', color='tab:blue')
    rects2 = ax.bar(x + width/2, nccl_times, width, label='NCCL', color='tab:orange')

    ax.set_ylabel('Time per Iteration (ms)')
    ax.set_title(f'Communication Backend Comparison (4 GPUs) - {target_kernel}')
    ax.set_xticks(x)
    ax.set_xticklabels(matrices, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    fig.tight_layout()
    plt.savefig('mpi_vs_nccl_comparison.png', dpi=300, bbox_inches='tight')
    print("Grafico salvato come 'mpi_vs_nccl_comparison.png'")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_comm.py <slurm_output.out>")
        sys.exit(1)
        
    log_file = sys.argv[1]
    
    # Scegli il kernel da graficare (es. 'CSR Hybrid' o 'cuSPARSE')
    target = "CSR Hybrid" 
    
    parsed_data = parse_log_file(log_file, target_kernel=target)
    plot_mpi_vs_nccl(parsed_data, target)