import sys
import re
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def parse_scaling_log(filepath, target_kernel="CSR Hybrid"):
    # Dizionario: data[matrix] = [time_np1, time_np2, time_np4]
    data = defaultdict(list)
    current_matrix = None
    current_kernel = None
    
    with open(filepath, 'r') as f:
        for line in f:
            mat_match = re.search(r'==== Matrix: .*/(.*\.mtx) ====', line)
            if mat_match:
                current_matrix = mat_match.group(1).replace('.mtx', '')
                
            kernel_match = re.search(r'––– Running GPU Benchmark: (.*) –––', line)
            if kernel_match:
                current_kernel = kernel_match.group(1).strip()
                
            time_match = re.search(r'Time per Iter:\s+([0-9.]+) ms', line)
            if time_match and current_matrix and current_kernel == target_kernel:
                time_ms = float(time_match.group(1))
                data[current_matrix].append(time_ms)
                
    return data

def plot_strong_scaling(data, target_kernel):
    gpu_counts = [1, 2, 4]
    
    plt.figure(figsize=(10, 7))
    
    # Disegna la linea di scaling ideale (y = x)
    plt.plot(gpu_counts, gpu_counts, 'k--', label='Ideal Scaling', linewidth=2, alpha=0.7)
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*']
    
    for i, (matrix, times) in enumerate(data.items()):
        if len(times) == 3: # Assicuriamoci che abbia completato i 3 run (np=1, 2, 4)
            t1 = times[0]
            # Calcola lo speedup: T1 / Tp
            speedups = [t1 / t for t in times]
            
            plt.plot(gpu_counts, speedups, marker=markers[i % len(markers)], 
                     label=matrix, linewidth=2, markersize=8)
        else:
            print(f"Attenzione: Dati incompleti per {matrix} (Trovati {len(times)} run su 3)")

    plt.xlabel('Number of GPUs', fontsize=12)
    plt.ylabel('Speedup', fontsize=12)
    plt.title(f'Strong Scaling - {target_kernel} (NCCL Backend)', fontsize=14)
    
    # Forza i tick dell'asse X a mostrare solo 1, 2, 4
    plt.xticks(gpu_counts, labels=[str(g) for g in gpu_counts])
    plt.ylim(bottom=0.5)
    
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    output_file = 'strong_scaling.png'
    plt.savefig(output_file, format='png', dpi=300, bbox_inches='tight')
    print(f"Grafico salvato con successo come '{output_file}'")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_scaling.py <slurm_output.out>")
        sys.exit(1)
        
    log_file = sys.argv[1]
    
    # Imposta il kernel di cui vuoi misurare lo scaling
    target = "CSR Hybrid" 
    
    parsed_data = parse_scaling_log(log_file, target_kernel=target)
    
    if not parsed_data:
        print(f"Nessun dato trovato per il kernel '{target}'. Controlla il log.")
    else:
        plot_strong_scaling(parsed_data, target)