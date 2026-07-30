import sys
import re
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def parse_format_log(filepath, kernel_coo="COO Vector", kernel_csr="Scalar"):
    # Struttura: data[matrix][kernel] = time_ms
    data = defaultdict(dict)
    current_matrix = None
    current_kernel = None
    
    with open(filepath, 'r') as f:
        for line in f:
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
            if time_match and current_matrix:
                time_ms = float(time_match.group(1))
                if current_kernel == kernel_coo or current_kernel == kernel_csr:
                    data[current_matrix][current_kernel] = time_ms
                
    return data

def plot_format_comparison(data, kernel_coo, kernel_csr):
    matrices = list(data.keys())
    if not matrices:
        print("Nessun dato trovato nel file di log.")
        return

    coo_times = [data[m].get(kernel_coo, 0) for m in matrices]
    csr_times = [data[m].get(kernel_csr, 0) for m in matrices]

    x = np.arange(len(matrices))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Barre per COO e CSR
    rects1 = ax.bar(x - width/2, coo_times, width, label=kernel_coo, color='tab:red')
    rects2 = ax.bar(x + width/2, csr_times, width, label=kernel_csr, color='tab:green')

    ax.set_ylabel('Time per Iteration (ms) - Log Scale')
    ax.set_title('Data Format Comparison: COO vs CSR (Single GPU)')
    ax.set_xticks(x)
    ax.set_xticklabels(matrices, rotation=45, ha="right")
    ax.legend()
    
    # Usa scala logaritmica per gestire differenze enormi di prestazioni
    ax.set_yscale('log')
    ax.grid(axis='y', linestyle='--', alpha=0.7, which='both')

    fig.tight_layout()
    output_file = 'coo_vs_csr_comparison.png'
    plt.savefig(output_file, format='png', dpi=300, bbox_inches='tight')
    print(f"Grafico salvato con successo come '{output_file}'")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_coo_vs_csr.py <slurm_output.out>")
        sys.exit(1)
        
    log_file = sys.argv[1]
    
    # Assicurati che questi nomi corrispondano ESATTAMENTE a quelli stampati dal tuo programma C
    # nel blocco "––– Running GPU Benchmark: [NOME] –––"
    name_coo = "COO Vector" 
    name_csr = "Scalar" 
    
    parsed_data = parse_format_log(log_file, kernel_coo=name_coo, kernel_csr=name_csr)
    
    if not parsed_data:
        print("Nessun dato trovato per i kernel specificati. Controlla il file di log e i nomi dei kernel.")
    else:
        plot_format_comparison(parsed_data, name_coo, name_csr)