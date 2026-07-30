#include "utils.cuh"
#include "../gpu/gpu.cuh"

void gpuAssert(cudaError_t code, const char *file, int line, bool abort){
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

Graph parse_and_create_coo(const char* filename){
    Graph g;
    g.format = COO_FORMAT;

    FILE *file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "[!] Error opening file: %s\n", filename);
        exit(EXIT_FAILURE); 
    }

    // Skip lines that start with '%'
    char line[256];
    while (fgets(line, sizeof(line), file)) {
        if (line[0] != '%') {
            break; 
        }
    }

    // Read first usefull line (rows, columns, nnz)
    int cols;
    if (sscanf(line, "%d %d %d", &g.num_vertices, &cols, &g.num_edges) != 3) {
        fprintf(stderr, "[!] Error reading matrix dimensions\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    // Memory allocation 
    gpuErrchk(cudaMallocHost((void**)&g.row_indices, g.num_edges * sizeof(int)));
    gpuErrchk(cudaMallocHost((void**)&g.col_indices, g.num_edges * sizeof(int)));
    gpuErrchk(cudaMallocHost((void**)&g.out_degree, g.num_vertices * sizeof(int)));
    g.row_ptr = NULL;
    g.partition_bounds = NULL;

    if (!g.row_indices || !g.col_indices || !g.out_degree) {
        fprintf(stderr, "[!] Error: allocation failed.\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    memset(g.out_degree, 0, g.num_vertices * sizeof(int));

    // Read elements
    for (int i = 0; i < g.num_edges; i++) {
        int row, col;
                
        if (fgets(line, sizeof(line), file) == NULL){
            fprintf(stderr, "[!] Error: file ended unexpectedly at entry %d\n", i);
            fclose(file);
            exit(EXIT_FAILURE);
        }

        int read_elements = sscanf(line, "%d %d", &row, &col);

        if (read_elements < 2){
            fprintf(stderr, "[!] Error reading entry %d\n", i);
            fclose(file);
            exit(EXIT_FAILURE);
        }

        // convert from based-1 to based-0
        g.row_indices[i] = row - 1;
        g.col_indices[i] = col - 1;
        g.out_degree[g.row_indices[i]]++;
    }
    fclose(file);
    return g; 
}

void handle_dangling_nodes(Graph *g) {
    if (g->format != COO_FORMAT) {
        fprintf(stderr, "[!] Error: handle_dangling_nodes requires a COO Graph.\n");
        return;
    }

    int dangling_count = 0;
    for (int i = 0; i < g->num_vertices; i++) {
        if (g->out_degree[i] == 0) {
            dangling_count++;
        }
    }

    if (dangling_count == 0) {
        fprintf(stdout, "No dangling nodes foundend, it's a regular Graph\n");
        return;
    }

    // Memory allocation 
    int new_num_edges = g->num_edges + dangling_count;
    
    int *new_row_indices = NULL;
    int *new_col_indices = NULL;

    gpuErrchk(cudaMallocHost((void**)&new_row_indices, new_num_edges * sizeof(int)));
    gpuErrchk(cudaMallocHost((void**)&new_col_indices, new_num_edges * sizeof(int)));

    memcpy(new_row_indices, g->row_indices, g->num_edges * sizeof(int));
    memcpy(new_col_indices, g->col_indices, g->num_edges * sizeof(int));

    // Add self-loops at the end array
    int current_edge_idx = g->num_edges;
    for (int i = 0; i < g->num_vertices; i++) {
        if (g->out_degree[i] == 0) {
            new_row_indices[current_edge_idx] = i; // Src: itself
            new_col_indices[current_edge_idx] = i; // Dest: itself
            
            g->out_degree[i] = 1; // Update out-degree to 1
            current_edge_idx++;
        }
    }

    // Free 
    gpuErrchk(cudaFreeHost(g->row_indices));
    gpuErrchk(cudaFreeHost(g->col_indices));

    g->row_indices = new_row_indices;
    g->col_indices = new_col_indices;
    g->num_edges = new_num_edges;
}

Graph convert_coo_to_csr(const Graph* g_coo){
    Graph g_csr;
    g_csr.format = CSR_FORMAT;
    g_csr.num_vertices = g_coo->num_vertices;
    g_csr.num_edges = g_coo->num_edges;
    g_csr.row_indices = NULL; 

    // ── SHALLOW COPY: Ereditiamo i bounds dal grafo COO ──
    g_csr.partition_bounds = g_coo->partition_bounds;

    // 1. Memory allocation
    gpuErrchk(cudaMallocHost((void**)&g_csr.row_ptr, (g_csr.num_vertices + 1) * sizeof(int)));
    memset(g_csr.row_ptr, 0, (g_csr.num_vertices + 1) * sizeof(int));
    gpuErrchk(cudaMallocHost((void**)&g_csr.col_indices, g_csr.num_edges * sizeof(int)));
    gpuErrchk(cudaMallocHost((void**)&g_csr.out_degree, g_csr.num_vertices * sizeof(int)));
        
    if (!g_csr.row_ptr || !g_csr.col_indices || !g_csr.out_degree) {
        fprintf(stderr, "[!] Error: CSR allocation failed.\n");
        exit(EXIT_FAILURE);
    }
    
    memcpy(g_csr.out_degree, g_coo->out_degree, g_csr.num_vertices * sizeof(int));

    // ── FASE 1: Istogram (Transpose) ──
    for (int i = 0; i < g_coo->num_edges; i++) {
        int dest = g_coo->col_indices[i];
        g_csr.row_ptr[dest + 1]++; 
    }

    // ── FASE 2: Prefix-Sum (Somma Cumulata Esclusiva) ──
    for (int i = 0; i < g_csr.num_vertices; i++) {
        g_csr.row_ptr[i + 1] += g_csr.row_ptr[i];
    }

    // ── FASE 3: Scatter (Distribuzione e Ordinamento implicito) ──
    int* current_row_offset = (int*)malloc(g_csr.num_vertices * sizeof(int));
    for (int i = 0; i < g_csr.num_vertices; i++) {
        current_row_offset[i] = g_csr.row_ptr[i];
    }

    for (int i = 0; i < g_coo->num_edges; i++) {
        int src = g_coo->row_indices[i];
        int dest = g_coo->col_indices[i];
        
        int pos = current_row_offset[dest]++; 
        g_csr.col_indices[pos] = src;
    }

    free(current_row_offset);

    return g_csr;
}

Graph copy_graph_to_device(const Graph *h_g) {
    Graph d_g;

    // 1. Metadata copy
    d_g.num_vertices = h_g->num_vertices;
    d_g.num_edges    = h_g->num_edges;
    d_g.format       = h_g->format;
    
    // 2. Safely init pointers
    d_g.col_indices = NULL;
    d_g.row_indices = NULL;
    d_g.row_ptr     = NULL;
    d_g.out_degree  = NULL;

    d_g.partition_bounds = h_g->partition_bounds;    

    size_t bytes_col = d_g.num_edges * sizeof(int);
    size_t bytes_deg = d_g.num_vertices * sizeof(int);

    gpuErrchk(cudaMalloc((void**)&d_g.col_indices, bytes_col));
    gpuErrchk(cudaMalloc((void**)&d_g.out_degree, bytes_deg));

    gpuErrchk(cudaMemcpy(d_g.col_indices, h_g->col_indices, bytes_col, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_g.out_degree, h_g->out_degree, bytes_deg, cudaMemcpyHostToDevice));

    if (d_g.format == COO_FORMAT) {
        size_t bytes_row = d_g.num_edges * sizeof(int);
        gpuErrchk(cudaMalloc((void**)&d_g.row_indices, bytes_row));
        gpuErrchk(cudaMemcpy(d_g.row_indices, h_g->row_indices, bytes_row, cudaMemcpyHostToDevice));
        
    } else if (d_g.format == CSR_FORMAT) {
        size_t bytes_row_ptr = (d_g.num_vertices + 1) * sizeof(int);
        gpuErrchk(cudaMalloc((void**)&d_g.row_ptr, bytes_row_ptr));
        gpuErrchk(cudaMemcpy(d_g.row_ptr, h_g->row_ptr, bytes_row_ptr, cudaMemcpyHostToDevice));
    }

    return d_g;
}

void free_host_graph(Graph *g) {
    if (g->col_indices) { 
        gpuErrchk(cudaFreeHost(g->col_indices)); 
        g->col_indices = NULL; 
    }
    if (g->out_degree) { 
        gpuErrchk(cudaFreeHost(g->out_degree)); 
        g->out_degree = NULL; 
    }

    if (g->format == COO_FORMAT) {
        if (g->row_indices) { 
            gpuErrchk(cudaFreeHost(g->row_indices)); 
            g->row_indices = NULL; 
        }
        // partition_bounds è allocato con calloc(), quindi usiamo il free() standard
        if (g->partition_bounds) { 
            free(g->partition_bounds); 
            g->partition_bounds = NULL; 
        }
    } else if (g->format == CSR_FORMAT) {
        if (g->row_ptr) { 
            gpuErrchk(cudaFreeHost(g->row_ptr)); 
            g->row_ptr = NULL; 
        }
    }
}

void free_device_graph(Graph *g) {
    if (g->col_indices) gpuErrchk(cudaFree(g->col_indices));
    if (g->out_degree)  gpuErrchk(cudaFree(g->out_degree));

    if (g->format == COO_FORMAT) {
        if (g->row_indices) gpuErrchk(cudaFree(g->row_indices));
    } else if (g->format == CSR_FORMAT) {
        if (g->row_ptr) gpuErrchk(cudaFree(g->row_ptr));
    }

    g->col_indices = NULL;
    g->out_degree  = NULL;
    g->row_indices = NULL;
    g->row_ptr     = NULL;
    g->partition_bounds = NULL;
}

void free_comm_pattern(CommPattern* comm) {
    if (comm == NULL || comm->send_counts == NULL) return;

    int size = comm->size;
    int rank = comm->rank;

    // 1. Free Device Buffers and Host Lists per rank
    for (int p = 0; p < size; p++) {
        if (p == rank) continue;

        // Host arrays
        if (comm->send_indices && comm->send_indices[p]) free(comm->send_indices[p]);
        if (comm->recv_indices && comm->recv_indices[p]) free(comm->recv_indices[p]);

        // Device arrays 
        if (comm->d_send_indices && comm->d_send_indices[p]) gpuErrchk(cudaFree(comm->d_send_indices[p]));
        if (comm->d_recv_indices && comm->d_recv_indices[p]) gpuErrchk(cudaFree(comm->d_recv_indices[p]));
        if (comm->d_send_buffers && comm->d_send_buffers[p]) gpuErrchk(cudaFree(comm->d_send_buffers[p]));
        if (comm->d_recv_buffers && comm->d_recv_buffers[p]) gpuErrchk(cudaFree(comm->d_recv_buffers[p]));
    }

    // 2. Free the array of pointers
    if (comm->send_indices) free(comm->send_indices);
    if (comm->recv_indices) free(comm->recv_indices);
    if (comm->d_send_indices) free(comm->d_send_indices);
    if (comm->d_recv_indices) free(comm->d_recv_indices);
    if (comm->d_send_buffers) free(comm->d_send_buffers);
    if (comm->d_recv_buffers) free(comm->d_recv_buffers);

    // 3. Free metadata arrays 
    if (comm->send_counts) free(comm->send_counts);
    if (comm->recv_counts) free(comm->recv_counts);
    if (comm->requests) free(comm->requests);

    // Prevent double-free issues
    comm->send_counts = NULL;
}

void generate_rank_filename(const char* input_filepath, char* output_buffer, size_t buffer_size) {
    const char* last_slash = strrchr(input_filepath, '/');
    const char* filename = last_slash ? last_slash + 1 : input_filepath;

    const char* last_dot = strrchr(filename, '.');
    int name_len = last_dot ? (last_dot - filename) : strlen(filename);

    snprintf(output_buffer, buffer_size, "../saved_ranks/h_ranks_%.*s.bin", name_len, filename);
}

void save_reference_to_file(const char* filepath, const float* ranks, int num_vertices, int iterations) {
    FILE *f = fopen(filepath, "wb");
    if (!f) {
        fprintf(stderr, "[!] Error: Cannot open file %s for writing\n", filepath);
        return;
    }
    
    fwrite(&num_vertices, sizeof(int), 1, f);
    fwrite(&iterations, sizeof(int), 1, f);
    fwrite(ranks, sizeof(float), num_vertices, f);
    
    fclose(f);
    fprintf(stdout, " [*] Reference saved successfully to: %s\n", filepath);
}

bool load_reference_from_file(const char* filepath, float* ranks, int expected_vertices, int* out_iterations) {
    FILE *f = fopen(filepath, "rb");
    if (!f) {
        return false; 
    }
    
    int file_vertices = 0;
    size_t read_items = fread(&file_vertices, sizeof(int), 1, f);
    if (read_items != 1 || file_vertices != expected_vertices) {
        fprintf(stderr, "[!] Error: Vertices mismatch in file %s (Expected: %d, Got: %d)\n", 
                filepath, expected_vertices, file_vertices);
        fclose(f);
        return false;
    }

    int file_iterations = 0;
    size_t read_i = fread(&file_iterations, sizeof(int), 1, f);
    if (read_i != 1) {
        fprintf(stderr, "[!] Error: Could not read iterations from file %s\n", filepath);
        fclose(f);
        return false;
    }
    if (out_iterations != NULL) {
        *out_iterations = file_iterations;
    }
    
    size_t read_ranks = fread(ranks, sizeof(float), expected_vertices, f);
    if (read_ranks != (size_t)expected_vertices) {
        fprintf(stderr, "[!] Error: Could not read all ranks from file %s\n", filepath);
        fclose(f);
        return false;
    }

    fclose(f);
    return true;
}

void init_pr_vectors(float* pr, float* pr_next, int size){
    float value = 1.0f / size;
    for (int i=0; i < size; i++){
        pr[i] = value;
        pr_next[i] = value;
    }
}

Graph distribute_matrix_1D(const Graph* global_coo, int rank, int size) {
    Graph local_coo;
    local_coo.format = COO_FORMAT;

    int total_vertices = 0;
    int local_num_edges = 0;

    int* edges_per_rank = NULL;
    int* bounds = NULL;

    bounds = (int*)calloc(size + 1, sizeof(int));

    if (rank == 0) {
        total_vertices = global_coo->num_vertices;

        int* in_degrees = (int*)calloc(total_vertices, sizeof(int));
        for (int e = 0; e < global_coo->num_edges; e++) {
            in_degrees[global_coo->col_indices[e]]++;
        }
        
        int target_edges = global_coo->num_edges / size;
        int current_rank = 0;
        int current_edges = 0;
        
        bounds[0] = 0;
        for (int v = 0; v < total_vertices; v++) {
            current_edges += in_degrees[v];
            if (current_edges >= target_edges && current_rank < size - 1) {
                current_rank++;
                bounds[current_rank] = v + 1;
                current_edges = 0;
            }
        }
        bounds[size] = total_vertices;
        free(in_degrees);

        edges_per_rank = (int*)calloc(size, sizeof(int));
        for (int e = 0; e < global_coo->num_edges; e++) {
            int dest = global_coo->col_indices[e];
            int owner = 0;
            while (owner < size - 1 && dest >= bounds[owner + 1]) owner++;
            edges_per_rank[owner]++;
        }
    }

    MPI_Bcast(&total_vertices, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(bounds, size + 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Scatter(edges_per_rank, 1, MPI_INT, 
                &local_num_edges, 1, MPI_INT, 
                0, MPI_COMM_WORLD);

    local_coo.num_vertices = total_vertices;
    local_coo.num_edges = local_num_edges;
    local_coo.partition_bounds = bounds;

    // Allocazione standard
    cudaMallocHost((void**)&local_coo.row_indices, local_num_edges * sizeof(int));
    cudaMallocHost((void**)&local_coo.col_indices, local_num_edges * sizeof(int));
    cudaMallocHost((void**)&local_coo.out_degree, total_vertices * sizeof(int));

    int chunk_size = 50000000; 

    if (rank == 0) {
        int* chunk_row = (int*)malloc(chunk_size * sizeof(int));
        int* chunk_col = (int*)malloc(chunk_size * sizeof(int));
        
        for (int p = 1; p < size; p++) {
            int count = 0;
            for (int e = 0; e < global_coo->num_edges; e++) {
                int src = global_coo->row_indices[e];
                int dest = global_coo->col_indices[e];
                
                int owner = 0;
                while (owner < size - 1 && dest >= bounds[owner + 1]) owner++;
                
                if (owner == p) {
                    chunk_row[count] = src;
                    chunk_col[count] = dest;
                    count++;
                    
                    if (count == chunk_size) {
                        MPI_Send(chunk_row, count, MPI_INT, p, 0, MPI_COMM_WORLD);
                        MPI_Send(chunk_col, count, MPI_INT, p, 1, MPI_COMM_WORLD);
                        count = 0;
                    }
                }
            }
            if (count > 0) {
                MPI_Send(chunk_row, count, MPI_INT, p, 0, MPI_COMM_WORLD);
                MPI_Send(chunk_col, count, MPI_INT, p, 1, MPI_COMM_WORLD);
            }
        }
        
        free(chunk_row);
        free(chunk_col);

        int local_idx = 0;
        for (int e = 0; e < global_coo->num_edges; e++) {
            int src = global_coo->row_indices[e];
            int dest = global_coo->col_indices[e];
            
            int owner = 0;
            while (owner < size - 1 && dest >= bounds[owner + 1]) owner++;
            
            if (owner == 0) {
                local_coo.row_indices[local_idx] = src;
                local_coo.col_indices[local_idx] = dest;
                local_idx++;
            }
        }
        
        free(edges_per_rank);
        
    } else {
        int recvd = 0;
        while (recvd < local_num_edges) {
            int count = local_num_edges - recvd;
            if (count > chunk_size) count = chunk_size;
            
            MPI_Recv(local_coo.row_indices + recvd, count, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(local_coo.col_indices + recvd, count, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
            recvd += count;
        }
    }

    if (rank == 0) {
        memcpy(local_coo.out_degree, global_coo->out_degree, total_vertices * sizeof(int));
    }
    MPI_Bcast(local_coo.out_degree, total_vertices, MPI_INT, 0, MPI_COMM_WORLD);

    local_coo.row_ptr = NULL; 
    return local_coo;
}

CommPattern setup_communication(const Graph* local_coo, int rank, int size) {
    CommPattern comm;
    comm.rank = rank;
    comm.size = size;

    // Allocazione array Host base con standard RAM
    comm.send_counts = (int*)calloc(size, sizeof(int));
    comm.recv_counts = (int*)calloc(size, sizeof(int));
    
    comm.send_indices = (int**)calloc(size, sizeof(int*));
    comm.recv_indices = (int**)calloc(size, sizeof(int*));
    
    int V = local_coo->num_vertices;
    int* bounds = local_coo->partition_bounds;
    
    char* is_needed = (char*)calloc(V, sizeof(char));

    for (int i = 0; i < local_coo->num_edges; i++) {
        int src = local_coo->row_indices[i];
        
        int owner = 0;
        while(src >= bounds[owner + 1]) owner++;
        
        if (owner != rank) {
            is_needed[src] = 1;
        }
    }
    
    for (int p = 0; p < size; p++) {
        if (p == rank) continue;
        
        int start_v = bounds[p];
        int end_v = bounds[p + 1];
        
        for (int v = start_v; v < end_v; v++) { 
            if (is_needed[v]) {
                comm.recv_counts[p]++;
            }
        }
        
        comm.recv_indices[p] = (int*)malloc(comm.recv_counts[p] * sizeof(int));
        int idx = 0;
        for (int v = start_v; v < end_v; v++) {
            if (is_needed[v]) {
                comm.recv_indices[p][idx++] = v;
            }
        }
    }
    free(is_needed); 
    
    MPI_Alltoall(comm.recv_counts, 1, MPI_INT, 
                 comm.send_counts, 1, MPI_INT, 
                 MPI_COMM_WORLD);
                 
    for (int p = 0; p < size; p++) {
        if (p == rank) {
            comm.send_indices[p] = NULL;
            continue;
        }
        
        comm.send_indices[p] = (int*)malloc(comm.send_counts[p] * sizeof(int));
        
        MPI_Sendrecv(comm.recv_indices[p], comm.recv_counts[p], MPI_INT, p, 0,
                     comm.send_indices[p], comm.send_counts[p], MPI_INT, p, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    comm.d_send_indices = (int**)calloc(size, sizeof(int*));
    comm.d_recv_indices = (int**)calloc(size, sizeof(int*));
    comm.d_send_buffers = (float**)calloc(size, sizeof(float*));
    comm.d_recv_buffers = (float**)calloc(size, sizeof(float*));

    comm.requests = (MPI_Request*)malloc(2 * size * sizeof(MPI_Request));

    for (int p = 0; p < size; p++) {
        if (p == rank) {
            comm.d_send_indices[p] = NULL;
            comm.d_recv_indices[p] = NULL;
            comm.d_send_buffers[p] = NULL;
            comm.d_recv_buffers[p] = NULL;
            continue;
        }
        
        // Allocazioni dei buffer di Device su GPU (restano inalterate)
        if (comm.send_counts[p] > 0) {
            gpuErrchk(cudaMalloc((void**)&comm.d_send_indices[p], comm.send_counts[p] * sizeof(int)));
            gpuErrchk(cudaMemcpy(comm.d_send_indices[p], comm.send_indices[p], comm.send_counts[p] * sizeof(int), cudaMemcpyHostToDevice));
            gpuErrchk(cudaMalloc((void**)&comm.d_send_buffers[p], comm.send_counts[p] * sizeof(float)));
        }

        if (comm.recv_counts[p] > 0) {
            gpuErrchk(cudaMalloc((void**)&comm.d_recv_indices[p], comm.recv_counts[p] * sizeof(int)));
            gpuErrchk(cudaMemcpy(comm.d_recv_indices[p], comm.recv_indices[p], comm.recv_counts[p] * sizeof(int), cudaMemcpyHostToDevice));
            gpuErrchk(cudaMalloc((void**)&comm.d_recv_buffers[p], comm.recv_counts[p] * sizeof(float)));
        }
    }
    
    return comm;
}

int validate_results(const float* cpu_ranks, const float* gpu_ranks, int start_v, int end_v, float tolerance, int cpu_iters, int gpu_iters, int rank) {
    int passed = 1;

    if (cpu_iters != gpu_iters) {
        fprintf(stderr, "  [RANK %d] [WARNING] Iteration mismatch ! CPU = %d, GPU = %d\n",rank, cpu_iters, gpu_iters);
    }

    float max_error = 0.0f;
    int max_error_idx = -1;

    for (int i = start_v; i < end_v; i++) {
        float diff = fabs(cpu_ranks[i] - gpu_ranks[i]);
        
        if (diff > max_error) {
            max_error = diff;
            max_error_idx = i;
        }
        
        if (diff > tolerance) {
            fprintf(stderr, "  [RANK %d] [ERROR] Vertex %d failed validation!\n", rank, i);
            fprintf(stderr, "        CPU: %.8f | GPU: %.8f | Diff: %.8f\n", cpu_ranks[i], gpu_ranks[i], diff);
            passed = 0;
            break; 
        }
    }

    if (passed) {
        fprintf(stdout, "  [RANK %d] [SUCCESS] Validation passed. (Max error: %.8f at vertex %d)\n", rank, max_error, max_error_idx);
    } else {
        fprintf(stderr, "  [RANK %d] [FAILED] Validation failed.\n", rank);
    }

    return passed;
}

void run_gpu_benchmark(const char* alg_name, PageRankKernel kernel_launcher,
                    Graph* g, float* d_pr, float* d_pr_next,
                    float damping, float tolerance, 
                    int WARMUP, int NITER, int MAX_ITER,
                    const float* h_pr,const int cpu_iter, const float VAL_TOLERANCE, 
                    CommPattern* comm) 
{
    int rank = (comm != NULL) ? comm->rank : 0;

    if (rank == 0) {
        printf(" ––– Running GPU Benchmark: %s ––– \n", alg_name);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    float* d_error_out;
    gpuErrchk(cudaMalloc(&d_error_out, sizeof(float)));

    double total_solution_time = 0.0;
    int total_iterations_run = 0;

    for (int b = -WARMUP; b < NITER; b++) {
        reset_device_vectors(d_pr, d_pr_next, g->num_vertices); 
        cudaDeviceSynchronize();

        if (b >= 0) cudaEventRecord(start);

        int iter = kernel_launcher(g, d_pr, d_pr_next, damping, tolerance, MAX_ITER, d_error_out, comm);

        if (b >= 0) {
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            
            float ms = 0;
            cudaEventElapsedTime(&ms, start, stop);
            total_solution_time += ms;
            total_iterations_run = iter;
        }
    }

    int local_valid = 0;
    int global_valid = 0;

    if (h_pr == NULL) {
        if (rank == 0) fprintf(stderr, "  [!] Skipping validation: No CPU reference provided.\n");
    } else {
        float* h_pr_out = (float*)malloc(g->num_vertices * sizeof(float));
        if (h_pr_out == NULL) {
            fprintf(stderr, "  [ERROR] Memory allocation failed for validation array.\n");
            exit(EXIT_FAILURE);
        }

        gpuErrchk(cudaMemcpy(h_pr_out, d_pr, g->num_vertices * sizeof(float), cudaMemcpyDeviceToHost));

        int start_v = 0;
        int end_v = g->num_vertices;
        
        if (g->partition_bounds != NULL && comm != NULL) {
            start_v = g->partition_bounds[rank];
            end_v   = g->partition_bounds[rank + 1];
        }
        
        local_valid = validate_results(h_pr, h_pr_out, start_v, end_v, VAL_TOLERANCE, cpu_iter, total_iterations_run, rank);
        
        if (comm != NULL) {
            MPI_Reduce(&local_valid, &global_valid, 1, MPI_INT, MPI_LAND, 0, MPI_COMM_WORLD);
        } else {
            global_valid = local_valid;
        }
        
        free(h_pr_out);
    }


    // METRICS Min / Avg / Max
    long long local_edges = g->num_edges;
    long long min_edges = local_edges, max_edges = local_edges, sum_edges = local_edges;
    long long local_vertices = g->num_vertices;
    long long sum_vertices = local_vertices;

    long long local_send_bytes = 0;
    if (comm != NULL) {
        long long local_send_elements = 0;
        for (int i = 0; i < comm->size; i++) {
            local_send_elements += comm->send_counts[i];
        }
        local_send_bytes = local_send_elements * sizeof(float);
    }
    long long min_vol = local_send_bytes, max_vol = local_send_bytes, sum_vol = local_send_bytes;

    if (comm != NULL) {
        MPI_Reduce(&local_edges, &min_edges, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_edges, &max_edges, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_edges, &sum_edges, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        MPI_Reduce(&local_send_bytes, &min_vol, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_send_bytes, &max_vol, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_send_bytes, &sum_vol, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        MPI_Reduce(&local_vertices, &sum_vertices, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    }

    if (rank == 0 && global_valid) {
        double avg_solution_time = total_solution_time / NITER;
        double avg_time_per_iter = avg_solution_time / total_iterations_run;
        double time_per_iter_s   = avg_time_per_iter / 1000.0; 

        double bytes_cached = 0.0;
        double bytes_uncached = 0.0;

        long long V = (comm != NULL) ? sum_vertices : g->num_vertices;
        long long E = (comm != NULL) ? sum_edges : g->num_edges;
        
        int word_size = sizeof(float);

        if (g->format == CSR_FORMAT) {
            bytes_cached   = word_size * (4.0 * V + E + 1.0);
            bytes_uncached = word_size * (2.0 * V + 3.0 * E + 1.0);
        } 
        else if (g->format == COO_FORMAT) {
            bytes_cached   = word_size * (3.0 * V + 2.0 * E);
            bytes_uncached = word_size * (V + 4.0 * E);
        }

        double bw_cached_GBs   = (bytes_cached / 1e9) / time_per_iter_s;
        double bw_uncached_GBs = (bytes_uncached / 1e9) / time_per_iter_s;
        double gflops = (2.0 * E) / (time_per_iter_s * 1e9);

        printf("  Performance Report:\n");
        printf("   Time to Converge:  %.2f ms\n", avg_solution_time);
        printf("   Time per Iter:     %.2f ms\n", avg_time_per_iter);
        printf("   Iterations:        %d\n\n", total_iterations_run);
        printf("   Operations:        %.3f GFLOP/s\n", gflops);
        printf("   Effective BW:      %.2f GB/s (Lower bound - Ideal Cache)\n", bw_cached_GBs);
        printf("   Actual BW:         %.2f GB/s (Upper bound - No Cache)\n\n", bw_uncached_GBs);

        int n_ranks = (comm != NULL) ? comm->size : 1;
        double avg_edges = (double)sum_edges / n_ranks;
        double avg_vol   = (double)sum_vol / n_ranks;

        printf("   Local Edges (NNZ):  Min: %lld | Avg: %.1f | Max: %lld\n", min_edges, avg_edges, max_edges);
        printf("   Comm Volume (Byte): Min: %lld | Avg: %.1f | Max: %lld\n\n", min_vol, avg_vol, max_vol);
    }

    gpuErrchk(cudaFree(d_error_out));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}