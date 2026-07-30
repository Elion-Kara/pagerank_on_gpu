#ifndef UTILS_CUH
#define UTILS_CUH
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <cub/cub.cuh>
#include <mpi.h>
#include <cuda_runtime.h>
#ifdef USE_NCCL
#include <nccl.h>
#endif

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__, true); }

#define TIMER_DEF     struct timeval temp_1, temp_2

#define TIMER_START   gettimeofday(&temp_1, (struct timezone*)0)

#define TIMER_STOP    gettimeofday(&temp_2, (struct timezone*)0)

#define TIMER_ELAPSED ((temp_2.tv_sec - temp_1.tv_sec) * 1000.0 + \
                       (temp_2.tv_usec - temp_1.tv_usec) / 1000.0)


typedef enum {
    COO_FORMAT,
    CSR_FORMAT
} GraphFormat;

typedef struct {
    int num_vertices;
    int num_edges;
    GraphFormat format;
    int   *col_indices;  //  Shared
    int   *row_ptr;      //  GraphFormat == CSR_FORMAT
    int   *row_indices;  //  GraphFormat == COO_FORMAT
    int   *out_degree;   //  #num_vertices

    int   *partition_bounds; // Array che contiene gli "start_vertex" di ogni rank
} Graph;

typedef struct {
    int rank;
    int size;
    
    int* send_counts;    // Quanti vertici inviare a ogni rank
    int* recv_counts;    // Quanti vertici ricevere da ogni rank
    int** send_indices;  // Gli ID locali dei vertici da impacchettare per l'invio
    int** recv_indices;  // (Opzionale) Gli ID per sapere dove spacchettare la ricezione

    // Array e Buffer per GPU (Esecuzione CUDA-Aware MPI)
    int** d_send_indices;
    int** d_recv_indices;
    float** d_send_buffers;
    float** d_recv_buffers;
    
    // Handler per chiamate MPI asincrone
    MPI_Request* requests;

#ifdef USE_NCCL
    ncclComm_t nccl_comm;
    cudaStream_t stream;
#endif
} CommPattern;

typedef int (*PageRankKernel)(
    Graph* g,
    float* d_pr,
    float* d_pr_next, 
    float damping,
    float tolerance,
    int max_iter,
    float* d_error_out,
    
    CommPattern* comm
);



// ––– File handlers –––
Graph parse_and_create_coo(const char* filename);
void save_reference_to_file(const char* filepath, const float* ranks, int num_vertices, int iterations);
bool load_reference_from_file(const char* filepath, float* ranks, int expected_vertices, int* out_iterations);
void generate_rank_filename(const char* input_filepath, char* output_buffer, size_t buffer_size);


// ––– Memory handlers ––– 
void gpuAssert(cudaError_t code, const char *file, int line, bool abort);
Graph copy_graph_to_device(const Graph *g);
void free_device_graph(Graph *g);
void free_host_graph(Graph *g);
void free_comm_pattern(CommPattern* comm);

// ––– Graph handlers –––
void handle_dangling_nodes(Graph *g);
Graph convert_coo_to_csr(const Graph* g_coo);
void init_pr_vectors(float* pr, float* pr_next, int size);

// –– Communitacion handlers
Graph distribute_matrix_1D(const Graph* global_coo, int rank, int size);
CommPattern setup_communication(const Graph* local_coo, int rank, int size);

// –– Benchmark handlers –––
int validate_results(const float* cpu_ranks,const float* gpu_ranks, int start_v, int end_v,
    float tolerance, int cpu_iters,int gpu_iters, int rank);
void run_gpu_benchmark(const char* alg_name, PageRankKernel kernel_launcher,
                    Graph* g, float* d_pr, float* d_pr_next,
                    float damping, float tolerance, 
                    int WARMUP, int NITER, int MAX_ITER,
                    const float* h_pr, const int cpu_iter, const float VAL_TOLERANCE, 
                    CommPattern* comm);

#endif // UTILS_CUH