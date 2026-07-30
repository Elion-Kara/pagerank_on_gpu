#ifndef GPU_CUH
#define GPU_CUH

#include "../utils/utils.cuh" 
#include <cusparse.h> 

void sort_coo_by_destination(Graph* g);

int launch_pagerank_coo(
    Graph* g, 
    float* d_pr, 
    float* d_pr_next, 
    float damping, 
    float tolerance, 
    int max_iter, 
    float* d_error_out,
    CommPattern* comm
); 

int launch_pagerank_coo_cusparse(
    Graph* g, 
    float* d_pr, 
    float* d_pr_next,
    float damping, 
    float tolerance, 
    int max_iter, 
    float* d_error_out, 
    CommPattern* comm
);

int launch_pagerank_csr_scalar(
    Graph* g,
    float* d_pr, 
    float* d_pr_next, 
    float damping,
    float tolerance, 
    int max_iter,
    float* d_error_out,
    CommPattern* comm
); 

int launch_pagerank_csr_block(
    Graph* g, 
    float* d_pr,
    float* d_pr_next, 
    float damping, 
    float tolerance, 
    int max_iter, 
    float* d_error_out,
    CommPattern* comm
);

int launch_pagerank_static_csr(
    Graph* g, 
    float* d_pr, 
    float* d_pr_next, 
    float damping, 
    float tolerance, 
    int max_iter, 
    float* d_error_out,
    CommPattern* comm
);

int launch_pagerank_cusparse(
    Graph* g, 
    float* d_pr, 
    float* d_pr_next, 
    float damping, 
    float tolerance, 
    int max_iter, 
    float* d_error_out,
    CommPattern* comm
);

float compute_l1_error_gpu(
    Graph* g,
    const float* d_pr, 
    const float* d_pr_next, 
    float* d_error_out,
    CommPattern* comm
);

void reset_device_vectors(
    float* d_pr,
    float* d_pr_next, 
    int num_vertices
);


#endif