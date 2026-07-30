
#include "cpu.cuh"


int pagerank_cpu_coo(
    const Graph *g,
    float *pr,
    float* pr_next,
    float damping_factor,
    float tolerance,
    int max_iter)
{
    int V = g->num_vertices;
    int E = g->num_edges;

    // Initailize pr vector to 1/V
    float val = 1.0f / V;
    for (int i=0; i < V; i++){
        pr[i] = val;
    }

    float base_score = (1.0f - damping_factor) / V;
    int iter = 0;
    float error = 1.0f;

    // PageRank iterations
    while(iter < max_iter && error > tolerance){
        error = 0.0f;

        // Clean pr_next for accumulation
        for(int i = 0; i < V; i++) {
            pr_next[i] = 0.0f; 
        }

        for(int i=0; i<E; i++){
            int src = g->row_indices[i];
            int dest = g->col_indices[i];

            pr_next[dest] += pr[src] / g->out_degree[src];
        }

        for(int i=0; i<V; i++) {
            pr_next[i] = base_score + damping_factor * pr_next[i];
            error += fabs(pr_next[i] - pr[i]);
            pr[i] = pr_next[i];
        }
        iter++;
    }
    return iter;
}

int pagerank_cpu_csr(
    const Graph *g,
    float *pr,
    float* pr_next,
    float damping_factor,
    float tolerance,
    int max_iter)
{
    int V = g->num_vertices;

    // Initailize pr vectors to 1/V
    init_pr_vectors(pr, pr_next, V);

    float base_score = (1.0f - damping_factor) / V;
    int iter = 0;
    float error = 1.0f;

    // PageRank iterations
    while (iter < max_iter && error > tolerance) {
        error = 0.0f;

        for (int i = 0; i < V; i++) {
            float incoming_sum = 0.0f;             
            int start_edge = g->row_ptr[i];
            int end_edge   = g->row_ptr[i + 1];

            for (int j = start_edge; j < end_edge; j++) {
                int src = g->col_indices[j];
                incoming_sum += pr[src] / g->out_degree[src];
            }
            pr_next[i] = base_score + damping_factor * incoming_sum;
        }
        
        for (int i = 0; i < V; i++) {
            error += fabs(pr_next[i] - pr[i]);
            pr[i] = pr_next[i];
        }
        
        iter++;
    }
    return iter;
}

