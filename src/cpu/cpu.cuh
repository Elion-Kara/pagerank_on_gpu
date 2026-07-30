#ifndef CPU_CUH
#define CPU_CUH
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "../utils/utils.cuh"

int pagerank_cpu_coo(
    const Graph *g,
    float *pr,
    float *pr_next,
    float damping_factor,
    float tolerance,
    int max_iter);
    
int pagerank_cpu_csr(
    const Graph *g,
    float *pr,
    float *pr_next,
    float damping_factor,
    float tolerance,
    int max_iter);

#endif

