#include "gpu.cuh"

// 
//  –––– GHOST-VERTEX EXCHANGE (MULTI-GPU COMM) ––––
// 
// Every rank owns a contiguous range of destination vertices. Before each
// local SpMV, a rank must fetch the current rank value of every "ghost"
// source vertex it needs but does not own. This section implements the
// pack -> transfer (MPI or NCCL) -> unpack pipeline used by every kernel
// launcher below.

__global__ void pack_ghosts_kernel(const float* pr, const int* indices, float* buffer, int count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        buffer[tid] = pr[indices[tid]];
    }
}

__global__ void unpack_ghosts_kernel(float* pr, const int* indices, const float* buffer, int count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        pr[indices[tid]] = buffer[tid];
    }
}

void exchange_ghost_entries(float* d_pr, CommPattern* comm) {
    int req_count = 0;
    int threadsPerBlock = 256;

    // --- STREAM SETUP ---
    cudaStream_t current_stream = 0; // Default stream, used by the MPI backend
#ifdef USE_NCCL
    current_stream = comm->stream;   // Dedicated async stream, used by the NCCL backend
#endif

    // --- 1. PACK ---
    // Gather the values that each peer rank needs into contiguous send buffers.
    for (int p = 0; p < comm->size; p++) {
        if (p != comm->rank && comm->send_counts[p] > 0) {
            int blocks = (comm->send_counts[p] + threadsPerBlock - 1) / threadsPerBlock;
            pack_ghosts_kernel<<<blocks, threadsPerBlock, 0, current_stream>>>(
                d_pr, comm->d_send_indices[p], comm->d_send_buffers[p], comm->send_counts[p]
            );
        }
    }

    // --- 2. TRANSFER (MPI or NCCL) ---
#ifdef USE_NCCL
    // NCCL enqueues the network operations right after the pack kernels, on
    // the same stream, so no extra host-side synchronization is required here.
    ncclGroupStart();
    for (int p = 0; p < comm->size; p++) {
        if (p == comm->rank) continue;

        if (comm->send_counts[p] > 0) {
            ncclSend(comm->d_send_buffers[p], comm->send_counts[p], ncclFloat,
                     p, comm->nccl_comm, current_stream);
        }

        if (comm->recv_counts[p] > 0) {
            ncclRecv(comm->d_recv_buffers[p], comm->recv_counts[p], ncclFloat,
                     p, comm->nccl_comm, current_stream);
        }
    }
    ncclGroupEnd();
#else
    // Plain MPI needs the GPU to have finished packing before the host can
    // safely hand the device pointers to MPI_Isend/MPI_Irecv.
    gpuErrchk(cudaDeviceSynchronize());

    for (int p = 0; p < comm->size; p++) {
        if (p == comm->rank) continue;

        if (comm->recv_counts[p] > 0) {
            MPI_Irecv(comm->d_recv_buffers[p], comm->recv_counts[p], MPI_FLOAT,
                      p, 0, MPI_COMM_WORLD, &comm->requests[req_count++]);
        }
        if (comm->send_counts[p] > 0) {
            MPI_Isend(comm->d_send_buffers[p], comm->send_counts[p], MPI_FLOAT,
                      p, 0, MPI_COMM_WORLD, &comm->requests[req_count++]);
        }
    }

    MPI_Waitall(req_count, comm->requests, MPI_STATUSES_IGNORE);
#endif

    // --- 3. UNPACK ---
    // Scatter the received values into the local rank vector at the correct
    // ghost-vertex slots.
    for (int p = 0; p < comm->size; p++) {
        if (p != comm->rank && comm->recv_counts[p] > 0) {
            int blocks = (comm->recv_counts[p] + threadsPerBlock - 1) / threadsPerBlock;
            unpack_ghosts_kernel<<<blocks, threadsPerBlock, 0, current_stream>>>(
                d_pr, comm->d_recv_indices[p], comm->d_recv_buffers[p], comm->recv_counts[p]
            );
        }
    }

    // --- 4. FINAL SYNC ---
    // Make sure the unpack is complete before the caller launches the local
    // SpMV kernel, which reads the freshly-unpacked ghost values.
#ifdef USE_NCCL
    cudaStreamSynchronize(current_stream);
#else
    gpuErrchk(cudaDeviceSynchronize());
#endif
}

// 
//  ––— SHARED AUXILIARY KERNELS (INIT, BLOCK REDUCTION, L1 ERROR) –––
//


__global__
void init_pr_kernel(float* d_pr, int N, float init_val) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        d_pr[tid] = init_val;
    }
}

__device__ inline float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Block-level reduction built on top of warp_reduce_sum (uses shared memory
// to combine the per-warp partial sums).
__device__ inline float block_reduce_sum(float val, float* shared_warp_sums) {
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    // 1. Each warp reduces its own values.
    val = warp_reduce_sum(val);

    // 2. The first thread of each warp writes the partial sum to shared memory.
    if (lane == 0) {
        shared_warp_sums[wid] = val;
    }
    __syncthreads(); // Wait until every warp has written its partial sum.

    // 3. The first warp reads back the partial sums (0.0f for the warps that
    //    do not exist when blockDim.x is not a multiple of the warp count).
    val = (threadIdx.x < blockDim.x / warpSize) ? shared_warp_sums[lane] : 0.0f;

    // 4. Final reduction, performed entirely within the first warp.
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__
void l1_error_kernel(const float* pr, const float* pr_next, int start_vertex, int end_vertex, float* d_error_out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float local_diff = 0.0f;

    // Only accumulate the absolute difference for vertices owned by this rank.
    if (tid >= start_vertex && tid < end_vertex) {
        local_diff = fabsf(pr_next[tid] - pr[tid]);
    }

    __shared__ float shared_warp_sums[32];
    float block_sum = block_reduce_sum(local_diff, shared_warp_sums);

    if (threadIdx.x == 0) {
        atomicAdd(d_error_out, block_sum);
    }
}

// Computes the local (per-rank) L1 convergence error ||pr_next - pr||_1,
// restricted to the vertex range owned by this rank.
float compute_l1_error_gpu(
    Graph* g,
    const float* d_pr,
    const float* d_pr_next,
    float* d_error_out,
    CommPattern* comm)
{
    int rank = (comm != NULL) ? comm->rank : 0;

    int start_vertex = (g->partition_bounds != NULL) ? g->partition_bounds[rank] : 0;
    int end_vertex   = (g->partition_bounds != NULL) ? g->partition_bounds[rank + 1] : g->num_vertices;

    gpuErrchk(cudaMemset(d_error_out, 0, sizeof(float)));

    int threadsPerBlock = 256;
    int blocksPerGrid = (g->num_vertices + threadsPerBlock - 1) / threadsPerBlock;

    l1_error_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_pr, d_pr_next, start_vertex, end_vertex, d_error_out
    );
    gpuErrchk(cudaPeekAtLastError());

    float h_error = 0.0f;
    gpuErrchk(cudaMemcpy(&h_error, d_error_out, sizeof(float), cudaMemcpyDeviceToHost));

    return h_error;
}

// 
// ––– COO KERNEL (PUSH) –––
// 

__global__
void pagerank_coo_push_kernel(
    int num_edges,
    const int *row_indices,
    const int *col_indices,
    const int *out_degree,
    const float *pr,
    float *pr_next,
    float damping_factor)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_edges) {
        int src = row_indices[tid];
        int dest = col_indices[tid];

        float contribution = (pr[src] / out_degree[src]) * damping_factor;

        atomicAdd(&pr_next[dest], contribution);
    }
}

// 
//  ––— CSR KERNELS (PULL) –––
// 

// One thread per vertex.
__global__ void pagerank_csr_scalar(
    int num_vertices,
    const int* row_ptr,
    const int* col_indices,
    const int* out_degree,
    const float* pr,
    float* pr_next,
    float damping_factor)
{
    int dest = blockIdx.x * blockDim.x + threadIdx.x;

    if (dest < num_vertices) {
        int start_edge = row_ptr[dest];
        int end_edge = row_ptr[dest + 1];

        float c = 0.0f;
        float base_score = (1.0f - damping_factor) / (float)num_vertices;

        for (int e = start_edge; e < end_edge; ++e) {
            int src = col_indices[e];
            c += pr[src] / out_degree[src];
        }
        pr_next[dest] = base_score + damping_factor * c;
    }
}

// One thread block per vertex.
__global__
void pagerank_csr_block(
    int num_vertices,
    const int *row_ptr,
    const int *col_indices,
    const int *out_degree,
    const float *pr,
    float *pr_next,
    float damping_factor)
{
    int dest = blockIdx.x; // one block handles exactly one vertex

    if (dest >= num_vertices) return; // safety check: more blocks than vertices

    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    float base_score = (1.0f - damping_factor) / (float)num_vertices;

    int start_edge = row_ptr[dest];
    int end_edge = row_ptr[dest + 1];

    float local_sum = 0.0f;

    // 1. Cooperative, block-strided read of the row's neighbors: if there are
    //    more edges than threads, each thread processes several of them.
    for (int i = start_edge + tid; i < end_edge; i += blockDim.x) {
        int src = col_indices[i];
        local_sum += pr[src] / out_degree[src];
    }

    // Store the partial sums in shared memory.
    sdata[tid] = local_sum;
    __syncthreads();

    // 2. Parallel tree reduction in shared memory.
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // 3. Only thread 0 writes the final result.
    if (tid == 0) {
        pr_next[dest] = base_score + damping_factor * sdata[0];
    }
}

// 
//  ––— HYBRID CSR KERNELS (degree-partitioned: scalar + block) –––
// 

// Thread-per-vertex kernel, applied to the first Np entries of P (the low-degree vertices).
__global__ void pagerank_hybrid_scalar_kernel(
    int Np,
    const int* P,
    const int* row_ptr,
    const int* col_ind,
    const int* out_degree,
    const float* pr,
    float* pr_next,
    float damping_factor,
    int num_vertices)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < Np) {
        int dest = P[i]; // map the logical index back to the actual vertex id

        float c = 0.0f;
        float base_score = (1.0f - damping_factor) / (float)num_vertices;

        int start_edge = row_ptr[dest];
        int end_edge = row_ptr[dest + 1];

        for (int e = start_edge; e < end_edge; ++e) {
            int src = col_ind[e];
            c += pr[src] / (float)out_degree[src];
        }

        pr_next[dest] = base_score + damping_factor * c;
    }
}

// Block-per-vertex kernel, applied to the remaining entries of P (the high-degree vertices).
__global__ void pagerank_hybrid_block_kernel(
    int num_high_degree,
    int Np,
    const int* P,
    const int* row_ptr,
    const int* col_indices,
    const int* out_degree,
    const float* pr,
    float* pr_next,
    float damping_factor,
    int num_vertices)
{
    int i = blockIdx.x; // logical index of the hub vertex

    if (i >= num_high_degree) return;

    // High-degree vertices are stored in P shifted by Np positions.
    int dest = P[Np + i];
    int tid = threadIdx.x;

    extern __shared__ float sdata[];

    float base_score = (1.0f - damping_factor) / (float)num_vertices;
    float local_sum = 0.0f;

    int start_edge = row_ptr[dest];
    int end_edge = row_ptr[dest + 1];

    for (int e = start_edge + tid; e < end_edge; e += blockDim.x) {
        int src = col_indices[e];
        local_sum += pr[src] / (float)out_degree[src];
    }

    sdata[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        pr_next[dest] = base_score + damping_factor * sdata[0];
    }
}

// 
// ––— KERNEL LAUNCHERS –––
// 

//  COO Vector (naive atomic push)
int launch_pagerank_coo(
    Graph* g, float* d_pr, float* d_pr_next,
    float damping, float tolerance, int max_iter, float* d_error_out, CommPattern* comm)
{
    int iter = 0;
    float error = 1.0f;
    int threadsPerBlock = 256;

    float* current = d_pr;
    float* next = d_pr_next;

    int blocks_for_vertices = (g->num_vertices + threadsPerBlock - 1) / threadsPerBlock;
    int blocks_for_edges = (g->num_edges + threadsPerBlock - 1) / threadsPerBlock;

    // Initial setup (iteration 0).
    float init_val = 1.0f / (float)g->num_vertices;
    init_pr_kernel<<<blocks_for_vertices, threadsPerBlock>>>(current, g->num_vertices, init_val);
    gpuErrchk(cudaDeviceSynchronize());

    float base_score = (1.0f - damping) / (float)g->num_vertices;

    // Convergence loop.
    while (error > tolerance && iter < max_iter) {

        if (comm != NULL) {
            exchange_ghost_entries(current, comm);
        }

        // in the PUSH (COO) model, threads perform atomicAdd, so
        // the destination buffer (next) must be reset to base_score at the
        // start of every iteration, otherwise it would accumulate on top of
        // the previous iteration's values.
        init_pr_kernel<<<blocks_for_vertices, threadsPerBlock>>>(next, g->num_vertices, base_score);

        pagerank_coo_push_kernel<<<blocks_for_edges, threadsPerBlock>>>(
            g->num_edges,
            g->row_indices,
            g->col_indices,
            g->out_degree,
            current,
            next,
            damping
        );

        float local_error = compute_l1_error_gpu(g, current, next, d_error_out, comm);

        if (comm != NULL) {
            MPI_Allreduce(&local_error, &error, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else {
            error = local_error;
        }

        float* temp = current;
        current = next;
        next = temp;

        iter++;
    }

    // Pointer contract with the host: make sure the final result is in d_pr.
    if (iter % 2 != 0) {
        gpuErrchk(cudaMemcpy(d_pr, current, g->num_vertices * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    gpuErrchk(cudaPeekAtLastError());

    return iter;
}

// ––– COO destination sort –––

// Forward declaretion, usefull for COO
void global_exclusive_scan(int* d_in, int* d_out, int num_items);


__global__ void histogram_by_dest_kernel(int num_edges, const int* col_indices, int* count) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < num_edges) {
        atomicAdd(&count[col_indices[e]], 1);
    }
}

__global__ void scatter_by_dest_kernel(
    int num_edges,
    const int* row_indices_in, const int* col_indices_in,
    int* write_cursor,
    int* row_indices_out, int* col_indices_out)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < num_edges) {
        int dest = col_indices_in[e];
        int pos = atomicAdd(&write_cursor[dest], 1);
        row_indices_out[pos] = row_indices_in[e];
        col_indices_out[pos] = dest;
    }
}

void sort_coo_by_destination(Graph* g) {
    int V = g->num_vertices;
    int E = g->num_edges;
    int threadsPerBlock = 256;
    int blocks_e = (E + threadsPerBlock - 1) / threadsPerBlock;

    //  Histogram: number of edges per destination vertex.
    int *d_count, *d_offsets;
    gpuErrchk(cudaMalloc(&d_count, (V + 1) * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_offsets, (V + 1) * sizeof(int)));
    gpuErrchk(cudaMemset(d_count, 0, (V + 1) * sizeof(int)));

    histogram_by_dest_kernel<<<blocks_e, threadsPerBlock>>>(E, g->col_indices, d_count);
    gpuErrchk(cudaPeekAtLastError());

    //  Exclusive prefix sum: turns per-destination counts into bucket offsets.
    global_exclusive_scan(d_count, d_offsets, V + 1);

    //    Scatter every edge into its final, sorted position. write_cursor
    //    starts as a copy of the bucket offsets and is advanced atomically
    //    as edges are written into their bucket.
    int *d_row_out, *d_col_out, *d_write_cursor;
    gpuErrchk(cudaMalloc(&d_row_out, E * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_col_out, E * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_write_cursor, V * sizeof(int)));
    gpuErrchk(cudaMemcpy(d_write_cursor, d_offsets, V * sizeof(int), cudaMemcpyDeviceToDevice));

    scatter_by_dest_kernel<<<blocks_e, threadsPerBlock>>>(
        E, g->row_indices, g->col_indices, d_write_cursor, d_row_out, d_col_out);
    gpuErrchk(cudaPeekAtLastError());

    // Replace the original (unsorted) arrays with the sorted ones.
    gpuErrchk(cudaFree(d_count));
    gpuErrchk(cudaFree(d_offsets));
    gpuErrchk(cudaFree(d_write_cursor));
    gpuErrchk(cudaFree(g->row_indices));
    gpuErrchk(cudaFree(g->col_indices));
    g->row_indices = d_row_out;  // src, reordered to match the sorted dest
    g->col_indices = d_col_out;  // dest, now monotonically increasing
}

// --- COO cuSPARSE --------------------------------------------------------
__global__ void init_coo_values_kernel(int num_edges, const int* row_indices /*src*/, const int* out_degree, float* values) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < num_edges) {
        int src = row_indices[e];
        values[e] = 1.0f / (float)out_degree[src];
    }
}

int launch_pagerank_coo_cusparse(
    Graph* g, float* d_pr, float* d_pr_next,
    float damping, float tolerance, int max_iter, float* d_error_out, CommPattern* comm)
{
    int iter = 0;
    float error = 1.0f;
    float base_score = (1.0f - damping) / (float)g->num_vertices;
    int threadsPerBlock = 256;

    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // Static per-edge weights (1 / out_degree(src))
    float* d_values;
    gpuErrchk(cudaMalloc(&d_values, g->num_edges * sizeof(float)));
    int blocks_e = (g->num_edges + threadsPerBlock - 1) / threadsPerBlock;
    init_coo_values_kernel<<<blocks_e, threadsPerBlock>>>(g->num_edges, g->row_indices, g->out_degree, d_values);

    cusparseSpMatDescr_t matA;
    cusparseCreateCoo(&matA, g->num_vertices, g->num_vertices, g->num_edges,
                       g->col_indices,   // cooRowInd -> dest
                       g->row_indices,   // cooColInd -> src
                       d_values,
                       CUSPARSE_INDEX_32I,
                       CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

    float* current = d_pr;
    float* next = d_pr_next;

    cusparseDnVecDescr_t vecCurr, vecNext;
    cusparseCreateDnVec(&vecCurr, g->num_vertices, current, CUDA_R_32F);
    cusparseCreateDnVec(&vecNext, g->num_vertices, next, CUDA_R_32F);

    float alpha = damping;
    float beta = 1.0f;
    size_t bufferSize = 0;
    void* dBuffer = NULL;
    cusparseSpMV_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecCurr, &beta, vecNext, CUDA_R_32F,
        CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize);
    gpuErrchk(cudaMalloc(&dBuffer, bufferSize));

    int blocks_v = (g->num_vertices + threadsPerBlock - 1) / threadsPerBlock;
    init_pr_kernel<<<blocks_v, threadsPerBlock>>>(current, g->num_vertices, 1.0f / (float)g->num_vertices);

    while (error > tolerance && iter < max_iter) {

        if (comm != NULL) {
            exchange_ghost_entries(current, comm);
        }

        init_pr_kernel<<<blocks_v, threadsPerBlock>>>(next, g->num_vertices, base_score);

        cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &alpha, matA, vecCurr, &beta, vecNext, CUDA_R_32F,
                     CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);

        float local_error = compute_l1_error_gpu(g, current, next, d_error_out, comm);
        if (comm != NULL) {
            MPI_Allreduce(&local_error, &error, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else {
            error = local_error;
        }

        float* temp = current; current = next; next = temp;
        cusparseDnVecDescr_t temp_vec = vecCurr; vecCurr = vecNext; vecNext = temp_vec;

        iter++;
    }

    if (iter % 2 != 0) {
        gpuErrchk(cudaMemcpy(d_pr, current, g->num_vertices * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    gpuErrchk(cudaFree(dBuffer));
    gpuErrchk(cudaFree(d_values));
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecCurr);
    cusparseDestroyDnVec(vecNext);
    cusparseDestroy(handle);

    return iter;
}

// --- CSR Scalar -----------------------------------------------------------
int launch_pagerank_csr_scalar(
    Graph* g, float* d_pr, float* d_pr_next,
    float damping, float tolerance, int max_iter, float* d_error_out, CommPattern* comm)
{
    int iter = 0;
    float error = 1.0f;
    int threadsPerBlock = 256;
    int blocks_per_grid = (g->num_vertices + threadsPerBlock - 1) / threadsPerBlock;

    float* current = d_pr;
    float* next = d_pr_next;

    float init_val = 1.0f / (float)g->num_vertices;

    init_pr_kernel<<<blocks_per_grid, threadsPerBlock>>>(current, g->num_vertices, init_val);
    init_pr_kernel<<<blocks_per_grid, threadsPerBlock>>>(next, g->num_vertices, 0.0f);
    gpuErrchk(cudaDeviceSynchronize());

    while (error > tolerance && iter < max_iter) {

        if (comm != NULL) {
            exchange_ghost_entries(current, comm);
        }

        pagerank_csr_scalar<<<blocks_per_grid, threadsPerBlock>>>(
            g->num_vertices,
            g->row_ptr,
            g->col_indices,
            g->out_degree,
            current,
            next,
            damping
        );

        float local_error = compute_l1_error_gpu(g, current, next, d_error_out, comm);

        if (comm != NULL) {
            MPI_Allreduce(&local_error, &error, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else {
            error = local_error;
        }

        float* temp = current;
        current = next;
        next = temp;

        iter++;
    }

    // Pointer contract: if we ran an odd number of iterations, the final
    // result physically lives in d_pr_next (now pointed to by `current`).
    // Copy it into d_pr so the caller finds it where it expects it.
    if (iter % 2 != 0) {
        gpuErrchk(cudaMemcpy(d_pr, current, g->num_vertices * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    gpuErrchk(cudaPeekAtLastError());

    return iter;
}

// --- CSR Block ------------------------------------------------------------
int launch_pagerank_csr_block(
    Graph* g, float* d_pr, float* d_pr_next,
    float damping, float tolerance, int max_iter, float* d_error_out, CommPattern* comm)
{
    int iter = 0;
    float error = 1.0f;
    int threadsPerBlock = 256;

    // One block per vertex.
    int grid_size_block = g->num_vertices;
    size_t shared_mem_size = threadsPerBlock * sizeof(float);

    int blocks_for_init = (g->num_vertices + threadsPerBlock - 1) / threadsPerBlock;

    float* current = d_pr;
    float* next = d_pr_next;

    float init_val = 1.0f / (float)g->num_vertices;

    init_pr_kernel<<<blocks_for_init, threadsPerBlock>>>(current, g->num_vertices, init_val);
    init_pr_kernel<<<blocks_for_init, threadsPerBlock>>>(next, g->num_vertices, 0.0f);
    gpuErrchk(cudaDeviceSynchronize());

    while (error > tolerance && iter < max_iter) {

        if (comm != NULL) {
            exchange_ghost_entries(current, comm);
        }

        pagerank_csr_block<<<grid_size_block, threadsPerBlock, shared_mem_size>>>(
            g->num_vertices,
            g->row_ptr,
            g->col_indices,
            g->out_degree,
            current,
            next,
            damping
        );

        float local_error = compute_l1_error_gpu(g, current, next, d_error_out, comm);

        if (comm != NULL) {
            MPI_Allreduce(&local_error, &error, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else {
            error = local_error;
        }

        float* temp = current;
        current = next;
        next = temp;

        iter++;
    }

    // Pointer contract: if we ran an odd number of iterations, copy the
    // final result (now in `current`, physically d_pr_next) back into d_pr.
    if (iter % 2 != 0) {
        gpuErrchk(cudaMemcpy(d_pr, current, g->num_vertices * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    gpuErrchk(cudaPeekAtLastError());

    return iter;
}

// 
//  ––– DEGREE-BASED VERTEX PARTITIONING –––
// 

void global_exclusive_scan(int* d_in, int* d_out, int num_items) {
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    // 1st call: pass d_temp_storage = nullptr so CUB tells us how many bytes it needs.
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage, temp_storage_bytes,
        d_in, d_out, num_items
    );

    // Allocate exactly the amount of temporary memory CUB requested.
    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    // 2nd call: perform the actual, highly-optimized scan.
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage, temp_storage_bytes,
        d_in, d_out, num_items
    );

    cudaFree(d_temp_storage);
}

// Marks each vertex with 1 if its out-degree is <= Dp (low-degree), else 0.
__global__ void populate_low_degree(int num_vertices, const int* row_ptr, int Dp, int* Bk) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < num_vertices) {
        int degree = row_ptr[v + 1] - row_ptr[v];
        Bk[v] = (degree <= Dp) ? 1 : 0;
    }
}

// Packs the low-degree vertices into P, using the exclusive-scan offsets.
__global__ void write_low_degree(int num_vertices, const int* row_ptr, int Dp, const int* scan_Bk, int* P) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < num_vertices) {
        int degree = row_ptr[v + 1] - row_ptr[v];
        if (degree <= Dp) {
            P[scan_Bk[v]] = v;
        }
    }
}

// Marks each vertex with 1 if its out-degree is > Dp (high-degree), else 0.
__global__ void populate_high_degree(int num_vertices, const int* row_ptr, int Dp, int* Bk) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < num_vertices) {
        int degree = row_ptr[v + 1] - row_ptr[v];
        Bk[v] = (degree > Dp) ? 1 : 0;
    }
}

// Packs the high-degree vertices into P, offset by Np (the low-degree count).
__global__ void write_high_degree(int num_vertices, const int* row_ptr, int Dp, const int* scan_Bk, int Np, int* P) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < num_vertices) {
        int degree = row_ptr[v + 1] - row_ptr[v];
        if (degree > Dp) {
            P[Np + scan_Bk[v]] = v;
        }
    }
}

// Partitions vertex ids into a low-degree prefix and a high-degree suffix of
// P, using the classic histogram + exclusive-scan + scatter scheme. Returns
// Np, the number of low-degree vertices (P is filled in-place through d_P).
int partition_graph(
    int num_vertices,
    const int* d_row_ptr,
    int Dp,
    int* d_P,
    int threads_per_block)
{
    int blocks = (num_vertices + threads_per_block - 1) / threads_per_block;

    // Bk (and its scanned counterpart) is allocated with V + 1 entries so
    // that Bk[V] can safely hold the exclusive-scan's total count.
    int *d_Bk, *d_scan_Bk;
    gpuErrchk(cudaMalloc(&d_Bk, (num_vertices + 1) * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_scan_Bk, (num_vertices + 1) * sizeof(int)));

    // --- Low-degree pass ---
    populate_low_degree<<<blocks, threads_per_block>>>(num_vertices, d_row_ptr, Dp, d_Bk);
    gpuErrchk(cudaMemset(&d_Bk[num_vertices], 0, sizeof(int)));
    global_exclusive_scan(d_Bk, d_scan_Bk, num_vertices + 1);

    int Np;
    gpuErrchk(cudaMemcpy(&Np, &d_scan_Bk[num_vertices], sizeof(int), cudaMemcpyDeviceToHost));

    write_low_degree<<<blocks, threads_per_block>>>(num_vertices, d_row_ptr, Dp, d_scan_Bk, d_P);

    // --- High-degree pass ---
    populate_high_degree<<<blocks, threads_per_block>>>(num_vertices, d_row_ptr, Dp, d_Bk);
    global_exclusive_scan(d_Bk, d_scan_Bk, num_vertices + 1);
    write_high_degree<<<blocks, threads_per_block>>>(num_vertices, d_row_ptr, Dp, d_scan_Bk, Np, d_P);

    gpuErrchk(cudaFree(d_Bk));
    gpuErrchk(cudaFree(d_scan_Bk));

    return Np;
}

// 
// ––— CSR HYBRID (STATIC) LAUNCHER –––
// 

int launch_pagerank_static_csr(
    Graph* g,
    float* d_pr,
    float* d_pr_next,
    float damping,
    float tolerance,
    int max_iter,
    float* d_error_out,
    CommPattern* comm)
{
    int num_vertices = g->num_vertices;
    int threadsPerBlock = 256;

    // 1. Vector initialization: pr = 1/|V|, pr_next = 0.
    float init_val = 1.0f / (float)num_vertices;
    int blocks_init = (num_vertices + threadsPerBlock - 1) / threadsPerBlock;

    float* current = d_pr;
    float* next = d_pr_next;

    init_pr_kernel<<<blocks_init, threadsPerBlock>>>(current, num_vertices, init_val);
    init_pr_kernel<<<blocks_init, threadsPerBlock>>>(next, num_vertices, 0.0f);
    gpuErrchk(cudaDeviceSynchronize());

    // 2. Degree-based graph partitioning.
    // Dp is the threshold that separates low-degree from high-degree vertices.
    int Dp = 256;

    int* d_P;
    gpuErrchk(cudaMalloc(&d_P, num_vertices * sizeof(int)));

    int Np = partition_graph(num_vertices, g->row_ptr, Dp, d_P, threadsPerBlock);
    int num_high_degree = num_vertices - Np;

    // 3. Iterative hybrid execution (ping-pong).
    int blocks_scalar = (Np > 0) ? ((Np + threadsPerBlock - 1) / threadsPerBlock) : 0;
    int blocks_hybrid = num_high_degree; // one block per hub vertex
    size_t shared_mem_size = threadsPerBlock * sizeof(float);

    int iter = 0;
    float error = 1.0f;

    while (error > tolerance && iter < max_iter) {

        if (comm != NULL) {
            exchange_ghost_entries(current, comm);
        }

        // Scalar kernel for the low-degree vertices.
        if (Np > 0) {
            pagerank_hybrid_scalar_kernel<<<blocks_scalar, threadsPerBlock>>>(
                Np, d_P, g->row_ptr, g->col_indices, g->out_degree,
                current, next, damping, num_vertices
            );
        }

        // Block kernel for the high-degree (hub) vertices.
        if (num_high_degree > 0) {
            pagerank_hybrid_block_kernel<<<blocks_hybrid, threadsPerBlock, shared_mem_size>>>(
                num_high_degree, Np, d_P, g->row_ptr, g->col_indices, g->out_degree,
                current, next, damping, num_vertices
            );
        }

        float local_error = compute_l1_error_gpu(g, current, next, d_error_out, comm);

        if (comm != NULL) {
            MPI_Allreduce(&local_error, &error, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else {
            error = local_error;
        }

        float* temp = current;
        current = next;
        next = temp;

        iter++;
    }

    if (iter % 2 != 0) {
        gpuErrchk(cudaMemcpy(d_pr, current, num_vertices * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    gpuErrchk(cudaFree(d_P));
    gpuErrchk(cudaPeekAtLastError());

    return iter;
}

// 
// ––— CSR cuSPARSE –––
// 

void reset_device_vectors(float* d_pr, float* d_pr_next, int num_vertices) {
    // Zero d_pr_next in a single call (much faster than a custom kernel).
    gpuErrchk(cudaMemset(d_pr_next, 0, num_vertices * sizeof(float)));

    // Initial PageRank value: 1.0 / N.
    float init_val = 1.0f / (float)num_vertices;

    // Launch the init kernel for d_pr.
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_vertices + threadsPerBlock - 1) / threadsPerBlock;

    init_pr_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_pr, num_vertices, init_val);

    gpuErrchk(cudaPeekAtLastError());
}

__global__ void init_csr_values_kernel(int num_edges, const int* col_indices, const int* out_degree, float* values) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < num_edges) {
        int src = col_indices[e];
        // Edge weight = 1 / out_degree(src).
        values[e] = 1.0f / (float)out_degree[src];
    }
}

int launch_pagerank_cusparse(
    Graph* g, float* d_pr, float* d_pr_next,
    float damping, float tolerance, int max_iter, float* d_error_out, CommPattern* comm)
{
    int iter = 0;
    float error = 1.0f;
    float base_score = (1.0f - damping) / (float)g->num_vertices;
    int threadsPerBlock = 256;

    // 1. cuSPARSE handle.
    cusparseHandle_t handle;
    cusparseCreate(&handle);

    // 2. Precompute the CSR value (weight) array.
    float* d_values;
    gpuErrchk(cudaMalloc(&d_values, g->num_edges * sizeof(float)));
    int blocks_e = (g->num_edges + threadsPerBlock - 1) / threadsPerBlock;
    init_csr_values_kernel<<<blocks_e, threadsPerBlock>>>(g->num_edges, g->col_indices, g->out_degree, d_values);

    // 3. cuSPARSE descriptors (generic API).
    cusparseSpMatDescr_t matA;
    cusparseCreateCsr(&matA, g->num_vertices, g->num_vertices, g->num_edges,
                      g->row_ptr, g->col_indices, d_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

    float* current = d_pr;
    float* next = d_pr_next;

    cusparseDnVecDescr_t vecCurr, vecNext;
    cusparseCreateDnVec(&vecCurr, g->num_vertices, current, CUDA_R_32F);
    cusparseCreateDnVec(&vecNext, g->num_vertices, next, CUDA_R_32F);

    // 4. SpMV configuration: next = alpha * (A * current) + beta * next,
    //    with beta = 1.0 so the SpMV accumulates on top of the base_score
    //    already written into `next` at the start of each iteration.
    float alpha = damping;
    float beta = 1.0f;
    size_t bufferSize = 0;
    void* dBuffer = NULL;
    cusparseSpMV_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, vecCurr, &beta, vecNext, CUDA_R_32F,
        CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize);
    gpuErrchk(cudaMalloc(&dBuffer, bufferSize));

    // Initial setup: current = 1/V.
    int blocks_v = (g->num_vertices + threadsPerBlock - 1) / threadsPerBlock;
    init_pr_kernel<<<blocks_v, threadsPerBlock>>>(current, g->num_vertices, 1.0f / (float)g->num_vertices);

    // 5. PageRank convergence loop.
    while (error > tolerance && iter < max_iter) {

        if (comm != NULL) {
            exchange_ghost_entries(current, comm);
        }

        // Reset next to base_score before accumulating the SpMV result onto it.
        init_pr_kernel<<<blocks_v, threadsPerBlock>>>(next, g->num_vertices, base_score);

        cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                     &alpha, matA, vecCurr, &beta, vecNext, CUDA_R_32F,
                     CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);

        float local_error = compute_l1_error_gpu(g, current, next, d_error_out, comm);

        if (comm != NULL) {
            MPI_Allreduce(&local_error, &error, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        } else {
            error = local_error;
        }

        // Swap both the raw pointers and the matching cuSPARSE dense-vector
        // descriptors, so vecCurr/vecNext always alias current/next.
        float* temp = current; current = next; next = temp;
        cusparseDnVecDescr_t temp_vec = vecCurr; vecCurr = vecNext; vecNext = temp_vec;

        iter++;
    }

    if (iter % 2 != 0) {
        gpuErrchk(cudaMemcpy(d_pr, current, g->num_vertices * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    // Cleanup.
    gpuErrchk(cudaFree(dBuffer));
    gpuErrchk(cudaFree(d_values));
    cusparseDestroySpMat(matA);
    cusparseDestroyDnVec(vecCurr);
    cusparseDestroyDnVec(vecNext);
    cusparseDestroy(handle);

    return iter;
}
