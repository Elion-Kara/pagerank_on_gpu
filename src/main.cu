#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h> 
#include <math.h>  
#include <string.h> 
#include <mpi.h>


#include "utils/utils.cuh"
#include "cpu/cpu.cuh"
#include "gpu/gpu.cuh"

#ifdef USE_NCCL
#include <nccl.h>
#endif

#define WARMUP 3
#define NITER 7
#define MAX_ITER 500
#define DAMPING_FACTOR 0.85f
#define TOLERANCE 1e-5f
#define VAL_TOLERANCE 1e-5f

enum ExecMode {
    CPU_ONLY,
    GPU_ONLY,
    BOTH
};

enum TestMode {
    STRONG,
    COMM,
    FORMAT
};

// –– Main Loop ––
int main(int argc, char *argv[])
{

    //
    // ––– MPI SETUP –––
    //
    int myid, ntask;
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &myid);
	MPI_Comm_size(MPI_COMM_WORLD, &ntask);

    int deviceCount = 0;
    cudaError_t error_id = cudaGetDeviceCount(&deviceCount);

    if (error_id != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(error_id));
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    int gpu_id = myid % deviceCount;
    cudaSetDevice(gpu_id);

    // DEBUG
    fprintf(stdout, "Process %d mapped to GPU %d (Total GPUs: %d).\n", myid, gpu_id, deviceCount);

#ifdef USE_NCCL
    ncclComm_t nccl_comm;
    ncclUniqueId nccl_id;
    cudaStream_t nccl_stream;
    
    if (myid == 0) {
        ncclGetUniqueId(&nccl_id);
    }
    
    // Broadcast dell'ID da Rank 0 a tutti gli altri rank
    MPI_Bcast(&nccl_id, sizeof(nccl_id), MPI_BYTE, 0, MPI_COMM_WORLD);
    
    // Inizializza il communicator NCCL
    ncclCommInitRank(&nccl_comm, ntask, nccl_id, myid);
    cudaStreamCreate(&nccl_stream);
    
    if (myid == 0) {
        printf("[*] NCCL Communicator initialized successfully.\n");
    }
#endif
    
    //
    // ––– INPUT HANDELING –––
    //
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <COO|CSR> <cpu|gpu|both> <matrix1.mtx> [matrix2.mtx ...]\n", argv[0]);
        return EXIT_FAILURE;
    } 

    /// FIXME: is it needed?
    srand(42);

    // Read Test format from input
    GraphFormat format;
    if (strcmp(argv[1], "COO") == 0) {
        format = COO_FORMAT;
    } else if (strcmp(argv[1], "CSR") == 0) {
        format = CSR_FORMAT;
    } else {
        fprintf(stderr, "[!] Error: Unknown format. Use 'COO' or 'CSR'.\n");
        return EXIT_FAILURE;
    }

    // Check for execution mode (CPU, GPU, BOTH)
    ExecMode mode = BOTH;
    if (strcmp(argv[2], "cpu") == 0) {
        mode = CPU_ONLY;
    } else if (strcmp(argv[2], "gpu") == 0) {
        mode = GPU_ONLY;
    } else if (strcmp(argv[2], "both") == 0){
        mode = BOTH;
    } else {
        fprintf(stderr, "[!] Error: Unknown execution mode. Use 'cpu', 'gpu' or 'both'.\n");
        return EXIT_FAILURE;
    }

    //
    // ––– RUNNING TESTS –––
    //
    
    for (int idx_file = 3; idx_file < argc; idx_file++){
        const char* filename = argv[idx_file];

        if (myid == 0) {
            fprintf(stdout, "==== Matrix: %s ====\n", filename);
            fprintf(stdout, " Running Test with Matrix format: %s\n\n", format == COO_FORMAT ? "COO" : "CSR");
        }
        
        //
        // ––– 1. Disk reading and CPU setup –––
        //
        Graph global_coo;
        Graph global_csr;

        if (myid == 0) {
            global_coo = parse_and_create_coo(filename);
            handle_dangling_nodes(&global_coo); 
        }

        Graph h_g_coo = distribute_matrix_1D(myid == 0 ? &global_coo : NULL, myid, ntask);
    
        CommPattern comm;
        CommPattern* p_comm = NULL;

        if (ntask > 1) {
            comm = setup_communication(&h_g_coo, myid, ntask);
            p_comm = &comm;
        }

#ifdef USE_NCCL
        comm.nccl_comm = nccl_comm;
        comm.stream = nccl_stream;
#endif

        Graph h_g_csr;
        float* h_ranks;
        float* h_ranks_final_ref; 
        int h_iters = 0;
        gpuErrchk(cudaMallocHost((void**)&h_ranks, h_g_coo.num_vertices * sizeof(float)));
        gpuErrchk(cudaMallocHost((void**)&h_ranks_final_ref, h_g_coo.num_vertices * sizeof(float)));

        if(format == CSR_FORMAT){
            h_g_csr = convert_coo_to_csr(&h_g_coo);
        }

        int local_edges = (format == CSR_FORMAT) ? h_g_csr.num_edges : h_g_coo.num_edges;
        fprintf(stdout,"  [RANK %d] Local NNZ (Edges): %d\n", myid, local_edges);

        if (ntask > 1) {
            int total_elements_sent = 0;
            int total_elements_recv = 0;
            
            // Somma i vertici scambiati con tutti gli altri rank
            for (int i = 0; i < comm.size; i++) {
                total_elements_sent += comm.send_counts[i];
                total_elements_recv += comm.recv_counts[i];
            }
            
            size_t send_volume_bytes = total_elements_sent * sizeof(float);
            size_t recv_volume_bytes = total_elements_recv * sizeof(float);
            
            printf("  [RANK %d] Comm Volume -> Sent: %zu bytes | Recv: %zu bytes\n", 
                   myid, send_volume_bytes, recv_volume_bytes);
        }

        TIMER_DEF;
        //
        // ––– 2. CPU execution –––
        //
        if (mode == CPU_ONLY || mode == BOTH){
                
            // OTTIMIZZAZIONE 1: Ritarda la conversione CSR globale a questo punto, 
            // DOPO che distribute_matrix_1D ha finito di usare la RAM per lo smistamento.
            if (myid == 0 && format == CSR_FORMAT) {
                global_csr = convert_coo_to_csr(&global_coo);
            }

            if (myid == 0){
                TIMER_START;
                if(format == COO_FORMAT){
                    h_iters = pagerank_cpu_coo(&global_coo, h_ranks, h_ranks_final_ref,
                        DAMPING_FACTOR, TOLERANCE, MAX_ITER);
                }else if(format == CSR_FORMAT){
                    h_iters = pagerank_cpu_csr(&global_csr, h_ranks, h_ranks_final_ref, 
                        DAMPING_FACTOR, TOLERANCE, MAX_ITER);
                }
                TIMER_STOP;        
                fprintf(stdout, "  CPU -> Converged in %lf ms for %d iterations.\n", TIMER_ELAPSED, h_iters);
            }
            
            MPI_Bcast(&h_iters, 1, MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(h_ranks_final_ref, h_g_coo.num_vertices, MPI_FLOAT, 0, MPI_COMM_WORLD);
            
            if (mode == CPU_ONLY){
                char rank_filepath[256];
                generate_rank_filename(filename, rank_filepath, sizeof(rank_filepath));
                if (myid == 0){
                    save_reference_to_file(rank_filepath, h_ranks_final_ref, h_g_coo.num_vertices, h_iters);
                }
            }

            // OTTIMIZZAZIONE 2: "Svuota il cestino" prima di attivare le GPU.
            if (myid == 0) {
                free_host_graph(&global_coo);
                if (format == CSR_FORMAT) free_host_graph(&global_csr);
            }
        }
        
        //
        // ––– 3. GPU execution –––
        //
        if (mode == GPU_ONLY || mode == BOTH){
            Graph d_g_coo, d_g_csr;
            float *d_pr, *d_pr_next;

            TIMER_START;
            if(format == COO_FORMAT){
                d_g_coo = copy_graph_to_device(&h_g_coo);
            }else if(format == CSR_FORMAT){
                d_g_csr = copy_graph_to_device(&h_g_csr);
            }
            // Allocazione vettori PageRank su GPU (usando num_vertices)
            gpuErrchk(cudaMalloc((void**)&d_pr, h_g_coo.num_vertices * sizeof(float)));
            gpuErrchk(cudaMalloc((void**)&d_pr_next, h_g_coo.num_vertices * sizeof(float)));
            
            // Copia del vettore iniziale
            gpuErrchk(cudaMemcpy(d_pr, h_ranks, h_g_coo.num_vertices * sizeof(float), cudaMemcpyHostToDevice));
            
            // Read reference if only gpu exec is running
            if (mode == GPU_ONLY){
                char rank_filepath[256];
                generate_rank_filename(filename, rank_filepath, sizeof(rank_filepath));
                if (load_reference_from_file(rank_filepath, h_ranks_final_ref, h_g_coo.num_vertices, &h_iters)){
                    // fprintf(stdout, " [*] Reference loaded successfully from: %s\n", rank_filepath);
                }else{
                    fprintf(stderr, " [!] Error: Reference file %s is corrupted or doesn't match current graph size.\n", rank_filepath);
                }
            }

            

            //
            // ––– 3.1 Kernels –––
            //
            if (format == COO_FORMAT){
                sort_coo_by_destination(&d_g_coo);
                
                // run_gpu_benchmark("COO Vector", launch_pagerank_coo,
                //     &d_g_coo, d_pr, d_pr_next,
                //     DAMPING_FACTOR, TOLERANCE, WARMUP, NITER, MAX_ITER,
                //     h_ranks_final_ref, h_iters, VAL_TOLERANCE, 
                //     p_comm);

                run_gpu_benchmark("COO cuSPARSE", launch_pagerank_coo_cusparse,
                    &d_g_coo, d_pr, d_pr_next,
                    DAMPING_FACTOR, TOLERANCE, WARMUP, NITER, MAX_ITER,
                    h_ranks_final_ref, h_iters, VAL_TOLERANCE,
                    p_comm);
            }else if (format == CSR_FORMAT){
                if (mode == BOTH){
                    run_gpu_benchmark("CSR Scalar", launch_pagerank_csr_scalar,
                        &d_g_csr, d_pr, d_pr_next,
                        DAMPING_FACTOR, TOLERANCE, WARMUP, NITER, MAX_ITER,
                        h_ranks_final_ref, h_iters, VAL_TOLERANCE, 
                        p_comm); 
                    run_gpu_benchmark("CSR Block", launch_pagerank_csr_block,
                        &d_g_csr, d_pr, d_pr_next,
                        DAMPING_FACTOR, TOLERANCE, WARMUP, NITER, MAX_ITER,
                        h_ranks_final_ref, h_iters, VAL_TOLERANCE, 
                        p_comm);
                } 
                run_gpu_benchmark("CSR Hybrid", launch_pagerank_static_csr,
                    &d_g_csr, d_pr, d_pr_next,
                    DAMPING_FACTOR, TOLERANCE, WARMUP, NITER, MAX_ITER,
                    h_ranks_final_ref, h_iters, VAL_TOLERANCE, 
                    p_comm); 
                run_gpu_benchmark("CSR cuSPARSE", launch_pagerank_cusparse,
                    &d_g_csr, d_pr, d_pr_next,
                    DAMPING_FACTOR, TOLERANCE, WARMUP, NITER, MAX_ITER,
                    h_ranks_final_ref, h_iters, VAL_TOLERANCE, 
                    p_comm);
            } 
            
            //
            // ––– 3.2 Free Device Memory –––
            //
            if(format == COO_FORMAT){
                free_device_graph(&d_g_coo);
            }else if(format == CSR_FORMAT){
                free_device_graph(&d_g_csr);
            }
            gpuErrchk(cudaFree(d_pr));
            gpuErrchk(cudaFree(d_pr_next));
        }

        //
        // ––– 4. Free Host Memory –––
        //
        free_host_graph(&h_g_coo);
        if(format == CSR_FORMAT) {free_host_graph(&h_g_csr);}
        gpuErrchk(cudaFreeHost(h_ranks));
        gpuErrchk(cudaFreeHost(h_ranks_final_ref));
        if (ntask > 1) {
            free_comm_pattern(&comm);
        }

#ifdef USE_NCCL
        ncclCommDestroy(nccl_comm);
        cudaStreamDestroy(nccl_stream);
#endif

        MPI_Barrier(MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return 0;
}