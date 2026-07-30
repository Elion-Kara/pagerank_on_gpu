# Imposta a 0 per compilare MPI pura
USE_NCCL ?= 1

# Compilatore principale
NVCC=nvcc

# Diciamo a nvcc di usare mpicxx per il codice Host e il linking MPI
CCBIN=-ccbin mpicxx

# Flags di compilazione (i tuoi originali)
NVCCFLAGS=-O3 -gencode arch=compute_80,code=sm_80
INCLUDES=-I./

# Librerie
# (Non serve più -L... -lcudart, perché nvcc in fase di linking lo fa in automatico)
LIBS=-lcusparse -lm 

ifeq ($(USE_NCCL), 1)
    NVCCFLAGS += -DUSE_NCCL
    LIBS += -lnccl
endif

MAIN_NAME=PageRank_GPU
MAIN_BIN=$(MAIN_NAME)

# Uniamo tutti i sorgenti in un'unica variabile
SRCS=main.cu \
     utils/utils.cu \
     cpu/cpu.cu \
     gpu/gpu.cu

all: $(MAIN_BIN)

# Compilazione e linking in un unico comando
$(MAIN_BIN): $(SRCS)
	$(NVCC) $(CCBIN) $(NVCCFLAGS) $(INCLUDES) $(SRCS) -o $(MAIN_BIN) $(LIBS)

# Pulizia: rimuove solo l'eseguibile visto che non ci sono più file .o
clean:
	rm -rf $(MAIN_BIN)