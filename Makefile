# ============================================================
# Makefile — Traffic Congestion Prediction (MPI/HPC)
# ============================================================
CC        = mpicc
CFLAGS    = -O2 -Wall -Wextra -std=c11
LDFLAGS   = -lm
SRC       = src/traffic_mpi.c
TARGET    = traffic_mpi
DATA_DIR  = data
RESULT_DIR= results
NP        = 4           # default MPI process count

.PHONY: all clean run run-np dirs

all: dirs $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

dirs:
	mkdir -p $(DATA_DIR) $(RESULT_DIR)

run: $(TARGET)
	mpirun -np $(NP) ./$(TARGET) $(DATA_DIR) $(RESULT_DIR)

# e.g.  make run-np NP=8
run-np: $(TARGET)
	mpirun -np $(NP) ./$(TARGET) $(DATA_DIR) $(RESULT_DIR)

# Optimised HPC build
hpc: $(SRC)
	$(CC) -O3 -march=native -funroll-loops -std=c11 -o $(TARGET)_hpc $^ $(LDFLAGS)
	@echo "HPC binary: $(TARGET)_hpc"

clean:
	rm -f $(TARGET) $(TARGET)_hpc
	rm -f $(RESULT_DIR)/*.csv
