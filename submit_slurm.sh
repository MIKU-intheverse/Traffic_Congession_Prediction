#!/bin/bash
#SBATCH --job-name=traffic_mpi
#SBATCH --output=logs/traffic_%j.out
#SBATCH --error=logs/traffic_%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16          # 32 MPI processes total
#SBATCH --cpus-per-task=4             # 4 OpenMP threads per rank (optional)
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=compute

# ── Module loads (adjust to your cluster) ────────────────────────────────
module load openmpi/4.1.5
module load gcc/12.2

# ── Environment ───────────────────────────────────────────────────────────
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMPI_MCA_btl=^openib        # avoid IB warnings if not present

# ── Directories ───────────────────────────────────────────────────────────
WORK_DIR=$SLURM_SUBMIT_DIR
DATA_DIR=$WORK_DIR/data
RESULT_DIR=$WORK_DIR/results
LOG_DIR=$WORK_DIR/logs
mkdir -p $RESULT_DIR $LOG_DIR

# ── Pre-process (single process, uses Python) ─────────────────────────────
echo "[$(date)] Preprocessing..."
python3 $WORK_DIR/scripts/preprocess.py $WORK_DIR/raw_data $DATA_DIR

# ── Compile ───────────────────────────────────────────────────────────────
echo "[$(date)] Compiling..."
cd $WORK_DIR
make hpc

# ── Run MPI job ───────────────────────────────────────────────────────────
echo "[$(date)] Running MPI job with $SLURM_NTASKS tasks..."
mpirun -np $SLURM_NTASKS \
       --map-by node:PE=$SLURM_CPUS_PER_TASK \
       $WORK_DIR/traffic_mpi_hpc \
       $DATA_DIR $RESULT_DIR

# ── Post-process ──────────────────────────────────────────────────────────
echo "[$(date)] Visualising results..."
python3 $WORK_DIR/scripts/visualise_results.py $RESULT_DIR

echo "[$(date)] Job complete."
