#!/bin/bash
# Merge shards and build the tables, bootstrap CIs, per-scene deltas and failure cases (CPU only).
#   sbatch slurm/analyze.sbatch
#SBATCH --job-name=defog-analyze
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tkhambadkone@scu.edu
#SBATCH --partition=cpu            # CPU-only work (sinfo: 4 nodes, 4-day limit)
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/WAVE/projects/ECEN331-Fa26/defog-project/logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/slurm/env_hpc.sh"      # submit from the repo root: sbatch slurm/NAME.sbatch
python scripts/analyze_hpc.py --results-dir "$RESULTS" --out-dir "$RESULTS/analysis" --n-boot ${N_BOOT:-500}
