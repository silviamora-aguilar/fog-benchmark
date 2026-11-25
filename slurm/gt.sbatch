#!/bin/bash
#SBATCH --job-name=defog-gt
#SBATCH --partition=gpu            # CPU-only work; use a CPU partition if WAVE has one (sinfo)
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
source /WAVE/users/tkhambadkone/fog-benchmark/slurm/env.sh
python -m src gt --config "$CFG"
