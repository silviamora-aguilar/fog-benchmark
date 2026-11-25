#!/bin/bash
# ONE job, ONE node, exclusive: classical (CPU) + DehazeFormer (GPU and CPU) timed on identical hardware.
#SBATCH --job-name=defog-timing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8         # == timing.threads in the config
#SBATCH --mem=64G
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source /WAVE/users/tkhambadkone/fog-benchmark/slurm/env.sh
python -m src time --config "$CFG" --beta 0.01
