#!/bin/bash
# Usage: sbatch slurm/enhance_detect.sbatch   (enhance + detect for ALL methods/betas, then eval)
#SBATCH --job-name=defog-run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1              # verify syntax: sinfo -o "%P %G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
source /WAVE/users/tkhambadkone/fog-benchmark/slurm/env.sh
python -m src enhance --config "$CFG"
python -m src detect  --config "$CFG"
python -m src eval    --config "$CFG" --n-boot 1000
