#!/bin/bash
# 10-scene dry run of the whole HPC path at all three betas (incl. 0.01, which the Colab pilot skipped):
# raw + DehazeFormer -> per-image records -> analysis. Read the log for seconds per scene before sizing the real job.
#   sbatch slurm/smoke.sbatch
#SBATCH --job-name=defog-smoke
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tkhambadkone@scu.edu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1              # verify syntax: sinfo -o "%P %G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/WAVE/projects/ECEN331-Fa26/defog-project/logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/slurm/env_hpc.sh"      # submit from the repo root: sbatch slurm/NAME.sbatch
SMOKE=$P/results/smoke-$SLURM_JOB_ID
mkdir -p "$SMOKE"
for METHOD in identity dehazeformer; do
  python -m src.pilot --config "$HPC_CFG" --method "$METHOD" --scenes-file splits/pilot_scenes.txt \
    --results-dir "$SMOKE" --sample-scenes splits/pilot_scenes.txt --sample-dir "$SMOKE/samples" \
    --output "$SMOKE/$METHOD.csv"
done
python scripts/analyze_hpc.py --results-dir "$SMOKE" --out-dir "$SMOKE/analysis" --n-boot 50
