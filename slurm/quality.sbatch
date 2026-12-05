#!/bin/bash
# One shard of a full quality run (500 val scenes x 3 betas, one method). Restart-safe: finished scenes are skipped.
#   METHOD=identity     NSHARDS=4 sbatch --array=0-3 slurm/quality.sbatch
#   METHOD=dehazeformer NSHARDS=4 sbatch --array=0-3 slurm/quality.sbatch
# Size NSHARDS and --time from the smoke job's seconds per scene. Check whether array tasks count toward the
# 2-jobs-per-user limit (squeue -u $USER); if they do, use NSHARDS=2 or one task per submission.
#SBATCH --job-name=defog-quality
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tkhambadkone@scu.edu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1              # verify syntax: sinfo -o "%P %G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/WAVE/projects/ECEN331-Fa26/defog-project/logs/%x-%A_%a.out
source "$SLURM_SUBMIT_DIR/slurm/env_hpc.sh"      # submit from the repo root: sbatch slurm/NAME.sbatch
: "${METHOD:?set METHOD, e.g. METHOD=dehazeformer}"
NSHARDS=${NSHARDS:-4}
TASK=${SLURM_ARRAY_TASK_ID:-0}
# optional: save defogged images of a few scenes for the failure figures (splits/sample_scenes.txt, see README)
SAMPLE=()
if [ -f splits/sample_scenes.txt ]; then SAMPLE=(--sample-scenes splits/sample_scenes.txt --sample-dir "$RESULTS/samples"); fi
python -m src.pilot --config "$HPC_CFG" --method "$METHOD" --shard "$TASK/$NSHARDS" \
  --results-dir "$RESULTS" "${SAMPLE[@]}" --output "$RESULTS/rows-$METHOD-$TASK-of-$NSHARDS.csv"
