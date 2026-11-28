#!/bin/bash
# GPU cost: DehazeFormer (params, GFLOPs, peak memory, latency at 2 sizes x fp32/fp16) plus YOLO and Mask2Former.
# Exclusive node so nothing perturbs the timings. Submit from the repo root: sbatch slurm/cost_gpu.sbatch
#SBATCH --job-name=defog-cost-gpu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tkhambadkone@scu.edu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=/WAVE/projects/ECEN331-Fa26/defog-project/logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/slurm/env_hpc.sh"
IMG=$(find "$FOG_DATASET_ROOT/leftImg8bit_foggy/val" -name '*_leftImg8bit_foggy_beta_0.01.png' | sort | head -1)
echo "image: $IMG"
mkdir -p "$RESULTS/cost"
python scripts/cost_profile.py --repo-dir "$P/code/DehazeFormer" \
  --weights "$P/checkpoints/dehazeformer-b.pth" --variant dehazeformer-b --image "$IMG" \
  --sizes 2048x1024 1024x512 --precisions fp32 fp16 --repeats 50 --warmup 10 \
  --detector "$P/checkpoints/yolo11l.pt" --det-imgsz 640 --segmenter --out "$RESULTS/cost/gpu.json"
