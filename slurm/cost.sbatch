#!/bin/bash
# Cost profile of DehazeFormer (params, GFLOPs, peak memory, latency at 2 sizes x fp32/fp16), plus YOLO and
# Mask2Former for reference. EXCLUSIVE node so nothing else perturbs the timings. Record the GPU model it prints.
#   sbatch slurm/cost.sbatch
#SBATCH --job-name=defog-cost
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tkhambadkone@scu.edu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1              # verify syntax: sinfo -o "%P %G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=/WAVE/projects/ECEN331-Fa26/defog-project/logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/slurm/env_hpc.sh"      # submit from the repo root: sbatch slurm/NAME.sbatch
# one real val image, resized to each size; a fixed scene keeps detector NMS time comparable between runs
IMG=$(find "$FOG_DATASET_ROOT/leftImg8bit_foggy/val" -name '*_leftImg8bit_foggy_beta_0.01.png' | sort | head -1)
mkdir -p "$RESULTS/cost"
python scripts/cost_profile.py --repo-dir $P/code/DehazeFormer \
  --weights "$P/checkpoints/dehazeformer-b.pth" --variant dehazeformer-b --image "$IMG" \
  --sizes 2048x1024 1024x512 --precisions fp32 fp16 --repeats 50 --warmup 10 \
  --detector "$P/checkpoints/yolo11l.pt" --det-imgsz 640 --segmenter --out "$RESULTS/cost/gpu.json"
# CPU run: DehazeFormer (CPU twin), CLAHE and DCP timed together in this one job on identical hardware, same 8 threads.
# Silvia's tuned settings are read from $HPC_CFG, so update that config before this job runs. DehazeFormer: few repeats, it is slow.
OMP_NUM_THREADS=8 python scripts/cost_profile.py --repo-dir $P/code/DehazeFormer \
  --weights "$P/checkpoints/dehazeformer-b.pth" --variant dehazeformer-b --image "$IMG" \
  --sizes 2048x1024 1024x512 --precisions fp32 --device cpu --repeats 5 --warmup 1 \
  --classical clahe dcp --config "$HPC_CFG" --classical-repeats 30 --threads 8 --out "$RESULTS/cost/cpu.json"
