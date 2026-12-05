#!/bin/bash
# CPU cost: DehazeFormer, CLAHE and DCP on identical CPU hardware, at 1 and 8 threads.
# Run after the final CLAHE/DCP settings are in the config. Submit from the repo root: sbatch slurm/cost_cpu.sbatch
#SBATCH --job-name=defog-cost-cpu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tkhambadkone@scu.edu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=/WAVE/projects/ECEN331-Fa26/defog-project/logs/%x-%j.out
source "$SLURM_SUBMIT_DIR/slurm/env_hpc.sh"
IMG=$(find "$FOG_DATASET_ROOT/leftImg8bit_foggy/val" -name '*_leftImg8bit_foggy_beta_0.01.png' | sort | head -1)
echo "image: $IMG"; lscpu | grep -E "Model name|^CPU\(s\)"
mkdir -p "$RESULTS/cost"
for T in 8 1; do
  REP=5; [ "$T" = 1 ] && REP=3
  OMP_NUM_THREADS=$T python scripts/cost_profile.py --repo-dir "$P/code/DehazeFormer" \
    --weights "$P/checkpoints/dehazeformer-b.pth" --variant dehazeformer-b --image "$IMG" \
    --sizes 2048x1024 1024x512 --precisions fp32 --device cpu --repeats $REP --warmup 1 \
    --classical clahe dcp --config "$HPC_CFG" --classical-repeats 30 --threads $T \
    --out "$RESULTS/cost/cpu_t$T.json" || exit 1
done
