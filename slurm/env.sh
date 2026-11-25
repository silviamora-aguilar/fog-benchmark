# source this from every sbatch script. Adjust ENV_NAME / module names to what WAVE provides (check `module avail`).
export REPO=/WAVE/users/tkhambadkone/fog-benchmark
export CFG=${CFG:-$REPO/configs/full_hpc.yaml}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate defog
cd "$REPO"
mkdir -p logs
echo "node=$(hostname) job=$SLURM_JOB_ID cfg=$CFG"; nvidia-smi -L 2>/dev/null || true
