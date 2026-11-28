# source this from the quality / smoke / analyze / cost jobs (the older slurm/env.sh serves the python -m src path).
# Adjust the conda env path and module names to what WAVE provides (`module avail`).
export P=/WAVE/projects/ECEN331-Fa26/defog-project
export REPO=${REPO:-$SLURM_SUBMIT_DIR}      # the checkout you submitted from (shared: $P/code/fog-benchmark)
export FOG_DATASET_ROOT=${FOG_DATASET_ROOT:-$P/data/cityscapes}
export HPC_CFG=${HPC_CFG:-configs/hpc_dehazeformer.yaml}
export RESULTS=${RESULTS:-$P/results/run1}
# $HOME is a 50 GB quota that fills quickly: keep every cache in project space
export XDG_CACHE_HOME=$P/cache PIP_CACHE_DIR=$P/cache/pip CONDA_PKGS_DIRS=$P/cache/conda-pkgs
export TORCH_HOME=$P/cache/torch YOLO_CONFIG_DIR=$P/cache/ultralytics MPLCONFIGDIR=$P/cache/matplotlib
export HF_HOME=$P/cache/hf
export PYTHONNOUSERSITE=1      # ignore ~/.local pip --user packages, which would shadow the pinned versions in the env
if [ -d "$HF_HOME" ]; then export HF_HUB_OFFLINE=1 YOLO_OFFLINE=1; fi   # compute nodes may have no internet; cache first (README)
module purge                       # always start clean (WAVE software-management module)
module load Anaconda3              # `module spider Anaconda3` if the name differs
# module load CUDA/12.6.2          # only if torch.cuda.is_available() is False in a GPU job; match the torch CUDA build
source activate $P/conda-envs/fog      # full path, as the course slides recommend
cd "$REPO"
mkdir -p "$RESULTS" "$P/logs"
echo "node=$(hostname) job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-none} cfg=$HPC_CFG results=$RESULTS"
nvidia-smi -L 2>/dev/null || true
# module load can leave Anaconda's own python ahead of the env; put the env first and verify
export PATH=$P/conda-envs/fog/bin:$PATH
export CONDA_PREFIX=$P/conda-envs/fog
hash -r
case "$(command -v python)" in
  "$P/conda-envs/fog/bin/python") ;;
  *) echo "ERROR: wrong python: $(command -v python)" >&2; exit 1 ;;
esac
