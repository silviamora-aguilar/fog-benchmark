# fog-benchmark

**Does a deep-learning defogging model improve autonomous-driving perception enough to justify its additional
computational cost compared with classical methods?**

Pipeline: Foggy Cityscapes image -> optional enhancement -> one fixed pretrained YOLOv11l -> COCO AP against labeled
objects, plus latency and per-image failure statistics.

## Who owns what
| Area | Owner |
|---|---|
| `src/classical.py` (CLAHE, Dark Channel Prior), classical parameter study on the dev split, classical cost + artifact analysis | Silvia |
| `src/learned.py` (pretrained DehazeFormer), HPC runs, learned-model cost + artifact/generalization analysis, optional fine-tune | Tara |
| Shared (change only after telling the other): `src/{data,gt,models,evaluate,timing,benchmark,methods}.py`, `configs/`, `splits/`, report, slides | both |

## Experiment (fixed)
* Conditions: `beta_0.005` (light), `beta_0.01` (medium), `beta_0.02` (heavy), plus `clear` as the upper bound.
* Methods: `identity` (raw fog), `clahe`, `dcp`, `dehazeformer`. Detector: YOLOv11l, same weights/settings everywhere.
* Classes: person (rider merged in) and car; GT boxes from `gtFine/*_instanceIds.png`, crowd/group regions ignored.
* Metrics: AP@[.5:.95] and AP50 (mean and per class), the paper's "Change" = (AP_m - AP_fog)/(AP_clear - AP_fog)*100,
  paired bootstrap CIs vs. raw, per-image F1 improved/worsened, latency (see below).
* Rule: tune CLAHE/DCP on `splits/dev.txt` only; DehazeFormer is used as released. Never tune on the evaluated scenes.

## Layout
```
configs/pilot.yaml        Colab pilot (10 scenes, Drive paths)      configs/full_hpc.yaml   full val run on WAVE
splits/pilot_scenes.txt   the 10 shared scenes (committed IDs)      splits/dev.txt          tuning scenes (disjoint)
notebooks/pilot.ipynb     open in Colab
src/data.py gt.py models.py methods.py classical.py learned.py evaluate.py timing.py benchmark.py
slurm/ (gt, enhance_detect, timing)   scripts/ (make_split.py, make_smoke_subset.sh)   tests/
```
`python -m src <gt|enhance|detect|eval|time|all> --config configs/pilot.yaml [--beta 0.01] [--method dcp]`.
Add a method: a class in `classical.py`/`learned.py` (an `Enhancer`: BGR uint8 in, same-size BGR uint8 out) + a branch in
`methods.build_method` + a config entry. Run one method with several settings via `label:` entries.

## Data rules
Cityscapes licensing forbids redistributing images or annotations: **no data in Git** (`.gitignore` blocks png/jpg/data/outputs/results;
keep this repo private). Expected layout under `data_root`: `leftImg8bit/val/<city>/*.png`,
`leftImg8bit_foggy/val/<city>/*_beta_{0.005,0.01,0.02}.png`, `gtFine/val/<city>/*_instanceIds.png`.

## Pilot (Colab, 10 scenes)
1. Where the full data lives: `python scripts/make_split.py --root <cityscapes_root> --n 10 --seed 0 --out splits/pilot_scenes.txt`,
   commit the file; then `scripts/make_smoke_subset.sh <cityscapes_root> <out_dir> splits/pilot_scenes.txt` and upload `<out_dir>`
   to a PRIVATE Drive folder `defog_smoke/data` (matches `configs/pilot.yaml`).
2. Put the DehazeFormer RS-Haze checkpoint at `defog_smoke/weights/dehazeformer-b.pth`.
3. Run `notebooks/pilot.ipynb`. Pass criteria:
   - [ ] every condition x method gives 10 PNGs with the input's size and filenames
   - [ ] GT boxes drawn on an image look right (counts plausible, riders merged, no crowd boxes)
   - [ ] `clear` AP clearly above raw-fog AP
   - [ ] re-running `eval` reproduces identical numbers
   - [ ] DehazeFormer runs at native 2048x1024 without OOM
   - [ ] `time` writes JSONs (ignore the numbers on Colab)
   Ten scenes say nothing about accuracy; they only prove the plumbing.

## HPC (WAVE) - project dir /WAVE/projects/ECEN331-Fa26
```bash
cd /WAVE/users/tkhambadkone && git clone <repo> fog-benchmark && cd fog-benchmark
module avail    # find conda/cuda
conda create -n defog python=3.10 -y && conda activate defog
pip install torch torchvision && pip install -r requirements.txt   # pick the CUDA wheel matching the node driver
git clone https://github.com/IDKiro/DehazeFormer.git /WAVE/users/tkhambadkone/repos/DehazeFormer
# data -> /WAVE/projects/ECEN331-Fa26/data/cityscapes ; weights -> /WAVE/projects/ECEN331-Fa26/weights/
sbatch slurm/gt.sbatch              # check box counts in the log
sbatch slurm/enhance_detect.sbatch  # enhance + detect + eval, all methods x betas
sbatch slurm/timing.sbatch          # exclusive node: every latency number comes from here
```
Outputs in `<out_root>/results/`: `metrics.csv`, `bootstrap.csv`, `per_image_summary.csv`, `per_image/`, `timing/*.json`, `dets/`.
Paths in `slurm/env.sh` and `configs/full_hpc.yaml` assume the layout above; edit if yours differs. Run commands from the repo root.

## Latency protocol
One exclusive job on one node; images preloaded (no disk I/O); batch 1; native resolution; 10 warm-up + 100 timed images;
median/p95; CUDA synchronised; CPU<->GPU transfer included; `timing.threads` == `--cpus-per-task`; CPU model, GPU and Slurm node saved
in every JSON. DehazeFormer is timed on GPU and CPU (`dehazeformer_cpu`) so it can be compared with classical CPU methods on equal hardware.

## Known assumptions (not yet checked against real data/weights)
* DehazeFormer wrapper follows the DehazeFormer README conventions as recalled (constructor `dehazeformer_b`, checkpoint `state_dict`,
  input in [-1,1], internal padding); `test.py` could not be read. Compare one output against the repo's own `test.py`. Tested only with a stub network.
* Foggy Cityscapes / gtFine filenames follow the standard release naming (tested on synthetic files with that naming).
* `imgsz: 1280` is our choice, not the paper's; identical for all conditions. Check the authors' repo.
* The paper's class mapping (rider, crowd handling) is undocumented; our choices are listed above.
* Segmentation (Mask2Former) is out of scope; add it only if detection finishes early.

## Tests
`python tests/test_all.py` (synthetic data, fake detector, no downloads): GT extraction, method shapes, DCP sanity, full
gt->enhance->detect->eval flow, custom bootstrap AP == pycocotools, split-file selection.
