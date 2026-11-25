# fog-benchmark

**Does a deep-learning defogging model improve autonomous-driving perception enough to justify its additional
computational cost compared with classical methods?**

The Colab pilot scores optional defogging with fixed YOLO11l detection and Mask2Former Swin Large panoptic segmentation.
The WAVE scripts retain the detector-only workflow for the extended experiment.

## Who owns what
| Area | Owner |
|---|---|
| `src/classical.py` (CLAHE, Dark Channel Prior), classical parameter study on the dev split, classical cost + artifact analysis | Silvia |
| `src/learned.py` (pretrained DehazeFormer), HPC runs, learned-model cost + artifact/generalization analysis, optional fine-tune | Tara |
| Shared (change only after telling the other): `src/{data,gt,models,evaluate,timing,benchmark,methods,pilot}.py`, `configs/`, `splits/`, report, slides | both |

## Extended WAVE experiment
* Conditions: `beta_0.005` (light), `beta_0.01` (medium), `beta_0.02` (heavy), plus `clear` as the upper bound.
* Methods: `identity` (raw fog), `clahe`, `dcp`, `dehazeformer`. Detector: YOLOv11l, same weights/settings everywhere.
* Classes: person (rider merged in) and car; GT boxes from `gtFine/*_instanceIds.png`, crowd/group regions ignored.
* Metrics: AP@[.5:.95] and AP50 (mean and per class), the paper's "Change" = (AP_m - AP_fog)/(AP_clear - AP_fog)*100,
  paired bootstrap CIs vs. raw, per-image F1 improved/worsened, latency (see below).
* Rule: tune CLAHE/DCP on `splits/dev.txt` only; DehazeFormer is used as released. Never tune on the evaluated scenes.

## Layout
```
configs/pilot.yaml        10-scene paired pilot      configs/full_hpc.yaml   full val run on WAVE
splits/pilot_scenes.txt   the 10 shared scenes (committed IDs)      splits/dev.txt          tuning scenes (disjoint)
notebooks/pilot.ipynb     open in Colab
src/pilot.py    paired mAP, PQ, and timing
src/data.py gt.py models.py methods.py classical.py learned.py evaluate.py timing.py benchmark.py
slurm/ (gt, enhance_detect, timing)   scripts/ (make_split.py, make_smoke_subset.sh)   tests/
```
`python -m src <gt|enhance|detect|eval|time|all> --config configs/full_hpc.yaml [--beta 0.01] [--method dcp]`.
Add a method: a class in `classical.py`/`learned.py` (an `Enhancer`: BGR uint8 in, same-size BGR uint8 out) + a branch in
`methods.build_method` + a config entry. Run one method with several settings via `label:` entries.

## Data rules
Cityscapes licensing forbids redistributing images or annotations: **no data in Git** (`.gitignore` blocks png/jpg/data/outputs/results;
keep this repo private). Expected layout under `data_root`: `leftImg8bit/val/<city>/*.png`,
`leftImg8bit_foggy/val/<city>/*_beta_{0.005,0.01,0.02}.png`, `gtFine/val/<city>/*_instanceIds.png`.

## Pilot (Colab, 10 scenes)

1. Use the committed scene list in `splits/pilot_scenes.txt`. Both fog levels (β = 0.005 and 0.02) and the
   corresponding `gtFine` instance and semantic masks must be present. In Colab, mount Drive and set
   `FOG_DATASET_ROOT` to your path to the shared `cityscapes-pilot` folder.
2. Open `notebooks/pilot.ipynb` on a GPU runtime. If needed, add a My Drive shortcut to the shared
   `Google_Colab_PilotFolder`. The setup cell mounts Drive and verifies the SHA-256 of the
   [code-only snapshot](https://drive.google.com/file/d/1Ww7casFhTw_OfXl_rE7aeurWEGwJqSrn/view?usp=drivesdk)
   of commit `bbfc569` before extracting it. Run the raw-fog check or the classical comparison below the setup.
   An alternate Drive layout can set `FOG_DATASET_ROOT` and `FOG_CODE_SNAPSHOT`.
   The WAVE command uses a Git checkout and the matching PyTorch build:

   ```bash
   python -m pip install -r requirements-pilot.txt
   python -m src.pilot --check-baseline
   ```

3. Run `python -m src.pilot --method clahe` or `--method dcp` on those same scenes. To run DehazeFormer, add
   a `dehazeformer` entry under `methods` in a copy of the pilot config in `configs/`. Set its local
   `repo_dir`, `weights`, `variant`, and `device`, then pass `--config` and `--method dehazeformer`.
   Use `--output outputs/<method>.csv` to keep scores. Compare each method against identity at the same density.

The pilot uses YOLO11l at 640 pixels and a 0.001 confidence floor for COCO mAP@[.50:.95] on seven classes
(person, bicycle, car, motorcycle, bus, train, truck). It uses the pinned Swin Large Cityscapes panoptic
checkpoint with default post-processing for PQ. The two Swin load-report warnings were checked in Colab:
the regenerated attention indices matched and perturbing the flagged normalization parameters left the
prediction unchanged. `configs/pilot_raw_reference.csv` records the original Colab T4 results. The
baseline check compares the rounded mAP and PQ values (within 0.02 points); timing varies by runtime.
These pilot scores validate the workflow. Compare absolute paper scores using a separate paper-matched run.

The first classical pilot run is in [reports/classical-pilot.csv](reports/classical-pilot.csv).
Both methods used the defaults in `configs/pilot.yaml`. Each row scores the same ten scenes at that
density and reports changes from the raw-fog reference. The timings are median CPU defogging times
per image from the Colab T4 session, rounded to two decimals along with the scores.

To score the pretrained DehazeFormer on the same scenes, run the Learned defogging section at the end of
`notebooks/pilot.ipynb` on the same Colab T4. It clones `IDKiro/DehazeFormer`, expects the `rshaze` checkpoint
`dehazeformer-b.pth` in the shared Drive folder (or at `DEHAZEFORMER_WEIGHTS`), checks one image visually, scores both fog
densities with `src.pilot`, and prints the changes from the raw-fog reference. The table includes the classical rows when
`reports/classical-pilot.csv` is in the code snapshot or the classical cells ran in the same session; otherwise it shows
DehazeFormer only. The DehazeFormer rows are saved as `reports/dehazeformer-pilot.csv`. The wrapper in `src/learned.py`
matches DehazeFormer's `test.py` on model names, checkpoint loading (`state_dict`, `module.` prefix), [-1, 1] input scaling
and output mapping. Its output has not yet been compared numerically with `test.py`.

### Pilot results (10 scenes, 20 images)

Scores on the same 10 Foggy Cityscapes validation scenes at two fog densities, from one Colab T4 session. Changes are
percentage points (pp) from the raw-fog reference in `configs/pilot_raw_reference.csv`. mAP is COCO mAP@[.50:.95] on
seven classes (YOLO11l at 640 px); PQ is panoptic quality from Mask2Former Swin Large.

| Fog (β) | Method | mAP (%) | mAP change (pp) | PQ | PQ change | Defog time (ms/image) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.005 (light) | Raw fog | 33.87 | n/a | 44.14 | n/a | n/a |
| 0.005 (light) | CLAHE | 31.82 | -2.05 | 38.54 | -5.60 | 50 |
| 0.005 (light) | Dark Channel Prior | 33.78 | -0.09 | 39.28 | -4.86 | 452 |
| 0.005 (light) | DehazeFormer | 33.17 | -0.70 | 37.61 | -6.53 | 2,928 |
| 0.02 (heavy) | Raw fog | 29.67 | n/a | 33.29 | n/a | n/a |
| 0.02 (heavy) | CLAHE | 30.58 | +0.91 | 33.46 | +0.17 | 51 |
| 0.02 (heavy) | Dark Channel Prior | 31.91 | +2.24 | 35.97 | +2.68 | 459 |
| 0.02 (heavy) | DehazeFormer | 30.02 | +0.35 | 31.60 | -1.69 | 2,923 |

Sources: `reports/classical-pilot.csv` and `reports/dehazeformer-pilot.csv`. Both runs use the defaults in
`configs/pilot.yaml` (CLAHE clip 2.0, tile 8; DCP omega 0.95, t0 0.1, patch 15) and the DehazeFormer-B `rshaze` checkpoint.

* Ten scenes are too few to rank the methods. Differences of one to two points are within noise, and these runs have no
  confidence intervals. The pilot validates the workflow; the full WAVE run will give intervals.
* Defog time is the median per image at 2048x1024. CLAHE and DCP ran on the Colab CPU and DehazeFormer on the T4 GPU, so the
  times are not a controlled comparison. Controlled timings come from the exclusive-node WAVE job.
* Across all three methods, defogging lowered the scores at light fog (except CLAHE's and DCP's mAP at heavy fog) and raised
  them at heavy fog; segmentation (PQ) dropped more than detection (mAP) at light fog.

## Tests
`python tests/test_all.py` (synthetic data, fake detector, no downloads): GT extraction, method shapes, DCP sanity, full
gt->enhance->detect->eval flow, custom bootstrap AP == pycocotools, split-file selection.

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

## Extended WAVE experiment assumptions
* DehazeFormer wrapper follows the DehazeFormer README conventions as recalled (constructor `dehazeformer_b`, checkpoint `state_dict`,
  input in [-1,1], internal padding); `test.py` could not be read. Compare one output against the repo's own `test.py`. Tested only with a stub network.
* Foggy Cityscapes / gtFine filenames follow the standard release naming (tested on synthetic files with that naming).
* `imgsz: 1280` is our choice, not the paper's; identical for all conditions. Check the authors' repo.
* The paper's class mapping (rider, crowd handling) is undocumented; our choices are listed above.
