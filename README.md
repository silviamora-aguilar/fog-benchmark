# fog-benchmark
 
**Does a deep-learning defogging model improve autonomous-driving perception enough to justify its additional
computational cost compared with classical methods?**
 
ECEN 331 final project, Fall 2026, Santa Clara University (Silvia Mora Aguilar and Tara Khambadkone).
 
This project explores whether a learned defogger is worth its cost for driving perception. We compare pretrained DehazeFormer-B against two classical methods, Contrast Limited Adaptive Histogram Equalization (CLAHE) and Dark Channel Prior (DCP), as a preprocessing step for a fixed detector (YOLO11l) and a fixed panoptic segmenter (Mask2Former). Each method is scored on 500 Foggy Cityscapes validation scenes at three synthetic fog densities, with raw fog as the baseline, and its processing time is measured on SCU's WAVE HPC cluster. The setup follows Aryashad et al., From Filters to VLMs (arXiv:2510.03906), and adds a fog-density sweep, confidence intervals, and latency measurements.
 
## Status
 
All experiments are complete (WAVE `run1`). The report and slides use the numbers below.
 
## Main results
 
Change is measured against raw fog at the same density, with paired-bootstrap 95% intervals over scenes (500 resamples, seed 0).
mAP is COCO mAP@[.50:.95] on seven classes (YOLO11l, 640 px input). PQ is panoptic quality (Mask2Former Swin Large).
There are 18 intervals (3 methods x 3 densities x 2 metrics), with no correction for multiple comparisons.
 
| Fog (beta) | Method | mAP (%) | mAP change [95% CI] | PQ | PQ change [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.005 (light) | Raw fog | 27.15 | n/a | 40.64 | n/a |
| 0.005 | CLAHE | 27.07 | -0.08 [-0.68, +0.86] | 39.99 | -0.65 [-1.21, -0.02] |
| 0.005 | DCP | 27.45 | +0.30 [-0.33, +1.43] | 40.58 | -0.06 [-0.59, +0.54] |
| 0.005 | DehazeFormer-B | 26.72 | -0.42 [-0.98, +0.26] | 36.61 | -4.03 [-4.69, -3.29] |
| 0.01 (medium) | Raw fog | 25.54 | n/a | 37.83 | n/a |
| 0.01 | CLAHE | 25.43 | -0.11 [-0.55, +0.42] | 36.91 | -0.92 [-1.54, -0.36] |
| 0.01 | DCP | 26.29 | +0.76 [+0.11, +1.92] | 38.61 | +0.78 [+0.12, +1.58] |
| 0.01 | DehazeFormer-B | 25.37 | -0.16 [-0.90, +0.59] | 32.70 | -5.13 [-6.15, -4.12] |
| 0.02 (dense) | Raw fog | 22.32 | n/a | 32.23 | n/a |
| 0.02 | CLAHE | 23.21 | +0.89 [+0.36, +1.38] | 31.98 | -0.24 [-1.44, +0.83] |
| 0.02 | DCP | 24.41 | +2.09 [+1.35, +3.13] | 35.96 | +3.74 [+2.56, +4.86] |
| 0.02 | DehazeFormer-B | 23.13 | +0.81 [+0.14, +1.66] | 27.52 | -4.70 [-5.86, -3.56] |
 
Defogging time, median ms per 2048 x 1024 image (one medium-fog image, batch 1, image preloaded):
 
| Method | Hardware | ms / image |
| --- | --- | --- |
| CLAHE | Xeon Platinum 8168, 1 thread | 41.4 |
| DCP | Xeon Platinum 8168, 1 thread | 319.6 |
| DehazeFormer-B | Tesla V100 PCIe 32 GB, FP32 | 1,091.1 |
| DehazeFormer-B | Tesla V100 PCIe 32 GB, FP16 | 683.3 |
| CLAHE | Xeon Platinum 8168, 8 threads | 7.3 |
| DCP | Xeon Platinum 8168, 8 threads | 350.6 |
| DehazeFormer-B | Xeon Platinum 8168, 1 thread, FP32 | 127,518.9 |
| DehazeFormer-B | Xeon Platinum 8168, 8 threads, FP32 | 22,880.5 |
 
DehazeFormer-B has 2.52 M parameters and needs about 1,628 GFLOPs per 2048 x 1024 frame. On the same V100, YOLO11l takes
about 12.1 ms and Mask2Former about 82.6 ms.
 
## Method details
 
* **Data:** 500 Foggy Cityscapes validation scenes at beta = 0.005 (light), 0.01 (medium), 0.02 (dense), with the Cityscapes
  `gtFine` labels. Four conditions per image gives 6,000 evaluations.
* **Methods:** `identity` (raw fog), `clahe`, `dcp`, `dehazeformer`. Every method returns a 2048 x 1024 image.
* **CLAHE / DCP settings (untuned defaults from `configs/`):** CLAHE clip limit 2.0, 8 x 8 tiles, on the LAB lightness
  channel. DCP omega 0.95, t0 0.1, 15 x 15 patch, top fraction 0.001, guided-filter radius 40, eps 1e-3. The dev split
  (`splits/dev.txt`) exists for tuning, but **no tuning was run for the reported results**.
* **DehazeFormer-B:** pretrained `dehazeformer-b.pth` from the DehazeFormer authors, used as released (no fine-tuning, FP32).
  The pilot notes call it the `rshaze` checkpoint. <!-- TODO: confirm the WAVE copy is the same file (SHA-256) and which dataset rshaze was trained on, then state it here and in the report -->
* **Detector:** `yolo11l.pt`, input size 640, confidence 0.001, NMS IoU 0.7; classes person, bicycle, car, motorcycle, bus,
  train, truck; scored with pycocotools.
* **Segmenter:** pinned Cityscapes Mask2Former Swin Large panoptic checkpoint, default post-processing; scored with PanopticAPI.
* **Software:** Ultralytics 8.4.189, Transformers 5.22.1.
 
## Latency protocol
 
Dedicated WAVE jobs time the defogging step on one full-resolution medium-fog image
(`frankfurt_000000_000294`, beta = 0.01), batch 1, image preloaded, CUDA synchronised, CPU-GPU transfer included.
Median and p95 are saved with the CPU model, GPU and Slurm node in every JSON.
 
| Run | Repeats |
| --- | --- |
| V100 (DehazeFormer-B, FP32 and FP16) | 10 warm-ups, 50 timed |
| CLAHE and DCP on the CPU | 30 timed |
| DehazeFormer-B on the CPU | 1 warm-up, 3 timed (1 thread), 5 timed (8 threads) |
 
Run-to-run spread is small (standard deviation under 0.4% of the median for the DehazeFormer-B CPU runs). The
`cost_cpu_shared*` JSONs come from shared-node runs and are not used in the report.
 
## Limitations
 
* **Synthetic fog only.** Foggy Cityscapes adds haze with a physical scattering model. Aryashad et al. found that defogging
  gains on synthetic fog did not carry over to real fog (ACDC), so absolute scores, and DCP's gains in particular, may not hold on real roads.
* **One learned checkpoint, one detector, one segmenter.** The released DehazeFormer-B was not trained on Foggy Cityscapes.
* **Timing is not an AV benchmark.** One image, repeated; stages timed separately; V100 and Xeon, not automotive hardware.
  A Jetson AGX Orin 64GB offers about 4.4 times less memory bandwidth (204.8 vs 900 GB/s), so the GPU timings are likely a best case.
* **Hardware differs between headline timings** (classical on CPU, DehazeFormer-B on GPU); the same-CPU rows above remove that difference.
* The DehazeFormer wrapper in `src/learned.py` matches the repo's `test.py` pre/post-processing (checked with a randomly
  initialised network); the released weights have not been run through `test.py` itself.
* Our CLAHE and DCP implementations are our own, so they will not match the paper's exactly.
 
## Who owns what
 
| Area | Owner |
|---|---|
| `src/classical.py` (CLAHE, Dark Channel Prior), classical cost and artifact analysis | Silvia |
| `src/learned.py` (pretrained DehazeFormer), HPC runs, learned-model cost and generalization analysis | Tara |
| Shared (tell the other before changing): `src/{data,gt,models,evaluate,timing,benchmark,methods,pilot,hpc}.py`, `configs/`, `splits/`, report, slides | both |
 
## Layout
 
```
configs/pilot.yaml               10-scene paired pilot        configs/hpc_dehazeformer.yaml   quality run on WAVE
configs/full_hpc.yaml            older detector-only path     splits/                         scene lists (IDs only)
notebooks/pilot.ipynb            open in Colab                reports/                        pilot CSVs (10 scenes)
src/pilot.py                     paired mAP, PQ, timing       src/hpc.py                      sharded, restart-safe scoring
src/data.py gt.py models.py methods.py classical.py learned.py evaluate.py timing.py benchmark.py
slurm/                           quality, analyze, cost, smoke (and detector-only gt, enhance_detect, timing)
scripts/                         make_split.py, make_smoke_subset.sh, analyze_hpc.py     tests/
```
 
## Data rules
 
Cityscapes licensing forbids redistributing images or annotations: **no data in Git** (`.gitignore` blocks png/jpg/data/outputs/results;
keep this repo private). Expected layout under the data root: `leftImg8bit/val/<city>/*.png`,
`leftImg8bit_foggy/val/<city>/*_beta_{0.005,0.01,0.02}.png`, `gtFine/val/<city>/*_instanceIds.png`.
 
## Reproducing the WAVE run (project dir `/WAVE/projects/ECEN331-Fa26`)
 
`slurm/env_hpc.sh` and `configs/hpc_dehazeformer.yaml` assume the conda env `$P/conda-envs/fog`, the DehazeFormer clone at
`$P/code/DehazeFormer`, and data, `checkpoints/` (`yolo11l.pt`, `dehazeformer-b.pth`), `cache/hf`, `results/` and `logs/`
under `P=/WAVE/projects/ECEN331-Fa26/defog-project`. Edit those two files if your layout differs.
 
```bash
export P=/WAVE/projects/ECEN331-Fa26/defog-project; mkdir -p $P/logs          # Slurm will not create the log directory
python scripts/make_split.py --root $P/data/cityscapes --n 500 --betas 0.005 0.01 0.02 --out splits/val_scenes.txt
sbatch slurm/smoke.sbatch                                          # 10 scenes x 3 betas; read s/scene
METHOD=identity     NSHARDS=4 sbatch --array=0-3 slurm/quality.sbatch
METHOD=clahe        NSHARDS=4 sbatch --array=0-3 slurm/quality.sbatch
METHOD=dcp          NSHARDS=4 sbatch --array=0-3 slurm/quality.sbatch
METHOD=dehazeformer NSHARDS=4 sbatch --array=0-3 slurm/quality.sbatch
sbatch slurm/analyze.sbatch                                        # after every method has finished
sbatch slurm/cost.sbatch                                           # dedicated node: params, GFLOPs, memory, latency
```
 
* Restart: resubmit the same command. Finished scenes are skipped and a torn last line is repaired. Results are one JSONL per
  method and shard in `$P/results/run1`. Keep one shard count per method.
* `analyze_hpc.py` writes `summary.csv/.md` (mAP, PQ, change vs raw fog with paired bootstrap 95% CIs over scenes),
  `per_class_ap.csv`, `per_scene.csv` and `failure_cases.csv`. It stops if a method lacks scenes the others have;
  `--allow-partial` scores the shared scenes only.
* Latency columns in `summary.csv` come from shared-node quality runs and are for sanity only. Report numbers come from `cost.sbatch`.
* Run one method on the CPU from the command line with `python -m src.pilot --config configs/pilot.yaml --method <identity|clahe|dcp|dehazeformer>`.
 
## Pilot (Colab, 10 scenes)
 
The Colab pilot validated the workflow before the WAVE run (YOLO11l at 640 px, 0.001 confidence floor, seven classes; pinned
Swin Large panoptic checkpoint). Open `notebooks/pilot.ipynb` on a GPU runtime, set `FOG_DATASET_ROOT` to the shared
`cityscapes-pilot` folder, and run the setup cell (it checks the SHA-256 of the code snapshot). From a Git checkout:
 
```bash
python -m pip install -r requirements-pilot.txt
python -m src.pilot --check-baseline
python -m src.pilot --method clahe      # or dcp; add a dehazeformer entry to a copy of the pilot config for the learned model
```
 
`configs/pilot_raw_reference.csv` holds the original Colab T4 raw-fog results; the baseline check agrees within 0.02 points.
Pilot results are in `reports/classical-pilot.csv` and `reports/dehazeformer-pilot.csv`. Ten scenes are too few to rank
methods, so use them only as a workflow check; the WAVE run supersedes them.
 
## Tests
 
`python tests/test_all.py` (synthetic data, fake detector, no downloads) checks GT extraction, method shapes, DCP sanity, the
full gt -> enhance -> detect -> eval flow, bootstrap AP against pycocotools, and split-file selection.
`python tests/test_hpc.py` (fake YOLO and Mask2Former) checks sharding, torn-line repair, crash and resume, record-based mAP and PQ
against the pilot scorer, the analysis script, the DehazeFormer wrapper, and the cost profiler. The wrapper and profiler
tests need `timm` and a DehazeFormer clone (`DEHAZEFORMER_REPO=...`) and are skipped otherwise.
 
 
## References

1. A. Aryashad, P. Razmara, A. Mahjoub, S. Azizi, M. Salmani, and A. Firouzkouhi, "From filters to VLMs: Benchmarking defogging methods through object detection and segmentation performance," arXiv:2510.03906v1, 2025. [arXiv](https://arxiv.org/abs/2510.03906v1)
2. Same paper, version 2, 2026. [arXiv](https://arxiv.org/abs/2510.03906v2)
3. C. Sakaridis, D. Dai, and L. Van Gool, "Semantic foggy scene understanding with synthetic data," *Int. J. Comput. Vis.*, 2018. [arXiv](https://arxiv.org/abs/1708.07819)
4. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, 1994. [DOI](https://doi.org/10.1016/B978-0-12-336156-1.50061-6)
5. K. He, J. Sun, and X. Tang, "Single image haze removal using dark channel prior," *IEEE Trans. Pattern Anal. Mach. Intell.*, 2011. [DOI](https://doi.org/10.1109/TPAMI.2010.168)
6. Y. Song, Z. He, H. Qian, and X. Du, "Vision transformers for single image dehazing," *IEEE Trans. Image Process.*, 2023. [DOI](https://doi.org/10.1109/TIP.2023.3256763) (code and checkpoints: [IDKiro/DehazeFormer](https://github.com/IDKiro/DehazeFormer))
7. B. Cheng et al., "Masked-attention mask transformer for universal image segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022. [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.html)
8. A. Aryashad et al., "Defog detection benchmark," public evaluation and filter code. [GitHub](https://github.com/prazmara/defog-detection-benchmark)
9. M. Cordts et al., "The Cityscapes dataset for semantic urban scene understanding," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016. [CVF](https://openaccess.thecvf.com/content_cvpr_2016/html/Cordts_The_Cityscapes_Dataset_CVPR_2016_paper.html)
 
