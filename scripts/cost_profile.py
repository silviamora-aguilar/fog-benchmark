"""Cost profile of the learned defogger (and, optionally, the detector and segmenter) on ONE machine.

Reports what a reader needs to judge cost beyond a single latency number:
  * parameters, GFLOPs (2 x multiply-accumulates, counted by torch.utils.flop_counter), peak GPU memory
  * latency end to end (RGB/BGR array in, array out, includes host<->device copies) and model-only
  * at several input sizes and precisions, with each latency as a share of a 33 ms / 100 ms frame budget
    and as a ratio to the detector's own latency on the same machine

Run it in an exclusive Slurm job (slurm/cost.sbatch). Batch size 1, preloaded image, warm-up runs, CUDA sync.
Absolute milliseconds describe THIS GPU only; they are not embedded-AV measurements.

usage: python scripts/cost_profile.py --repo-dir DehazeFormer --weights dehazeformer-b.pth --out cost.json
         [--variant dehazeformer-b] [--sizes 2048x1024 1024x512] [--precisions fp32 fp16] [--device cuda]
         [--image IMG.png] [--repeats 50] [--warmup 10]
         [--detector yolo11l.pt --det-imgsz 640] [--segmenter]
         [--classical clahe dcp --config configs/hpc_dehazeformer.yaml --threads 8]

--classical times CLAHE / DCP (CPU) with the settings in --config, at the same sizes, in the SAME job as the
DehazeFormer runs, so all three methods are measured on identical hardware. Use --threads == --cpus-per-task.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.learned import DehazeFormer  # noqa: E402
from src.methods import build_method  # noqa: E402
from src.timing import _stats, hw_info  # noqa: E402

BUDGETS_MS = {"share_of_33ms": 1000 / 30, "share_of_100ms": 100.0}


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    ms = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        ms.append((time.perf_counter() - start) * 1e3)
    return _stats(ms)


def flops_of(module, *inputs, **kwargs):
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        module(*inputs, **kwargs)
    return counter.get_total_flops() / 1e9


def parse_size(text):
    width, height = (int(v) for v in text.lower().split("x"))
    return width, height


def base_image(path, width, height):
    if path:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
    else:
        image = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    interp = cv2.INTER_AREA if image.shape[1] > width else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(image, (width, height), interpolation=interp))


def peak_memory_mib(fn, device):
    if not str(device).startswith("cuda"):
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    sync(device)
    return torch.cuda.max_memory_allocated() / 2 ** 20


def profile_defogger(args, device):
    rows = []
    flops_cache = {}
    for precision in args.precisions:
        if precision == "fp16" and not str(device).startswith("cuda"):
            print("skipping fp16 on CPU", flush=True)
            continue
        enhancer = DehazeFormer(args.repo_dir, args.weights, args.variant, device, half=precision == "fp16")
        params = sum(p.numel() for p in enhancer.net.parameters())
        for size in args.sizes:
            width, height = parse_size(size)
            image = base_image(args.image, width, height)
            x = torch.randn(1, 3, height, width, device=device)
            if precision == "fp16":
                x = x.half()

            def end_to_end():
                return enhancer(image)

            def model_only():
                with torch.inference_mode():
                    return enhancer.net(x)

            if size not in flops_cache:
                fp32 = enhancer.net if precision == "fp32" else enhancer.net.float()
                flops_cache[size] = flops_of(fp32, x.float())
                if precision == "fp16":
                    enhancer.net.half()
            row = dict(model=args.variant, precision=precision, size=size, params_M=params / 1e6,
                       gflops=flops_cache[size], peak_mem_MiB=peak_memory_mib(end_to_end, device),
                       end_to_end=timed(end_to_end, device, args.warmup, args.repeats),
                       model_only=timed(model_only, device, args.warmup, args.repeats))
            median = row["end_to_end"]["median_ms"]
            row.update({key: median / budget for key, budget in BUDGETS_MS.items()})
            rows.append(row)
            print(f"{args.variant} {precision} {size}: {median:.1f} ms end to end, "
                  f"{row['gflops']:.0f} GFLOPs, peak {row['peak_mem_MiB']} MiB", flush=True)
        del enhancer
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return rows


def profile_classical(args):
    """CLAHE / DCP end to end on CPU (BGR uint8 array in, array out), same sizes and protocol."""
    config = yaml.safe_load(Path(args.config).read_text())
    rows = []
    for name in args.classical:
        method = build_method(name, **(config["methods"].get(name) or {}))
        for size in args.sizes:
            width, height = parse_size(size)
            image = base_image(args.image, width, height)
            row = dict(model=name, device="cpu", size=size, params=method.params(),
                       threads=cv2.getNumThreads(),
                       end_to_end=timed(lambda: method(image), "cpu", min(args.warmup, 3), args.classical_repeats))
            median = row["end_to_end"]["median_ms"]
            row.update({key: median / budget for key, budget in BUDGETS_MS.items()})
            rows.append(row)
            print(f"{name} {size}: {median:.1f} ms on CPU ({row['threads']} cv2 threads)", flush=True)
    return rows


def profile_detector(args, device):
    from ultralytics import YOLO

    from src.pilot import DETECTOR_CLASSES
    detector = YOLO(args.detector)
    net = detector.model
    params = sum(p.numel() for p in net.parameters())
    rows = []
    for size in args.sizes:
        width, height = parse_size(size)
        image = base_image(args.image, width, height)

        def predict():
            return detector.predict(source=image, imgsz=args.det_imgsz, conf=0.001, iou=0.7,
                                    classes=list(DETECTOR_CLASSES), device=device, verbose=False)

        letterbox_h = int(np.ceil(args.det_imgsz * min(height, width) / max(height, width) / 32) * 32)
        shape = (1, 3, args.det_imgsz, letterbox_h) if width >= height else (1, 3, letterbox_h, args.det_imgsz)
        net_fp32 = net.float().to(device).eval()
        gflops = flops_of(net_fp32, torch.zeros(shape, device=device))
        rows.append(dict(model=Path(args.detector).name, size=size, imgsz=args.det_imgsz, params_M=params / 1e6,
                         gflops=gflops, peak_mem_MiB=peak_memory_mib(predict, device),
                         end_to_end=timed(predict, device, args.warmup, args.repeats)))
        print(f"detector {size}: {rows[-1]['end_to_end']['median_ms']:.1f} ms, {gflops:.0f} GFLOPs", flush=True)
    return rows


def profile_segmenter(args, device):
    from PIL import Image
    from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

    from src.pilot import CHECKPOINT, REVISION
    processor = Mask2FormerImageProcessor.from_pretrained(CHECKPOINT, revision=REVISION)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        CHECKPOINT, revision=REVISION, use_safetensors=True).to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    rows = []
    for size in args.sizes:
        width, height = parse_size(size)
        picture = Image.fromarray(base_image(args.image, width, height)[:, :, ::-1])

        def segment():
            with torch.inference_mode():
                inputs = processor(images=picture, return_tensors="pt").to(device)
                outputs = model(**inputs)
                return processor.post_process_panoptic_segmentation(outputs, target_sizes=[(height, width)])

        row = dict(model="mask2former-swin-large-cityscapes-panoptic", size=size, params_M=params / 1e6,
                   peak_mem_MiB=peak_memory_mib(segment, device),
                   end_to_end=timed(segment, device, min(args.warmup, 3), min(args.repeats, 20)))
        try:
            inputs = processor(images=picture, return_tensors="pt").to(device)
            row["gflops"] = flops_of(model, **inputs)
        except Exception as error:      # FLOP counting is best effort for this model
            row["gflops"] = None
            row["gflops_error"] = repr(error)[:200]
        rows.append(row)
        print(f"segmenter {size}: {row['end_to_end']['median_ms']:.1f} ms", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-dir", type=Path, required=True, help="clone of IDKiro/DehazeFormer")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--variant", default="dehazeformer-b")
    ap.add_argument("--sizes", nargs="+", default=["2048x1024", "1024x512"], help="WIDTHxHEIGHT")
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--image", type=Path, help="a real Foggy Cityscapes image (random noise if omitted)")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--detector", help="YOLO weights to profile at the same sizes")
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--segmenter", action="store_true", help="also profile Mask2Former Swin-L")
    ap.add_argument("--classical", nargs="+", choices=["clahe", "dcp"], default=[],
                    help="also time these classical methods on CPU, with the settings in --config")
    ap.add_argument("--config", type=Path, help="YAML with a `methods:` section (required with --classical)")
    ap.add_argument("--classical-repeats", type=int, default=30)
    ap.add_argument("--threads", type=int, help="CPU threads for torch and OpenCV (match --cpus-per-task)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.classical and not args.config:
        ap.error("--classical needs --config")
    if args.threads:
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(args.threads)
    device = args.device
    torch.backends.cudnn.benchmark = False
    result = dict(hw=hw_info(), device=device, args={k: str(v) for k, v in vars(args).items()})
    if str(device).startswith("cuda"):
        result["gpu"] = torch.cuda.get_device_name(0)
    result["defogger"] = profile_defogger(args, device)
    if args.classical:
        result["classical"] = profile_classical(args)
    result["threads"] = dict(torch=torch.get_num_threads(), opencv=cv2.getNumThreads())
    if args.detector:
        result["detector"] = profile_detector(args, device)
        reference = {r["size"]: r["end_to_end"]["median_ms"] for r in result["detector"]}
        for row in result["defogger"] + result.get("classical", []):
            row["ratio_to_detector"] = row["end_to_end"]["median_ms"] / reference[row["size"]]
    if args.segmenter:
        result["segmenter"] = profile_segmenter(args, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
