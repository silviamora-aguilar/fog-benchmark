"""Latency benchmark. Run on ONE hardware config (HPC node) for all methods; images preloaded into RAM
(disk I/O excluded). Includes CPU<->GPU transfer. batch size 1, native resolution."""
import json
import os
import platform
import socket
import time

import numpy as np

from .data import imread


def _sync(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def hw_info(threads=None):
    info = {"host": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME"),
            "cpus_allocated": os.environ.get("SLURM_CPUS_PER_TASK"), "threads_set": threads}
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(l.split(":")[1].strip() for l in f if l.startswith("model name"))
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def _stats(ms):
    a = np.asarray(ms)
    return {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95)),
            "std_ms": float(a.std())}


def time_pipeline(method, detector, image_paths, warmup=10, n=100):
    imgs = [imread(p) for p in image_paths[: n + warmup]]
    enh, det = [], []
    for k, img in enumerate(imgs):
        _sync(method.device); t0 = time.perf_counter()
        out = method(img)
        _sync(method.device); t1 = time.perf_counter()
        if detector is not None:
            detector.predict(out)
            _sync(getattr(detector, "device", "cpu")); t2 = time.perf_counter()
        else:
            t2 = t1
        if k >= warmup:
            enh.append((t1 - t0) * 1e3)
            det.append((t2 - t1) * 1e3)
    tot = [a + b for a, b in zip(enh, det)]
    return {"method": method.name, "device": method.device, "n_timed": len(tot),
            "enhance": _stats(enh), "detect": _stats(det) if detector is not None else None,
            "total": _stats(tot), "image_hw": list(imgs[0].shape[:2])}
