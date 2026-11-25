"""benchmark.py - stages: gt -> enhance -> detect -> eval (+ time). Each stage is idempotent and file-based so Slurm can
run them as separate jobs and Colab can run them in one go."""
import csv
import json
import os

import numpy as np
import yaml

from . import data
from .data import cond_name, image_path, imread, imwrite_png
from .models import build_detector, to_coco_results
from .gt import write_coco
from .methods import build_method


def load_cfg(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        cfg[k] = v
    cfg.setdefault("split", "val")
    cfg.setdefault("seed", 0)
    cfg.setdefault("limit", None)
    return cfg


def paths(cfg):
    out = cfg["out_root"]
    return {"gt": os.path.join(out, "gt", f"gt_{cfg['split']}.json"),
            "keys": os.path.join(out, "gt", f"keys_{cfg['split']}.json"),
            "img": lambda cond, m: os.path.join(out, "outputs", cond, m),
            "det": lambda cond, m: os.path.join(out, "results", "dets", cond, f"{m}.json"),
            "res": os.path.join(out, "results")}


def method_specs(cfg):
    """[(label, name, kwargs)]; label defaults to name (use `label:` to run one method twice, e.g. param sweeps)."""
    specs = []
    for m in cfg["methods"]:
        m = dict(m) if isinstance(m, dict) else {"name": m}
        name = m.pop("name")
        label = m.pop("label", name)
        specs.append((label, name, m))
    return specs


def conditions(cfg):
    return [cond_name(b) for b in cfg["betas"]]


def beta_of(cond):
    return "clear" if cond == "clear" else cond.split("_", 1)[1]


def stage_gt(cfg):
    P = paths(cfg)
    keys = data.select_keys(cfg["data_root"], cfg["split"], cfg["betas"], cfg["limit"], cfg["seed"],
                            cfg.get("scenes_file"))
    if not keys:
        raise SystemExit(f"no images found under {cfg['data_root']} for betas {cfg['betas']}")
    coco = write_coco(cfg["data_root"], cfg["split"], keys, P["gt"])
    with open(P["keys"], "w") as f:
        json.dump(keys, f)
    n_cat = {c["id"]: 0 for c in coco["categories"]}
    for a in coco["annotations"]:
        n_cat[a["category_id"]] += 1
    print(f"GT: {len(keys)} images, boxes per category {n_cat} -> {P['gt']}")


def _keys(cfg):
    with open(paths(cfg)["keys"]) as f:
        return json.load(f)


def stage_enhance(cfg, cond, label, name, kw, overwrite=False):
    P = paths(cfg)
    m = build_method(name, **kw)
    outdir = P["img"](cond, label)
    n = 0
    for key in _keys(cfg):
        src = image_path(cfg["data_root"], cfg["split"], beta_of(cond), key)
        dst = os.path.join(outdir, os.path.basename(src))
        if os.path.exists(dst) and not overwrite:
            continue
        img = imread(src)
        out = m(img)
        assert out.shape == img.shape and out.dtype == np.uint8, (out.shape, img.shape, out.dtype)
        imwrite_png(dst, out)                      # lossless; never JPEG
        n += 1
    with open(os.path.join(outdir, "params.json"), "w") as f:
        json.dump({"method": name, "params": m.params()}, f, indent=1)
    print(f"enhance {cond}/{label}: wrote {n} new images -> {outdir}")


def stage_detect(cfg, cond, label, detector=None):
    P = paths(cfg)
    detector = detector or build_detector(cfg["detector"])
    with open(P["gt"]) as f:
        gt = json.load(f)
    outdir = P["img"](cond, label)
    res = []
    for im in gt["images"]:
        fn = os.path.basename(image_path(cfg["data_root"], cfg["split"], beta_of(cond), im["file_name"]))
        img = imread(os.path.join(outdir, fn))
        assert img.shape[:2] == (im["height"], im["width"]), "enhanced image size differs from GT"
        res += to_coco_results(detector.predict(img), im["id"])
    p = P["det"](cond, label)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(res, f)
    print(f"detect {cond}/{label}: {len(res)} detections -> {p}")


def stage_eval(cfg, n_boot=1000, baseline="identity"):
    from .evaluate import Evaluated, paired_bootstrap
    P = paths(cfg)
    with open(P["gt"]) as f:
        gt = json.load(f)
    evs, rows = {}, []
    labels = [l for l, _, _ in method_specs(cfg)]
    conds = (["clear"] if os.path.exists(P["det"]("clear", "identity")) else []) + conditions(cfg)
    for cond in conds:
        for label in (["identity"] if cond == "clear" else labels):
            p = P["det"](cond, label)
            if not os.path.exists(p):
                print("missing", p)
                continue
            with open(p) as f:
                ev = Evaluated(gt, json.load(f))
            evs[(cond, label)] = ev
            rows.append({"condition": cond, "method": label, "n_images": len(ev.img_ids), **ev.metrics()})
    clear_ap = next((r["AP"] for r in rows if r["condition"] == "clear"), None)
    raw = {r["condition"]: r["AP"] for r in rows if r["method"] == baseline}
    for r in rows:   # paper's 'Change' metric: (AP_m - AP_foggy) / (AP_clear - AP_foggy) * 100
        r["change_pct"] = (100 * (r["AP"] - raw[r["condition"]]) / (clear_ap - raw[r["condition"]])
                           if clear_ap is not None and r["condition"] in raw and clear_ap != raw[r["condition"]]
                           and r["condition"] != "clear" else None)
    os.makedirs(P["res"], exist_ok=True)
    _write_csv(os.path.join(P["res"], "metrics.csv"), rows)
    boot, per = [], []
    for (cond, label), ev in evs.items():
        if cond == "clear":
            continue
        base = evs.get((cond, baseline))
        c = ev.per_image_counts()
        if base is not None and label != baseline:
            b = base.per_image_counts()
            d = c["f1"] - b["f1"]
            ok = ~np.isnan(d)
            per.append({"condition": cond, "method": label, "frac_improved": float(np.mean(d[ok] > 1e-9)),
                        "frac_worsened": float(np.mean(d[ok] < -1e-9)), "mean_f1_delta": float(np.mean(d[ok]))})
            if n_boot:
                for k, v in paired_bootstrap(ev, base, n_boot=n_boot).items():
                    boot.append({"condition": cond, "method": label, "vs": baseline, "metric": k, **v})
        _write_csv(os.path.join(P["res"], "per_image", f"{cond}__{label}.csv"),
                   [{"image": key, "tp": c["tp"][i], "fp": c["fp"][i], "fn": c["fn"][i], "f1": c["f1"][i]}
                    for i, key in enumerate(_keys(cfg))])
    _write_csv(os.path.join(P["res"], "bootstrap.csv"), boot)
    _write_csv(os.path.join(P["res"], "per_image_summary.csv"), per)
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def _write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def stage_time(cfg, cond, label, name, kw, detector=None):
    from .timing import hw_info, time_pipeline
    import cv2
    t = cfg.get("timing", {})
    if t.get("threads"):
        cv2.setNumThreads(int(t["threads"]))
        try:
            import torch
            torch.set_num_threads(int(t["threads"]))
        except ImportError:
            pass
    m = build_method(name, **kw)
    det = detector if detector is not None else build_detector(cfg["detector"])
    paths_ = [image_path(cfg["data_root"], cfg["split"], beta_of(cond), k) for k in _keys(cfg)]
    r = time_pipeline(m, det, paths_, warmup=t.get("warmup", 10), n=t.get("n", 100))
    r.update({"label": label, "condition": cond, "hw": hw_info(t.get("threads")), "params": m.params()})
    out = os.path.join(paths(cfg)["res"], "timing", f"{cond}__{label}__{m.device}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(r, f, indent=1)
    print(f"time {label} [{m.device}]: enhance {r['enhance']['median_ms']:.1f} ms, "
          f"total {r['total']['median_ms']:.1f} ms")
