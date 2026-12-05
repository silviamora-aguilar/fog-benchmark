"""Scale-up helpers for src/pilot.py: sharding, per-image result records with crash-safe resume,
and aggregation of those records into the same table the pilot prints.

Record format (one JSON object per line, one line per scene x fog density, per method):
  scene, beta, method, width, height, accelerator,
  gt_boxes : [{category_id, iscrowd, area, bbox:[x, y, w, h]}]         (detector classes only)
  dets     : [[category_id, x, y, w, h, score], ...]                    (YOLO output after the defogger)
  pq       : {category_id: [tp, fp, fn, iou_sum]}                       (Mask2Former panoptic stats, this image)
  ms       : {defog, yolo, mask}                                        (NOT exclusive-node timings; do not report)
Everything the report needs (mAP, PQ, bootstrap CIs, per-scene deltas) can be recomputed from these files.
"""
import contextlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

# Cityscapes label ids of the seven classes YOLO11l is scored on (mirrors pilot.DETECTOR_CLASSES).
DETECT_IDS = {24: "person", 26: "car", 27: "truck", 28: "bus", 31: "train", 32: "motorcycle", 33: "bicycle"}
COCO_CATEGORIES = [dict(id=i, name=n) for i, n in sorted(DETECT_IDS.items())]


# --------------------------------------------------------------------------- sharding
def parse_shard(text):
    """'i/N' (0-based) -> (i, N)."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like 2/4, got {text!r}") from None
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--shard i/N needs 0 <= i < N, got {text!r}")
    return i, n


def take_shard(items, i, n):
    """Strided split of an ordered list, so every shard mixes cities and covers every scene exactly once."""
    return list(items)[i::n]


# --------------------------------------------------------------------------- storage
def results_file(results_dir, method, shard=None):
    name = method if shard is None else f"{method}.shard{shard[0]}of{shard[1]}"
    return Path(results_dir) / f"{name}.jsonl"


def read_jsonl(path, repair=False):
    """Read records. Every newline-terminated line must parse. The unterminated tail (a job killed
    mid-write) is kept if it is valid JSON, otherwise dropped; with repair=True the file is rewritten so
    appending can continue cleanly."""
    path = Path(path)
    if not path.is_file():
        return []
    raw = path.read_bytes()
    *complete, tail = raw.split(b"\n")
    records = []
    for k, line in enumerate(complete, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            raise ValueError(f"{path}: corrupt record on line {k}") from None
    keep = len(raw) - len(tail)              # bytes through the last newline
    tail_ok = False
    if tail.strip():
        try:
            records.append(json.loads(tail))
            tail_ok = True
        except json.JSONDecodeError:
            pass
    if repair and (tail.strip() or tail):
        with path.open("r+b") as f:
            f.truncate(keep)
            if tail_ok:
                f.seek(0, os.SEEK_END)
                f.write(tail + b"\n")
    return records


class Store:
    """Append-only per-image record file for one (method, shard)."""

    def __init__(self, results_dir, method, shard=None):
        self.path = results_file(results_dir, method, shard)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = read_jsonl(self.path, repair=True)

    def done_scenes(self, densities):
        seen = defaultdict(set)
        for rec in self.records:
            seen[rec["scene"]].add(rec["beta"])
        return {scene for scene, betas in seen.items() if set(densities) <= betas}

    def append(self, rec):
        with self.path.open("a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
        self.records.append(rec)


def load_dir(results_dir):
    """All records under a results directory, de-duplicated on (method, scene, beta), last one wins."""
    merged = {}
    dupes = 0
    for path in sorted(Path(results_dir).glob("*.jsonl")):
        for rec in read_jsonl(path):
            key = (rec["method"], rec["scene"], rec["beta"])
            dupes += key in merged
            merged[key] = rec
    if dupes:
        print(f"note: {dupes} duplicate (method, scene, beta) records; kept the last of each")
    return list(merged.values())


def pq_to_dict(stat):
    """panopticapi PQStat -> {category_id: [tp, fp, fn, iou_sum]} for categories that occur."""
    out = {}
    for cat, s in stat.pq_per_cat.items():
        if s.tp + s.fp + s.fn:
            out[str(int(cat))] = [int(s.tp), int(s.fp), int(s.fn), float(s.iou)]
    return out


def make_record(scene, beta, method, size, gt_boxes, dets, pq, ms, accelerator=None):
    width, height = size
    return dict(
        scene=scene, beta=beta, method=method, width=int(width), height=int(height), accelerator=accelerator,
        gt_boxes=[dict(category_id=int(b["category_id"]), iscrowd=int(b["iscrowd"]), area=int(b["area"]),
                       bbox=[int(v) for v in b["bbox"]]) for b in gt_boxes],
        dets=[[int(d["category_id"]), round(float(d["bbox"][0]), 3), round(float(d["bbox"][1]), 3),
               round(float(d["bbox"][2]), 3), round(float(d["bbox"][3]), 3), round(float(d["score"]), 6)]
              for d in dets],
        pq=pq if isinstance(pq, dict) else pq_to_dict(pq),
        ms={k: round(float(v), 3) for k, v in ms.items()},
    )


# --------------------------------------------------------------------------- metrics from records
def coco_inputs(recs):
    """recs: records of ONE (method, beta), any order. -> (scene order, images, gt boxes, detections),
    with image ids 1..n assigned in sorted scene order so every method gets identical ids."""
    recs = sorted(recs, key=lambda r: r["scene"])
    images, boxes, preds = [], [], []
    for frame_id, rec in enumerate(recs, 1):
        images.append(dict(id=frame_id, width=rec["width"], height=rec["height"],
                           file_name=rec["scene"] + ".png"))
        for b in rec["gt_boxes"]:
            boxes.append(dict(b, id=len(boxes) + 1, image_id=frame_id))
        for cat, x, y, w, h, score in rec["dets"]:
            preds.append(dict(image_id=frame_id, category_id=cat, bbox=[x, y, w, h], score=score))
    return [r["scene"] for r in recs], images, boxes, preds


def gt_json(images, boxes):
    return {"info": {}, "images": images, "categories": COCO_CATEGORIES, "annotations": boxes}


def evaluate_detection(images, boxes, preds):
    """COCO mAP@[.5:.95] over the seven detector classes (same call sequence as pilot.evaluate_detection)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = gt_json(images, boxes)
        truth.createIndex()
        if preds:
            detected = truth.loadRes(preds)
        else:
            detected = COCO()
            detected.dataset = {**truth.dataset, "annotations": []}
            detected.createIndex()
        metric = COCOeval(truth, detected, "bbox")
        metric.params.imgIds = [image["id"] for image in images]
        metric.evaluate()
        metric.accumulate()
        metric.summarize()
    return float(metric.stats[0])


def pq_matrix(recs_in_scene_order):
    """-> (cat_ids, array [scenes, cats, 4] of tp, fp, fn, iou_sum)."""
    cats = sorted({int(c) for r in recs_in_scene_order for c in r["pq"]})
    col = {c: k for k, c in enumerate(cats)}
    arr = np.zeros((len(recs_in_scene_order), len(cats), 4))
    for i, r in enumerate(recs_in_scene_order):
        for c, v in r["pq"].items():
            arr[i, col[int(c)]] = v
    return cats, arr


def pq_from_stats(total):
    """total: [cats, 4] summed stats. Panoptic Quality as panopticapi's pq_average: mean over the
    categories that occur (tp + fp + fn > 0) of iou_sum / (tp + fp/2 + fn/2)."""
    tp, fp, fn, iou = total[:, 0], total[:, 1], total[:, 2], total[:, 3]
    present = (tp + fp + fn) > 0
    if not present.any():
        return 0.0
    return float(np.mean(iou[present] / (tp[present] + 0.5 * fp[present] + 0.5 * fn[present])))


def pq_per_image(arr):
    """Image-level PQ for each scene in a [scenes, cats, 4] matrix (nan if the scene has no segments)."""
    return np.array([pq_from_stats(arr[i]) if (arr[i, :, :3].sum() > 0) else np.nan for i in range(len(arr))])


def median_ms(recs, key):
    values = [r["ms"][key] for r in recs]
    return float(median(values)) if values else float("nan")


def aggregate(records, densities):
    """Records of one method -> the same rows run_pilot builds in memory (so resumed and sharded runs report
    exactly what a single uninterrupted run would)."""
    latest = {(r["scene"], r["beta"]): r for r in records}      # a scene redone after a crash counts once
    rows = []
    for beta in densities:
        recs = [r for (_, b), r in latest.items() if b == beta]
        scenes, images, boxes, preds = coco_inputs(recs)
        ordered = sorted(recs, key=lambda r: r["scene"])
        _, arr = pq_matrix(ordered)
        rows.append(dict(
            fog_beta=beta, scenes=len(scenes),
            mAP_percent=100 * evaluate_detection(images, boxes, preds) if scenes else float("nan"),
            PQ=100 * pq_from_stats(arr.sum(axis=0)) if scenes else float("nan"),
            YOLO_median_ms=median_ms(recs, "yolo"), Mask2Former_median_ms=median_ms(recs, "mask"),
            defog_median_ms=median_ms(recs, "defog")))
    return rows
