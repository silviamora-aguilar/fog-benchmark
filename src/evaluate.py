"""COCO evaluation (pycocotools) + a paired image-level bootstrap built on COCOeval's own matching.

We run COCOeval.evaluate() once, then re-accumulate AP from its per-image matches for any multiset of
images (bootstrap resamples). `ap_from_entries` reproduces COCOeval.accumulate (area=all, maxDets=100);
tests/test_eval.py asserts it equals COCOeval.stats[0]/stats[1].
"""
import io
import contextlib

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)


def run_cocoeval(gt_json, dets, img_ids=None):
    """gt_json: COCO dict; dets: list of COCO result dicts. Returns (cocoEval, per-image entries)."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_json
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else COCO()
        if not dets:
            dt.dataset = {"images": gt_json["images"], "annotations": [], "categories": gt_json["categories"]}
            dt.createIndex()
        E = COCOeval(gt, dt, "bbox")
        if img_ids is not None:
            E.params.imgIds = list(img_ids)
        E.params.maxDets = [1, 10, 100]
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E


def _entries(E):
    """entries[cat_idx][img_idx] -> dict(scores, matches[T,D], ign_dt[T,D], n_gt) for area='all'."""
    K, A, I = len(E.params.catIds), len(E.params.areaRng), len(E.params.imgIds)
    ent = []
    for k in range(K):
        row = []
        for i in range(I):
            e = E.evalImgs[k * A * I + 0 * I + i]      # area index 0 = 'all'
            if e is None:
                row.append(None)
                continue
            md = e["maxDet"] if "maxDet" in e else 100
            sc = np.asarray(e["dtScores"])[:100]
            row.append({"scores": sc,
                        "match": np.asarray(e["dtMatches"])[:, :100],
                        "ign": np.asarray(e["dtIgnore"])[:, :100],
                        "n_gt": int((~np.asarray(e["gtIgnore"], dtype=bool)).sum())})
        ent.append(row)
    return ent


def ap_from_entries(entries_k, idx):
    """AP per IoU threshold for one category over image multiset `idx` -> array[T] (nan if no GT)."""
    ents = [entries_k[i] for i in idx if entries_k[i] is not None]
    n_gt = sum(e["n_gt"] for e in ents)
    T = len(IOU_THRS)
    if n_gt == 0:
        return np.full(T, np.nan)
    if not ents:
        return np.zeros(T)
    sc = np.concatenate([e["scores"] for e in ents])
    order = np.argsort(-sc, kind="mergesort")
    match = np.concatenate([e["match"] for e in ents], axis=1)[:, order]
    ign = np.concatenate([e["ign"] for e in ents], axis=1)[:, order].astype(bool)
    out = np.zeros(T)
    for t in range(T):
        tps = np.logical_and(match[t] != 0, ~ign[t])
        fps = np.logical_and(match[t] == 0, ~ign[t])
        tp, fp = np.cumsum(tps).astype(float), np.cumsum(fps).astype(float)
        if len(tp) == 0:
            continue
        rc = tp / n_gt
        pr = tp / (fp + tp + np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        inds = np.searchsorted(rc, REC_THRS, side="left")
        q = np.zeros(len(REC_THRS))
        valid = inds < len(pr)
        q[valid] = pr[inds[valid]]
        out[t] = q.mean()
    return out


class Evaluated:
    """Holds COCOeval matches for one (condition, method)."""

    def __init__(self, gt_json, dets):
        self.E = run_cocoeval(gt_json, dets)
        self.img_ids = list(self.E.params.imgIds)
        self.cat_ids = list(self.E.params.catIds)
        self.ent = _entries(self.E)
        self.cat_names = {c["id"]: c["name"] for c in gt_json["categories"]}

    def metrics(self, idx=None):
        """idx: indices into self.img_ids (multiset) or None for all. Returns dict of AP numbers (x100)."""
        idx = list(range(len(self.img_ids))) if idx is None else idx
        res, ap_all, ap50 = {}, [], []
        for k, cid in enumerate(self.cat_ids):
            a = ap_from_entries(self.ent[k], idx)
            res[f"AP_{self.cat_names[cid]}"] = 100 * np.nanmean(a)
            res[f"AP50_{self.cat_names[cid]}"] = 100 * a[0]
            ap_all.append(np.nanmean(a))
            ap50.append(a[0])
        res["AP"] = 100 * float(np.nanmean(ap_all))
        res["AP50"] = 100 * float(np.nanmean(ap50))
        return res

    def per_image_counts(self, score_thr=0.25):
        """Per-image TP/FP/FN at IoU=0.5 and conf>=score_thr (summed over categories)."""
        n = len(self.img_ids)
        tp, fp, fn = np.zeros(n), np.zeros(n), np.zeros(n)
        for k in range(len(self.cat_ids)):
            for i in range(n):
                e = self.ent[k][i]
                if e is None:
                    continue
                keep = e["scores"] >= score_thr
                m, ig = e["match"][0][keep] != 0, e["ign"][0][keep].astype(bool)
                tp[i] += np.sum(m & ~ig)
                fp[i] += np.sum(~m & ~ig)
                fn[i] += e["n_gt"] - np.sum(m & ~ig)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
        return {"tp": tp, "fp": fp, "fn": fn, "f1": f1}


def paired_bootstrap(ev_a, ev_b, n_boot=1000, seed=0, keys=("AP", "AP50")):
    """Delta = metric(a) - metric(b) over resampled images. Both must cover the same images in order."""
    assert ev_a.img_ids == ev_b.img_ids
    rng = np.random.default_rng(seed)
    n = len(ev_a.img_ids)
    d = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ma, mb = ev_a.metrics(idx), ev_b.metrics(idx)
        for k in keys:
            d[k].append(ma[k] - mb[k])
    out = {}
    full_a, full_b = ev_a.metrics(), ev_b.metrics()
    for k in keys:
        x = np.asarray(d[k])
        out[k] = {"delta": full_a[k] - full_b[k], "lo": float(np.percentile(x, 2.5)),
                  "hi": float(np.percentile(x, 97.5))}
    return out
