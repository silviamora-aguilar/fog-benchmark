"""Merge the per-image records written by `python -m src.pilot --results-dir DIR` and build the report tables.

For every fog density and every method it reports mAP and PQ, their change against the baseline method
(default: identity = raw fog) with paired bootstrap 95% CIs over SCENES, and the latency medians recorded
during the quality runs (shared nodes: for exclusive-node timings use the timing job, not these).

usage: python scripts/analyze_hpc.py --results-dir DIR --out-dir OUT [--baseline identity]
                                     [--n-boot 500] [--seed 0] [--allow-partial]
writes: summary.csv, summary.md, per_class_ap.csv, per_scene.csv, failure_cases.csv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src import hpc  # noqa: E402
from src.evaluate import Evaluated  # noqa: E402


def collect(records, baseline, allow_partial):
    """-> {beta: {method: records sorted by scene}} restricted to scenes every method has."""
    methods = sorted({r["method"] for r in records})
    if baseline not in methods:
        raise SystemExit(f"baseline method {baseline!r} has no records (found: {methods})")
    betas = sorted({r["beta"] for r in records}, key=float)
    table = {}
    for beta in betas:
        by_method = {m: {r["scene"]: r for r in records if r["method"] == m and r["beta"] == beta}
                     for m in methods}
        common = set.intersection(*(set(v) for v in by_method.values()))
        for m, v in by_method.items():
            missing = set().union(*(set(x) for x in by_method.values())) - set(v)
            if missing and not allow_partial:
                raise SystemExit(f"{m} is missing {len(missing)} scenes at beta {beta} "
                                 f"(e.g. {sorted(missing)[:3]}); finish the run or pass --allow-partial")
        table[beta] = {m: [by_method[m][s] for s in sorted(common)] for m in methods}
        if not common:
            raise SystemExit(f"no scene is shared by all methods at beta {beta}")
    return methods, betas, table


class Cell:
    """Everything for one (beta, method): COCO matches, PQ matrix, per-scene scores."""

    def __init__(self, recs):
        self.recs = recs
        self.scenes, images, boxes, preds = hpc.coco_inputs(recs)
        self.ev = Evaluated(hpc.gt_json(images, boxes), preds)
        self.cats, self.pq = hpc.pq_matrix(recs)
        self.f1 = self.ev.per_image_counts(0.25)["f1"]
        self.pq_image = hpc.pq_per_image(self.pq)

    def map_pq(self, idx=None):
        """mAP and PQ (both x100) over a multiset of scene indices (None = all)."""
        if idx is None:
            idx = np.arange(len(self.scenes))
        return (self.ev.metrics(list(idx))["AP"], 100 * hpc.pq_from_stats(self.pq[idx].sum(axis=0)))


def bootstrap(base, cells, n_boot, seed):
    """Paired over scenes: the SAME resampled scene set scores the baseline and every method."""
    rng = np.random.default_rng(seed)
    n = len(base.scenes)
    draws = rng.integers(0, n, (n_boot, n))
    base_scores = np.array([base.map_pq(idx) for idx in draws])
    out = {}
    for name, cell in cells.items():
        scores = np.array([cell.map_pq(idx) for idx in draws]) - base_scores
        out[name] = {"mAP": np.percentile(scores[:, 0], [2.5, 97.5]), "PQ": np.percentile(scores[:, 1], [2.5, 97.5])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--baseline", default="identity")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--worst", type=int, default=5, help="scenes listed per best/worst table")
    a = ap.parse_args()

    records = hpc.load_dir(a.results_dir)
    if not records:
        raise SystemExit(f"no records in {a.results_dir}")
    methods, betas, table = collect(records, a.baseline, a.allow_partial)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    summary, per_class, per_scene, failures = [], [], [], []
    for beta in betas:
        cells = {m: Cell(table[beta][m]) for m in methods}
        base = cells[a.baseline]
        ci = bootstrap(base, {m: c for m, c in cells.items() if m != a.baseline}, a.n_boot, a.seed)
        base_map, base_pq = base.map_pq()
        for m in methods:
            cell = cells[m]
            m_map, m_pq = cell.map_pq()
            row = dict(beta=beta, method=m, scenes=len(cell.scenes), mAP=m_map, PQ=m_pq,
                       defog_ms_median=hpc.median_ms(cell.recs, "defog"),
                       yolo_ms_median=hpc.median_ms(cell.recs, "yolo"),
                       mask_ms_median=hpc.median_ms(cell.recs, "mask"))
            if m != a.baseline:
                row.update(mAP_delta=m_map - base_map, mAP_delta_lo=ci[m]["mAP"][0], mAP_delta_hi=ci[m]["mAP"][1],
                           PQ_delta=m_pq - base_pq, PQ_delta_lo=ci[m]["PQ"][0], PQ_delta_hi=ci[m]["PQ"][1])
                row["mAP_ci_excludes_0"] = bool(ci[m]["mAP"][0] > 0 or ci[m]["mAP"][1] < 0)
                row["PQ_ci_excludes_0"] = bool(ci[m]["PQ"][0] > 0 or ci[m]["PQ"][1] < 0)
            summary.append(row)
            per_class.append(dict(beta=beta, method=m, **{k[3:]: v for k, v in cell.ev.metrics().items()
                                                         if k.startswith("AP_")}))
            d_f1, d_pq = cell.f1 - base.f1, cell.pq_image - base.pq_image
            frame = pd.DataFrame(dict(beta=beta, method=m, scene=cell.scenes, f1=cell.f1, f1_delta=d_f1,
                                      pq_image=cell.pq_image, pq_image_delta=d_pq))
            per_scene.append(frame)
            if m != a.baseline:
                valid = frame.dropna(subset=["f1_delta"]).sort_values("f1_delta")
                for tag, part in (("worst", valid.head(a.worst)), ("best", valid.tail(a.worst)[::-1])):
                    failures.append(part.assign(rank=tag))
        print(f"beta {beta}: {len(base.scenes)} scenes, {len(methods)} methods", flush=True)

    summary = pd.DataFrame(summary)
    summary.to_csv(a.out_dir / "summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_class).to_csv(a.out_dir / "per_class_ap.csv", index=False, float_format="%.4f")
    pd.concat(per_scene).to_csv(a.out_dir / "per_scene.csv", index=False, float_format="%.5f")
    if failures:
        pd.concat(failures).to_csv(a.out_dir / "failure_cases.csv", index=False, float_format="%.5f")

    def fmt(value, lo=None, hi=None):
        if pd.isna(value):
            return "-"
        return f"{value:.2f}" if lo is None else f"{value:+.2f} [{lo:+.2f}, {hi:+.2f}]"

    lines = ["| fog beta | method | scenes | mAP | mAP change [95% CI] | PQ | PQ change [95% CI] |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in summary.itertuples():
        base_row = row.method == a.baseline
        lines.append(f"| {row.beta} | {row.method} | {row.scenes} | {row.mAP:.2f} | "
                     f"{'-' if base_row else fmt(row.mAP_delta, row.mAP_delta_lo, row.mAP_delta_hi)} | "
                     f"{row.PQ:.2f} | {'-' if base_row else fmt(row.PQ_delta, row.PQ_delta_lo, row.PQ_delta_hi)} |")
    (a.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {a.out_dir}/ (bootstrap: {a.n_boot} resamples of scenes, seed {a.seed}); "
          "latency columns come from shared-node quality runs and are not for the report")


if __name__ == "__main__":
    main()
