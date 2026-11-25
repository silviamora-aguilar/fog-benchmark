"""Pick N scene keys (seeded) that exist for every beta and have GT; write one per line.
usage: python scripts/make_split.py --root DATA --n 10 --seed 0 --out splits/pilot_scenes.txt [--split val]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--split", default="val")
ap.add_argument("--betas", nargs="+", default=["0.005", "0.01", "0.02", "clear"])
ap.add_argument("--exclude", help="split file whose scenes must not appear (e.g. keep dev disjoint from pilot)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
keys = data.select_keys(a.root, a.split, a.betas)
keys = [k for k in keys if os.path.exists(os.path.join(a.root, "gtFine", a.split, k.split("_")[0],
                                                       f"{k}_gtFine_instanceIds.png"))]
if a.exclude:
    keys = [k for k in keys if k not in set(data.read_scenes(a.exclude))]
import random
sel = sorted(random.Random(a.seed).sample(keys, a.n))
with open(a.out, "w") as f:
    f.write(f"# {a.n} scenes, split={a.split}, seed={a.seed}\n" + "\n".join(sel) + "\n")
print(f"wrote {len(sel)} of {len(keys)} eligible scenes -> {a.out}")
