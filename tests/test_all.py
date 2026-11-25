import json
import os
import sys
import tempfile

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import synth
from src import data, benchmark as pipeline
from src.evaluate import Evaluated, ap_from_entries, paired_bootstrap
from src.gt import boxes_from_instance_png
from src.methods import build_method


def test_boxes_from_instance():
    inst = np.zeros((50, 50), np.int32)
    inst[5:15, 10:20] = 24001      # person
    inst[20:30, 0:10] = 25002      # rider -> person
    inst[30:40, 30:50] = 26003     # car
    inst[40:45, 0:5] = 27004       # truck -> ignored
    inst[0:3, 0:3] = 24            # crowd group -> ignored
    b = sorted(boxes_from_instance_png(inst))
    assert [(x[0], x[1], x[2], x[3], x[4]) for x in b] == [(0, 20, 10, 10, 1), (10, 5, 10, 10, 1), (30, 30, 20, 10, 2)]


def test_methods_shape_dtype():
    img = (np.random.default_rng(0).random((120, 200, 3)) * 255).astype(np.uint8)
    for name in ["identity", "clahe", "dcp"]:
        out = build_method(name)(img)
        assert out.shape == img.shape and out.dtype == np.uint8, name


def test_dcp_removes_haze():
    clear = np.full((100, 100, 3), 120, np.uint8)
    clear[30:60, 30:60] = (30, 60, 90)
    fog = (clear * 0.5 + 235 * 0.5).astype(np.uint8)
    out = build_method("dcp")(fog)
    c = lambda x: x[30:60, 30:60].std() + abs(int(x[40, 40].mean()) - int(x[5, 5].mean()))
    assert c(out) > c(fog)


def _cfg(tmp, root, limit=None):
    cfg = {"data_root": root, "out_root": tmp, "betas": synth.BETAS, "split": "val", "limit": limit, "seed": 0,
           "methods": ["identity", "clahe", "dcp"], "detector": {"type": "fake"}}
    return pipeline.load_cfg(_dump(tmp, cfg))


def _dump(tmp, cfg):
    p = os.path.join(tmp, "cfg.yaml")
    yaml.safe_dump(cfg, open(p, "w"))
    return p


def test_end_to_end_and_eval_consistency():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "data")
        keys = synth.make_dataset(root)
        cfg = _cfg(tmp, root)
        pipeline.stage_gt(cfg)
        gt = json.load(open(pipeline.paths(cfg)["gt"]))
        assert len(gt["images"]) == len(keys) and len(gt["annotations"]) > 0
        det = synth.FakeDetector()
        for cond in pipeline.conditions(cfg) + ["clear"]:
            for label, name, kw in ([("identity", "identity", {})] if cond == "clear" else pipeline.method_specs(cfg)):
                pipeline.stage_enhance(cfg, cond, label, name, kw)
                pipeline.stage_detect(cfg, cond, label, det)
        rows = pipeline.stage_eval(cfg, n_boot=30)
        ap = {(r["condition"], r["method"]): r["AP"] for r in rows}
        assert ap[("clear", "identity")] > 90, ap                      # detector works on clear images
        assert ap[("beta_0.02", "identity")] < ap[("beta_0.005", "identity")] <= ap[("clear", "identity")] + 1e-6
        # own re-accumulation must equal pycocotools' numbers
        dets = json.load(open(pipeline.paths(cfg)["det"]("beta_0.01", "clahe")))
        ev = Evaluated(gt, dets)
        m = ev.metrics()
        assert abs(m["AP"] - 100 * np.mean([ev.E.eval["precision"][:, :, k, 0, 2][ev.E.eval["precision"][:, :, k, 0, 2] > -1].mean() for k in range(2)])) < 1e-6
        # bootstrap CI contains the point estimate for a method vs itself -> delta 0
        b = paired_bootstrap(ev, ev, n_boot=10)
        assert b["AP"]["delta"] == 0 and b["AP"]["lo"] == 0 and b["AP"]["hi"] == 0
        for f in ["metrics.csv", "bootstrap.csv", "per_image_summary.csv"]:
            assert os.path.exists(os.path.join(pipeline.paths(cfg)["res"], f)), f


def test_limit_and_key_selection():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "data")
        synth.make_dataset(root, n_per_city=5)
        ks = data.select_keys(root, "val", synth.BETAS, limit=4, seed=1)
        assert len(ks) == 4 and ks == data.select_keys(root, "val", synth.BETAS, limit=4, seed=1)


def test_scenes_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "data")
        keys = synth.make_dataset(root, n_per_city=4)
        f = os.path.join(tmp, "s.txt")
        open(f, "w").write("# c\n" + keys[1] + "\n\n" + keys[5] + "  # inline\n")
        assert data.select_keys(root, "val", synth.BETAS, scenes_file=f) == sorted([keys[1], keys[5]])
        open(f, "w").write("nowhere_000000_000000\n")
        try:
            data.select_keys(root, "val", synth.BETAS, scenes_file=f); assert False
        except SystemExit:
            pass
        os.system(f"{sys.executable} {os.path.join(os.path.dirname(__file__), '..', 'scripts', 'make_split.py')} "
                  f"--root {root} --n 3 --seed 0 --betas 0.005 0.01 0.02 clear --out {f}")
        assert len(data.read_scenes(f)) == 3


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
