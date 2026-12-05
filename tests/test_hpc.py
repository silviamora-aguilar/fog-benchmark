"""Tests for the HPC scale-up: sharding, crash-safe records, resume, record-based aggregation vs the
pilot's in-memory scoring, the analysis script and the cost profiler. No GPU, weights or Cityscapes needed:
YOLO and Mask2Former are replaced by small fakes, everything else (cv2, pycocotools, panopticapi,
cityscapesScripts, torch) is real.

python tests/test_hpc.py
"""
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import hpc, pilot  # noqa: E402

BETAS = ["0.005", "0.01", "0.02"]
FOG_GAIN = {"0.005": 0.15, "0.01": 0.3, "0.02": 0.6}


# ----------------------------------------------------------------------------- fakes + synthetic data
def make_dataset(root, n_scenes=6, size=(128, 256)):
    """Cityscapes-shaped tree: gtFine instance/label ids and foggy images at three betas."""
    rng = np.random.default_rng(0)
    h, w = size
    scenes = []
    for k in range(n_scenes):
        scene = f"aachen_000000_{k:06d}"
        scenes.append(scene)
        inst = np.full((h, w), 7, np.int32)                 # road everywhere
        inst[: h // 3] = 23                                 # sky
        img = rng.integers(20, 90, (h, w, 3)).astype(np.float32)
        for obj in range(int(rng.integers(3, 7))):
            big = bool(rng.integers(0, 2))
            bh, bw = (30, 40) if big else (12, 6)
            y, x = int(rng.integers(h // 3, h - bh)), int(rng.integers(0, w - bw))
            inst[y:y + bh, x:x + bw] = (26 if big else 24) * 1000 + obj
            img[y:y + bh, x:x + bw] = 235
        label = np.where(inst >= 1000, inst // 1000, inst).astype(np.uint8)
        city = scene.split("_")[0]
        gt = Path(root) / "gtFine" / "val" / city
        gt.mkdir(parents=True, exist_ok=True)
        Image.fromarray(inst.astype(np.uint16)).save(gt / f"{scene}_gtFine_instanceIds.png")
        Image.fromarray(label).save(gt / f"{scene}_gtFine_labelIds.png")
        fog_dir = Path(root) / "leftImg8bit_foggy" / "val" / city
        fog_dir.mkdir(parents=True, exist_ok=True)
        for beta in BETAS:
            a = FOG_GAIN[beta]
            foggy = np.clip(img * (1 - a) + 210 * a, 0, 255).astype(np.uint8)
            Image.fromarray(foggy).save(fog_dir / f"{scene}_leftImg8bit_foggy_beta_{beta}.png")
    return scenes


class FakeYOLO:
    """Finds bright blobs; drops more of them the brighter (foggier) the image is."""

    def __init__(self, weights):
        pass

    def predict(self, source, imgsz, conf, iou, classes, device, verbose):
        rgb = np.asarray(source)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rng = np.random.default_rng(int(hashlib.md5(rgb.tobytes()).hexdigest()[:8], 16))
        keep_prob = float(np.clip(1.2 - gray.mean() / 180.0, 0.15, 1.0))
        count, _, stats, _ = cv2.connectedComponentsWithStats((gray > 200).astype(np.uint8))
        boxes, labels, scores = [], [], []
        for k in range(1, count):
            x, y, bw, bh, area = stats[k]
            if area < 20 or rng.random() > keep_prob:
                continue
            boxes.append([x, y, x + bw, y + bh])
            labels.append(2 if area > 400 else 0)           # car / person
            scores.append(float(rng.uniform(0.3, 0.99)))
        boxes.append([5, 5, 30, 25]); labels.append(2); scores.append(0.002)    # a low-score false positive
        t = lambda v, dt: torch.tensor(v, dtype=dt)
        box = types.SimpleNamespace(xyxy=t(boxes, torch.float32), cls=t(labels, torch.float32),
                                    conf=t(scores, torch.float32))
        return [types.SimpleNamespace(boxes=box)]


def install_fakes():
    """Stand-ins for ultralytics + transformers, whose versions pilot.run_pilot checks."""
    ultra = types.ModuleType("ultralytics")
    ultra.__version__ = "8.4.189"
    ultra.YOLO = FakeYOLO

    class Batch(dict):
        def to(self, device):
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, checkpoint, revision=None):
            return cls()

        def __call__(self, images, return_tensors):
            return Batch(h=images.height, w=images.width)

        def post_process_panoptic_segmentation(self, outputs, target_sizes):
            h, w = target_sizes[0]
            seg = torch.zeros((h, w), dtype=torch.int32)
            seg[: h // 3] = 1                               # "sky"
            seg[h // 3:, : w // 2] = 2                      # "road"
            seg[h // 3:, w // 2:] = 3                       # "car"
            seg[h // 2:, w // 2:] = -1                      # empty prediction
            info = [dict(id=1, label_id=10), dict(id=2, label_id=0), dict(id=3, label_id=13)]
            return [dict(segmentation=seg, segments_info=info)]

    class Segmenter(torch.nn.Module):
        config = types.SimpleNamespace(id2label={0: "road", 10: "sky", 13: "car"})

        @classmethod
        def from_pretrained(cls, checkpoint, revision=None, use_safetensors=True):
            return cls()

        def forward(self, **kwargs):
            return None

    trans = types.ModuleType("transformers")
    trans.__version__ = "5.22.1"
    trans.Mask2FormerImageProcessor = Processor
    trans.Mask2FormerForUniversalSegmentation = Segmenter
    sys.modules["ultralytics"], sys.modules["transformers"] = ultra, trans


def write_config(tmp, scenes_file="scenes.txt"):
    cfg = dict(split="val", scenes_file=scenes_file, betas=BETAS,
               detector=dict(weights="fake.pt", imgsz=640, conf=0.001, iou=0.7),
               methods={"identity": None, "clahe": dict(clip_limit=2.0, tile=8),
                        "clahe_strong": dict(name="clahe", clip_limit=6.0, tile=4)})
    path = Path(tmp) / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        yield


def run(cfg, tmp, method, **kw):
    manifest = Path(tmp) / "scenes.txt"
    with quiet():
        return pilot.run_pilot(cfg, Path(tmp) / "data", manifest, method, **kw)


def same_rows(a, b, tol=0.05):
    assert [r["fog_beta"] for r in a] == [r["fog_beta"] for r in b]
    for x, y in zip(a, b):
        assert x["scenes"] == y["scenes"], (x, y)
        for key in ("mAP_percent", "PQ"):
            assert abs(x[key] - y[key]) <= tol, (key, x, y)


# ----------------------------------------------------------------------------- tests
def test_shards():
    assert hpc.parse_shard("2/4") == (2, 4)
    for bad in ("4/4", "-1/3", "a/b", "1", "0/0"):
        try:
            hpc.parse_shard(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    items = list("abcdefghij")
    parts = [hpc.take_shard(items, i, 3) for i in range(3)]
    assert sorted(sum(parts, [])) == items and all(parts)


def test_store_resume_and_repair():
    with tempfile.TemporaryDirectory() as tmp:
        store = hpc.Store(tmp, "m", (0, 2))
        for scene in ("a", "b"):
            for beta in ("0.01", "0.02"):
                store.append(dict(scene=scene, beta=beta, method="m"))
        assert store.done_scenes(["0.01", "0.02"]) == {"a", "b"}
        with store.path.open("a") as f:                     # a job killed mid-write
            f.write('{"scene":"c","beta":"0.01","met')
        again = hpc.Store(tmp, "m", (0, 2))
        assert len(again.records) == 4 and again.done_scenes(["0.01", "0.02"]) == {"a", "b"}
        again.append(dict(scene="c", beta="0.01", method="m"))
        assert len(hpc.read_jsonl(again.path)) == 5          # file is clean again
        assert hpc.Store(tmp, "m", (0, 2)).done_scenes(["0.01", "0.02"]) == {"a", "b"}   # c has one beta only
        again.path.write_bytes(again.path.read_bytes().replace(b'"scene":"b"', b'"scene":'))
        try:
            hpc.read_jsonl(again.path)
            raise AssertionError("corrupt middle line must raise")
        except ValueError:
            pass


def test_pilot_default_path_unchanged_and_records_match():
    install_fakes()
    with tempfile.TemporaryDirectory() as tmp:
        scenes = make_dataset(Path(tmp) / "data")
        (Path(tmp) / "scenes.txt").write_text("\n".join(scenes) + "\n")
        _, cfg = write_config(tmp)
        for method in ("identity", "clahe", "clahe_strong"):
            memory = run(cfg, tmp, method)                                    # the old, in-memory path
            records = run(cfg, tmp, method, results_dir=Path(tmp) / f"r_{method}")   # new record path
            same_rows(memory, records)
            assert all(r["scenes"] == len(scenes) for r in records)
        assert run(cfg, tmp, "identity")[0]["mAP_percent"] > run(cfg, tmp, "identity")[2]["mAP_percent"] - 100


def test_shard_crash_resume_equals_full_run():
    install_fakes()
    with tempfile.TemporaryDirectory() as tmp:
        scenes = make_dataset(Path(tmp) / "data")
        (Path(tmp) / "scenes.txt").write_text("\n".join(scenes) + "\n")
        _, cfg = write_config(tmp)
        full = run(cfg, tmp, "clahe")
        results = Path(tmp) / "results"
        for i in range(2):
            run(cfg, tmp, "clahe", shard=(i, 2), results_dir=results)
        # the two shards together cover every scene exactly once
        recs = hpc.load_dir(results)
        assert len(recs) == len(scenes) * len(BETAS)
        assert len({(r["scene"], r["beta"]) for r in recs}) == len(recs)
        same_rows(full, hpc.aggregate(recs, BETAS))
        # kill shard 1 after 4 records and tear the last line, then restart it
        path = hpc.results_file(results, "clahe", (1, 2))
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[:4]) + lines[4][:30])
        resumed = run(cfg, tmp, "clahe", shard=(1, 2), results_dir=results)
        # scene 2 of the shard was half written, so it was redone: its first record exists twice in the file
        assert len(hpc.read_jsonl(path)) == len(lines) + 1
        assert len(hpc.load_dir(results)) == len(scenes) * len(BETAS)
        assert resumed[0]["scenes"] == len(scenes[1::2])
        same_rows(full, hpc.aggregate(hpc.load_dir(results), BETAS))
        # a finished shard re-run does no work and changes nothing
        before = path.read_bytes()
        run(cfg, tmp, "clahe", shard=(1, 2), results_dir=results)
        assert path.read_bytes() == before


def test_sample_images_saved():
    install_fakes()
    with tempfile.TemporaryDirectory() as tmp:
        scenes = make_dataset(Path(tmp) / "data", n_scenes=3)
        (Path(tmp) / "scenes.txt").write_text("\n".join(scenes) + "\n")
        _, cfg = write_config(tmp)
        run(cfg, tmp, "clahe", sample={scenes[1]}, sample_dir=Path(tmp) / "samples")
        files = sorted(p.name for p in (Path(tmp) / "samples" / "clahe").glob("*.png"))
        assert files == [f"{scenes[1]}_beta_{b}.png" for b in BETAS], files


def test_pq_matches_panopticapi():
    from panopticapi.evaluation import PQStat
    rng = np.random.default_rng(1)
    stat = PQStat()
    recs = []
    for _ in range(8):
        one = PQStat()
        for cat in (7, 24, 26):
            one.pq_per_cat[cat].tp += int(rng.integers(0, 5))
            one.pq_per_cat[cat].fp += int(rng.integers(0, 3))
            one.pq_per_cat[cat].fn += int(rng.integers(0, 3))
            one.pq_per_cat[cat].iou += float(rng.random() * one.pq_per_cat[cat].tp)
        stat += one
        recs.append(dict(pq=hpc.pq_to_dict(one)))
    categories = {7: dict(isthing=0), 24: dict(isthing=1), 26: dict(isthing=1), 11: dict(isthing=0)}
    reference = stat.pq_average(categories, None)[0]["pq"]
    _, arr = hpc.pq_matrix(recs)
    assert abs(hpc.pq_from_stats(arr.sum(axis=0)) - reference) < 1e-12


def test_coco_map_matches_pilot_scorer():
    rng = np.random.default_rng(2)
    images = [dict(id=i, width=200, height=100, file_name=f"{i}.png") for i in range(1, 6)]
    boxes, preds = [], []
    for img in images:
        for _ in range(4):
            x, y = float(rng.integers(0, 150)), float(rng.integers(0, 70))
            cat = int(rng.choice(list(hpc.DETECT_IDS)))
            boxes.append(dict(id=len(boxes) + 1, image_id=img["id"], category_id=cat, iscrowd=0,
                              area=400, bbox=[x, y, 20.0, 20.0]))
            preds.append(dict(image_id=img["id"], category_id=cat, score=float(rng.random()),
                              bbox=[x + float(rng.normal(0, 2)), y, 20.0, 20.0]))
    categories = [dict(id=i, name=n, isthing=1) for i, n in sorted(hpc.DETECT_IDS.items())]
    assert abs(pilot.evaluate_detection(images, boxes, preds, categories)
               - hpc.evaluate_detection(images, boxes, preds)) < 1e-12


def test_analysis_script():
    import pandas as pd
    install_fakes()
    with tempfile.TemporaryDirectory() as tmp:
        scenes = make_dataset(Path(tmp) / "data", n_scenes=10)
        (Path(tmp) / "scenes.txt").write_text("\n".join(scenes) + "\n")
        _, cfg = write_config(tmp)
        results, out = Path(tmp) / "results", Path(tmp) / "out"
        rows = {m: run(cfg, tmp, m, results_dir=results) for m in ("identity", "clahe", "clahe_strong")}
        cmd = [sys.executable, str(ROOT / "scripts" / "analyze_hpc.py"), "--results-dir", str(results),
               "--out-dir", str(out), "--n-boot", "40"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        summary = pd.read_csv(out / "summary.csv", dtype={"beta": str})
        assert len(summary) == 9 and set(summary.method) == {"identity", "clahe", "clahe_strong"}
        for method, table in rows.items():                    # point estimates = the pilot's own rows
            for row in table:
                got = summary[(summary.method == method) & (summary.beta == row["fog_beta"])].iloc[0]
                assert abs(got.mAP - row["mAP_percent"]) < 1e-3 and abs(got.PQ - row["PQ"]) < 1e-3, (method, row, got.mAP, got.PQ)  # csv keeps 4 decimals
        for beta in BETAS:
            base = summary[(summary.method == "identity") & (summary.beta == beta)].iloc[0]
            for method in ("clahe", "clahe_strong"):
                got = summary[(summary.method == method) & (summary.beta == beta)].iloc[0]
                assert abs(got.mAP_delta - (got.mAP - base.mAP)) < 1e-3
                assert abs(got.PQ_delta - (got.PQ - base.PQ)) < 1e-3
                assert got.mAP_delta_lo <= got.mAP_delta_hi and got.PQ_delta_lo <= got.PQ_delta_hi
        assert pd.read_csv(out / "per_scene.csv").scene.nunique() == len(scenes)
        failures = pd.read_csv(out / "failure_cases.csv")
        assert set(failures["rank"]) == {"worst", "best"}
        assert "| 0.01 | clahe |" in (out / "summary.md").read_text()
        # an incomplete method must stop the analysis unless --allow-partial
        path = hpc.results_file(results, "clahe")
        path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
        bad = subprocess.run(cmd, capture_output=True, text=True)
        assert bad.returncode != 0 and "missing" in (bad.stderr + bad.stdout)
        ok = subprocess.run(cmd + ["--allow-partial"], capture_output=True, text=True)
        assert ok.returncode == 0, ok.stderr[-2000:]


def dehazeformer_repo():
    for candidate in (os.environ.get("DEHAZEFORMER_REPO"), "/tmp/dhf"):
        if candidate and (Path(candidate) / "models" / "dehazeformer.py").is_file():
            try:
                import timm  # noqa: F401
            except ImportError:
                return None
            return Path(candidate)
    return None


def random_checkpoint(repo, tmp, variant="dehazeformer_t"):
    """A randomly initialised DehazeFormer saved the way the released .pth files are (module. prefix)."""
    import importlib
    sys.path.insert(0, str(repo))
    try:
        models = importlib.import_module("models")
    finally:
        sys.path.pop(0)
    torch.manual_seed(0)
    net = getattr(models, variant)().eval()
    path = Path(tmp) / "random.pth"
    torch.save({"state_dict": {"module." + k: v for k, v in net.state_dict().items()}}, path)
    return net, path


def test_wrapper_matches_repo_pipeline():
    repo = dehazeformer_repo()
    if repo is None:
        print("skip test_wrapper_matches_repo_pipeline (set DEHAZEFORMER_REPO and install timm)")
        return
    from src.learned import DehazeFormer
    with tempfile.TemporaryDirectory() as tmp:
        net, ckpt = random_checkpoint(repo, tmp)
        wrapper = DehazeFormer(repo, ckpt, "dehazeformer-t", "cpu")
        bgr = np.random.default_rng(3).integers(0, 256, (100, 150, 3), dtype=np.uint8)   # not a multiple of 8
        out = wrapper(bgr)
        assert out.shape == bgr.shape and out.dtype == np.uint8
        # the repo's own test.py / utils path: read_img -> *2-1, network, clamp, *0.5+0.5, write_img
        rgb = bgr[:, :, ::-1].astype("float32") / 255.0 * 2 - 1
        x = torch.from_numpy(np.transpose(rgb, (2, 0, 1)).copy())[None]
        with torch.no_grad():
            y = net(x).clamp_(-1, 1) * 0.5 + 0.5
        ref = np.round(np.transpose(y[0].numpy(), (1, 2, 0))[:, :, ::-1].copy() * 255.0).astype("uint8")
        assert np.abs(out.astype(int) - ref.astype(int)).max() <= 1


def test_cost_profile_script():
    repo = dehazeformer_repo()
    if repo is None:
        print("skip test_cost_profile_script (set DEHAZEFORMER_REPO and install timm)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        _, ckpt = random_checkpoint(repo, tmp)
        out = Path(tmp) / "cost.json"
        cfg_path, _ = write_config(tmp)
        cmd = [sys.executable, str(ROOT / "scripts" / "cost_profile.py"), "--repo-dir", str(repo),
               "--weights", str(ckpt), "--variant", "dehazeformer-t", "--sizes", "128x64", "64x32",
               "--precisions", "fp32", "fp16", "--device", "cpu", "--repeats", "2", "--warmup", "1",
               "--classical", "clahe", "dcp", "--config", str(cfg_path), "--classical-repeats", "3",
               "--threads", "2", "--out", str(out)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        report = json.loads(out.read_text())
        assert report["threads"] == {"torch": 2, "opencv": 2}
        classical = report["classical"]
        assert [(r["model"], r["size"]) for r in classical] == [
            ("clahe", "128x64"), ("clahe", "64x32"), ("dcp", "128x64"), ("dcp", "64x32")]
        assert all(r["end_to_end"]["median_ms"] > 0 and r["device"] == "cpu" for r in classical)
        assert classical[0]["params"] == {"clip_limit": 2.0, "tile": 8}     # settings come from the config
        rows = report["defogger"]
        assert [r["size"] for r in rows] == ["128x64", "64x32"]            # fp16 is skipped on CPU
        big, small = rows
        assert big["params_M"] > 0 and small["gflops"] > 0 and big["peak_mem_MiB"] is None
        assert 2.0 < big["gflops"] / small["gflops"] < 6.0, (big["gflops"], small["gflops"])
        assert big["end_to_end"]["median_ms"] > 0 and big["share_of_100ms"] == big["end_to_end"]["median_ms"] / 100


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} tests passed")
