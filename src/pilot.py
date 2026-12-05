"""Score the shared 10-scene pilot with YOLO11l and Mask2Former Swin Large."""
import argparse
import csv
import os
from contextlib import redirect_stdout
from io import StringIO
from math import isclose
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import yaml

from . import data, hpc
from .methods import build_method

CHECKPOINT = "facebook/mask2former-swin-large-cityscapes-panoptic"
REVISION = "544d76fe93971ee046dacae19b6d4f6ecb5d9088"
DETECTOR_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
                    5: "bus", 6: "train", 7: "truck"}


def image_paths(root, split, densities, manifest):
    fog_root = root / "leftImg8bit_foggy" / split
    label_root = root / "gtFine" / split
    keys = data.read_scenes(manifest)
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate scene IDs in {manifest}")
    selected = []
    for scene in keys:
        prefix = label_root / scene.split("_")[0] / f"{scene}_gtFine"
        labels = (prefix.with_name(prefix.name + "_instanceIds.png"),
                  prefix.with_name(prefix.name + "_labelIds.png"))
        paths = {density: fog_root / scene.split("_")[0] /
                 f"{scene}_leftImg8bit_foggy_beta_{density}.png" for density in densities}
        for path in (*labels, *paths.values()):
            if not path.is_file():
                raise FileNotFoundError(path)
        selected.append((scene, labels, paths))
    return selected


def city_ground_truth(instance_path, label_path, categories, detect_ids):
    with Image.open(instance_path) as source:
        instances = np.asarray(source, dtype=np.int32)
    with Image.open(label_path) as source:
        semantic = np.asarray(source, dtype=np.int32)
    raw_labels = np.where(instances >= 1000, instances // 1000, instances)
    valid = np.isin(raw_labels, list(categories))
    if instances.shape != semantic.shape or not np.array_equal(raw_labels[valid], semantic[valid]):
        raise ValueError(f"Inconsistent Cityscapes labels for {instance_path.name}")
    panoptic = np.where(valid, instances, 0)
    segments, boxes = [], []
    ids, counts = np.unique(panoptic, return_counts=True)
    for instance_id, count in zip(ids, counts):
        if instance_id == 0:
            continue
        category = int(instance_id // 1000 if instance_id >= 1000 else instance_id)
        crowd = int(instance_id < 1000 and categories[category]["isthing"])
        segment = dict(id=int(instance_id), category_id=category, iscrowd=crowd, area=int(count))
        segments.append(segment)
        if category in detect_ids:
            y, x = np.nonzero(panoptic == instance_id)
            boxes.append(dict(category_id=category, iscrowd=crowd, area=int(count),
                              bbox=[int(x.min()), int(y.min()),
                                    int(x.max() - x.min() + 1), int(y.max() - y.min() + 1)]))
    return panoptic, segments, boxes


def evaluate_detection(images, truth_boxes, predictions, categories):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        truth = COCO()
        truth.dataset = {"info": {}, "images": images, "categories": categories,
                         "annotations": truth_boxes}
        truth.createIndex()
        if predictions:
            detected = truth.loadRes(predictions)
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


def run_pilot(config, root, manifest, method="identity", shard=None, results_dir=None,
              sample=None, sample_dir=None):
    """shard=(i, n) scores every n-th scene starting at i. results_dir turns on per-image records
    (src/hpc.py): finished scenes are skipped on restart and the returned rows are computed from ALL
    records in the file. sample/sample_dir save the defogged images of a few scenes for figures."""
    densities = config["betas"]
    selected = image_paths(root, config["split"], densities, manifest)
    if shard is not None:
        selected = hpc.take_shard(selected, *shard)
    store = hpc.Store(results_dir, method, shard) if results_dir is not None else None
    finished = store.done_scenes(densities) if store is not None else set()
    if store is not None:
        print(f"Results file {store.path}: {len(finished)} of {len(selected)} scenes already done", flush=True)
    print("Selected paired scenes:", ", ".join(item[0] for item in selected), flush=True)
    import torch
    import transformers
    import ultralytics
    from cityscapesscripts.helpers.labels import labels
    from panopticapi.evaluation import PQStat, pq_compute_single_core
    from panopticapi.utils import id2rgb
    from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
    from ultralytics import YOLO

    city_labels = [label for label in labels if not label.ignoreInEval]
    categories = {label.id: dict(id=label.id, name=label.name, isthing=int(label.hasInstances))
                  for label in city_labels}
    city_id = {label.name: label.id for label in city_labels}
    detection_map = {key: city_id[name] for key, name in DETECTOR_CLASSES.items()}
    detect_ids = set(detection_map.values())
    if detect_ids != set(hpc.DETECT_IDS):
        raise RuntimeError("DETECTOR_CLASSES and hpc.DETECT_IDS disagree.")
    detection_categories = [categories[key] for key in sorted(detect_ids)]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    accelerator = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    print(f"Running {method} on {accelerator}", flush=True)
    for package, required in (("ultralytics", "8.4.189"), ("transformers", "5.22.1")):
        actual = {"ultralytics": ultralytics.__version__, "transformers": transformers.__version__}[package]
        if actual != required:
            raise RuntimeError(f"Install {package}=={required}; found {actual}.")
    detector_cfg = config["detector"]
    detector = YOLO(detector_cfg["weights"])
    method_args = dict(config["methods"][method] or {})
    kind = method_args.pop("name", method)      # lets one method name map to another entry, e.g. a second checkpoint
    enhancer = None if kind == "identity" else build_method(kind, **method_args)
    processor = Mask2FormerImageProcessor.from_pretrained(CHECKPOINT, revision=REVISION)
    segmenter = Mask2FormerForUniversalSegmentation.from_pretrained(
        CHECKPOINT, revision=REVISION, use_safetensors=True,
    ).to(device).eval()
    segment_classes = {key: city_id[name.lower().replace("_", " ")]
                       for key, name in segmenter.config.id2label.items()}

    def synchronize():
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    def detect(image, frame_id):
        result = detector.predict(source=image, imgsz=detector_cfg["imgsz"], conf=detector_cfg["conf"],
                                  iou=detector_cfg["iou"],
                                  classes=list(detection_map), device=device, verbose=False)[0]
        predictions = []
        for box, label, score in zip(result.boxes.xyxy.cpu().tolist(),
                                     result.boxes.cls.cpu().tolist(),
                                     result.boxes.conf.cpu().tolist()):
            left, top, right, bottom = box
            predictions.append(dict(image_id=frame_id, category_id=detection_map[int(label)],
                                    bbox=[left, top, right - left, bottom - top], score=score))
        return predictions

    @torch.inference_mode()
    def segment(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        outputs = segmenter(**inputs)
        result = processor.post_process_panoptic_segmentation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]
        ids = result["segmentation"].cpu().numpy().astype(np.int32)
        segments = [dict(id=entry["id"], category_id=segment_classes[entry["label_id"]])
                    for entry in result["segments_info"]]
        return ids, segments

    def elapsed(call, *args):
        synchronize()
        before = perf_counter()
        result = call(*args)
        synchronize()
        return result, (perf_counter() - before) * 1000

    def pq_for_pair(truth_dir, prediction_dir, truth, prediction):
        with redirect_stdout(StringIO()):
            return pq_compute_single_core(0, [(truth, prediction)], str(truth_dir),
                                          str(prediction_dir), categories)

    data = {density: dict(pred=[], yolo=[], mask=[], defog=[], pq=PQStat()) for density in densities}
    images, boxes = [], []
    with TemporaryDirectory(prefix="fog-pilot-") as scratch:
        scratch = Path(scratch)
        truth_dir, pred_dir = scratch / "labels", scratch / "pred"
        truth_dir.mkdir()
        pred_dir.mkdir()
        first_scene = True
        for frame_id, (scene, label_paths, paths) in enumerate(selected, 1):
            if scene in finished:
                print(f"Skipping scene {frame_id}/{len(selected)} (already done): {scene}", flush=True)
                continue
            gt, gt_segments, gt_boxes = city_ground_truth(*label_paths, categories, detect_ids)
            height, width = gt.shape
            name = f"{scene}.png"
            Image.fromarray(id2rgb(gt)).save(truth_dir / name)
            gt_record = dict(image_id=frame_id, file_name=name, segments_info=gt_segments)
            images.append(dict(id=frame_id, width=width, height=height, file_name=name))
            next_box_id = len(boxes) + 1
            boxes.extend(dict(box, id=box_id, image_id=frame_id)
                         for box_id, box in enumerate(gt_boxes, next_box_id))

            if first_scene:
                oracle = pq_for_pair(truth_dir, truth_dir, gt_record, gt_record)
                assert abs(oracle.pq_average(categories, None)[0]["pq"] - 1) < 1e-12
                exact_boxes = [dict(image_id=box["image_id"], category_id=box["category_id"],
                                    bbox=box["bbox"], score=1.0) for box in boxes if not box["iscrowd"]]
                oracle_ap = evaluate_detection(images, boxes, exact_boxes, detection_categories)
                assert abs(oracle_ap - 1) < 1e-12
                print("One-scene scorer check: scoring the labels against themselves gives mAP 100% and PQ 100.",
                      flush=True)

            for density, path in paths.items():
                with Image.open(path) as source:
                    image = source.convert("RGB")
                if image.size != (width, height):
                    raise ValueError(f"Image and labels do not align for {path.name}")
                defog_ms = 0.0
                if enhancer is not None:
                    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
                    if first_scene and density == densities[0]:
                        enhancer(bgr)
                    enhanced, defog_ms = elapsed(enhancer, bgr)
                    if enhanced.shape != bgr.shape or enhanced.dtype != np.uint8:
                        raise ValueError(f"{method} must return a same-sized uint8 BGR image.")
                    image = Image.fromarray(np.ascontiguousarray(enhanced[:, :, ::-1]))
                if first_scene and density == densities[0]:
                    detect(image, frame_id)
                    segment(image)
                predicted_boxes, detection_ms = elapsed(detect, image, frame_id)
                (panoptic, segments), segment_ms = elapsed(segment, image)
                pred_record = dict(image_id=frame_id, file_name=name, segments_info=segments)
                # PanopticAPI uses zero for void. HF uses -1 for an empty prediction.
                Image.fromarray(id2rgb(np.maximum(panoptic, 0))).save(pred_dir / name)
                group = data[density]
                group["pred"].extend(predicted_boxes)
                group["yolo"].append(detection_ms)
                group["mask"].append(segment_ms)
                group["defog"].append(defog_ms)
                pair_stat = pq_for_pair(truth_dir, pred_dir, gt_record, pred_record)
                group["pq"] += pair_stat
                if store is not None:
                    store.append(hpc.make_record(
                        scene, density, method, (width, height), gt_boxes, predicted_boxes, pair_stat,
                        dict(defog=defog_ms, yolo=detection_ms, mask=segment_ms), accelerator))
                if sample_dir is not None and sample and scene in sample:
                    target = Path(sample_dir) / method / f"{scene}_beta_{density}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    image.save(target)
                if first_scene:
                    score = evaluate_detection(images, boxes, group["pred"], detection_categories)
                    pq = group["pq"].pq_average(categories, None)[0]["pq"]
                    print(f"One-scene check β={density} | mAP {100*score:.2f}% | PQ {100*pq:.2f}",
                          flush=True)
            first_scene = False
            print(f"Scored scene {frame_id}/{len(selected)} at all densities: {scene}", flush=True)

    if store is not None:
        return hpc.aggregate(store.records, densities)
    rows = []
    for density, group in data.items():
        score = evaluate_detection(images, boxes, group["pred"], detection_categories)
        pq = group["pq"].pq_average(categories, None)[0]["pq"]
        rows.append(dict(fog_beta=density, scenes=len(images), mAP_percent=100 * score,
                         PQ=100 * pq, YOLO_median_ms=median(group["yolo"]),
                         Mask2Former_median_ms=median(group["mask"]),
                         defog_median_ms=median(group["defog"])))
    return rows


def check_baseline(rows, reference_path):
    with reference_path.open(newline="") as source:
        expected = {row["fog_beta"]: row for row in csv.DictReader(source)}
    if {row["fog_beta"] for row in rows} != expected.keys():
        raise RuntimeError("Fog densities differ from the recorded Colab baseline.")
    for row in rows:
        reference = expected[row["fog_beta"]]
        if row["scenes"] != int(reference["scenes"]):
            raise RuntimeError("Scene counts differ from the recorded Colab baseline.")
        for key in ("mAP_percent", "PQ"):
            if not isclose(row[key], float(reference[key]), rel_tol=0, abs_tol=0.02):
                raise RuntimeError(f"Baseline mismatch at beta {row['fog_beta']} for {key}: "
                                   f"{row[key]:.2f} vs {reference[key]}.")
    print("Baseline check passed: mAP and PQ agree with the saved Colab run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--data-root", type=Path, default=os.environ.get("FOG_DATASET_ROOT"))
    parser.add_argument("--method", default="identity")
    parser.add_argument("--check-baseline", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenes-file", type=Path, help="override the config's scene list")
    parser.add_argument("--shard", help="i/N: score every N-th scene starting at i (0-based)")
    parser.add_argument("--results-dir", type=Path,
                        help="write per-image records here; a restarted run skips finished scenes")
    parser.add_argument("--sample-scenes", type=Path, help="scene list whose defogged images are saved")
    parser.add_argument("--sample-dir", type=Path, help="where to save those images")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.data_root is None:
        parser.error("Set FOG_DATASET_ROOT or pass --data-root.")
    if args.method not in config["methods"]:
        parser.error(f"Unknown method: {args.method}")
    if args.check_baseline and args.method != "identity":
        parser.error("--check-baseline requires the identity method.")
    shard = None
    if args.shard:
        if args.check_baseline:
            parser.error("--check-baseline needs the whole pilot, not a shard.")
        try:
            shard = hpc.parse_shard(args.shard)
        except ValueError as error:
            parser.error(str(error))
    if bool(args.sample_scenes) != bool(args.sample_dir):
        parser.error("--sample-scenes and --sample-dir go together.")
    sample = set(data.read_scenes(args.sample_scenes)) if args.sample_scenes else None
    manifest = args.scenes_file or args.config.parent / config["scenes_file"]
    rows = run_pilot(config, args.data_root, manifest, args.method, shard=shard,
                     results_dir=args.results_dir, sample=sample, sample_dir=args.sample_dir)
    print("fog beta | scenes | mAP (%) | PQ | YOLO ms | Mask2Former ms | defog ms")
    for row in rows:
        print(" | ".join(str(round(value, 2)) if isinstance(value, float) else str(value)
                         for value in row.values()))
    if args.check_baseline:
        check_baseline(rows, args.config.parent / config["baseline_reference"])
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
