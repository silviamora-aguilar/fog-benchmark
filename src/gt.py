"""Build COCO-format GT (person, car) from Cityscapes gtFine instance masks.

Cityscapes instanceIds PNG: pixel = classId*1000 + instanceNumber for individual instances;
pixel < 1000 means a 'group'/crowd region (skipped: never counted as GT, never penalised).
Class ids: person=24, rider=25, car=26.
Decision (document in report): rider is merged into person, because COCO's `person` includes riders.
"""
import json
import os

import cv2
import numpy as np

from .data import image_path

CITYSCAPES_TO_CAT = {24: 1, 25: 1, 26: 2}    # person, rider -> 1 ; car -> 2
CATEGORIES = [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}]
MIN_BOX_PX = 1                                # keep every instance; filter in eval via area ranges if needed


def boxes_from_instance_png(inst):
    """inst: HxW int array. Returns list of (x, y, w, h, cat_id, area_px)."""
    out = []
    ids = np.unique(inst)
    for v in ids:
        if v < 1000:
            continue
        cat = CITYSCAPES_TO_CAT.get(int(v) // 1000)
        if cat is None:
            continue
        ys, xs = np.nonzero(inst == v)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if (x1 - x0) < MIN_BOX_PX or (y1 - y0) < MIN_BOX_PX:
            continue
        out.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), cat, int(xs.size)))
    return out


def build_coco(root, split, keys, ref_beta=None):
    images, anns = [], []
    aid = 1
    for iid, key in enumerate(keys, start=1):
        city = key.split("_")[0]
        p = os.path.join(root, "gtFine", split, city, f"{key}_gtFine_instanceIds.png")
        inst = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if inst is None:
            raise FileNotFoundError(p)
        h, w = inst.shape[:2]
        images.append({"id": iid, "file_name": key, "width": w, "height": h})
        for x, y, bw, bh, cat, area in boxes_from_instance_png(inst.astype(np.int32)):
            anns.append({"id": aid, "image_id": iid, "category_id": cat, "bbox": [x, y, bw, bh],
                         "area": bw * bh, "mask_area": area, "iscrowd": 0})
            aid += 1
    return {"images": images, "annotations": anns, "categories": CATEGORIES}


def write_coco(root, split, keys, out_path):
    coco = build_coco(root, split, keys)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(coco, f)
    return coco
