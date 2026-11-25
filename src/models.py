"""models.py - fixed detector. Same weights + same settings for every condition.

Detector.predict(bgr) -> list of (x1, y1, x2, y2, score, cat_id) with cat_id 1=person, 2=car.
"""
import json
import os

import numpy as np

COCO_TO_CAT = {0: 1, 2: 2}      # COCO person -> 1, car -> 2


class YoloDetector:
    device = "cuda"

    def __init__(self, weights="yolo11l.pt", imgsz=1280, conf=0.001, iou=0.7, device="cuda", half=False):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, device=device,
                       classes=list(COCO_TO_CAT), verbose=False, max_det=300)
        if half:                                   # off by default: fp32 for every condition
            self.kw["half"] = True
        self.device = device
        self.weights = weights

    def predict(self, bgr):
        r = self.model.predict(bgr, **self.kw)[0]     # boxes are returned in original-image pixels
        b = r.boxes
        out = []
        for (x1, y1, x2, y2), s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            out.append((float(x1), float(y1), float(x2), float(y2), float(s), COCO_TO_CAT[int(c)]))
        return out

    def params(self):
        return {"weights": self.weights, **{k: v for k, v in self.kw.items() if k != "classes"}}


def build_detector(cfg):
    cfg = dict(cfg)
    kind = cfg.pop("type", "yolo")
    if kind == "yolo":
        return YoloDetector(**cfg)
    raise ValueError(kind)


def to_coco_results(dets, image_id):
    return [{"image_id": image_id, "category_id": int(c),
             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)}
            for x1, y1, x2, y2, s, c in dets]
