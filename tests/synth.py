"""Tiny synthetic Foggy-Cityscapes-shaped dataset + a fake detector, for plumbing tests (no downloads)."""
import os

import cv2
import numpy as np

H, W = 256, 512
BETAS = ["0.005", "0.01", "0.02"]
FOG = {"0.005": 0.2, "0.01": 0.4, "0.02": 0.65}     # blend factor toward airlight


def make_dataset(root, n_per_city=3, cities=("aachen", "bonn"), split="val", seed=0):
    rng = np.random.default_rng(seed)
    keys = []
    for city in cities:
        for i in range(n_per_city):
            key = f"{city}_{i:06d}_000019"
            keys.append(key)
            img = np.full((H, W, 3), 150, np.uint8)
            inst = np.zeros((H, W), np.int32)
            n = 0
            for cat_id, (bw, bh) in [(24, (14, 40)), (26, (50, 24)), (24, (14, 40)), (26, (50, 24))]:
                x, y = int(rng.integers(0, W - bw)), int(rng.integers(0, H - bh))
                if (inst[y:y + bh, x:x + bw] > 0).any():
                    continue
                n += 1
                img[y:y + bh, x:x + bw] = 40
                inst[y:y + bh, x:x + bw] = cat_id * 1000 + n
            inst[0:6, 0:20] = 24          # a 'group' (crowd) region, value < 1000 -> must be ignored
            for sub, name, arr in [("leftImg8bit", f"{key}_leftImg8bit.png", img)] + [
                    ("leftImg8bit_foggy", f"{key}_leftImg8bit_foggy_beta_{b}.png",
                     (img * (1 - FOG[b]) + 235 * FOG[b]).astype(np.uint8)) for b in BETAS]:
                d = os.path.join(root, sub, split, city)
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, name), arr)
            d = os.path.join(root, "gtFine", split, city)
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"{key}_gtFine_instanceIds.png"), inst.astype(np.uint16))
    return keys


class FakeDetector:
    """Finds regions darker than a fixed threshold; person if tall, car if wide."""
    device = "cpu"

    def predict(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mask = (g < 110).astype(np.uint8)          # fixed threshold -> fog (raised intensities) breaks it
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 30:
                continue
            out.append((x, y, x + w, y + h, 0.9, 1 if h > w else 2))
        return out
