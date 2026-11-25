"""Classical defogging (Silvia): CLAHE and Dark Channel Prior. Reference implementations to tune/replace."""
import cv2
import numpy as np

from .methods import Enhancer


class CLAHE(Enhancer):
    """Reference implementation (Silvia owns/tunes this): CLAHE on the L channel of LAB."""
    name = "clahe"

    def __init__(self, clip_limit=2.0, tile=8):
        self.clip_limit, self.tile = float(clip_limit), int(tile)
        self._c = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile, self.tile))

    def __call__(self, bgr):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[..., 0] = self._c.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def params(self):
        return {"clip_limit": self.clip_limit, "tile": self.tile}


def _guided_filter(I, p, r, eps):
    """Gray-guide guided filter (He et al.) using box filters; no opencv-contrib needed."""
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = mean(I), mean(p)
    cov = mean(I * p) - mI * mp
    var = mean(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


class DCP(Enhancer):
    """Reference implementation (Silvia owns/tunes this): Dark Channel Prior, He et al. 2009,
    with guided-filter transmission refinement."""
    name = "dcp"

    def __init__(self, omega=0.95, t0=0.1, patch=15, top_frac=0.001, gf_radius=40, gf_eps=1e-3):
        self.omega, self.t0, self.patch = float(omega), float(t0), int(patch)
        self.top_frac, self.gf_radius, self.gf_eps = float(top_frac), int(gf_radius), float(gf_eps)
        self._k = cv2.getStructuringElement(cv2.MORPH_RECT, (self.patch, self.patch))

    def _dark(self, img):
        return cv2.erode(img.min(axis=2), self._k)

    def __call__(self, bgr):
        I = bgr.astype(np.float32) / 255.0
        dark = self._dark(I)
        n = max(1, int(dark.size * self.top_frac))
        idx = np.argpartition(dark.ravel(), -n)[-n:]
        cand = I.reshape(-1, 3)[idx]
        A = cand[cand.sum(axis=1).argmax()]            # brightest pixel among the haziest 0.1%
        A = np.maximum(A, 1e-3)
        t = 1.0 - self.omega * self._dark(I / A)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        t = np.clip(_guided_filter(gray, t.astype(np.float32), self.gf_radius, self.gf_eps), self.t0, 1.0)
        J = (I - A) / t[..., None] + A
        return (np.clip(J, 0, 1) * 255.0 + 0.5).astype(np.uint8)

    def params(self):
        return dict(omega=self.omega, t0=self.t0, patch=self.patch, top_frac=self.top_frac,
                    gf_radius=self.gf_radius, gf_eps=self.gf_eps)
