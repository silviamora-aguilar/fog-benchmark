"""Shared interface + registry. Every defogging method is an Enhancer; add a method by defining a class in
classical.py / learned.py (or a new file) and one branch in build_method."""
import numpy as np


class Enhancer:
    """__call__ takes and returns a BGR uint8 HxWx3 array of the SAME size (no resizing).
    `device` is 'cpu' or 'cuda'; timing.py uses it to decide whether to synchronize."""
    name = "base"
    device = "cpu"

    def __call__(self, bgr: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def params(self) -> dict:
        return {}


class Identity(Enhancer):
    """No enhancement (the 'raw fog' condition)."""
    name = "identity"

    def __call__(self, bgr):
        return bgr


def build_method(name, **kw) -> Enhancer:
    """Config entries look like {name: clahe, clip_limit: 3.0, label: clahe_c3}."""
    if name == "identity":
        return Identity()
    if name in ("clahe", "dcp"):
        from . import classical
        return {"clahe": classical.CLAHE, "dcp": classical.DCP}[name](**kw)
    if name == "dehazeformer":
        from .learned import DehazeFormer        # lazy: needs torch + the cloned DehazeFormer repo
        return DehazeFormer(**kw)
    raise ValueError(f"unknown method {name!r}")
