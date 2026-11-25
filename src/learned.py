import importlib
import sys
import numpy as np
from .methods import Enhancer


class DehazeFormer(Enhancer):
    """Pretrained DehazeFormer (Song et al., TIP 2023) wrapper (Tara).

    repo_dir : clone of github.com/IDKiro/DehazeFormer
    weights  : path to the released .pth (e.g. RS-Haze checkpoint), e.g. weights/rshaze/dehazeformer-b.pth
    variant  : dehazeformer-t/s/b/m/l

    ASSUMPTIONS (taken from the repo README/test.py as recalled; VERIFY on first run, see README):
      * models/ exposes constructors named like `dehazeformer_b`
      * checkpoint is a dict with 'state_dict' (keys may carry a 'module.' prefix)
      * input is RGB scaled to [-1, 1]; output is clamped to [-1, 1] then mapped to [0, 1]
      * the network pads internally to its patch multiple
    """
    name = "dehazeformer"

    def __init__(self, repo_dir, weights, variant="dehazeformer-b", device="cuda", half=False):
        import torch
        self.torch = torch
        self.device = device
        self.variant, self.half = variant, bool(half)
        sys.path.insert(0, str(repo_dir))
        try:
            models = importlib.import_module("models")
        finally:
            sys.path.pop(0)
        net = getattr(models, variant.replace("-", "_"))()
        ckpt = torch.load(weights, map_location="cpu")
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        net.load_state_dict(state)
        self.net = net.to(device).eval()
        if self.half:
            self.net = self.net.half()
        self.weights = str(weights)

    def __call__(self, bgr):
        torch = self.torch
        rgb = bgr[..., ::-1].astype(np.float32) / 255.0 * 2.0 - 1.0
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].to(self.device)
        if self.half:
            x = x.half()
        with torch.inference_mode():
            y = self.net(x).clamp_(-1, 1) * 0.5 + 0.5
        out = y[0].float().permute(1, 2, 0).cpu().numpy()
        return (out[..., ::-1] * 255.0 + 0.5).astype(np.uint8).copy()

    def params(self):
        return {"variant": self.variant, "weights": self.weights, "half": self.half}
