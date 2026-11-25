"""Foggy Cityscapes file layout (standard release names):

<root>/leftImg8bit/<split>/<city>/<city>_<seq>_<frame>_leftImg8bit.png                      (clear)
<root>/leftImg8bit_foggy/<split>/<city>/<city>_<seq>_<frame>_leftImg8bit_foggy_beta_0.01.png (fog)
<root>/gtFine/<split>/<city>/<city>_<seq>_<frame>_gtFine_instanceIds.png                    (GT)

An image 'key' is <city>_<seq>_<frame> and is shared by clear, every beta, and GT.
A *condition* is 'clear' or 'beta_<b>'.
"""
import glob
import os
import random
import re

import cv2

KEY_RE = re.compile(r"^(?P<key>.+?)_leftImg8bit")


def key_of(path):
    return KEY_RE.match(os.path.basename(path)).group("key")


def cond_name(beta):
    return "clear" if beta in (None, "clear") else f"beta_{beta}"


def list_condition(root, split, beta):
    if beta in (None, "clear"):
        pat = os.path.join(root, "leftImg8bit", split, "*", "*_leftImg8bit.png")
    else:
        pat = os.path.join(root, "leftImg8bit_foggy", split, "*", f"*_leftImg8bit_foggy_beta_{beta}.png")
    return sorted(glob.glob(pat))


def read_scenes(path):
    """splits/*.txt: one key per line (e.g. frankfurt_000000_000294); '#' starts a comment."""
    with open(path) as f:
        keys = [l.split("#")[0].strip() for l in f]
    keys = [k for k in keys if k]
    if not keys:
        raise SystemExit(f"{path} lists no scenes - generate it with scripts/make_split.py")
    return keys


def select_keys(root, split, betas, limit=None, seed=0, scenes_file=None):
    """Keys present in ALL requested betas. If scenes_file is given, exactly those scenes (all must exist);
    otherwise every available key, optionally a seeded random subset of size `limit`."""
    if scenes_file:
        want = sorted(set(read_scenes(scenes_file)))
        have = select_keys(root, split, betas)
        missing = [k for k in want if k not in set(have)]
        if missing:
            raise SystemExit(f"{len(missing)} scenes in {scenes_file} missing from the data (e.g. {missing[:3]})")
        return want
    keys = None
    for b in betas:
        ks = {key_of(p) for p in list_condition(root, split, b)}
        keys = ks if keys is None else keys & ks
    keys = sorted(keys or [])
    if limit and limit < len(keys):
        keys = sorted(random.Random(seed).sample(keys, limit))
    return keys


def image_path(root, split, beta, key):
    city = key.split("_")[0]
    if beta in (None, "clear"):
        return os.path.join(root, "leftImg8bit", split, city, f"{key}_leftImg8bit.png")
    return os.path.join(root, "leftImg8bit_foggy", split, city, f"{key}_leftImg8bit_foggy_beta_{beta}.png")


def imread(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def imwrite_png(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise IOError(path)
