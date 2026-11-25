import argparse

from .benchmark import (beta_of, conditions, load_cfg, method_specs, stage_detect, stage_enhance,
                       stage_eval, stage_gt, stage_time)


def main():
    ap = argparse.ArgumentParser(prog="python -m src")
    ap.add_argument("stage", choices=["gt", "enhance", "detect", "eval", "time", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", help="label of one method (default: all in config)")
    ap.add_argument("--beta", help="one beta, or 'clear' (default: all in config)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config, {"limit": a.limit} if a.limit else None)

    specs = [s for s in method_specs(cfg) if a.method in (None, s[0])]
    conds = [("clear" if a.beta == "clear" else f"beta_{a.beta}")] if a.beta else conditions(cfg)

    if a.stage in ("gt", "all"):
        stage_gt(cfg)
    if a.stage in ("enhance", "all"):
        for c in conds:
            for label, name, kw in specs:
                stage_enhance(cfg, c, label, name, kw, a.overwrite)
        if cfg.get("include_clear", True) and not a.beta:
            stage_enhance(cfg, "clear", "identity", "identity", {}, a.overwrite)
    if a.stage in ("detect", "all"):
        from .models import build_detector
        det = build_detector(cfg["detector"])
        for c in conds:
            for label, _, _ in specs:
                stage_detect(cfg, c, label, det)
        if cfg.get("include_clear", True) and not a.beta:
            stage_detect(cfg, "clear", "identity", det)
    if a.stage in ("eval", "all"):
        stage_eval(cfg, a.n_boot)
    if a.stage == "time":
        c = conds[0]
        for label, name, kw in specs:
            stage_time(cfg, c, label, name, kw)


if __name__ == "__main__":
    main()
