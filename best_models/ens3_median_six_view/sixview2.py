"""Median fusion + sharpening probes on ens3 maps (six-view track)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from breakthrough.score import load_eval_cache
from breakthrough.sixview import fuse
from research_lab.lab import evaluate_single_view, brief

ROOT = Path(__file__).resolve().parents[1]
ENS3 = ROOT / "breakthrough" / "ens3_maps.npz"
RESULTS = ROOT / "breakthrough" / "results_sixview2.json"


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    scenes = [c["scene"] for c in cache["meta"]["captures"]]
    z = np.load(ENS3)
    keys = sorted(int(k[1:]) for k in z.files if k.startswith("m") and k[1:].isdigit())
    maps = [z[f"m{i}"].astype(np.float32) for i in keys]
    results = {}
    for op in ("mean", "median", "trimmed"):
        fused = fuse(maps, scenes, op)
        s = evaluate_single_view(cache, fused, f"ens3_{op}_sixfusion")
        results[f"ens3_{op}"] = {"au_pro": s["au_pro_mean"], "tiny": s["tiny_pro_mean"]}
        print(f"{op:10s} [{brief(s)}] ({time.perf_counter()-t0:.0f}s)", flush=True)
    # sharpening on single-view ens3 maps (pre-fusion): m + 0.5*(m - gauss2(m))
    sharp = [m + 0.5 * (m - gaussian_filter(m, 2.0)) for m in maps]
    s = evaluate_single_view(cache, sharp, "ens3_sharpen0.5")
    sx = evaluate_single_view(cache, sharp, "ens3_sharpen0.5+six", six_view=True)
    results["ens3_sharpen0.5"] = {"single": s["au_pro_mean"], "six": sx["au_pro_mean"]}
    print(f"sharpen0.5 single[{brief(s)}] six[{brief(sx)}]", flush=True)
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
