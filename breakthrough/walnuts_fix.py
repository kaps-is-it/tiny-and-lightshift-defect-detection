"""Walnuts regression check: transfer gave 47.3 (pc_dark) vs old context-only 57.4.
Sweep branch weight {0, 0.25, 0.5} x {lumdark, pc_dark} on the walnuts cache."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import breakthrough.score as score_mod
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits
from research_lab.lab import evaluate_single_view, brief

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
CAT = "walnuts"
RESULTS = ROOT / "breakthrough" / "results_walnuts_fix.json"


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = ROOT / "breakthrough" / f"cache_feat_{CAT}"
    score_mod.FEAT = cache_dir
    _, validation_paths, captures = load_splits(DATASET, CAT, 42)
    val_images = []
    for p in validation_paths:
        with Image.open(p) as im:
            val_images.append(np.asarray(im.convert("RGB")))
    test_images = []
    masks, present = [], []
    for c in captures:
        with Image.open(c.image) as im:
            test_images.append(np.asarray(im.convert("RGB")))
        if c.mask:
            with Image.open(c.mask) as t:
                masks.append(np.asarray(t) != 0)
            present.append(True)
        else:
            masks.append(None); present.append(False)
    cache = {"meta": {"captures": [{"image": str(c.image), "scene": c.scene, "lighting": c.lighting,
                                     "is_defective": c.mask is not None} for c in captures]},
             "present": present, "test_masks": masks}
    pool = np.load(cache_dir / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    v = Variant(pool=pool, pool_mean=mu, bank_size=65536, seed=42)
    deep_val = deep_maps(FeatStore("val"), v)
    deep_test = deep_maps(FeatStore("test"), v)
    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    results = {}
    for branch_name in ("lumdark", "perchannel"):
        for w in (0.0, 0.25, 0.5):
            maps = []
            for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
                parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
                branch = parts["dark"] if branch_name == "lumdark" else pc
                maps.append(roundtrip_map(finalize_map(parts["deep"] + w * branch, 5, 99.9), 1.5))
            name = f"walnuts_{branch_name}_w{w}"
            s = evaluate_single_view(cache, maps, name)
            sx = evaluate_single_view(cache, maps, name + "+six", six_view=True)
            results[name] = {"single": s["au_pro_mean"], "six": sx["au_pro_mean"]}
            print(f"{name:28s} single[{brief(s)}] six[{brief(sx)}]", flush=True)
            RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
