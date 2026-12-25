"""Combine feature wins (bank size / bagging) with pixel wins (per-channel).
Memory-light: uint8 images, incremental bagged deep-mean accumulation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache, report
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_feat3.json"


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    results = {}

    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    del val_pc
    print(f"pc branch {time.perf_counter()-t0:.0f}s", flush=True)

    def evaluate_deep(name, deep_val, deep_test):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
        for branch_name in ("lumdark", "perchannel"):
            maps = []
            for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
                parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
                branch = parts["dark"] if branch_name == "lumdark" else pc
                fused = parts["deep"] + 0.5 * branch
                maps.append(roundtrip_map(finalize_map(fused, 5, 99.9), 1.5))
            key = f"{name}+{branch_name}"
            results[key] = report(cache, maps, key)
            RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
            print(f"  [{key} {time.perf_counter()-t0:.0f}s]", flush=True)
            del maps

    def run_variant(name, **kw):
        v = Variant(pool=pool, pool_mean=mu, **kw)
        evaluate_deep(name, deep_maps(val_store, v), deep_maps(test_store, v))

    run_variant("b16384", bank_size=16384, seed=42)

    # bagged deep mean, incremental accumulation
    val_sum = None; test_sum = None
    for s in (42, 7, 99, 1234, 2024):
        v = Variant(pool=pool, pool_mean=mu, bank_size=4096, seed=s)
        dv = deep_maps(val_store, v); dt = deep_maps(test_store, v)
        if val_sum is None:
            val_sum = [m.astype(np.float32) for m in dv]; test_sum = [m.astype(np.float32) for m in dt]
        else:
            for i in range(len(dv)):
                val_sum[i] += dv[i]
            for i in range(len(dt)):
                test_sum[i] += dt[i]
        del dv, dt
        print(f"bag seed {s} accumulated {time.perf_counter()-t0:.0f}s", flush=True)
    evaluate_deep("bag5x4096", [m / 5 for m in val_sum], [m / 5 for m in test_sum])
    del val_sum, test_sum
    run_variant("b16384_k5", bank_size=16384, seed=42, k=5)
    run_variant("b65536", bank_size=65536, seed=42)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
