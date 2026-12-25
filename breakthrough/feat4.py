"""Bank-scaling continuation: b131072, b262144, bag3x65536 (deep-mean), each
with lumdark + perchannel branches. Builds on feat3's b65536 win (69.34/71.45).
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
RESULTS = ROOT / "breakthrough" / "results_feat4.json"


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
        for branch_name in ("perchannel", "lumdark"):
            maps = []
            for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
                parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
                branch = pc if branch_name == "perchannel" else parts["dark"]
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

    run_variant("b131072", bank_size=131072, seed=42)
    # bag3 x 65536 deep-mean, incremental
    vsum = None; tsum = None
    for s in (42, 7, 99):
        v = Variant(pool=pool, pool_mean=mu, bank_size=65536, seed=s)
        dv = deep_maps(val_store, v); dt = deep_maps(test_store, v)
        if vsum is None:
            vsum = [m.astype(np.float32) for m in dv]; tsum = [m.astype(np.float32) for m in dt]
        else:
            for i in range(len(dv)): vsum[i] += dv[i]
            for i in range(len(dt)): tsum[i] += dt[i]
        del dv, dt
        print(f"bag65k seed {s} accumulated {time.perf_counter()-t0:.0f}s", flush=True)
    evaluate_deep("bag3x65536", [m / 3 for m in vsum], [m / 3 for m in tsum])
    del vsum, tsum
    run_variant("b262144", bank_size=262144, seed=42)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
