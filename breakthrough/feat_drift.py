"""Drift-projection variants (TopoVoid step 1) on cached ResNet features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from breakthrough.feat1 import soft_projector, hard_projector
from breakthrough.score import FeatStore, Variant, deep_maps, finalize_maps, load_eval_cache, load_images, report

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
RESULTS = ROOT / "breakthrough" / "results_featdrift.json"


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    drift = np.load(FEAT / "drift.npz")
    dmu = drift["mu"].astype(np.float32)
    dvals, dvecs = drift["vals"], drift["vecs"]
    print("top vals:", np.round(dvals[:8], 2), flush=True)
    results = {}

    def run(name, **kw):
        vt0 = time.perf_counter()
        variant = Variant(pool=pool, pool_mean=kw.pop("pool_mean", dmu), **kw)
        deep_val = deep_maps(val_store, variant)
        deep_test = deep_maps(test_store, variant)
        maps, _ = finalize_maps(deep_val, deep_test, val_images, test_images)
        out = report(cache, maps, name)
        print(f"  [{name} {time.perf_counter()-vt0:.0f}s]", flush=True)
        results[name] = out
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    for r in (4, 8, 16, 32, 64):
        run(f"drift_soft{r}", project=soft_projector(dvals, dvecs, r))
    run("drift_hard8", project=hard_projector(dvecs, 8))
    run("drift_hard16", project=hard_projector(dvecs, 16))
    run("drift_soft16_cosine", project=soft_projector(dvals, dvecs, 16), metric="cosine")
    run("drift_soft16_b16384", project=soft_projector(dvals, dvecs, 16), bank_size=16384)
    run("drift_soft8_b16384", project=soft_projector(dvals, dvecs, 8), bank_size=16384)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
