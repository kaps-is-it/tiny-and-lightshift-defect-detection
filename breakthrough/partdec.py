"""Part-decision rules on the strong pc_b131072 maps with val-fitted thresholds.

Rules: max, top-tail means (1e-4, 1e-3), local-contrast score (project),
hotspot SpatialScorer. Threshold = p90 of good-val scores per rule.
Reports changed-light caught/false-reject counts.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.part_scoring import local_contrast_score
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_partdec.json"


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def top_tail(m, frac):
    k = max(1, int(m.size * frac))
    return float(np.partition(m.ravel(), -k)[-k:].mean())


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    v = Variant(pool=pool, pool_mean=mu, bank_size=131072, seed=42)
    deep_val = deep_maps(val_store, v); deep_test = deep_maps(test_store, v)
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    val_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in val_pc]
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]

    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])

    def final_maps(deeps, images, pcs):
        out = []
        for deep, image, pc in zip(deeps, images, pcs, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            out.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        return out

    val_maps = final_maps(deep_val, val_images, val_pc_std)
    test_maps = final_maps(deep_test, test_images, test_pc_std)
    print(f"maps done {time.perf_counter()-t0:.0f}s", flush=True)

    rules = {
        "max": lambda m: float(m.max()),
        "top1e4": lambda m: top_tail(m, 1e-4),
        "top1e3": lambda m: top_tail(m, 1e-3),
        "local_contrast": lambda m: float(local_contrast_score(m)),
    }
    # hotspot SpatialScorer if importable
    try:
        from local_contrast.spatial_scoring import SpatialScorer
        scorer = SpatialScorer()
        # API guess: fit on val maps; fall back gracefully
        try:
            scorer.fit(val_maps)
        except TypeError:
            scorer.fit(val_maps, val_images)
        rules["spatial"] = lambda m: float(scorer.score(m))
        print("SpatialScorer fitted", flush=True)
    except Exception as e:
        print(f"SpatialScorer unavailable: {e}", flush=True)

    captures = cache["meta"]["captures"]
    results = {}
    for name, fn in rules.items():
        val_scores = [fn(m) for m in val_maps]
        thr = float(np.quantile(val_scores, 0.90))
        by_light = defaultdict(lambda: {"caught": 0, "def": 0, "fr": 0, "good": 0})
        for cap, m in zip(captures, test_maps):
            if cap["lighting"] == "regular":
                continue
            s = fn(m)
            rej = s >= thr
            d = by_light[cap["lighting"]]
            if cap["is_defective"]:
                d["def"] += 1; d["caught"] += int(rej)
            else:
                d["good"] += 1; d["fr"] += int(rej)
        tot = {k: sum(d[k] for d in by_light.values()) for k in ("caught", "def", "fr", "good")}
        tot["threshold"] = thr
        results[name] = {"by_light": dict(by_light), "totals_changed": tot}
        print(f"{name:16s} thr={thr:.4f} caught {tot['caught']}/{tot['def']} false_reject {tot['fr']}/{tot['good']}", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
