"""Six-view fusion operators beyond the mean, applied to final maps.

Loads ens1 selected ensemble maps if present; otherwise recomputes the
pc_b131072 final maps. Operators across the aligned lights of each scene:
mean (control), median, trimmed (drop min+max), 2nd-smallest, min, geomean1p.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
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
ENSNPZ = ROOT / "breakthrough" / "ens1_maps.npz"
RESULTS = ROOT / "breakthrough" / "results_sixview.json"


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def recompute_pc_b131072(cache):
    val_images, test_images = load_u8()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    v = Variant(pool=pool, pool_mean=mu, bank_size=131072, seed=42)
    deep_val = deep_maps(val_store, v); deep_test = deep_maps(test_store, v)
    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
    maps = []
    for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
        parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
        maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
    return maps


def fuse(maps, scenes, op):
    by_scene = defaultdict(list)
    for i, s in enumerate(scenes):
        by_scene[s].append(i)
    out = [None] * len(maps)
    for idxs in by_scene.values():
        stack = np.stack([maps[i].astype(np.float32) for i in idxs])
        if op == "mean":
            f = stack.mean(0)
        elif op == "median":
            f = np.median(stack, axis=0)
        elif op == "trimmed":
            srt = np.sort(stack, axis=0)
            f = srt[1:-1].mean(0) if len(idxs) > 2 else stack.mean(0)
        elif op == "second_min":
            f = np.sort(stack, axis=0)[1] if len(idxs) > 1 else stack[0]
        elif op == "min":
            f = stack.min(0)
        elif op == "geomean1p":
            f = np.expm1(np.log1p(np.maximum(stack, 0)).mean(0))
        else:
            raise ValueError(op)
        for i in idxs:
            out[i] = f
    return out


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    scenes = [c["scene"] for c in cache["meta"]["captures"]]
    if ENSNPZ.exists():
        z = np.load(ENSNPZ)
        keys = sorted(int(k[1:]) for k in z.files if k.startswith("m") and k[1:].isdigit())
        maps = [z[f"m{i}"].astype(np.float32) for i in keys]
        print(f"loaded ens1 maps {len(maps)} from {ENSNPZ}", flush=True)
    else:
        print("ens1 maps missing; recomputing pc_b131072", flush=True)
        maps = recompute_pc_b131072(cache)
    results = {}
    from research_lab.lab import evaluate_single_view, brief
    for op in ("mean", "median", "trimmed", "second_min", "min", "geomean1p"):
        fused = fuse(maps, scenes, op)
        single = evaluate_single_view(cache, fused, f"six_{op}")
        results[op] = {"au_pro": single["au_pro_mean"], "changed": single["changed_light_au_pro"],
                       "tiny": single["tiny_pro_mean"]}
        print(f"{op:12s} [{brief(single)}] ({time.perf_counter()-t0:.0f}s)", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
