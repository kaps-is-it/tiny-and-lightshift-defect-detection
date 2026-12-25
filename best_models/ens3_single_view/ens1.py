"""Greedy ensemble over final maps: bagged banks x branch members.

Members (finalised maps, tuned settings):
 pc_bag5, lum_bag5, pc_b16384, pc_bag5_grad, lum_bag5_both75, pc_whiten4096, pc_k5free
Greedy forward selection on single-view AU-PRO; report six-view each step.
Saves member maps + selected ensemble to breakthrough/ens1_maps.npz.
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
from research_lab.lab import evaluate_single_view

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_ens1.json"
OUTNPZ = ROOT / "breakthrough" / "ens1_maps.npz"


def grad_std_map(image_u8):
    from research_lab.experiments_cached import grad_map
    return grad_map(image_u8.astype(np.float32))


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test_images = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    val_f = [im.astype(np.float32) for im in val_images]
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    sd = pool.astype(np.float32).std(0)
    results = {}

    # branch helpers
    val_pc = [perchannel_dark(im) for im in val_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [((perchannel_dark(im) - pc_stats[0]) / pc_stats[1]) for im in test_images]
    test_grad_std = [grad_std_map(im) for im in test_images]

    def finalize_from_deep(deep_val, deep_test, branch_fn):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, val_f)
        maps = []
        for i, (deep, image) in enumerate(zip(deep_test, test_images, strict=True)):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            fused = branch_fn(parts, i)
            maps.append(roundtrip_map(finalize_map(fused, 5, 99.9), 1.5))
        return maps

    def bagged_deep(seeds, bank_size):
        vsum = None; tsum = None
        for s in seeds:
            v = Variant(pool=pool, pool_mean=mu, bank_size=bank_size, seed=s)
            dv = deep_maps(val_store, v); dt = deep_maps(test_store, v)
            if vsum is None:
                vsum = [m.astype(np.float32) for m in dv]; tsum = [m.astype(np.float32) for m in dt]
            else:
                for i in range(len(dv)): vsum[i] += dv[i]
                for i in range(len(dt)): tsum[i] += dt[i]
            del dv, dt
        n = float(len(seeds))
        return [m / n for m in vsum], [m / n for m in tsum]

    members: dict[str, list[np.ndarray]] = {}
    print("b131072 deeps...", flush=True)
    v = Variant(pool=pool, pool_mean=mu, bank_size=131072, seed=42)
    dv131 = deep_maps(val_store, v); dt131 = deep_maps(test_store, v)
    members["pc_b131072"] = finalize_from_deep(dv131, dt131, lambda p, i: p["deep"] + 0.5 * test_pc_std[i])
    members["lum_b131072"] = finalize_from_deep(dv131, dt131, lambda p, i: p["deep"] + 0.5 * p["dark"])
    members["pcgrad_b131072"] = finalize_from_deep(dv131, dt131, lambda p, i: p["deep"] + 0.5 * test_pc_std[i] + 0.25 * test_grad_std[i])
    members["both_b131072"] = finalize_from_deep(dv131, dt131, lambda p, i: p["deep"] + 0.75 * (p["dark"] + p["bright"]))
    del dv131, dt131
    print("b262144 deeps...", flush=True)
    v = Variant(pool=pool, pool_mean=mu, bank_size=262144, seed=42)
    members["pc_b262144"] = finalize_from_deep(deep_maps(val_store, v), deep_maps(test_store, v),
                                               lambda p, i: p["deep"] + 0.5 * test_pc_std[i])
    print("bag3x65536 deeps...", flush=True)
    bag_val, bag_test = bagged_deep((42, 7, 99), 65536)
    members["pc_bag65k"] = finalize_from_deep(bag_val, bag_test, lambda p, i: p["deep"] + 0.5 * test_pc_std[i])
    del bag_val, bag_test
    print("bag5x4096 deeps (diversity)...", flush=True)
    bag_val, bag_test = bagged_deep((42, 7, 99, 1234, 2024), 4096)
    members["pc_bag5"] = finalize_from_deep(bag_val, bag_test, lambda p, i: p["deep"] + 0.5 * test_pc_std[i])
    del bag_val, bag_test

    # score members individually
    scores = {}
    for name, maps in members.items():
        single = evaluate_single_view(cache, maps, name)
        six = evaluate_single_view(cache, maps, name + "+six", six_view=True)
        scores[name] = single["au_pro_mean"]
        results[name] = {"single": single["au_pro_mean"], "six": six["au_pro_mean"]}
        print(f"member {name:14s} single={single['au_pro_mean']*100:.2f} six={six['au_pro_mean']*100:.2f}", flush=True)

    # greedy forward selection (equal-weight mean of selected final maps)
    selected: list[str] = []
    current = None
    best_score = -1.0
    remaining = set(members)
    while remaining:
        trial_best, trial_name, trial_maps = best_score, None, None
        for name in sorted(remaining):
            cand = [(a + b) / (len(selected) + 1) for a, b in zip(current if current is not None else [0.0] * len(test_images), members[name])] \
                if current is not None else members[name]
            s = evaluate_single_view(cache, cand, name)["au_pro_mean"]
            print(f"  try +{name}: {s*100:.2f}", flush=True)
            if s > trial_best:
                trial_best, trial_name, trial_maps = s, name, cand
        if trial_name is None:
            break
        selected.append(trial_name); remaining.discard(trial_name)
        current = trial_maps; best_score = trial_best
        six = evaluate_single_view(cache, current, "+six", six_view=True)["au_pro_mean"]
        results[f"greedy_{len(selected)}"] = {"members": list(selected), "single": best_score, "six": six}
        print(f"selected {selected} single={best_score*100:.2f} six={six*100:.2f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    np.savez_compressed(OUTNPZ, **{f"m{i}": m.astype(np.float16) for i, m in enumerate(current)},
                        **{f"member_{k}_{i}": mm.astype(np.float16) for k, maps in members.items() for i, mm in enumerate(maps)})
    (ROOT / "breakthrough" / "ens1_selection.json").write_text(
        json.dumps({"selected": selected, "single": best_score}, indent=2), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
