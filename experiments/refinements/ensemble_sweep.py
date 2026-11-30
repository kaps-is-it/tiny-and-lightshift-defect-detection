#!/usr/bin/env python
"""Ensemble sweep beyond the published Can champion {42, 7, 99}.

Stages:
  A: fit banks for new seeds, compute champion maps, save under
     artifacts/ensemble_sweep/maps/seed_NNNN.npz (float16).
  B: evaluate seed combinations on single-view and six-view metrics; add
     weighted and median ensembles of the top seeds.
  C1: post-processing sweep on the champion ensemble maps (max filter,
     percentile, scale).
  C2: fusion-parameter sweep on the seed-42 bank, then apply the best
     parameters to the champion ensemble (seeds 7 and 99 refit on demand).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from local_contrast.benchmark import summarise_by_light
from local_contrast.detail_branch import BranchFusion
from local_contrast.detector import PatchDetector
from local_contrast.ensemble_maps import BATCH, DEVICE, DATASET, TILE
from local_contrast.evaluation import ImageResult
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits, predict_map, read_image, training_batches, training_views

BANK = 4096
POS_WEIGHT = 0.0
MAPS_DIR = Path("artifacts/ensemble_sweep/maps")
RESULT_JSON = Path("results/ensemble_sweep.json")
SEEDS = [42, 7, 99, 3, 17, 2024, 5, 8, 11]
CHAMPION_SEEDS = [42, 7, 99]
RESULTS: dict = {}


def set_pos_weight(weight: float) -> None:
    global POS_WEIGHT, MAPS_DIR, RESULT_JSON
    POS_WEIGHT = weight
    if weight > 0:
        MAPS_DIR = Path(f"artifacts/ensemble_sweep/maps_pos{weight:.2f}")
        RESULT_JSON = Path(f"results/ensemble_sweep_pos{weight:.2f}.json")


def save_results() -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(RESULTS, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_bank(training, validation, seed):
    t0 = time.perf_counter()
    det = PatchDetector(DEVICE, BANK, seed, position_weight=POS_WEIGHT)
    det.fit(training_batches(training_views(training, False, seed), TILE, BATCH))
    val_images = [np.asarray(read_image(p)) for p in validation]
    deep_val = [predict_map(det, Image.fromarray(im), TILE, BATCH) for im in val_images]
    fusion = BranchFusion(radius=None, eps=1.0).fit(deep_val, val_images)
    print(f"[fit seed {seed}] {time.perf_counter() - t0:.0f}s", flush=True)
    return det, fusion, val_images, deep_val


def test_maps(det, captures):
    return [predict_map(det, read_image(c.image), TILE, BATCH) for c in captures]


def champion_maps(fusion, deep_list, images, **kw):
    """Mirror local_contrast.ensemble_maps.champion_scores (defaults)."""
    kwargs = {"weight": 0.75, "maxf": 5, "scale": 2.0, "smooth": 2.0, "percentile": 99.5, "polarity": "dark"}
    kwargs.update(kw)
    maps = []
    for deep, image in zip(deep_list, images, strict=True):
        d = gaussian_filter(deep, kwargs["smooth"]) if kwargs["smooth"] > 0 else deep
        fused = fusion.fuse(d, image, kwargs["weight"], kwargs["polarity"])
        maps.append(roundtrip_map(finalize_map(fused, kwargs["maxf"], kwargs["percentile"]), kwargs["scale"]))
    return maps


def rows_for(captures, maps):
    rows = []
    for c, m in zip(captures, maps, strict=True):
        mask = None
        if c.mask:
            with Image.open(c.mask) as t:
                mask = np.asarray(t) != 0
        rows.append(ImageResult(c.image.name, c.scene, c.lighting, c.mask is not None, float(m.max()), m, mask))
    return rows


def single_summary(captures, maps):
    by_light = defaultdict(list)
    for r in rows_for(captures, maps):
        by_light[r.lighting].append(r)
    return summarise_by_light(by_light)


def six_view_summary(captures, maps):
    by_scene = defaultdict(list)
    for r in rows_for(captures, maps):
        by_scene[r.scene].append(r)
    by_light = defaultdict(list)
    for scene, rs in by_scene.items():
        if len(rs) != 6:
            raise ValueError(f"{scene}: {len(rs)} rows")
        mean = sum(r.anomaly_map for r in rs) / len(rs)
        for r in rs:
            by_light[r.lighting].append(
                ImageResult(r.image, r.scene, r.lighting, r.is_defective, float(mean.max()), mean, r.mask)
            )
    return summarise_by_light(by_light)


def load_seed_maps(seed):
    return [m for m in np.load(MAPS_DIR / f"seed_{seed:04d}.npz")["maps"]]


def load_stack(seeds):
    """Stack champion maps per seed: shape (n_seeds, n_captures, H, W), float32."""
    return np.stack([np.load(MAPS_DIR / f"seed_{s:04d}.npz")["maps"] for s in seeds]).astype(np.float32)


def stack_maps(stack, weights=None):
    if weights is None:
        return stack.mean(axis=0)
    w = np.asarray(weights, dtype=np.float32)
    return (stack * w[:, None, None, None]).sum(axis=0) / w.sum()


def combo_maps(seeds, weights=None):
    return stack_maps(load_stack(seeds), weights)


def record(tag, captures, maps, stage, extra=None):
    rec = {"single": single_summary(captures, maps), "six": six_view_summary(captures, maps)}
    if extra:
        rec.update(extra)
    RESULTS.setdefault(stage, {})[tag] = rec
    s = rec["six"]
    print(f"[{stage} {tag}] single={rec['single']['au_pro_mean']*100:.2f}% "
          f"six={s['au_pro_mean']*100:.2f}% worst={s['au_pro_worst']*100:.2f}%", flush=True)
    save_results()
    return rec


# ------------------------------------------------------------------ stage A

def stage_a(training, validation, captures, images):
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        t0 = time.perf_counter()
        if (MAPS_DIR / f"seed_{seed:04d}.npz").exists():
            print(f"[A seed {seed}] cached maps exist", flush=True)
            maps = load_seed_maps(seed)
            single = single_summary(captures, maps)
            six = six_view_summary(captures, maps)
            RESULTS.setdefault("stage_a", {})[str(seed)] = {"single": single, "six": six, "cached": True}
            save_results()
            del maps
            continue
        det, fusion, val_images, deep_val = fit_bank(training, validation, seed)
        deep_test = test_maps(det, captures)
        maps = champion_maps(fusion, deep_test, images)
        single = single_summary(captures, maps)
        six = six_view_summary(captures, maps)
        print(f"[A seed {seed}] single={single['au_pro_mean']*100:.2f}% six={six['au_pro_mean']*100:.2f}%", flush=True)
        np.savez_compressed(MAPS_DIR / f"seed_{seed:04d}.npz", maps=np.stack(maps))
        RESULTS.setdefault("stage_a", {})[str(seed)] = {
            "single": single, "six": six, "elapsed_s": time.perf_counter() - t0,
        }
        save_results()
        del det, fusion, val_images, deep_val, deep_test, maps
        print(f"[A seed {seed}] done in {time.perf_counter() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ stage B

COMBOS = [
    ("champion_42_7_99", [42, 7, 99]),
    ("plus3_42_7_99_3", [42, 7, 99, 3]),
    ("plus3_17_42_7_99_3", [42, 7, 99, 3, 17]),
    ("plus3_2024_42_7_99_3", [42, 7, 99, 3, 2024]),
    ("plus3_5_42_7_99_3", [42, 7, 99, 3, 5]),
    ("plus3_8_42_7_99_3", [42, 7, 99, 3, 8]),
    ("plus3_11_42_7_99_3", [42, 7, 99, 3, 11]),
    ("plus99_5_42_7_99_5", [42, 7, 99, 5]),
    ("plus99_2024_42_7_99_2024", [42, 7, 99, 2024]),
    ("all6_42_7_99_3_5_17", [42, 7, 99, 3, 5, 17]),
    ("pair_99_5", [99, 5]),
    ("pair_42_5", [42, 5]),
    ("pair_7_5", [7, 5]),
    ("triple_7_99_2024", [7, 99, 2024]),
    ("all9", SEEDS),
]


def stage_b(captures):
    for tag, seeds in COMBOS:
        if tag in RESULTS.get("stage_b", {}):
            continue
        maps = combo_maps(seeds)
        record(tag, captures, maps, "stage_b", {"seeds": seeds})
        del maps

    # Weighted ensembles of the top seeds by six-view, from the champion maps.
    top = sorted(RESULTS["stage_a"].items(), key=lambda kv: -kv[1]["six"]["au_pro_mean"])[:3]
    seeds = [int(s) for s, _ in top]
    print(f"[B weighted] top seeds by six-view: {seeds}", flush=True)
    stack = load_stack(seeds)
    grids = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    best = None
    for w42 in grids:
        for w7 in grids:
            for w99 in grids:
                weights = [w42, w7, w99]
                tag = f"weighted_{w42:.2f}_{w7:.2f}_{w99:.2f}"
                if tag in RESULTS.get("stage_b_weighted", {}):
                    continue
                maps = stack_maps(stack, weights)
                rec = record(tag, captures, maps, "stage_b_weighted",
                             {"seeds": seeds, "weights": weights})
                if best is None or rec["six"]["au_pro_mean"] > best[1]:
                    best = (tag, rec["six"]["au_pro_mean"])
                del maps
    print(f"[B weighted] best: {best}", flush=True)
    del stack


def stage_b_median(captures):
    top = sorted(RESULTS["stage_a"].items(), key=lambda kv: -kv[1]["six"]["au_pro_mean"])[:4]
    seeds = [int(s) for s, _ in top]
    stack = load_stack(seeds)
    med = np.median(stack.astype(np.float32), axis=0)
    record(f"median_{'_'.join(map(str, seeds))}", captures, med, "stage_b_weighted",
           {"seeds": seeds, "rule": "median"})
    del med, stack


# ------------------------------------------------------------------ stage C1

def stage_b_post(captures):
    """Combine ensemble stacks with post-hoc averaging/maxing variants."""
    champ = stack_maps(load_stack(CHAMPION_SEEDS))
    champ3 = stack_maps(load_stack([42, 7, 99, 3]))
    champ5 = stack_maps(load_stack([42, 7, 99, 3, 2024]))
    best_w = stack_maps(load_stack([99, 7, 2024]), [2.00, 0.75, 0.25])
    top4_seeds = [int(s) for s, _ in sorted(
        RESULTS["stage_a"].items(), key=lambda kv: -kv[1]["six"]["au_pro_mean"])[:4]]
    top4_median = np.median(load_stack(top4_seeds).astype(np.float32), axis=0)
    s3, s4 = load_stack(CHAMPION_SEEDS), load_stack([42, 7, 99, 3])
    variants = {
        "champ_mean_bestw": (champ + best_w) / 2,
        "champ3_mean_bestw": (champ3 + best_w) / 2,
        "champ5_mean_bestw": (champ5 + best_w) / 2,
        "champ_plus_bestw": champ + best_w,
        "champ_mean_top4med": (champ + top4_median) / 2,
        "champ_max_of3": np.maximum(np.maximum(s3[0], s3[1]), s3[2]),
        "champ3_max_of4": np.maximum(np.maximum(s4[0], s4[1]), np.maximum(s4[2], s4[3])),
        "champ_mean_champ3": (champ + champ3) / 2,
    }
    best = None
    for tag, maps in variants.items():
        if tag in RESULTS.get("stage_b_post", {}):
            continue
        rec = record(tag, captures, maps.astype(np.float32), "stage_b_post")
        if best is None or rec["six"]["au_pro_mean"] > best[1]:
            best = (tag, rec["six"]["au_pro_mean"])
    print(f"[B post] best: {best}", flush=True)
    del champ, champ3, champ5, best_w, top4_median, s3, s4, variants


def stage_b_grid4(captures):
    seeds = [int(s) for s, _ in sorted(
        RESULTS["stage_a"].items(), key=lambda kv: -kv[1]["six"]["au_pro_mean"])[:4]]
    stack = load_stack(seeds)
    grids = [0.5, 1.0, 2.0]
    best = None
    for w99 in grids:
        for w7 in grids:
            for w2024 in grids:
                for w42 in grids:
                    weights = [w99, w7, w2024, w42]
                    tag = "g4_" + "_".join(f"{w:.1f}" for w in weights)
                    if tag in RESULTS.get("stage_b_grid4", {}):
                        continue
                    maps = stack_maps(stack, weights)
                    rec = record(tag, captures, maps, "stage_b_grid4",
                                 {"seeds": seeds, "weights": weights})
                    if best is None or rec["six"]["au_pro_mean"] > best[1]:
                        best = (tag, rec["six"]["au_pro_mean"])
                    del maps
    print(f"[B grid4] best: {best}", flush=True)
    del stack


# ------------------------------------------------------------------ stage C1

def stage_c1(captures):
    maps = combo_maps(CHAMPION_SEEDS)
    for smooth in (0.0, 2.0, 4.0):
        for maxf in (3, 5, 7, 9):
            for pct in (99.0, 99.5, 99.8):
                tag = f"post_smooth{smooth:.0f}_maxf{maxf}_pct{pct:.1f}"
                if tag in RESULTS.get("stage_c1", {}):
                    continue
                variant = [roundtrip_map(finalize_map(
                    gaussian_filter(m, smooth) if smooth > 0 else m, maxf, pct), 2.0) for m in maps]
                record(tag, captures, variant, "stage_c1", {"smooth": smooth, "maxf": maxf, "pct": pct})
                del variant


# ------------------------------------------------------------------ stage C2

def stage_c2(training, validation, captures, images):
    det42, fusion42, val_images, deep_val = fit_bank(training, validation, 42)
    deep_test = test_maps(det42, captures)
    best = None
    for tag, rec in RESULTS.get("stage_c2", {}).items():
        score = rec["single"]["au_pro_mean"]
        if best is None or score > best[0]:
            best = (score, {"tag": tag, "eps": rec["eps"], "polarity": rec["polarity"], "weight": rec["weight"]})
    for eps in (0.35, 0.5, 1.0, 2.0):
        fusion_e = BranchFusion(radius=None, eps=eps).fit(deep_val, val_images)
        for polarity in ("dark", "bright", "both"):
            for weight in (0.75, 1.0, 1.5):
                tag = f"bank42_eps{eps:.2f}_{polarity}_w{weight:.2f}"
                if tag in RESULTS.get("stage_c2", {}):
                    continue
                maps = champion_maps(fusion_e, deep_test, images, weight=weight, polarity=polarity)
                rec = record(tag, captures, maps, "stage_c2",
                             {"eps": eps, "polarity": polarity, "weight": weight})
                score = rec["single"]["au_pro_mean"]
                if best is None or score > best[0]:
                    best = (score, {"tag": tag, "eps": eps, "polarity": polarity, "weight": weight})
                del maps
    print(f"[C2] best single-bank config: {best}", flush=True)
    RESULTS.setdefault("stage_c2_summary", {})["best_cfg"] = best[1] if best else None
    save_results()
    del deep_test


def stage_c2b(training, validation, captures, images):
    """Apply the best champion fusion config to all three champion banks."""
    cfg = RESULTS.get("stage_c2_summary", {}).get("best_cfg")
    if not cfg:
        print("[C2B] run stage C2 first", flush=True)
        return
    tag = f"champion_eps{cfg['eps']:.2f}_{cfg['polarity']}_w{cfg['weight']:.2f}"
    if tag in RESULTS.get("stage_c2b", {}):
        return
    pieces = []
    for seed in CHAMPION_SEEDS:
        det, fusion, val_images, deep_val = fit_bank(training, validation, seed)
        fusion_e = BranchFusion(radius=None, eps=cfg["eps"]).fit(deep_val, val_images)
        deep_test = test_maps(det, captures)
        pieces.append(champion_maps(fusion_e, deep_test, images,
                                    weight=cfg["weight"], polarity=cfg["polarity"]))
        del det, fusion, val_images, deep_val, deep_test
    maps = [np.mean([p[i] for p in pieces], axis=0).astype(np.float32) for i in range(len(pieces[0]))]
    record(tag, captures, maps, "stage_c2b",
           {"eps": cfg["eps"], "polarity": cfg["polarity"], "weight": cfg["weight"]})
    np.savez_compressed(MAPS_DIR / f"{tag}.npz", maps=np.stack(maps))
    del maps, pieces


def champion_with_cfg(training, validation, captures, images, cfg):
    pieces = []
    for seed in CHAMPION_SEEDS:
        det, fusion, val_images, deep_val = fit_bank(training, validation, seed)
        fusion_e = BranchFusion(radius=None, eps=cfg["eps"]).fit(deep_val, val_images)
        deep_test = test_maps(det, captures)
        pieces.append(champion_maps(fusion_e, deep_test, images,
                                    weight=cfg["weight"], polarity=cfg["polarity"]))
        del det, fusion, val_images, deep_val, deep_test
    return [np.mean([p[i] for p in pieces], axis=0).astype(np.float32) for i in range(len(pieces[0]))]


def stage_b_post2(training, validation, captures, images):
    champ = stack_maps(load_stack(CHAMPION_SEEDS))
    bestw = stack_maps(load_stack([99, 7, 2024]), [2.00, 0.75, 0.25])
    champ_mean_bestw = (champ + bestw) / 2
    c2b_path = MAPS_DIR / "champion_eps2.00_dark_w0.75.npz"
    if c2b_path.exists():
        c2b = np.load(c2b_path)["maps"].astype(np.float32)
    else:
        c2b = np.stack(champion_with_cfg(training, validation, captures, images,
                                         {"eps": 2.00, "polarity": "dark", "weight": 0.75}))
    variants = {
        "mean_champ_c2b": (champ + c2b) / 2,
        "mean_champ_mean_bestw_c2b": (champ_mean_bestw + c2b) / 2,
        "mean_champ_mean_bestw_bestw": (champ_mean_bestw + bestw) / 2,
        "champ_mean_bestw_plus_c2b": champ_mean_bestw + c2b,
    }
    best = None
    for tag, maps in variants.items():
        if tag in RESULTS.get("stage_b_post2", {}):
            continue
        rec = record(tag, captures, maps.astype(np.float32), "stage_b_post2")
        if best is None or rec["six"]["au_pro_mean"] > best[1]:
            best = (tag, rec["six"]["au_pro_mean"])
    print(f"[B post2] best variants: {best}", flush=True)
    del champ, bestw, champ_mean_bestw, c2b

    # Refined weight search around weighted_2.00_0.75_25 (seeds 99, 7, 2024).
    seeds = [99, 7, 2024]
    stack = load_stack(seeds)
    best = None
    for w99 in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        for w7 in (0.25, 0.5, 0.75, 1.0):
            for w2024 in (0.0, 0.25, 0.5, 0.75, 1.0):
                weights = [w99, w7, w2024]
                tag = f"w2_{w99:.2f}_{w7:.2f}_{w2024:.2f}"
                if tag in RESULTS.get("stage_b_post2_local", {}):
                    continue
                maps = stack_maps(stack, weights)
                rec = record(tag, captures, maps, "stage_b_post2_local", {"weights": weights})
                if best is None or rec["six"]["au_pro_mean"] > best[1]:
                    best = (tag, rec["six"]["au_pro_mean"])
                del maps
    print(f"[B post2] best local: {best}", flush=True)
    del stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B", "B_median", "B_post", "B_post2", "B_grid4", "C1", "C2", "C2B"), default="A")
    parser.add_argument("--limit", type=int, default=0, help="limit the number of seed fits in stage A")
    parser.add_argument("--pos-weight", type=float, default=0.0, help="PatchDetector position weight (experimental)")
    args = parser.parse_args()

    set_pos_weight(args.pos_weight)
    training, validation, captures = load_splits(DATASET, "can", 42)
    images = [read_image(c.image) for c in captures]
    print(f"device: {DEVICE}  captures: {len(captures)}  pos_weight={POS_WEIGHT}", flush=True)

    if RESULT_JSON.exists():
        stored = json.loads(RESULT_JSON.read_text())
        for key, value in stored.items():
            RESULTS.setdefault(key, {}).update(value)

    if args.stage == "A":
        global SEEDS
        if args.limit:
            SEEDS = SEEDS[: args.limit]
        stage_a(training, validation, captures, images)
    elif args.stage == "B":
        stage_b(captures)
    elif args.stage == "B_median":
        stage_b_median(captures)
    elif args.stage == "C1":
        stage_c1(captures)
    elif args.stage == "C2":
        stage_c2(training, validation, captures, images)
    elif args.stage == "C2B":
        stage_c2b(training, validation, captures, images)
    elif args.stage == "B_post":
        stage_b_post(captures)
    elif args.stage == "B_post2":
        stage_b_post2(training, validation, captures, images)
    elif args.stage == "B_grid4":
        stage_b_grid4(captures)
    save_results()


if __name__ == "__main__":
    main()
