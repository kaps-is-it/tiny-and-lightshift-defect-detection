"""Fast ablation battery on cached champion raw maps (no GPU re-inference).

Precomputes per-seed, per-image standardized components once (deep, dark,
bright, gradient), then evaluates fusion / post-processing / ensemble /
spatial-normalization variants cheaply. Scored with local_contrast.benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from local_contrast.detail_branch import BranchFusion, luminance
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.spatial_scoring import SpatialScorer

from research_lab.lab import (
    CHAMP_POLARITY, CHAMP_SMOOTH, CHAMP_WEIGHT, ENSEMBLE_SEEDS,
    POST_FILTER, POST_PERCENTILE, ROUNDTRIP_SCALE, brief,
    evaluate_single_view, load_cache, rebuild_fusion,
)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def grad_map(img_f32):
    lum = luminance(img_f32)
    gx = np.zeros_like(lum); gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1, :] = lum[2:] - lum[:-2]
    mag = np.hypot(gx, gy)
    c = float(np.median(mag)); s = max(float(np.percentile(mag, 99) - np.percentile(mag, 50)), 1e-6)
    return (mag - c) / s


def precompute(cache, seeds=ENSEMBLE_SEEDS, kind="test", smooth=CHAMP_SMOOTH):
    n = len(cache["meta"]["captures"]) if kind == "test" else len(cache["meta"]["validation"])
    per_seed = []
    for seed in seeds:
        fusion = rebuild_fusion(cache["seeds"][seed]["fusion_state"])
        rows = []
        for i in range(n):
            raw = cache["seeds"][seed][f"{kind}_maps"][i].astype(np.float32)
            img = cache["test_images"][i] if kind == "test" else cache["val_images"][i]
            img = img.astype(np.float32)
            d = ndimage.gaussian_filter(raw, smooth) if smooth > 0 else raw
            parts = fusion.components(d, img)
            rows.append({
                "deep": parts["deep"].astype(np.float32),
                "dark": parts["dark"].astype(np.float32),
                "bright": parts["bright"].astype(np.float32),
                "grad": grad_map(img).astype(np.float32),
                "deep_mean": ndimage.uniform_filter(parts["deep"], size=9, mode="reflect").astype(np.float32),
            })
        per_seed.append(rows)
    return per_seed


def combine(row, weight=CHAMP_WEIGHT, polarity=CHAMP_POLARITY, extra=None, deep_scale=1.0):
    branch = (row["dark"] if polarity == "dark" else
              row["bright"] if polarity == "bright" else
              (row["dark"] + row["bright"]) if polarity == "both" else 0.0)
    out = deep_scale * row["deep"] + weight * branch
    if extra:
        for name, w in extra.items():
            key = {"bright": "bright", "dark_extra": "dark", "grad": "grad", "deep_mean": "deep_mean"}[name]
            out = out + w * row[key]
    return out


def finalize(fused, post_filter=POST_FILTER, percentile=POST_PERCENTILE, scale=ROUNDTRIP_SCALE, extra_final=None):
    m = finalize_map(fused, post_filter, percentile)
    if extra_final:
        m = extra_final(m)
    return roundtrip_map(m, scale)


def per_seed_final(per_seed, n, combine_kw=None, final_kw=None):
    combine_kw = combine_kw or {}
    final_kw = final_kw or {}
    out = []
    for seed_rows in per_seed:
        out.append([finalize(combine(seed_rows[i], **combine_kw), **final_kw) for i in range(n)])
    return out


def ensemble(per_seed_final_maps, mode="mean"):
    n = len(per_seed_final_maps[0]); s = len(per_seed_final_maps)
    if mode == "mean":
        return [sum(per_seed_final_maps[k][i] for k in range(s)) / s for i in range(n)]
    stack = np.stack(per_seed_final_maps, axis=0)  # seeds x n x H x W
    if mode == "median":
        return [np.median(stack[:, i], axis=0) for i in range(n)]
    if mode == "max":
        return [stack[:, i].max(axis=0) for i in range(n)]
    if mode == "trimmed":
        stack.sort(axis=0)
        trimmed = stack[1:-1] if s >= 3 else stack
        return [trimmed[:, i].mean(axis=0) for i in range(n)]
    raise ValueError(mode)


def main():
    cache = load_cache()
    n = len(cache["meta"]["captures"])
    print(f"loaded cache: {n} captures, seeds={list(cache['seeds'])}", flush=True)
    per_seed = precompute(cache)
    base_final = per_seed_final(per_seed, n)
    results = {}

    def score(name, maps, six_view=True):
        s1 = evaluate_single_view(cache, maps, name)
        results.setdefault(name, {})["single"] = s1
        line = f"{name:40s} single[{brief(s1)}]"
        if six_view:
            s6 = evaluate_single_view(cache, maps, name + "+sixview", six_view=True)
            results[name]["six_view"] = s6
            line += f"\n{'':40s} sixview[{brief(s6)}]"
        print(line, flush=True)
        (OUT / "experiments_cached.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        return s1

    # ---- baseline
    score("champion_3bank", ensemble(base_final))

    # ---- post-processing sweeps (fusion fixed)
    for pf in (0, 3, 5, 7, 9, 11, 15):
        score(f"post_filter={pf}", ensemble(per_seed_final(per_seed, n, final_kw={"post_filter": pf})), six_view=False)
    for pct in (90.0, 95.0, 98.0, 99.0, 99.5, 99.9, 100.0):
        score(f"percentile={pct}", ensemble(per_seed_final(per_seed, n, final_kw={"percentile": pct})), six_view=False)
    for sc in (1.0, 1.5, 2.0, 3.0, 4.0):
        score(f"roundtrip_scale={sc}", ensemble(per_seed_final(per_seed, n, final_kw={"scale": sc})), six_view=False)

    def out_local_contrast(m, radius=65, positive_only=True):
        bg = ndimage.uniform_filter(m, size=radius, mode="reflect")
        r = m - bg
        return np.maximum(r, 0) if positive_only else r
    for rad in (33, 65, 129):
        score(f"out_local_contrast_r{rad}",
              ensemble(per_seed_final(per_seed, n, final_kw={"extra_final": lambda m, r=rad: out_local_contrast(m, r)})),
              six_view=False)

    def remove_small(m, min_px=4, thresh_pct=50):
        binary = m > np.percentile(m, thresh_pct)
        lab, cnt = ndimage.label(binary, structure=np.ones((3, 3)))
        if cnt == 0:
            return m
        sizes = np.bincount(lab.ravel())[1:]
        remove = np.isin(lab, np.nonzero(sizes < min_px)[0] + 1)
        out = m.copy(); out[remove] = float(np.median(m))
        return out
    for k in (2, 4, 8):
        score(f"remove_specks_k{k}", ensemble(per_seed_final(per_seed, n, final_kw={"extra_final": lambda m, k=k: remove_small(m, k)})), six_view=False)

    # ---- fusion weight / polarity sweeps
    for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        score(f"weight={w}", ensemble(per_seed_final(per_seed, n, combine_kw={"weight": w})), six_view=False)
    score("polarity=bright", ensemble(per_seed_final(per_seed, n, combine_kw={"polarity": "bright"})), six_view=False)
    score("polarity=both", ensemble(per_seed_final(per_seed, n, combine_kw={"polarity": "both"})), six_view=False)
    score("deep+dark+bright", ensemble(per_seed_final(per_seed, n, combine_kw={"weight": 0.75, "extra": {"bright": 0.75}})), six_view=False)
    score("+grad", ensemble(per_seed_final(per_seed, n, combine_kw={"weight": 0.75, "extra": {"grad": 0.25}})), six_view=False)
    score("+deep_mean", ensemble(per_seed_final(per_seed, n, combine_kw={"weight": 0.75, "extra": {"deep_mean": 0.25}})), six_view=False)
    for ds in (0.5, 0.75, 1.25, 1.5):
        score(f"deep_scale={ds}", ensemble(per_seed_final(per_seed, n, combine_kw={"deep_scale": ds})), six_view=False)

    # ---- ensemble combination
    for mode in ("mean", "median", "max", "trimmed"):
        score(f"ensemble={mode}", ensemble(base_final, mode), six_view=False)

    # ---- spatial normalization
    n_val = len(cache["meta"]["validation"])
    per_seed_val = precompute(cache, kind="val")
    val_final = ensemble(per_seed_final(per_seed_val, n_val), "mean")
    scorer = SpatialScorer().fit(val_final)
    single = ensemble(base_final)
    spatial_maps = [scorer.transform(m) for m in single]
    s1 = evaluate_single_view(cache, spatial_maps, "spatial_normalized"); results["spatial_normalized"] = {"single": s1}
    print(f"{'spatial_normalized':40s} single[{brief(s1)}]", flush=True)

    def renorm(m):
        c = float(np.median(m)); s = max(float(np.percentile(m, 99.5) - c), 1e-6)
        return (m - c) / s
    s1 = evaluate_single_view(cache, [renorm(m) for m in spatial_maps], "spatial+renorm"); results["spatial+renorm"] = {"single": s1}
    print(f"{'spatial+renorm':40s} single[{brief(s1)}]", flush=True)
    s1 = evaluate_single_view(cache, [0.5 * a + 0.5 * b for a, b in zip(single, spatial_maps)], "spatial blend")
    results["spatial_blend"] = {"single": s1}; print(f"{'spatial_blend':40s} single[{brief(s1)}]", flush=True)

    (OUT / "experiments_cached.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved {OUT/'experiments_cached.json'}", flush=True)


if __name__ == "__main__":
    main()
