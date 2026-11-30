"""Champion post-processing on a configurable patch detector (context / fine / fusion).

Reuses the project's own `predict_map` / `predict_branches`, then applies the
*champion* recipe (dark-zscore + 5x5 + per-image-norm + half-res round-trip +
per-branch scaling + 3-bank + optional six-view) so backbones/branches are
compared honestly on identical tiling + evaluation.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from local_contrast.benchmark import summarise_by_light
from local_contrast.detail_branch import BranchFusion
from local_contrast.evaluation import ImageResult
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits, predict_map, read_image, training_batches, training_views

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
CACHE = ROOT / "research_lab" / "cache_ms"
TILE, BATCH = 256, 32
SEEDS = (42, 7, 99)
SMOOTH = 2.0


def make_detector(kind, device, seed, bank=4096, fine_bank=1024):
    if kind == "ms_resnet":
        from experiments.baselines.multiscale_detector import MultiScaleDetector
        return MultiScaleDetector(device, bank, fine_bank, seed)
    if kind == "ms_dinov3":
        from research_lab.dinov3_ms import DinoV3MultiScale
        return DinoV3MultiScale(device, bank, fine_bank, seed)
    if kind == "patch_resnet":
        from local_contrast.detector import PatchDetector
        return PatchDetector(device, bank, seed)
    raise ValueError(kind)


def _maps(det, kind, image, batch=BATCH):
    if kind == "patch_resnet":
        return {"context": predict_map(det, image, TILE, batch)}
    from experiments.baselines.multiscale_experiment import predict_branches
    return predict_branches(det, image, batch)  # {'context','fine'}


def cache_kind(kind, device, seeds=SEEDS, category="can"):
    training, validation, captures = load_splits(DATASET, category, 42)
    out_dir = CACHE / kind
    out_dir.mkdir(parents=True, exist_ok=True)

    val_images = [np.asarray(read_image(p), dtype=np.uint8) for p in validation]
    test_images = [np.asarray(read_image(c.image), dtype=np.uint8) for c in captures]
    test_masks = []
    for c in captures:
        if c.mask:
            with Image.open(c.mask) as t:
                test_masks.append(np.asarray(t) != 0)
        else:
            test_masks.append(None)
    meta = {"kind": kind,
            "captures": [{"image": c.image.name, "scene": c.scene, "lighting": c.lighting, "is_defective": c.mask is not None} for c in captures],
            "n_val": len(validation), "n_train": len(training)}
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez_compressed(out_dir / "val_images.npz", *val_images)
    np.savez_compressed(out_dir / "test_images.npz", *test_images)
    np.savez(out_dir / "test_masks.npz", **{f"m{i}": (m if m is not None else np.zeros((1, 1), bool)) for i, m in enumerate(test_masks)})
    (out_dir / "present.json").write_text(json.dumps([m is not None for m in test_masks]))

    for seed in seeds:
        print(f"[{kind} seed {seed}] fitting...", flush=True)
        det = make_detector(kind, device, seed)
        train_t = [np.asarray(read_image(p), dtype=np.uint8) for p in training]
        det.fit(training_batches((Image.fromarray(im) for im in train_t), TILE, BATCH))
        val_maps = [_maps(det, kind, Image.fromarray(im)) for im in val_images]
        test_maps = [_maps(det, kind, Image.fromarray(im)) for im in test_images]
        branches = list(val_maps[0].keys())
        for bn in branches:
            np.savez_compressed(out_dir / f"seed{seed}_val_{bn}.npz", **{f"v{i}": val_maps[i][bn].astype(np.float16) for i in range(len(val_maps))})
            np.savez_compressed(out_dir / f"seed{seed}_test_{bn}.npz", **{f"t{i}": test_maps[i][bn].astype(np.float16) for i in range(len(test_maps))})
        print(f"[{kind} seed {seed}] cached branches={branches}", flush=True)
    return out_dir


def _load(path, prefix, n):
    with np.load(path) as z:
        return [np.asarray(z[f"{prefix}{i}"], dtype=np.float32) for i in range(n)]


def evaluate(kind, device=None, variant="fusion", detail=0.5, pct=99.9, scale=1.5, smooth=SMOOTH,
             six_view=True, seeds=SEEDS, dark_eps=1.0, dark_radius=25, polarity="dark",
             post_filter=5, ensemble="mean", fuse_alpha=0.5, name=None):
    out_dir = CACHE / kind
    meta = json.loads((out_dir / "meta.json").read_text())
    captures = meta["captures"]; n = len(captures); n_val = meta["n_val"]
    val_images = [np.asarray(a, dtype=np.float32) for a in np.load(out_dir / "val_images.npz").values()]
    test_images = [np.asarray(a, dtype=np.float32) for a in np.load(out_dir / "test_images.npz").values()]
    present = json.loads((out_dir / "present.json").read_text())
    mk = np.load(out_dir / "test_masks.npz")
    test_masks = [np.asarray(mk[f"m{i}"], bool) if p else None for i, p in enumerate(present)]
    has_fine = (out_dir / f"seed{seeds[0]}_test_fine.npz").exists()

    per_seed = []
    for seed in seeds:
        val_c = _load(out_dir / f"seed{seed}_val_context.npz", "v", n_val)
        val_f = _load(out_dir / f"seed{seed}_val_fine.npz", "v", n_val) if has_fine else None
        test_c = _load(out_dir / f"seed{seed}_test_context.npz", "t", n)
        test_f = _load(out_dir / f"seed{seed}_test_fine.npz", "t", n) if has_fine else None
        s_c = max(1e-8, float(np.median([m.max() for m in val_c])))
        s_f = max(1e-8, float(np.median([m.max() for m in val_f]))) if has_fine else 1.0

        def deep(ctx, fin):
            c = gaussian_filter(ctx, smooth)
            if variant == "context" or not has_fine:
                return c
            f = gaussian_filter(fin, smooth)
            if variant == "fine":
                return f
            return fuse_alpha * (c / s_c) + (1.0 - fuse_alpha) * (f / s_f)

        val_deep = [deep(val_c[i], val_f[i] if has_fine else None) for i in range(n_val)]
        fusion = BranchFusion(radius=dark_radius, eps=dark_eps, mode="zscore").fit(val_deep, val_images)
        maps = []
        for i in range(n):
            d = deep(test_c[i], test_f[i] if has_fine else None)
            img = test_images[i]
            parts = fusion.components(d, img)
            branch = parts["dark"] if polarity == "dark" else parts["bright"] if polarity == "bright" else parts["dark"] + parts["bright"]
            fused = parts["deep"] + detail * branch
            maps.append(roundtrip_map(finalize_map(fused, post_filter, pct), scale).astype(np.float32))
        per_seed.append(maps)

    ns = len(seeds)
    if ensemble == "mean":
        maps = [sum(per_seed[k][i] for k in range(ns)) / ns for i in range(n)]
    else:
        stack = np.stack(per_seed, 0); maps = [np.median(stack[:, i], axis=0) for i in range(n)]
    if six_view:
        maps = _scene_mean(maps, captures)
    return _score(maps, captures, test_masks, present, name or f"{kind}:{variant}")


def _scene_mean(maps, captures):
    by_scene = defaultdict(list)
    for i, c in enumerate(captures):
        by_scene[c["scene"]].append(i)
    out = [None] * len(maps)
    for scene, idxs in by_scene.items():
        mean = sum(maps[i] for i in idxs) / len(idxs)
        for i in idxs:
            out[i] = mean
    return out


def _score(maps, captures, test_masks, present, name):
    by_light = defaultdict(list)
    for i, c in enumerate(captures):
        m = maps[i]
        by_light[c["lighting"]].append(ImageResult(c["image"], c["scene"], c["lighting"], present[i], float(m.max()), m, test_masks[i]))
    s = summarise_by_light(by_light)
    changed = [s["per_light"][l]["au_pro_05"] for l in s["per_light"] if l != "regular"]
    s["changed_light_au_pro"] = float(np.mean(changed)); s["name"] = name
    return s
