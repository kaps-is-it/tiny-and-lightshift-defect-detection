"""Compact SubspaceAD on my native-256 tiling + champion post + my evaluator.

Reference: "SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace
Modeling" (arXiv:2602.23013) and "LocalSubspaceAD" (2611.32424). Frozen
backbone patch features -> PCA normal subspace -> reconstruction residual,
then champion post-processing + project evaluator. Compared against PatchCore-NN.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from local_contrast.benchmark import summarise_by_light
from local_contrast.detail_branch import BranchFusion
from local_contrast.evaluation import ImageResult
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits, read_image

from experiments.baselines.multiscale_experiment import native_tiles, stitch_weights
from local_contrast.run_experiment import normalize, restore_map

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "research_lab" / "results"
TILE, BATCH = 256, 32
SMOOTH = 2.0

# champion knobs (my measured best)
DETAIL = 0.5; PCT = 99.9; SCALE = 1.5; POST_FILTER = 5; POLARITY = "dark"


def make_backbone(device, kind="resnet18"):
    if kind == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18
        m = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval(); m.requires_grad_(False)
        return m, "resnet18"
    from timm import create_model
    m = create_model(kind, pretrained=True, num_classes=0).to(device).eval(); m.requires_grad_(False)
    return m, kind


@torch.inference_mode()
def context_features(model, batch, kind, device):
    b = batch.to(device, memory_format=torch.channels_last)
    if kind == "resnet18":
        stem = model.maxpool(model.relu(model.bn1(model.conv1(b))))
        l2 = model.layer2(model.layer1(stem)); l3 = model.layer3(l2)
        cf = torch.nn.functional.avg_pool2d(l2, 3, 1, 1)
        cc = torch.nn.functional.avg_pool2d(l3, 3, 1, 1)
        cc = torch.nn.functional.interpolate(cc, size=cf.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((cf, cc), dim=1).permute(0, 2, 3, 1)
    # timm convnext dino
    stem = model.stem(b); fine = model.stages[0](stem); s1 = model.stages[1](fine); s2 = model.stages[2](s1)
    cf = torch.nn.functional.avg_pool2d(s1, 3, 1, 1)
    cc = torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(s2, 3, 1, 1), size=cf.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((cf, cc), dim=1).permute(0, 2, 3, 1)


def score_tiled_subspace(model, kind, image, device, subspace, batch=BATCH):
    """Score per-patch residual per tile, stitch to native, sigma=2."""
    window, weights = stitch_weights(image.width, image.height)
    merged = np.zeros((image.height, image.width), dtype=np.float32)
    crops = list(native_tiles(image))
    mean, comps, scale = subspace  # mean(C), comps(C x r), scale(C,) residual scale
    for start in range(0, len(crops), batch):
        items = crops[start:start + batch]
        pixels = normalize([p for p, _, _ in items])
        feats = context_features(model, pixels, kind, device)  # N x h x w x C
        n, h, w, c = feats.shape
        x = feats.reshape(-1, c).float()
        xc = (x - mean) / scale
        proj = (xc @ comps) @ comps.T
        resid = ((xc - proj) ** 2).sum(dim=1).sqrt()
        grid = resid.reshape(n, h, w).cpu().numpy()
        for idx, (_, frame, (x0, y0, x1, y1)) in enumerate(items):
            wdt, hgt = x1 - x0, y1 - y0
            merged[y0:y1, x0:x1] += window[:hgt, :wdt] * restore_map(grid[idx], frame, (wdt, hgt))
    merged /= weights
    merged = gaussian_filter(merged, sigma=SMOOTH)
    return merged.astype(np.float32)


def fit_subspace(model, kind, training, device, *, sample_per_image=64, max_total=60000, tau=0.99, seed=42, position_debias=False, aug_rotations=0):
    rng = np.random.default_rng(seed)
    feats = []
    train_t = [np.asarray(read_image(p), dtype=np.uint8) for p in training]
    for im in train_t:
        pil = Image.fromarray(im)
        views = [pil]
        for _ in range(aug_rotations):
            views.append(pil.rotate(float(rng.uniform(0, 345)), expand=False, fillcolor=(0, 0, 0)))
        for v in views:
            crops = list(native_tiles(v))
            for start in range(0, len(crops), BATCH):
                items = crops[start:start + BATCH]
                pixels = normalize([p for p, _, _ in items])
                f = context_features(model, pixels, kind, device)
                n, h, w, c = f.shape
                arr = f.reshape(-1, c).float().cpu().numpy()
                if len(arr) > sample_per_image:
                    idx = rng.choice(len(arr), sample_per_image, replace=False)
                    arr = arr[idx]
                feats.append(arr)
    X = np.concatenate(feats, 0).astype(np.float32)
    if len(X) > max_total:
        X = X[rng.choice(len(X), max_total, replace=False)]
    c = X.shape[1]
    # collect (y,x) implicitly not tracked; position debias handled separately if requested
    mean = X.mean(0)
    Xc = X - mean
    # robust per-channel scale (avoid huge-norm dominating); then PCA on scaled
    scale = Xc.std(0) + 1e-6
    if not position_debias:
        scale = np.ones_like(scale)
    Xs = Xc / scale
    # covariance + eigh
    cov = (Xs.T @ Xs) / max(1, len(Xs) - 1)
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(vals)[::-1]; vals = vals[order]; vecs = vecs[:, order]
    total = vals.sum() + 1e-12
    cum = np.cumsum(vals) / total
    r = int(np.searchsorted(cum, tau) + 1); r = max(1, min(r, len(vals) - 1))
    comps = vecs[:, :r].astype(np.float32)
    print(f"[subspace] N={len(X)} C={c} r={r} tau={tau} explained={cum[r-1]:.4f}", flush=True)
    return (torch.tensor(mean).float().to(device), torch.tensor(comps).float().to(device), torch.tensor(scale).float().to(device))


def run(kind="resnet18", device="cuda", seed=42, six_view=True, detail=DETAIL, pct=PCT, scale=SCALE,
        polarity=POLARITY, tau=0.99, aug_rotations=0, n_seeds=1, name=None):
    training, validation, captures = load_splits(DATASET, "can", seed)
    model, backbone_name = make_backbone(device, kind)
    val_imgs = [np.asarray(read_image(p), dtype=np.float32) for p in validation]
    test_imgs = [np.asarray(read_image(c.image), dtype=np.uint8) for c in captures]
    test_masks = []
    for c in captures:
        if c.mask:
            with Image.open(c.mask) as t:
                test_masks.append(np.asarray(t) != 0)
        else:
            test_masks.append(None)
    present = [m is not None for m in test_masks]

    seeds = list(range(seed, seed + n_seeds)) if n_seeds > 1 else [seed]
    per_seed = []
    for sd in seeds:
        subspace = fit_subspace(model, backbone_name, training, device, tau=tau, seed=sd, aug_rotations=aug_rotations)
        val_maps = [score_tiled_subspace(model, backbone_name, Image.fromarray(v.astype(np.uint8)), device, subspace) for v in val_imgs]
        test_maps = [score_tiled_subspace(model, backbone_name, Image.fromarray(im), device, subspace) for im in test_imgs]
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(val_maps, val_imgs)
        maps = []
        for i, im in enumerate(test_imgs):
            parts = fusion.components(test_maps[i], im.astype(np.float32))
            branch = parts["dark"] if polarity == "dark" else parts["bright"] if polarity == "bright" else parts["dark"] + parts["bright"]
            fused = parts["deep"] + detail * branch
            maps.append(roundtrip_map(finalize_map(fused, POST_FILTER, pct), scale).astype(np.float32))
        per_seed.append(maps)
    n = len(per_seed[0]); ns = len(per_seed)
    maps = [sum(per_seed[k][i] for k in range(ns)) / ns for i in range(n)]
    cap_meta = [{"image": c.image.name, "scene": c.scene, "lighting": c.lighting} for c in captures]
    if six_view:
        maps = _scene_mean(maps, cap_meta)
    by_light = defaultdict(list)
    for i, c in enumerate(captures):
        m = maps[i]
        by_light[c.lighting].append(ImageResult(c.image.name, c.scene, c.lighting, present[i], float(m.max()), m, test_masks[i]))
    s = summarise_by_light(by_light)
    changed = [s["per_light"][l]["au_pro_05"] for l in s["per_light"] if l != "regular"]
    s["changed_light_au_pro"] = float(np.mean(changed)); s["name"] = name or f"subspace_{kind}"
    return s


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


if __name__ == "__main__":
    import sys
    kind = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
    OUT.mkdir(parents=True, exist_ok=True)
    s = run(kind=kind, name=f"subspace_{kind}")
    print(json.dumps({k: s[k] for k in ("name", "au_pro_mean", "changed_light_au_pro", "au_pro_worst", "tiny_pro_mean", "defect_percentile")}, indent=1))
