"""Multi-scale tiles (128 / 384) deep maps fused with the 256 champion scale.

Per scale: reservoir pool 80k from train images at that tile size, bank
65536, direct val/test deep maps. Scales standardised on val then averaged.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from breakthrough.post1 import perchannel_dark
from breakthrough.score import load_eval_cache, report, stitch_maps, nn_distances, DEVICE
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import normalize, tiles

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_msfeat.json"
BATCH = 32
POOL_SIZE = 80_000
BANK = 65536


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


@torch.inference_mode()
def image_feats(det, image: Image.Image, tile: int):
    crops = list(tiles(image, tile))
    feats, meta = [], []
    for s in range(0, len(crops), BATCH):
        batch = crops[s:s + BATCH]
        grid = det._feature_grid(normalize([p for p, _, _ in batch]))
        feats.append(grid.flatten(1, 2).reshape(-1, grid.shape[-1]).half().cpu())
        for _, frame, bounds in batch:
            meta.append({"frame": list(frame), "bounds": list(bounds)})
    return torch.cat(feats).numpy(), meta


@torch.inference_mode()
def build_pool(det, paths, tile):
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    bank = None; keys = None
    for pi, path in enumerate(paths):
        with Image.open(path) as im:
            image = im.convert("RGB")
        crops = list(tiles(image, tile))
        for s in range(0, len(crops), BATCH):
            batch = crops[s:s + BATCH]
            grid = det._feature_grid(normalize([p for p, _, _ in batch]))
            flat = grid.flatten(1, 2).reshape(-1, grid.shape[-1]).float()
            k = torch.rand(len(flat), generator=gen, device=DEVICE, dtype=torch.float64)
            if bank is not None:
                flat = torch.cat((bank, flat)); k = torch.cat((keys, k))
            keys, keep = k.topk(min(POOL_SIZE, len(k)), sorted=False)
            bank = flat[keep]
        if (pi + 1) % 100 == 0:
            print(f" tile{tile} pool {pi+1}/{len(paths)}", flush=True)
    return bank.half().cpu().numpy()


def deep_for_scale(det, bank_t, images_u8, tile):
    maps = []
    for im in images_u8:
        feats, meta = image_feats(det, Image.fromarray(im.astype(np.uint8)), tile)
        d = nn_distances(feats.astype(np.float32), bank_t, "euclid", 1)
        per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
        maps.append(stitch_maps(per_tile, meta, tuple(im.shape[:2])).astype(np.float32))
    return maps


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    meta_old = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta_old["training"]]
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    del val_pc
    results = {}

    def eval_deep(name, dv, dt):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(dv, [im.astype(np.float32) for im in val_images])
        maps = []
        for deep, image, pc in zip(dt, test_images, test_pc_std, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        results[name] = report(cache, maps, name)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{name} {time.perf_counter()-t0:.0f}s]", flush=True)
        return maps

    scale_val, scale_test = {}, {}
    for tile in (128, 384):
        pool = build_pool(det, train_paths, tile)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pool), size=min(BANK, len(pool)), replace=False)
        bank_t = torch.from_numpy(pool[idx].astype(np.float32)).to(DEVICE)
        dv = deep_for_scale(det, bank_t, val_images, tile)
        dt = deep_for_scale(det, bank_t, test_images, tile)
        scale_val[tile], scale_test[tile] = dv, dt
        eval_deep(f"tile{tile}_alone", dv, dt)
    # fuse across scales (standardised by val summary) at deep level
    def std_maps(maps, ref):
        st = _summary(np.concatenate([m.ravel() for m in ref]))
        return [(m - st[0]) / st[1] for m in maps]
    for combo in ((128, 384),):
        dv = [np.mean([std_maps(scale_val[t], scale_val[t])[i] for t in combo], axis=0) for i in range(len(val_images))]
        dt = [np.mean([std_maps(scale_test[t], scale_val[t])[i] for t in combo], axis=0) for i in range(len(test_images))]
        eval_deep("tile128+384_fused", dv, dt)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
