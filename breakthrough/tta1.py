"""Horizontal-flip TTA: flipped-image tile features scored vs the same bank;
deep maps averaged (original + flipped-back) before fusion."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from breakthrough.featcache import image_tile_features
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache, report, stitch_maps, nn_distances
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_tta1.json"
DEVICE = "cuda"
BANK = 65536


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


@torch.inference_mode()
def flipped_deep_maps(det, images_u8, bank_t) -> list[np.ndarray]:
    maps = []
    for im in images_u8:
        flipped = im[:, ::-1].copy()
        feats, meta = image_tile_features(det, Image.fromarray(flipped.astype(np.uint8)))
        d = nn_distances(feats.astype(np.float32), bank_t, "euclid", 1)
        per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
        m = stitch_maps(per_tile, meta, tuple(flipped.shape[:2]))
        maps.append(m[:, ::-1].copy())  # flip back
    return maps


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    v = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42)
    print("original deeps...", flush=True)
    orig_val = deep_maps(val_store, v); orig_test = deep_maps(test_store, v)
    print("flipped deeps...", flush=True)
    flip_val = flipped_deep_maps(det, val_images, v.bank)
    flip_test = flipped_deep_maps(det, test_images, v.bank)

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

    eval_deep("flip_only", flip_val, flip_test)
    eval_deep("orig_plus_flip", [(a + b) / 2 for a, b in zip(orig_val, flip_val)],
              [(a + b) / 2 for a, b in zip(orig_test, flip_test)])
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
