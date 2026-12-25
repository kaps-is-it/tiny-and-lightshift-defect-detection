"""Cache per-tile ResNet-18 context features (Can) for fast variant scoring.

Stores, per validation/test image, the exact tile feature grids the champion
PatchDetector sees (256px native tiles, step 192, stride-8, 384-d), plus a
large uniform reservoir pool of training patches. Variant experiments then
only re-run the matching step (different banks / metrics / projections).
Nothing in the existing project is modified.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from local_contrast.detector import PatchDetector
from local_contrast.run_experiment import normalize, tile_origins, tiles

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OLD_CACHE = ROOT / "research_lab" / "cache"
OUT = ROOT / "breakthrough" / "cache_feat"
TILE, BATCH = 256, 32
DEVICE = "cuda"
POOL_SIZE = 300_000
BATCH_TILES = 32


@torch.inference_mode()
def image_tile_features(det: PatchDetector, image: Image.Image) -> tuple[torch.Tensor, list]:
    """Return (flat patches float16 cpu, tile meta) for one image."""
    crops = list(tiles(image, TILE))
    feats = []
    meta = []
    for start in range(0, len(crops), BATCH):
        batch = crops[start:start + BATCH]
        grid = det._feature_grid(normalize([p for p, _, _ in batch]))  # (B,32,32,384)
        feats.append(grid.flatten(1, 2).half().cpu())
        for _, frame, bounds in batch:
            meta.append({"frame": list(frame), "bounds": list(bounds)})
    return torch.cat(feats).view(-1, grid.shape[-1]).numpy(), meta


@torch.inference_mode()
def build_pool(det: PatchDetector, train_paths: list[Path]) -> np.ndarray:
    """Uniform reservoir of POOL_SIZE training patches (float32 on GPU topk)."""
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    bank = None
    keys = None
    n_seen = 0
    t0 = time.perf_counter()
    for pi, path in enumerate(train_paths):
        with Image.open(path) as im:
            image = im.convert("RGB")
        crops = list(tiles(image, TILE))
        for start in range(0, len(crops), BATCH):
            batch = crops[start:start + BATCH]
            grid = det._feature_grid(normalize([p for p, _, _ in batch]))
            flat = grid.flatten(1, 2).reshape(-1, grid.shape[-1]).float()
            k = torch.rand(len(flat), generator=gen, device=DEVICE, dtype=torch.float64)
            if bank is not None:
                flat = torch.cat((bank, flat))
                k = torch.cat((keys, k))
            keys, keep = k.topk(min(POOL_SIZE, len(k)), sorted=False)
            bank = flat[keep]
            n_seen += len(batch)
        if (pi + 1) % 100 == 0:
            print(f"pool {pi+1}/{len(train_paths)} tiles={n_seen} {time.perf_counter()-t0:.0f}s", flush=True)
    return bank.half().cpu().numpy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((OLD_CACHE / "meta.json").read_text(encoding="utf-8"))
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    train_paths = [DATASET / p for p in meta["training"]]
    print(f"train={len(train_paths)} val={len(meta['validation'])} test={len(meta['captures'])}", flush=True)

    t0 = time.perf_counter()
    pool = build_pool(det, train_paths)
    np.save(OUT / "train_pool.npy", pool)
    print(f"pool {pool.shape} in {time.perf_counter()-t0:.0f}s", flush=True)

    for split, npz_name, key in (("val", "val_images.npz", "validation"), ("test", "test_images.npz", "captures")):
        images = [np.asarray(a) for a in np.load(OLD_CACHE / npz_name).values()]
        index = []
        total = 0
        arr = None
        for i, im in enumerate(images):
            feats, tile_meta = image_tile_features(det, Image.fromarray(im.astype(np.uint8)))
            n_tiles = len(tile_origins(im.shape[1], TILE)) * len(tile_origins(im.shape[0], TILE))
            assert n_tiles == len(tile_meta) and feats.shape[0] == n_tiles * 32 * 32, (n_tiles, feats.shape)
            index.append({"n_tiles": len(tile_meta), "n_patches": int(feats.shape[0]), "tiles": tile_meta,
                          "shape": list(im.shape)})
            if arr is None:
                grand = sum(len(tile_origins(a.shape[1], TILE)) * len(tile_origins(a.shape[0], TILE)) * 1024
                            for a in images)
                arr = np.lib.format.open_memmap(OUT / f"{split}_feats.npy", mode="w+", dtype=np.float16,
                                                 shape=(grand, feats.shape[1]))
            arr[total:total + feats.shape[0]] = feats
            total += feats.shape[0]
            if (i + 1) % 20 == 0:
                print(f"{split} {i+1}/{len(images)} patches={total} {time.perf_counter()-t0:.0f}s", flush=True)
        arr.flush()
        del arr
        real = OUT / f"{split}_feats.npy"
        (OUT / f"{split}_index.json").write_text(json.dumps(index), encoding="utf-8")
        print(f"{split} done patches={total} -> {real}", flush=True)
    print(f"ALL DONE {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
