"""Coreset (greedy k-center) bank selection at 65k/131k vs uniform sampling.

Greedy k-center in a 16-d random projection of the 300k pool (GPU, chunked
distance-to-selected updates). Snapshots at 65536 and 131072 selections.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache, report, DEVICE
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_feat6.json"
TARGETS = (65536, 131072)


def greedy_coreset(pool: np.ndarray, targets: tuple[int, ...], seed: int = 42) -> dict[int, np.ndarray]:
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    proj = torch.randn((pool.shape[1], 16), generator=gen, device=DEVICE)
    x = torch.from_numpy(pool.astype(np.float32)).to(DEVICE) @ proj
    norms = x.square().sum(dim=1)
    closest = torch.full_like(norms, float("inf"))
    center = x.mean(0, keepdim=True)
    first = (x - center).square().sum(dim=1).argmax()
    selected: list[int] = []
    out: dict[int, np.ndarray] = {}
    max_target = max(targets)
    for step in range(max_target):
        idx = int(first.item()) if step == 0 else int(current.item())
        selected.append(idx)
        point = x[idx]
        d = torch.addmv(norms, x, point, alpha=-2.0)
        d += point.square().sum()
        closest = torch.minimum(closest, d)
        closest[idx] = -1
        current = closest.argmax()
        if (step + 1) in targets:
            out[step + 1] = pool[np.array(selected)]
            print(f"coreset {step+1} done {time.perf_counter()-t0:.0f}s", flush=True)
    return out


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    results = {}
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    del val_pc

    coresets = greedy_coreset(pool, TARGETS)
    for size, bank_arr in sorted(coresets.items()):
        # Variant selects by index into given pool array; pass coreset as pool and bank_size=len
        v = Variant(pool=bank_arr, pool_mean=mu, bank_size=len(bank_arr), seed=42)
        deep_val = deep_maps(val_store, v); deep_test = deep_maps(test_store, v)
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
        for branch_name in ("perchannel", "lumdark"):
            maps = []
            for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
                parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
                branch = pc if branch_name == "perchannel" else parts["dark"]
                maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * branch, 5, 99.9), 1.5))
            key = f"coreset{size}+{branch_name}"
            results[key] = report(cache, maps, key)
            RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
            print(f"  [{key} {time.perf_counter()-t0:.0f}s]", flush=True)
            del maps
        del deep_val, deep_test
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
