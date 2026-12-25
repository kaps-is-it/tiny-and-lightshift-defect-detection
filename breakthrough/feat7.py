"""Hybrid euclid+cosine distance and local-scaling NN calibration.

Bank 16384 (probe speed). Hybrid: standardised euclid deep + alpha *
standardised cosine deep. Local scaling: score = d(q,NN)/mean-dist of NN
to its 10 nearest bank neighbours.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache, report, stitch_maps, DEVICE
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_feat7.json"
BANK = 16384


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


@torch.no_grad()
def nn_idx_dist(queries: np.ndarray, bank: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    bank_t = bank.T.contiguous(); bank_sq = bank.square().sum(dim=1)
    dists, idxs = [], []
    rows = max(64, min(1024, int(3e8 // max(len(bank) * 4, 1))))
    for s in range(0, len(queries), rows):
        chunk = torch.from_numpy(queries[s:s + rows].astype(np.float32)).to(DEVICE)
        d = torch.addmm(bank_sq, chunk, bank_t, alpha=-2.0)
        d += chunk.square().sum(dim=1, keepdim=True)
        d.clamp_min_(0)
        md, ix = d.min(dim=1)
        dists.append(md.sqrt().cpu().numpy()); idxs.append(ix.cpu().numpy())
    return np.concatenate(dists), np.concatenate(idxs)


def assemble(store: FeatStore, fn) -> list[np.ndarray]:
    maps = []
    for i in range(len(store.index)):
        patches, meta = store.image(i)
        d = fn(patches.astype(np.float32))
        per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * meta["n_tiles"]))[:-1]]
        maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
    return maps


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

    def eval_deep(name, deep_val, deep_test):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
        maps = []
        for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        results[name] = report(cache, maps, name)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{name} {time.perf_counter()-t0:.0f}s]", flush=True)

    v_e = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42, metric="euclid")
    v_c = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42, metric="cosine")
    ev_v, ev_t = deep_maps(val_store, v_e), deep_maps(test_store, v_e)
    cv_v, cv_t = deep_maps(val_store, v_c), deep_maps(test_store, v_c)
    se = _summary(np.concatenate([m.ravel() for m in ev_v]))
    sc = _summary(np.concatenate([m.ravel() for m in cv_v]))
    for alpha in (0.25, 0.5, 1.0):
        hv = [((a - se[0]) / se[1]) + alpha * ((b - sc[0]) / sc[1]) for a, b in zip(ev_v, cv_v)]
        ht = [((a - se[0]) / se[1]) + alpha * ((b - sc[0]) / sc[1]) for a, b in zip(ev_t, cv_t)]
        eval_deep(f"hybrid_a{alpha}", hv, ht)
    del ev_v, ev_t, cv_v, cv_t

    # local scaling
    bank = v_e.bank
    print("bank self-scales...", flush=True)
    bank_np = bank.cpu().numpy()
    self_d, _ = nn_idx_dist(bank_np, bank)  # includes self (0) as first neighbour -> use k=10 via loop below instead
    # proper: mean dist to 10 nearest excluding self
    scales = []
    bt = bank.T.contiguous(); bsq = bank.square().sum(dim=1)
    with torch.no_grad():
        for s in range(0, len(bank), 512):
            chunk = bank[s:s + 512]
            d = torch.addmm(bsq, chunk, bt, alpha=-2.0); d += chunk.square().sum(dim=1, keepdim=True)
            d.clamp_min_(0)
            top = d.topk(11, dim=1, largest=False).values[:, 1:]
            scales.append(top.mean(dim=1).sqrt().cpu().numpy())
    scale = np.concatenate(scales)
    scale = np.maximum(scale, 1e-6)

    def ls_fn(patches):
        d, ix = nn_idx_dist(patches, bank)
        return d / scale[ix]

    eval_deep("localscaling", assemble(val_store, ls_fn), assemble(test_store, ls_fn))
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
