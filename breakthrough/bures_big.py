"""Bures transport (alpha 0.5) at bank131072 — does the small-bank win scale?"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from breakthrough.bures import pca_basis, transport_map
from breakthrough.feat7 import nn_idx_dist, assemble
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, load_eval_cache, report
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_bures_big.json"
K = 32
BANK = 131072
ALPHA = 0.5


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def trimmed_stats(z, keep):
    zz = z[keep]
    m = zz.mean(0)
    return m, np.cov((zz - m).T) + 1e-4 * np.eye(z.shape[1])


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    V, _ = pca_basis(pool, mu)
    variant = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42)
    bank = variant.bank

    def coarse(x):
        d, _ = nn_idx_dist(x, bank)
        return d

    ref_mus, ref_covs = [], []
    for i in range(len(val_store.index)):
        patches, _ = val_store.image(i)
        x = patches.astype(np.float32)
        d = coarse(x)
        keep = d <= np.percentile(d, 90)
        m, c = trimmed_stats((x - mu) @ V, keep)
        ref_mus.append(m); ref_covs.append(c)
    mu_ref = np.mean(ref_mus, axis=0); c_ref = np.mean(ref_covs, axis=0)
    print(f"reference done {time.perf_counter()-t0:.0f}s", flush=True)

    def fn(patches):
        x = patches.astype(np.float32)
        d = coarse(x)
        keep = d <= np.percentile(d, 90)
        xc = x - mu
        z = xc @ V
        m_i, c_i = trimmed_stats(z, keep)
        A = transport_map(c_i, c_ref)
        z_tr = (1 - ALPHA) * z + ALPHA * (mu_ref + (z - m_i) @ A.T)
        perp = xc - z @ V.T
        s_perp = float(np.clip(np.sqrt(max(float(np.trace(c_ref)), 1e-9) / max(float(np.trace(c_i)), 1e-9)), 0.8, 1.25))
        x_new = mu + z_tr @ V.T + perp * s_perp
        d2, _ = nn_idx_dist(x_new.astype(np.float32), bank)
        return d2

    deep_val = assemble(val_store, fn)
    deep_test = assemble(test_store, fn)
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
    maps = []
    for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
        parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
        maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
    out = report(cache, maps, "bures_a0.5_b131072")
    RESULTS.write_text(json.dumps({"bures_a0.5_b131072": out}, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
