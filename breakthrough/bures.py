"""TopoVoid step 2: per-frame outlier-trimmed Bures-Monge alignment.

In the top-32 PCA subspace of pool covariance: trimmed (bottom-90% coarse
distance) inlier mean/covariance per frame, Gaussian W2 transport to a
matched trimmed reference estimated identically on validation frames.
Orthogonal complement rescaled by bounded factor. Variants: transport
strength alpha in {0.5, 1.0}, with/without drift_soft16 pre-projection.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter

from breakthrough.feat1 import soft_projector
from breakthrough.feat7 import nn_idx_dist, assemble
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, load_eval_cache, report
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_bures.json"
K = 32


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def pca_basis(pool, mu, k=K):
    x = pool[::10].astype(np.float64) - mu
    cov = (x.T @ x) / len(x)
    vals, vecs = np.linalg.eigh(cov)
    return vecs[:, ::-1][:, :k].astype(np.float32), vals[::-1]


def transport_map(c_src, c_ref):
    # A = C_s^{-1/2} (C_s^{1/2} C_r C_s^{1/2})^{1/2} C_s^{-1/2}
    cs_sqrt = sqrtm(c_src)
    cs_inv_sqrt = np.linalg.inv(cs_sqrt)
    mid = sqrtm(cs_sqrt @ c_ref @ cs_sqrt)
    return np.real(cs_inv_sqrt @ mid @ cs_inv_sqrt)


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

    V, _ = pca_basis(pool, mu)
    drift = np.load(FEAT / "drift.npz")
    dmu = drift["mu"].astype(np.float32)
    P_drift = soft_projector(drift["vals"], drift["vecs"], 16)

    def eval_deep(name, deep_val, deep_test):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
        maps = []
        for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        results[name] = report(cache, maps, name)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{name} {time.perf_counter()-t0:.0f}s]", flush=True)

    def trimmed_stats(patches_z, keep_mask):
        z = patches_z[keep_mask]
        m = z.mean(0)
        c = np.cov((z - m).T) + 1e-4 * np.eye(z.shape[1])
        return m, c

    def run_variant(name, alpha, use_drift):
        variant = Variant(pool=pool, pool_mean=dmu if use_drift else mu, bank_size=4096, seed=42,
                          project=P_drift if use_drift else None)
        bank = variant.bank

        def prep(patches):
            x = patches.astype(np.float32)
            if use_drift:
                x = (x - dmu) @ P_drift + dmu
            return x

        def coarse_dist(x):
            d, _ = nn_idx_dist(x, bank)
            return d

        # reference from val frames (trimmed identically)
        ref_mus, ref_covs = [], []
        for i in range(len(val_store.index)):
            patches, _ = val_store.image(i)
            x = prep(patches)
            d = coarse_dist(x)
            keep = d <= np.percentile(d, 90)
            z = (x - mu) @ V
            m, c = trimmed_stats(z, keep)
            ref_mus.append(m); ref_covs.append(c)
        mu_ref = np.mean(ref_mus, axis=0)
        c_ref = np.mean(ref_covs, axis=0)
        total_var_ref = float(np.mean([np.trace(c) for c in ref_covs]))

        def make_fn():
            def fn(patches):
                x = prep(patches)
                d = coarse_dist(x)
                keep = d <= np.percentile(d, 90)
                xc = x - mu
                z = xc @ V
                m_i, c_i = trimmed_stats(z, keep)
                A = transport_map(c_i, c_ref)
                z_tr = mu_ref + alpha * ((z - m_i) @ A.T) + (1 - alpha) * (z - m_i + (m_i - mu_ref) * 0) + (m_i - mu_ref) * (1 - alpha)
                # simpler blend: z' = (1-alpha)*z + alpha*(mu_ref + (z-m_i)@A.T)
                z_tr = (1 - alpha) * z + alpha * (mu_ref + (z - m_i) @ A.T)
                perp = xc - z @ V.T
                # bounded complement scale from inlier total variance ratio (subspace traces)
                tr_i = float(np.trace(c_i)); tr_r = float(np.trace(c_ref))
                s_perp = float(np.clip(np.sqrt(max(tr_r, 1e-9) / max(tr_i, 1e-9)), 0.8, 1.25))
                x_new = mu + z_tr @ V.T + perp * s_perp
                d2, _ = nn_idx_dist(x_new.astype(np.float32), bank)
                return d2
            return fn

        fn = make_fn()
        eval_deep(name, assemble(val_store, fn), assemble(test_store, fn))

    run_variant("bures_a1.0", 1.0, False)
    run_variant("bures_a0.5", 0.5, False)
    run_variant("bures_a1.0_drift", 1.0, True)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
