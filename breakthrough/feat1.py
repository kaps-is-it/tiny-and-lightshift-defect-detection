"""Feature-variant sweep on cached ResNet-18 tile features (Can).

Variants: bank size, Euclidean vs cosine, channel standardisation, kNN-k,
PCA whitening, and TopoVoid-style drift-subspace soft projection (pre-kNN).
All use the tuned champion finalize (w0.5 dark, post5, pct99.9, scale1.5).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from breakthrough.score import FeatStore, Variant, deep_maps, finalize_maps, load_eval_cache, load_images, report

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
RESULTS = ROOT / "breakthrough" / "results_feat1.json"


def soft_projector(vals: np.ndarray, vecs: np.ndarray, r: int) -> np.ndarray:
    top = vecs[:, :r]
    q, _ = np.linalg.qr(top)
    w = vals[:r] / (vals[:r] + 1.0)
    return (np.eye(vecs.shape[0]) - (q * w) @ q.T).astype(np.float32)


def hard_projector(vecs: np.ndarray, r: int) -> np.ndarray:
    q, _ = np.linalg.qr(vecs[:, :r])
    return np.eye(vecs.shape[0], dtype=np.float32) - q @ q.T


def whitening_matrix(pool: np.ndarray, mu: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    x = pool[::10].astype(np.float64) - mu
    cov = (x.T @ x) / len(x)
    cov += shrink * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    vals, vecs = np.linalg.eigh(cov)
    w = vecs * (1.0 / np.sqrt(np.maximum(vals, 1e-9)))
    return (w @ vecs.T).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    val_store = FeatStore("val")
    test_store = FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    sd = pool.astype(np.float32).std(0)
    print(f"pool {pool.shape} mu/sd done {time.perf_counter()-t0:.0f}s", flush=True)

    drift_path = FEAT / "drift.npz"
    have_drift = drift_path.exists()
    if have_drift:
        drift = np.load(drift_path)
        dmu = drift["mu"].astype(np.float32)
        dvals, dvecs = drift["vals"], drift["vecs"]
    else:
        print("drift.npz not ready yet; drift variants skipped this run", flush=True)
    white = whitening_matrix(pool, mu)

    def run(name: str, **kw):
        vt0 = time.perf_counter()
        variant = Variant(pool=pool, pool_mean=kw.pop("pool_mean", mu), pool_std=kw.pop("pool_std", sd), **kw)
        deep_val = deep_maps(val_store, variant)
        deep_test = deep_maps(test_store, variant)
        maps, _ = finalize_maps(deep_val, deep_test, val_images, test_images)
        out = report(cache, maps, name)
        print(f"  [{name} {time.perf_counter()-vt0:.0f}s]", flush=True)
        return out

    results = {}
    results["ctrl_euclid_b4096"] = run("ctrl_euclid_b4096")
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    results["cosine_b4096"] = run("cosine_b4096", metric="cosine")
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    results["std_euclid_b4096"] = run("std_euclid_b4096", standardize=True)
    results["std_cosine_b4096"] = run("std_cosine_b4096", standardize=True, metric="cosine")
    results["euclid_k5_b4096"] = run("euclid_k5_b4096", k=5)
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    results["euclid_b16384"] = run("euclid_b16384", bank_size=16384)
    results["cosine_b16384"] = run("cosine_b16384", bank_size=16384, metric="cosine")
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    results["whiten_euclid_b4096"] = run("whiten_euclid_b4096", project=white)
    if have_drift:
        results["drift_soft16"] = run("drift_soft16", project=soft_projector(dvals, dvecs, 16), pool_mean=dmu)
        results["drift_soft32"] = run("drift_soft32", project=soft_projector(dvals, dvecs, 32), pool_mean=dmu)
        results["drift_hard16"] = run("drift_hard16", project=hard_projector(dvecs, 16), pool_mean=dmu)
        results["drift_soft16_cosine"] = run("drift_soft16_cosine", project=soft_projector(dvals, dvecs, 16),
                                             pool_mean=dmu, metric="cosine")
        results["drift_soft16_b16384"] = run("drift_soft16_b16384", project=soft_projector(dvals, dvecs, 16),
                                             pool_mean=dmu, bank_size=16384)
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
