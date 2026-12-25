"""Recompute LocalSubspaceAD k12/t0.95 deep maps; save final maps as ensemble member."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.cluster import MiniBatchKMeans

from breakthrough.feat7 import assemble
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, load_eval_cache, report, DEVICE
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_localsub_member.json"
MEMBER = ROOT / "breakthrough" / "members" / "localsub_final.npz"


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
    sample = pool[np.random.default_rng(0).choice(len(pool), 100000, replace=False)].astype(np.float32)
    km = MiniBatchKMeans(n_clusters=12, random_state=0, batch_size=8192, n_init=3).fit(sample)
    labels = km.predict(sample)
    comps = []
    for c in range(12):
        X = sample[labels == c]
        if len(X) < 500:
            comps.append(None); continue
        m = X.mean(0)
        cov = np.cov((X - m).T)
        vals, vecs = np.linalg.eigh(cov)
        cum = np.cumsum(vals[::-1]) / vals.sum()
        r = int(np.searchsorted(cum, 0.95) + 1)
        comps.append((m, vecs[:, ::-1][:, :r].astype(np.float32)))
    mus = torch.stack([torch.from_numpy(c[0]).to(DEVICE) if c else torch.zeros(384, device=DEVICE) for c in comps])

    @torch.no_grad()
    def fn(patches):
        x = torch.from_numpy(patches).to(DEVICE)
        best = torch.full((len(x),), 1e18, device=DEVICE)
        for ci, c in enumerate(comps):
            if c is None:
                continue
            V = torch.from_numpy(c[1]).to(DEVICE)
            d = x - mus[ci]
            resid = d - (d @ V) @ V.T
            best = torch.minimum(best, resid.norm(dim=1))
        return best.cpu().numpy()

    deep_val = assemble(val_store, fn); deep_test = assemble(test_store, fn)
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
    maps = []
    for deep, image, pc in zip(deep_test, test_images, test_pc_std, strict=True):
        parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
        maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
    out = report(cache, maps, "localsub_k12t095_pc")
    RESULTS.write_text(json.dumps({"localsub_k12t095_pc": out}, indent=2, default=float), encoding="utf-8")
    MEMBER.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MEMBER, **{f"m{i}": m.astype(np.float16) for i, m in enumerate(maps)})
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
