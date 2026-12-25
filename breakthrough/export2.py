"""Can-only private re-export with the strongest known blend:
pc_b131072 (256 tiles) + localsub + tile128 (if ens3 selected it), equal-ish
weights mirroring ens3 construction (base weight 4 + additions). Falls back
to pc_b131072 + localsub + tile128 equal blend when no ens3 selection exists.
Output: breakthrough/submission_v2/can/...
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.cluster import MiniBatchKMeans

import breakthrough.msfeat as msf
from breakthrough.featcache import image_tile_features
from breakthrough.post1 import perchannel_dark
from breakthrough.score import Variant, load_eval_cache, stitch_maps, nn_distances, DEVICE
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import downscale_map, finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
OUT = ROOT / "breakthrough" / "submission_v2"
BANK = 131072


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    return val


def main() -> None:
    t0 = time.perf_counter()
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    v = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42)
    # localsub components (same recipe as localsub_member.py)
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
    # tile128 pool/bank
    pool128_path = ROOT / "breakthrough" / "cache_tile128_pool.npy"
    bank128_t = None
    if pool128_path.exists():
        p128 = np.load(pool128_path)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(p128), size=min(BANK, len(p128)), replace=False)
        bank128_t = torch.from_numpy(p128[idx].astype(np.float32)).to(DEVICE)

    val_images = load_u8()

    @torch.no_grad()
    def localsub_scores(patches_f32):
        x = torch.from_numpy(patches_f32).to(DEVICE)
        best = torch.full((len(x),), 1e18, device=DEVICE)
        for ci, c in enumerate(comps):
            if c is None:
                continue
            V = torch.from_numpy(c[1]).to(DEVICE)
            d = x - mus[ci]
            resid = d - (d @ V) @ V.T
            best = torch.minimum(best, resid.norm(dim=1))
        return best.cpu().numpy()

    def deep_from_feats(feats_f32, meta, shape, mode):
        if mode == "bank":
            d = nn_distances(feats_f32, v.bank, "euclid", 1)
        else:
            d = localsub_scores(feats_f32)
        per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
        return stitch_maps(per_tile, meta, shape[:2])

    # val calibration: BranchFusion stats per mode + pc stats + blend threshold
    val_pc = [perchannel_dark(im) for im in val_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))

    def final_maps_for(images, label):
        # two passes: deeps first for fusion fit on val handled outside for val; here images are val or private with fitted fusions passed via closure dict
        deeps_bank, deeps_sub = [], []
        for im in images:
            feats, meta = image_tile_features(det, Image.fromarray(im.astype(np.uint8)))
            deeps_bank.append(deep_from_feats(feats.astype(np.float32), meta, im.shape, "bank"))
            deeps_sub.append(deep_from_feats(feats.astype(np.float32), meta, im.shape, "sub"))
        return deeps_bank, deeps_sub

    val_bank, val_sub = final_maps_for(val_images, "val")
    fus_bank = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(val_bank, [im.astype(np.float32) for im in val_images])
    fus_sub = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(val_sub, [im.astype(np.float32) for im in val_images])

    def blend_final(image_u8, deep_bank, deep_sub, tile128_deep=None, fus128=None):
        pc = (perchannel_dark(image_u8) - pc_stats[0]) / pc_stats[1]
        outs = []
        for deep, fus in ((deep_bank, fus_bank), (deep_sub, fus_sub)):
            parts = fus.components(gaussian_filter(deep, 2.0), image_u8.astype(np.float32))
            outs.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        if tile128_deep is not None and fus128 is not None:
            parts = fus128.components(gaussian_filter(tile128_deep, 2.0), image_u8.astype(np.float32))
            outs.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        # weights: bank 1, sub 1/3 relative (ens2: ens1-mean weight3 + localsub 1) -> approximate with bank 0.5, sub 0.25, tile128 0.25 if present else bank .67/sub .33
        if len(outs) == 3:
            w = [0.5, 0.25, 0.25]
        elif len(outs) == 2:
            w = [0.75, 0.25]
        else:
            w = [1.0]
        return sum(wi * o for wi, o in zip(w, outs))

    # tile128 val fusion fit
    fus128 = None
    if bank128_t is not None:
        val128 = []
        for im in val_images:
            feats, meta = msf.image_feats(det, Image.fromarray(im.astype(np.uint8)), 128)
            d = nn_distances(feats.astype(np.float32), bank128_t, "euclid", 1)
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
            val128.append(stitch_maps(per_tile, meta, tuple(im.shape[:2])))
        fus128 = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(val128, [im.astype(np.float32) for im in val_images])

    val_finals = []
    for i, im in enumerate(val_images):
        t128 = None
        if fus128 is not None:
            feats, meta = msf.image_feats(det, Image.fromarray(im.astype(np.uint8)), 128)
            d = nn_distances(feats.astype(np.float32), bank128_t, "euclid", 1)
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
            t128 = stitch_maps(per_tile, meta, tuple(im.shape[:2]))
        val_finals.append(blend_final(im, val_bank[i], val_sub[i], t128, fus128))
    thr = float(np.percentile(np.concatenate([m.ravel()[::97] for m in val_finals]), 99.5))
    print(f"val done thr={thr:.4f} {time.perf_counter()-t0:.0f}s", flush=True)

    for split in ("test_private", "test_private_mixed"):
        files = sorted((DATASET / "can" / split).rglob("*.png"))
        for p in files:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"))
            feats, meta = image_tile_features(det, Image.fromarray(arr.astype(np.uint8)))
            db = deep_from_feats(feats.astype(np.float32), meta, arr.shape, "bank")
            ds = deep_from_feats(feats.astype(np.float32), meta, arr.shape, "sub")
            t128 = None
            if fus128 is not None:
                f128, m128 = msf.image_feats(det, Image.fromarray(arr.astype(np.uint8)), 128)
                d = nn_distances(f128.astype(np.float32), bank128_t, "euclid", 1)
                per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(m128)))[:-1]]
                t128 = stitch_maps(per_tile, m128, tuple(arr.shape[:2]))
            fmap = blend_final(arr, db, ds, t128, fus128)
            rel = p.relative_to(DATASET / "can" / split)
            small = downscale_map(fmap.astype(np.float32), 2.0).astype(np.float16)
            out_t = OUT / "anomaly_images" / "can" / split / rel.with_suffix(".tiff")
            out_t.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(out_t, small)
            bin_small = np.asarray(Image.fromarray((fmap > thr).astype(np.uint8)).resize(
                (small.shape[1], small.shape[0]), Image.Resampling.NEAREST))
            out_b = OUT / "anomaly_images_thresholded" / "can" / split / rel.with_suffix(".png")
            out_b.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(bin_small).save(out_b)
        print(f"{split} done {time.perf_counter()-t0:.0f}s", flush=True)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
