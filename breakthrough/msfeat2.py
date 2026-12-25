"""Tile128 at bank131072 + tile384 (stitch-fixed) + cross-scale deep fusion.

Saves final maps for tile128/tile384 as ensemble members.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

import breakthrough.msfeat as msf
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache, report, DEVICE
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_msfeat2.json"
MEMBER_DIR = ROOT / "breakthrough" / "members"


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    meta_old = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    train_paths = [ROOT / "data" / "mvtec_ad_2" / p for p in meta_old["training"]]
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    results = {}

    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    del val_pc

    def eval_deep(name, dv, dt, save_member=None):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(dv, [im.astype(np.float32) for im in val_images])
        maps = []
        for deep, image, pc in zip(dt, test_images, test_pc_std, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        out = report(cache, maps, name)
        results[name] = out
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{name} {time.perf_counter()-t0:.0f}s]", flush=True)
        if save_member:
            MEMBER_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(MEMBER_DIR / save_member, **{f"m{i}": m.astype(np.float16) for i, m in enumerate(maps)})
        return maps

    # tile128 big pool + bank131072
    msf.POOL_SIZE = 150_000
    pool128 = msf.build_pool(det, train_paths, 128)
    np.save(ROOT / "breakthrough" / "cache_tile128_pool.npy", pool128)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pool128), size=min(131072, len(pool128)), replace=False)
    bank_t = torch.from_numpy(pool128[idx].astype(np.float32)).to(DEVICE)
    dv128 = msf.deep_for_scale(det, bank_t, val_images, 128)
    dt128 = msf.deep_for_scale(det, bank_t, test_images, 128)
    maps128 = eval_deep("tile128_b131072+pc", dv128, dt128, save_member="tile128_final.npz")

    # tile384 (stitch fixed)
    msf.POOL_SIZE = 80_000
    pool384 = msf.build_pool(det, train_paths, 384)
    idx = rng.choice(len(pool384), size=min(65536, len(pool384)), replace=False)
    bank_t = torch.from_numpy(pool384[idx].astype(np.float32)).to(DEVICE)
    dv384 = msf.deep_for_scale(det, bank_t, val_images, 384)
    dt384 = msf.deep_for_scale(det, bank_t, test_images, 384)
    eval_deep("tile384_b65536+pc", dv384, dt384, save_member="tile384_final.npz")

    # cross-scale deep fusion: 128 + 256(b131072 cache) + 384, standardised mean
    pool256 = np.load(FEAT / "train_pool.npy")
    mu = pool256.astype(np.float32).mean(0)
    v256 = Variant(pool=pool256, pool_mean=mu, bank_size=131072, seed=42)
    dv256 = deep_maps(FeatStore("val"), v256); dt256 = deep_maps(FeatStore("test"), v256)

    def std_m(maps, ref):
        st = _summary(np.concatenate([m.ravel() for m in ref]))
        return [(m - st[0]) / st[1] for m in maps]

    for combo_name, dv_list, dt_list in (
        ("fuse128+256", [dv128, dv256], [dt128, dt256]),
        ("fuse128+256+384", [dv128, dv256, dv384], [dt128, dt256, dt384]),
    ):
        dv = [np.mean([std_m(dvl, dvl)[i] for dvl in dv_list], axis=0) for i in range(len(val_images))]
        dt = [np.mean([std_m(dtl, dvl)[i] for dtl, dvl in zip(dt_list, dv_list)], axis=0) for i in range(len(test_images))]
        eval_deep(combo_name, dv, dt)

    # final-map blend tile128 with ens1 ensemble maps
    ens_npz = ROOT / "breakthrough" / "ens1_maps.npz"
    if ens_npz.exists():
        z = np.load(ens_npz)
        keys = sorted(int(k[1:]) for k in z.files if k.startswith("m") and k[1:].isdigit())
        ens_maps = [z[f"m{i}"].astype(np.float32) for i in keys]
        blend = [(a + b) / 2 for a, b in zip(maps128, ens_maps)]
        out = report(cache, blend, "tile128_x_ens1_50_50")
        results["tile128_x_ens1_50_50"] = out
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
