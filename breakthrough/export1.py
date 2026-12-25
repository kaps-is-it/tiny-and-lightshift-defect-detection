"""Private-split export with the transfer cache recipe (bank65536 + per-channel).

For each category with a cache_feat_<cat> dir: score private + private_mixed
images tiled, write float16 TIFFs at half resolution + binary PNGs thresholded
at the p99.5 of validation final maps. Output: breakthrough/submission_v1/.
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

import breakthrough.score as score_mod
from breakthrough import featcache
from breakthrough.featcache import image_tile_features
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, stitch_maps, nn_distances
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import downscale_map, finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "breakthrough" / "submission_v1"
DEVICE = "cuda"
BANK = 65536


def load_u8_paths(paths):
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(np.asarray(im.convert("RGB")))
    return out


def main() -> None:
    t0 = time.perf_counter()
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    transfer_res = {}
    tp = ROOT / "breakthrough" / "results_transfer.json"
    if tp.exists():
        transfer_res = json.loads(tp.read_text(encoding="utf-8"))
    cats = ["can"] + ["fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
    done = []
    for cat in cats:
        cache_dir = ROOT / "breakthrough" / "cache_feat" if cat == "can" else ROOT / "breakthrough" / f"cache_feat_{cat}"
        if not (cache_dir / "train_pool.npy").exists():
            print(f"{cat}: no cache, skip", flush=True)
            continue
        score_mod.FEAT = cache_dir
        _, validation_paths, _ = load_splits(DATASET, cat, 42)
        val_images = load_u8_paths(validation_paths)
        pool = np.load(cache_dir / "train_pool.npy")
        mu = pool.astype(np.float32).mean(0)
        v = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42)
        deep_val = deep_maps(FeatStore("val"), v)
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
        # branch choice per cat from transfer results (default pc_dark; can -> pc_dark known best)
        branch = "pc_dark"
        if cat in transfer_res:
            cand = {k: transfer_res[cat][k]["single"] for k in ("lumdark", "pc_dark", "pc_bright") if k in transfer_res[cat]}
            if cand:
                branch = max(cand, key=cand.get)
        val_pc = [perchannel_dark(im) if branch != "pc_bright" else perchannel_dark(255 - im) for im in val_images]
        pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))

        def final_map(image_u8):
            feats, meta = image_tile_features(det, Image.fromarray(image_u8.astype(np.uint8)))
            d = nn_distances(feats.astype(np.float32), v.bank, "euclid", 1)
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
            deep = stitch_maps(per_tile, meta, tuple(image_u8.shape[:2]))
            parts = fusion.components(gaussian_filter(deep, 2.0), image_u8.astype(np.float32))
            if branch == "lumdark":
                br = parts["dark"]
            elif branch == "pc_bright":
                br = (perchannel_dark(255 - image_u8) - pc_stats[0]) / pc_stats[1]
            else:
                br = (perchannel_dark(image_u8) - pc_stats[0]) / pc_stats[1]
            return roundtrip_map(finalize_map(parts["deep"] + 0.5 * br, 5, 99.9), 1.5)

        val_final = [final_map(im) for im in val_images]
        thr = float(np.percentile(np.concatenate([m.ravel()[::97] for m in val_final]), 99.5))
        print(f"{cat} branch={branch} thr={thr:.4f} val done {time.perf_counter()-t0:.0f}s", flush=True)
        for split in ("test_private", "test_private_mixed"):
            files = sorted((DATASET / cat / split).rglob("*.png"))
            for p in files:
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB"))
                fmap = final_map(arr)
                rel = p.relative_to(DATASET / cat / split)
                small = downscale_map(fmap.astype(np.float32), 2.0).astype(np.float16)
                out_t = OUT / "anomaly_images" / cat / split / rel.with_suffix(".tiff")
                out_t.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(out_t, small)
                bin_small = np.asarray(Image.fromarray((fmap > thr).astype(np.uint8)).resize(
                    (small.shape[1], small.shape[0]), Image.Resampling.NEAREST))
                out_b = OUT / "anomaly_images_thresholded" / cat / split / rel.with_suffix(".png")
                out_b.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(bin_small).save(out_b)
            print(f"{cat} {split} {len(files)} done {time.perf_counter()-t0:.0f}s", flush=True)
        done.append(cat)
    print("DONE cats=", done, time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
