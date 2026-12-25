"""Transfer the winning recipe (bank65536 x per-channel) to all other categories.

Per category: build tile-feature cache (pool 150k reservoir + val/test
memmaps), score bank65536 with lum-dark / per-channel-dark / per-channel-bright
branches. Results per category in results_transfer.json; caches kept in
breakthrough/cache_feat_<cat>/ for ens2/export reuse.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

import breakthrough.score as score_mod
from breakthrough import featcache
from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, report
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits, read_image, tile_origins
from research_lab.lab import evaluate_single_view, brief

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
RESULTS = ROOT / "breakthrough" / "results_transfer.json"
CATS = ["fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
BANK = 65536
DEVICE = "cuda"


def cache_split(det, images_u8, outdir: Path, split: str):
    index = []
    grand = sum(len(tile_origins(im.shape[1], featcache.TILE)) * len(tile_origins(im.shape[0], featcache.TILE)) * 1024
                for im in images_u8)
    arr = np.lib.format.open_memmap(outdir / f"{split}_feats.npy", mode="w+", dtype=np.float16, shape=(grand, 384))
    total = 0
    for im in images_u8:
        feats, tile_meta = featcache.image_tile_features(det, Image.fromarray(im.astype(np.uint8)))
        index.append({"n_tiles": len(tile_meta), "n_patches": int(feats.shape[0]), "tiles": tile_meta,
                      "shape": list(im.shape)})
        arr[total:total + feats.shape[0]] = feats
        total += feats.shape[0]
    arr.flush(); del arr
    (outdir / f"{split}_index.json").write_text(json.dumps(index), encoding="utf-8")


def build_cat_cache(cat: str, det) -> Path:
    outdir = ROOT / "breakthrough" / f"cache_feat_{cat}"
    if (outdir / "test_feats.npy").exists() and (outdir / "train_pool.npy").exists():
        print(f"{cat}: cache exists", flush=True)
        return outdir
    outdir.mkdir(parents=True, exist_ok=True)
    training, validation, captures = load_splits(DATASET, cat, 42)
    featcache.POOL_SIZE = 150_000
    pool = featcache.build_pool(det, training)
    np.save(outdir / "train_pool.npy", pool)
    for split, paths in (("val", validation), ("test", [c.image for c in captures])):
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(np.asarray(im.convert("RGB")))
        cache_split(det, images, outdir, split)
    return outdir


def eval_cache_for(cat: str):
    training, validation, captures = load_splits(DATASET, cat, 42)
    masks, present = [], []
    for c in captures:
        if c.mask:
            with Image.open(c.mask) as t:
                masks.append(np.asarray(t) != 0)
            present.append(True)
        else:
            masks.append(None); present.append(False)
    meta = {"captures": [{"image": str(c.image), "scene": c.scene, "lighting": c.lighting,
                          "is_defective": c.mask is not None} for c in captures]}
    return {"meta": meta, "present": present, "test_masks": masks}, validation, captures


def main() -> None:
    t0 = time.perf_counter()
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    results = {}
    if RESULTS.exists():
        results = json.loads(RESULTS.read_text(encoding="utf-8"))
    for cat in CATS:
        if cat in results and results[cat].get("_done"):
            print(f"{cat}: done, skip", flush=True)
            continue
        ct0 = time.perf_counter()
        outdir = build_cat_cache(cat, det)
        score_mod.FEAT = outdir
        cache, validation_paths, captures = eval_cache_for(cat)
        val_images = []
        for p in validation_paths:
            with Image.open(p) as im:
                val_images.append(np.asarray(im.convert("RGB")))
        test_images = []
        for c in captures:
            with Image.open(c.image) as im:
                test_images.append(np.asarray(im.convert("RGB")))
        pool = np.load(outdir / "train_pool.npy")
        mu = pool.astype(np.float32).mean(0)
        v = Variant(pool=pool, pool_mean=mu, bank_size=BANK, seed=42)
        deep_val = deep_maps(FeatStore("val"), v)
        deep_test = deep_maps(FeatStore("test"), v)
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, [im.astype(np.float32) for im in val_images])
        branches = {}
        for bname, fn in (("lumdark", None), ("pc_dark", "dark"), ("pc_bright", "bright")):
            if fn == "dark":
                ref = [perchannel_dark(im) for im in val_images]
                tst = [perchannel_dark(im) for im in test_images]
            elif fn == "bright":
                ref = [perchannel_dark(255 - im) for im in val_images]
                tst = [perchannel_dark(255 - im) for im in test_images]
            else:
                ref = tst = None
            if ref is not None:
                st = _summary(np.concatenate([m.ravel() for m in ref]))
                tst_std = [(m - st[0]) / st[1] for m in tst]
            maps = []
            for i, (deep, image) in enumerate(zip(deep_test, test_images, strict=True)):
                parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
                if bname == "lumdark":
                    branch = parts["dark"]
                else:
                    branch = tst_std[i]
                maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * branch, 5, 99.9), 1.5))
            single = evaluate_single_view(cache, maps, f"{cat}_{bname}")
            six = evaluate_single_view(cache, maps, f"{cat}_{bname}+six", six_view=True)
            branches[bname] = {"single": single["au_pro_mean"], "changed": single["changed_light_au_pro"],
                               "six": six["au_pro_mean"], "tiny": single["tiny_pro_mean"]}
            print(f"{cat} {bname:10s} single[{brief(single)}] six[{brief(six)}]", flush=True)
            del maps
        results[cat] = {**branches, "_done": True, "seconds": time.perf_counter() - ct0}
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        del deep_val, deep_test, val_images, test_images
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
