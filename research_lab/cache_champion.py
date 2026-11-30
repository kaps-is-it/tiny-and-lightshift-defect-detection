"""Build a raw cache for champion reproduction experiments (Can, MVTec AD 2).

Fits the champion PatchDetector + BranchFusion exactly as
``local_contrast.ensemble_maps.fit_champion`` does, then caches:

* raw (unsmoothed, unfused) deep anomaly maps for every validation/test image,
* source images (uint8), masks, scene ids, lighting ids,
* fitted BranchFusion statistics per seed,
* training/validation image lists.

Nothing in the source project is modified. Cache goes to research_lab/cache/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from local_contrast.detail_branch import BranchFusion
from local_contrast.detector import PatchDetector
from local_contrast.run_experiment import (
    load_splits,
    predict_map,
    read_image,
    training_batches,
    training_views,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
CACHE = ROOT / "research_lab" / "cache"
TILE, BATCH = 256, 32
DEVICE = "cuda"
SEEDS = (42, 7, 99)
CATEGORY = "can"

# --- raw champion recipe constants (must match local_contrast.ensemble_maps) ---
CHAMP_SMOOTH = 2.0
CHAMP_WEIGHT = 0.75
CHAMP_POLARITY = "dark"
CHAMP_EPS = 1.0
POST_FILTER = 5
POST_PERCENTILE = 99.5
ROUNDTRIP_SCALE = 2.0
ENSEMBLE_SEEDS = (42, 7, 99)


def main() -> None:
    t0 = time.perf_counter()
    training, validation, captures = load_splits(DATASET, CATEGORY, 42)
    print(f"training={len(training)} validation={len(validation)} captures={len(captures)}", flush=True)

    CACHE.mkdir(parents=True, exist_ok=True)

    val_images = [np.asarray(read_image(p), dtype=np.float32) for p in validation]
    test_images = [np.asarray(read_image(c.image), dtype=np.float32) for c in captures]
    val_img_u8 = [im.astype(np.uint8) for im in val_images]
    test_img_u8 = [im.astype(np.uint8) for im in test_images]

    test_masks = []
    for c in captures:
        if c.mask:
            with Image.open(c.mask) as t:
                test_masks.append((np.asarray(t) != 0))
        else:
            test_masks.append(None)

    meta = {
        "category": CATEGORY,
        "dataset": str(DATASET),
        "seeds": SEEDS,
        "tile": TILE,
        "batch": BATCH,
        "training": [p.relative_to(DATASET).as_posix() for p in training],
        "validation": [p.relative_to(DATASET).as_posix() for p in validation],
        "captures": [
            {
                "image": c.image.relative_to(DATASET).as_posix(),
                "scene": c.scene,
                "lighting": c.lighting,
                "mask": c.mask.relative_to(DATASET).as_posix() if c.mask else None,
                "is_defective": c.mask is not None,
            }
            for c in captures
        ],
        "champion": {
            "smooth": CHAMP_SMOOTH, "weight": CHAMP_WEIGHT, "polarity": CHAMP_POLARITY,
            "eps": CHAMP_EPS, "post_filter": POST_FILTER, "post_percentile": POST_PERCENTILE,
            "roundtrip_scale": ROUNDTRIP_SCALE, "radius": None, "mode": "zscore",
        },
    }
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # store images once (uint8) + masks
    np.savez_compressed(CACHE / "val_images.npz", *val_img_u8)
    np.savez_compressed(CACHE / "test_images.npz", *test_img_u8)
    np.savez(
        CACHE / "test_masks.npz",
        **{f"m{i}": (m if m is not None else np.zeros((1, 1), bool)) for i, m in enumerate(test_masks)},
    )
    (CACHE / "test_mask_present.json").write_text(json.dumps([m is not None for m in test_masks]), encoding="utf-8")

    for seed in SEEDS:
        ts = time.perf_counter()
        det = PatchDetector(DEVICE, 4096, seed)
        det.fit(training_batches(training_views(training, False, seed), TILE, BATCH))
        print(f"[seed {seed}] fitted in {time.perf_counter() - ts:.0f}s", flush=True)

        val_maps = [predict_map(det, Image.fromarray(im.astype(np.uint8)), TILE, BATCH) for im in val_images]
        fusion = BranchFusion(radius=None, eps=CHAMP_EPS).fit(val_maps, val_images)

        test_maps = [predict_map(det, Image.fromarray(im.astype(np.uint8)), TILE, BATCH) for im in test_images]

        np.savez_compressed(
            CACHE / f"seed{seed}_val_maps.npz",
            **{f"v{i}": m.astype(np.float16) for i, m in enumerate(val_maps)},
        )
        np.savez_compressed(
            CACHE / f"seed{seed}_test_maps.npz",
            **{f"t{i}": m.astype(np.float16) for i, m in enumerate(test_maps)},
        )
        fusion_state = {
            "deep": fusion._deep_stats,
            "dark": fusion._branch_stats["dark"],
            "bright": fusion._branch_stats["bright"],
            "radius": fusion.radius, "eps": fusion.eps, "mode": fusion.mode,
        }
        (CACHE / f"seed{seed}_fusion.json").write_text(json.dumps(fusion_state), encoding="utf-8")
        print(f"[seed {seed}] cached val+test maps ({time.perf_counter() - ts:.0f}s total)", flush=True)

    print(f"done in {time.perf_counter() - t0:.0f}s -> {CACHE}", flush=True)


if __name__ == "__main__":
    main()
