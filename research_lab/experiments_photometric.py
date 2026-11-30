"""Photometric preprocessing screen on the champion Can pipeline (GPU re-inference).

Applies a transform consistently to training / validation / test images, re-fits
the PatchDetector bank + BranchFusion, and scores with the project evaluator.
Single seed 42 screen; baseline reproduces ~64.09% all-light AU-PRO.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:
    cv2 = None

from local_contrast.benchmark import summarise_by_light
from local_contrast.detail_branch import BranchFusion
from local_contrast.detector import PatchDetector
from local_contrast.evaluation import ImageResult
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import (
    load_splits, predict_map, read_image, training_batches, training_views,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "research_lab" / "results"
TILE, BATCH = 256, 32
DEVICE = "cuda"
SEED = 42
WEIGHT = 0.75
CHAMP_SMOOTH = 2.0


# ------------------------------------------------------------ transforms ----
def _u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def t_identity(img): return img

def t_luma(img):
    from experiments.baselines.photometric_views import transform_image
    return np.asarray(transform_image(Image.fromarray(img), "luma"))

def t_retinex(img):
    from experiments.baselines.photometric_views import transform_image
    return np.asarray(transform_image(Image.fromarray(img), "retinex"))

def t_gray_world(img):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    scale = means.mean() / means
    return _u8(f * scale[None, None, :])

def t_white_patch(img):
    f = img.astype(np.float32)
    hi = np.percentile(f.reshape(-1, 3), 98, axis=0) + 1e-6
    scale = 255.0 / hi
    return _u8(f * scale[None, None, :])

def t_exposure_match(img, target=128.0):
    f = img.astype(np.float32)
    med = float(np.median(luminance_np(f))) + 1e-6
    return _u8(f * (target / med))

def luminance_np(f):
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]

def t_gamma(img, gamma=1.0):
    f = img.astype(np.float32) / 255.0
    return _u8((f ** gamma) * 255.0)

def t_clahe(img):
    if cv2 is None:
        raise RuntimeError("cv2 required")
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def t_homomorphic(img):
    # log-domain illumination removal on luminance, keep color ratio
    f = img.astype(np.float32) + 1.0
    lum = luminance_np(f)
    log = np.log(lum)
    low = _gaussian(log, 32.0)
    corrected = np.exp(log - low + float(np.median(low)))
    ratio = corrected / np.maximum(lum, 1e-3)
    out = f * ratio[..., None]
    # normalize back to similar exposure
    out *= (np.median(lum) / max(np.median(out), 1e-3))
    return _u8(out - 1.0)

def _gaussian(x, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(x, sigma, mode="reflect")

def t_log_retinex(img, sigma=32.0):
    f = img.astype(np.float32) + 1.0
    lum = luminance_np(f)
    log = np.log(lum)
    ratio = np.exp(log - _gaussian(log, sigma)) / np.maximum(lum, 1e-3)
    out = f * ratio[..., None]
    out *= np.median(lum) / max(np.median(out), 1e-3)
    return _u8(out - 1.0)

def t_specular_suppress(img, val_thresh=245, sat_thresh=25):
    if cv2 is None:
        raise RuntimeError("cv2 required")
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2]; s = hsv[..., 1]
    mask = (v >= val_thresh) & (s <= sat_thresh)
    out = img.copy()
    if mask.any():
        # inpaint specular pixels from surroundings
        out = cv2.inpaint(out, (mask.astype(np.uint8) * 255), 3, cv2.INPAINT_TELEA)
    return out

def t_clip_highlights(img, pct=99.0):
    f = img.astype(np.float32)
    cap = np.percentile(f, pct)
    return _u8(np.minimum(f, cap))

TRANSFORMS = {
    "identity": t_identity,
    "luma": t_luma,
    "retinex": t_retinex,
    "gray_world": t_gray_world,
    "white_patch": t_white_patch,
    "exposure_match": t_exposure_match,
    "gamma0.5": lambda im: t_gamma(im, 0.5),
    "gamma1.5": lambda im: t_gamma(im, 1.5),
    "clahe": t_clahe,
    "homomorphic": t_homomorphic,
    "log_retinex": t_log_retinex,
    "specular_suppress": t_specular_suppress,
    "clip_highlights": t_clip_highlights,
}


def champion_final(fusion, raw_deep, img_u8, smooth=CHAMP_SMOOTH, weight=WEIGHT):
    from scipy.ndimage import gaussian_filter
    d = gaussian_filter(raw_deep, smooth) if smooth > 0 else raw_deep
    fused = fusion.fuse(d, img_u8.astype(np.float32), weight, "dark")
    return roundtrip_map(finalize_map(fused), 2.0)


def run_transform(name, fn, training, validation, captures):
    t0 = time.perf_counter()
    train_t = [np.asarray(fn(np.asarray(read_image(p), dtype=np.uint8))) for p in training]
    det = PatchDetector(DEVICE, 4096, SEED)
    det.fit(training_batches((Image.fromarray(im) for im in train_t), TILE, BATCH))

    val_imgs = [np.asarray(fn(np.asarray(read_image(p), dtype=np.uint8))) for p in validation]
    val_maps = [predict_map(det, Image.fromarray(im), TILE, BATCH) for im in val_imgs]
    fusion = BranchFusion(radius=None, eps=1.0).fit(val_maps, [im.astype(np.float32) for im in val_imgs])

    by_light = defaultdict(list)
    for c in captures:
        img = np.asarray(fn(np.asarray(read_image(c.image), dtype=np.uint8)))
        raw = predict_map(det, Image.fromarray(img), TILE, BATCH)
        m = champion_final(fusion, raw, img)
        mask = None
        if c.mask:
            with Image.open(c.mask) as t:
                mask = np.asarray(t) != 0
        by_light[c.lighting].append(ImageResult(c.image.name, c.scene, c.lighting, c.mask is not None,
                                                float(m.max()), m, mask))
    summary = summarise_by_light(by_light)
    changed = [summary["per_light"][l]["au_pro_05"] for l in summary["per_light"] if l != "regular"]
    summary["changed_light_au_pro"] = float(np.mean(changed))
    summary["name"] = name
    summary["seconds"] = time.perf_counter() - t0
    print(f"{name:18s} all={summary['au_pro_mean']*100:6.2f}% changed={summary['changed_light_au_pro']*100:6.2f}% "
          f"worst={summary['au_pro_worst']*100:6.2f}% tiny={summary['tiny_pro_mean']*100:6.2f}% "
          f"({summary['seconds']:.0f}s)", flush=True)
    return summary


def main():
    training, validation, captures = load_splits(DATASET, "can", SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    import sys
    only = sys.argv[1:] or list(TRANSFORMS)
    for name in only:
        fn = TRANSFORMS[name]
        try:
            results[name] = run_transform(name, fn, training, validation, captures)
        except Exception as e:  # honest failure reporting
            results[name] = {"name": name, "error": repr(e)}
            print(f"{name:18s} ERROR {e!r}", flush=True)
        (OUT / "experiments_photometric.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved {OUT/'experiments_photometric.json'}", flush=True)


if __name__ == "__main__":
    main()
