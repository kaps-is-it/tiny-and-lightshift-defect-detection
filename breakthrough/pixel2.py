"""Pixel-branch round 2: corrected black-hat, sigma-clipped annulus,
sector-median annulus, Gaussian multi-scale bandpass, channel screen.
Same harness as pixel1 (seed42 deep, tuned finalize, w=0.5 primary).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, uniform_filter

from local_contrast.detail_branch import local_zscore, luminance, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from research_lab.lab import evaluate_single_view, brief, rebuild_fusion
from breakthrough.score import load_eval_cache, load_images
from breakthrough.pixel1 import dark_z

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_pixel2.json"


def annulus_stats(lum, outer=51, inner=11):
    so = uniform_filter(lum, size=outer, mode="reflect") * outer * outer
    si = uniform_filter(lum, size=inner, mode="reflect") * inner * inner
    no, ni = outer * outer, inner * inner
    mean = (so - si) / (no - ni)
    qo = uniform_filter(lum * lum, size=outer, mode="reflect") * no
    qi = uniform_filter(lum * lum, size=inner, mode="reflect") * ni
    var = np.maximum((qo - qi) / (no - ni) - mean ** 2, 0)
    return mean, np.sqrt(var)


def clipped_annulus_dark(lum, outer=51, inner=11, iters=2, eps=1.0):
    x = lum
    for _ in range(iters):
        mean, std = annulus_stats(x, outer, inner)
        x = np.clip(lum, mean - 2 * std, mean + 2 * std)
    mean, std = annulus_stats(x, outer, inner)
    return np.maximum((mean - lum) / (std + eps), 0)


def sector_median_dark(lum, outer=51, inner=11, eps=1.0):
    pad = outer // 2
    img = np.pad(lum, pad, mode="reflect")
    integ = np.zeros((img.shape[0] + 1, img.shape[1] + 1), dtype=np.float64)
    integ[1:, 1:] = np.cumsum(np.cumsum(img, axis=0), axis=1)
    h2, g2 = outer // 2, inner // 2
    H, W = lum.shape

    def rect_sum(y0, y1, x0, x1):
        # pixel-relative coords in padded image: center at (i+pad, j+pad)
        return (integ[y1 + pad + 1, x1 + pad + 1] - integ[y0 + pad, x1 + pad + 1]
                - integ[y1 + pad + 1, x0 + pad] + integ[y0 + pad, x0 + pad])

    # Build sector mean maps via shifted integral slices (vectorised per sector)
    def sector_mean(dy0, dy1, dx0, dx1):
        # sum over rows [dy0,dy1) cols [dx0,dx1) relative to center, for every pixel
        y1 = dy1 + pad; x1 = dx1 + pad
        # integ indices for pixel (i,j): rows i+dy0+pad .. i+dy1+pad-1 inclusive
        A = integ[y1 + 1:y1 + 1 + H, x1 + 1:x1 + 1 + W]
        B = integ[dy0 + pad:dy0 + pad + H, x1 + 1:x1 + 1 + W]
        C = integ[y1 + 1:y1 + 1 + H, dx0 + pad:dx0 + pad + W]
        D = integ[dy0 + pad:dy0 + pad + H, dx0 + pad:dx0 + pad + W]
        area = (dy1 - dy0) * (dx1 - dx0)
        return (A - B - C + D) / area

    sectors = [
        sector_mean(-h2, -g2, -h2, -g2), sector_mean(-h2, -g2, g2, h2),
        sector_mean(g2, h2, -h2, -g2), sector_mean(g2, h2, g2, h2),
        sector_mean(-h2, -g2, -g2, g2), sector_mean(g2, h2, -g2, g2),
        sector_mean(-g2, g2, -h2, -g2), sector_mean(-g2, g2, g2, h2),
    ]
    bg = np.median(np.stack(sectors), axis=0)
    _, std = annulus_stats(lum, outer, inner)
    return np.maximum((bg - lum) / (std + eps), 0)


def blackhat_dark(lum, size=21):
    closed = grey_closing(lum, size=(size, size), mode="reflect")
    return np.maximum(closed - lum, 0)


def blackhat_scaled_dark(lum, size=21):
    _, std = annulus_stats(lum, 51, 11)
    closed = grey_closing(lum, size=(size, size), mode="reflect")
    return np.maximum((closed - lum) / (std + 1.0), 0)


def gauss_band(lum, s_lo, s_hi):
    return gaussian_filter(lum, s_hi, mode="reflect") - gaussian_filter(lum, s_lo, mode="reflect")


def channel_map(image, name):
    if name == "chan_G":
        ch = image[..., 1]
    elif name == "chan_mean":
        ch = image.mean(axis=-1)
    elif name == "chan_V":
        ch = image.max(axis=-1)
    elif name == "chan_Lstar":
        from skimage.color import rgb2lab
        ch = rgb2lab(image / 255.0)[..., 0] * 2.55
    elif name == "chan_lum_blur1":
        ch = gaussian_filter(luminance(image), 1.0, mode="reflect")
    else:
        raise ValueError(name)
    return dark_z(ch.astype(np.float32), 25)


def variant_maps(name, images):
    out = []
    for i, image in enumerate(images):
        lum = luminance(image)
        if name == "clipped_annulus":
            m = clipped_annulus_dark(lum)
        elif name == "sector_median":
            m = sector_median_dark(lum)
        elif name == "blackhat21":
            m = blackhat_dark(lum, 21)
        elif name == "blackhat31":
            m = blackhat_dark(lum, 31)
        elif name == "blackhat21_scaled":
            m = blackhat_scaled_dark(lum, 21)
        elif name.startswith("chan_"):
            m = channel_map(image, name)
        else:
            raise ValueError(name)
        out.append(m.astype(np.float16))
        if (i + 1) % 40 == 0:
            print(f"  {name} {i+1}/{len(images)}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    with np.load(OLD / "seed42_val_maps.npz") as z:
        val_deep_raw = [z[f"v{i}"].astype(np.float32) for i in range(len(val_images))]
    with np.load(OLD / "seed42_test_maps.npz") as z:
        test_deep_raw = [z[f"t{i}"].astype(np.float32) for i in range(len(test_images))]
    fusion = rebuild_fusion(json.loads((OLD / "seed42_fusion.json").read_text(encoding="utf-8")))
    test_deep_std = [fusion.components(gaussian_filter(d, 2.0), im)["deep"] for d, im in zip(test_deep_raw, test_images)]
    test_dark = [fusion.components(gaussian_filter(d, 2.0), im)["dark"] for d, im in zip(test_deep_raw, test_images)]

    def finalize(fused):
        return [roundtrip_map(finalize_map(f, 5, 99.9), 1.5) for f in fused]

    results = {}

    def evaluate_maps(maps, name):
        single = evaluate_single_view(cache, maps, name)
        six = evaluate_single_view(cache, maps, name + "+six", six_view=True)
        results[name] = {"single": single["au_pro_mean"], "changed": single["changed_light_au_pro"],
                         "tiny": single["tiny_pro_mean"], "six": six["au_pro_mean"]}
        print(f"{name:30s} single[{brief(single)}] six[{brief(six)}] ({time.perf_counter()-t0:.0f}s)", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return maps

    tuned_dark_maps = evaluate_maps(finalize([d + 0.5 * b for d, b in zip(test_deep_std, test_dark)]), "ctrl_dark25_w0.5")

    def run(name, val_branch, test_branch, blend=True):
        stats = _summary(np.concatenate([m.ravel() for m in val_branch]))
        test_std = [(m.astype(np.float32) - stats[0]) / stats[1] for m in test_branch]
        maps = evaluate_maps(finalize([d + 0.5 * b for d, b in zip(test_deep_std, test_std)]), f"{name}_w0.5")
        if blend:
            evaluate_maps([(a + b) / 2 for a, b in zip(maps, tuned_dark_maps)], f"blend_{name}")
        return maps

    for name in ("clipped_annulus", "sector_median", "blackhat21", "blackhat31", "blackhat21_scaled",
                 "chan_G", "chan_mean", "chan_V", "chan_Lstar", "chan_lum_blur1"):
        run(name, variant_maps(name, val_images), variant_maps(name, test_images))

    # Gaussian bandpass multi-scale: per-scale standardise, max across scales
    print("gauss bandpass...", flush=True)
    pairs = [(1.2, 3.0), (2.0, 5.0), (3.2, 8.0)]
    val_scales, test_scales = [], []
    for s_lo, s_hi in pairs:
        val_scales.append([gauss_band(luminance(im), s_lo, s_hi).astype(np.float16) for im in val_images])
        test_scales.append([gauss_band(luminance(im), s_lo, s_hi).astype(np.float16) for im in test_images])
    test_std_scales = []
    for li in range(len(pairs)):
        stats = _summary(np.concatenate([m.ravel() for m in val_scales[li]]))
        test_std_scales.append([(m.astype(np.float32) - stats[0]) / stats[1] for m in test_scales[li]])
    for agg in ("max", "mean"):
        if agg == "max":
            branch = [np.max([test_std_scales[l][i] for l in range(3)], axis=0) for i in range(len(test_images))]
        else:
            branch = [np.mean([test_std_scales[l][i] for l in range(3)], axis=0) for i in range(len(test_images))]
        maps = evaluate_maps(finalize([d + 0.5 * b for d, b in zip(test_deep_std, branch)]), f"gaussband_{agg}_w0.5")
        evaluate_maps([(a + b) / 2 for a, b in zip(maps, tuned_dark_maps)], f"blend_gaussband_{agg}")

    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
