"""Pixel-branch sweep on cached seed-42 deep maps (Can, single view + six view).

Each variant replaces/augments the champion r25 dark z-score. Standardisation
fits on validation images only; fusion/finalize mirror the tuned diverse
ensemble (extra sigma2, post_filter=5, pct=99.9, roundtrip scale=1.5).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, grey_opening, uniform_filter

from local_contrast.detail_branch import local_zscore, luminance, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from research_lab.lab import evaluate_single_view, brief, rebuild_fusion
from breakthrough.score import load_eval_cache, load_images

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_pixel1.json"


def dark_z(channel: np.ndarray, r: int = 25, eps: float = 1.0) -> np.ndarray:
    return np.maximum(local_zscore(channel, r, eps), 0)


def cfar_dark(lum: np.ndarray, outer: int = 51, inner: int = 11, eps: float = 1.0) -> np.ndarray:
    s_out = uniform_filter(lum, size=outer, mode="reflect") * outer * outer
    s_in = uniform_filter(lum, size=inner, mode="reflect") * inner * inner
    n_out, n_in = outer * outer, inner * inner
    mean_ref = (s_out - s_in) / (n_out - n_in)
    q_out = uniform_filter(lum * lum, size=outer, mode="reflect") * n_out
    q_in = uniform_filter(lum * lum, size=inner, mode="reflect") * n_in
    var_ref = np.maximum((q_out - q_in) / (n_out - n_in) - mean_ref ** 2, 0)
    return np.maximum((mean_ref - lum) / (np.sqrt(var_ref) + eps), 0)


def robust_mad_dark(lum: np.ndarray, r: int = 25, eps: float = 1.0) -> np.ndarray:
    blur = uniform_filter(lum, size=r, mode="reflect")
    mad = uniform_filter(np.abs(lum - blur), size=r, mode="reflect")
    return np.maximum((blur - lum) / (1.4826 * mad + eps), 0)


def dog_dark(lum: np.ndarray) -> np.ndarray:
    surround = uniform_filter(lum, size=51, mode="reflect")
    center = uniform_filter(lum, size=13, mode="reflect")
    mean = uniform_filter(lum, size=25, mode="reflect")
    msq = uniform_filter(lum * lum, size=25, mode="reflect")
    std = np.sqrt(np.maximum(msq - mean ** 2, 0))
    return np.maximum((surround - center) / (std + 1.0), 0)


def blackhat_dark(lum: np.ndarray, size: int = 31) -> np.ndarray:
    return np.maximum(grey_opening(lum, size=(size, size), mode="reflect") - lum, 0)


def frangi_dark(rgb: np.ndarray) -> np.ndarray:
    from skimage.filters import frangi
    inv = 1.0 - luminance(rgb) / 255.0
    return frangi(inv, sigmas=[1, 2, 3], black_ridges=False).astype(np.float32)


def multi_radius_parts(image: np.ndarray) -> dict[str, np.ndarray]:
    lum = luminance(image)
    return {f"r{r}": dark_z(lum, r) for r in (7, 13, 25, 51)}


def variant_maps(name: str, images: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for i, image in enumerate(images):
        lum = luminance(image)
        if name == "dark25":
            m = dark_z(lum, 25)
        elif name == "cfar51_11":
            m = cfar_dark(lum)
        elif name == "robust_mad25":
            m = robust_mad_dark(lum)
        elif name == "dog":
            m = dog_dark(lum)
        elif name == "blackhat31":
            m = blackhat_dark(lum, 31)
        elif name == "blackhat15":
            m = blackhat_dark(lum, 15)
        elif name == "perchannel_rgb":
            m = np.mean([dark_z(image[..., c], 25) for c in range(3)], axis=0)
        elif name == "frangi":
            m = frangi_dark(image)
        elif name in ("multi25_combo",):
            # handled specially in main via parts; placeholder
            m = dark_z(lum, 25)
        else:
            raise ValueError(name)
        out.append(m.astype(np.float16))
        if (i + 1) % 40 == 0:
            print(f"  {name} {i+1}/{len(images)}", flush=True)
    return out


def standardize(branch_maps, stats):
    mu, sd = stats
    return [(m.astype(np.float32) - mu) / sd for m in branch_maps]


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    with np.load(OLD / "seed42_val_maps.npz") as z:
        val_deep_raw = [z[f"v{i}"].astype(np.float32) for i in range(len(val_images))]
    with np.load(OLD / "seed42_test_maps.npz") as z:
        test_deep_raw = [z[f"t{i}"].astype(np.float32) for i in range(len(test_images))]
    fusion = rebuild_fusion(json.loads((OLD / "seed42_fusion.json").read_text(encoding="utf-8")))

    def deep_std(deep_raw_list, images):
        return [fusion.components(gaussian_filter(d, 2.0), im)["deep"] for d, im in zip(deep_raw_list, images)]

    val_deep_std = deep_std(val_deep_raw, val_images)
    test_deep_std = deep_std(test_deep_raw, test_images)

    def finalize(fused_list):
        return [roundtrip_map(finalize_map(f, 5, 99.9), 1.5) for f in fused_list]

    results = {}

    def evaluate_maps(maps, name):
        single = evaluate_single_view(cache, maps, name)
        six = evaluate_single_view(cache, maps, name + "+six", six_view=True)
        results[name] = {"single": single["au_pro_mean"], "changed": single["changed_light_au_pro"],
                         "tiny": single["tiny_pro_mean"], "six": six["au_pro_mean"]}
        print(f"{name:28s} single[{brief(single)}] six[{brief(six)}] ({time.perf_counter()-t0:.0f}s)", flush=True)
        return maps

    # control: tuned dark (w0.5) via fusion dark component
    def dark_branch(images):
        return [fusion.components(gaussian_filter(d, 2.0), im)["dark"]
                for d, im in zip(test_deep, images)] if False else None

    test_dark = [fusion.components(gaussian_filter(d, 2.0), im)["dark"] for d, im in zip(test_deep_raw, test_images)]
    tuned_dark_maps = evaluate_maps(finalize([d + 0.5 * b for d, b in zip(test_deep_std, test_dark)]), "ctrl_dark25_w0.5")

    variant_names = ["dark25", "cfar51_11", "robust_mad25", "dog", "blackhat31", "blackhat15", "perchannel_rgb", "frangi"]
    branch_store = {}
    for name in variant_names:
        vt0 = time.perf_counter()
        val_branch = variant_maps(name, val_images)
        test_branch = variant_maps(name, test_images)
        stats = _summary(np.concatenate([m.ravel() for m in val_branch]))
        test_std = standardize(test_branch, stats)
        branch_store[name] = (test_std, stats)
        for w in (0.5,):
            maps = evaluate_maps(finalize([d + w * b for d, b in zip(test_deep_std, test_std)]), f"{name}_w{w}")
            if name in ("cfar51_11", "robust_mad25", "perchannel_rgb", "frangi"):
                blend = [(a + b) / 2 for a, b in zip(maps, tuned_dark_maps)]
                evaluate_maps(blend, f"blend_{name}_w{w}")
        print(f"  [{name} branch+eval {time.perf_counter()-vt0:.0f}s]", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # multi-radius: standardized parts averaged
    print("multi-radius parts...", flush=True)
    val_parts = [multi_radius_parts(im) for im in val_images]
    test_parts = [multi_radius_parts(im) for im in test_images]
    part_stats = {}
    test_std_parts = {}
    for r in (7, 13, 25, 51):
        stats = _summary(np.concatenate([p[f"r{r}"].ravel() for p in val_parts]))
        part_stats[r] = stats
        test_std_parts[r] = standardize([p[f"r{r}"] for p in test_parts], stats)
    for combo_name, radii in (("multi_7_13_25_51", (7, 13, 25, 51)), ("multi_13_25_51", (13, 25, 51)), ("multi_7_25", (7, 25))):
        branch = [np.mean([test_std_parts[r][i] for r in radii], axis=0) for i in range(len(test_images))]
        maps = evaluate_maps(finalize([d + 0.5 * b for d, b in zip(test_deep_std, branch)]), f"{combo_name}_w0.5")
        blend = [(a + b) / 2 for a, b in zip(maps, tuned_dark_maps)]
        evaluate_maps(blend, f"blend_{combo_name}")

    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("DONE", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
