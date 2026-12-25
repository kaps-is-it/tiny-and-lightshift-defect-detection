"""Pixel round 3 v2 (memory-light): per-channel refinements in two batches.

Batch A (no Lab): pc_mean25, pc_mean_L, pc_multiradius, pc_r13, pc_r51, pc_max25.
Batch B (Lab/opponent): lab_combo, labL_only, opp_combo, pc_plus_opp.
Quantile stats from strided pixel subsamples of val parts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from local_contrast.detail_branch import local_zscore, luminance
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from research_lab.lab import evaluate_single_view, brief, rebuild_fusion
from breakthrough.score import load_eval_cache

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_pixel3.json"


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


def zc(ch, r=25, eps=1.0):
    return local_zscore(ch.astype(np.float32), r, eps)


def parts_basic(image: np.ndarray) -> dict[str, np.ndarray]:
    R, G, B = image[..., 0], image[..., 1], image[..., 2]
    lum = luminance(image.astype(np.float32))
    p = {}
    for tag, ch in (("R", R), ("G", G), ("B", B)):
        p[f"dark_{tag}"] = np.maximum(zc(ch), 0)
        p[f"dark_{tag}13"] = np.maximum(zc(ch, 13), 0)
        p[f"dark_{tag}51"] = np.maximum(zc(ch, 51), 0)
    p["dark_L"] = np.maximum(zc(lum), 0)
    return p


def parts_lab(image: np.ndarray) -> dict[str, np.ndarray]:
    from skimage.color import rgb2lab
    R, G, B = image[..., 0], image[..., 1], image[..., 2]
    lab = rgb2lab(image / 255.0)
    return {
        "dark_LabL": np.maximum(zc(lab[..., 0] * 2.55), 0),
        "abs_a": np.abs(zc(lab[..., 1] * 2.55 + 128)),
        "abs_b": np.abs(zc(lab[..., 2] * 2.55 + 128)),
        "abs_RmG": np.abs(zc((R.astype(np.float32) - G) / 2 + 128)),
        "abs_BmG": np.abs(zc((B.astype(np.float32) - G) / 2 + 128)),
        "dark_L": np.maximum(zc(luminance(image.astype(np.float32))), 0),
        "dark_R": np.maximum(zc(R), 0),
        "dark_G": np.maximum(zc(G), 0),
        "dark_B": np.maximum(zc(B), 0),
    }


COMBOS_A = {
    "pc_mean25": ["dark_R", "dark_G", "dark_B"],
    "pc_mean_L": ["dark_R", "dark_G", "dark_B", "dark_L"],
    "pc_multiradius": ["dark_R", "dark_G", "dark_B", "dark_R13", "dark_G13", "dark_B13", "dark_R51", "dark_G51", "dark_B51"],
    "pc_r13": ["dark_R13", "dark_G13", "dark_B13"],
    "pc_r51": ["dark_R51", "dark_G51", "dark_B51"],
}
COMBOS_B = {
    "lab_combo": ["dark_LabL", "abs_a", "abs_b"],
    "labL_only": ["dark_LabL"],
    "opp_combo": ["dark_L", "abs_RmG", "abs_BmG"],
    "pc_plus_opp": ["dark_R", "dark_G", "dark_B", "abs_RmG", "abs_BmG"],
}


def stats_from_samples(samples: dict[str, list[np.ndarray]]) -> dict[str, tuple[float, float]]:
    out = {}
    for k, chunks in samples.items():
        v = np.concatenate(chunks)
        out[k] = (float(np.median(v)), float(max(np.percentile(v, 99) - np.percentile(v, 50), 1e-6)))
    return out


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    with np.load(OLD / "seed42_test_maps.npz") as z:
        test_deep_raw = [z[f"t{i}"].astype(np.float32) for i in range(len(test_images))]
    fusion = rebuild_fusion(json.loads((OLD / "seed42_fusion.json").read_text(encoding="utf-8")))
    test_deep_std = [fusion.components(gaussian_filter(d, 2.0), im.astype(np.float32))["deep"].astype(np.float16)
                     for d, im in zip(test_deep_raw, test_images)]
    del test_deep_raw
    results = {}

    def evaluate_maps(maps16, name):
        maps = [m.astype(np.float32) for m in maps16]
        single = evaluate_single_view(cache, maps, name)
        six = evaluate_single_view(cache, maps, name + "+six", six_view=True)
        results[name] = {"single": single["au_pro_mean"], "changed": single["changed_light_au_pro"],
                         "tiny": single["tiny_pro_mean"], "six": six["au_pro_mean"]}
        print(f"{name:28s} single[{brief(single)}] six[{brief(six)}] ({time.perf_counter()-t0:.0f}s)", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def run_batch(combos, parts_fn, label):
        # stats pass over val (subsampled)
        samples: dict[str, list[np.ndarray]] = {}
        for im in val_images:
            p = parts_fn(im)
            for k, v in p.items():
                samples.setdefault(k, []).append(v.ravel()[::37].astype(np.float32))
        stats = stats_from_samples(samples)
        del samples
        all_combos = list(combos.items())
        if label == "A":
            all_combos.append(("pc_max25", (["dark_R", "dark_G", "dark_B"], "max")))
        for name, spec in all_combos:
            if isinstance(spec, tuple):
                keys, agg = spec
            else:
                keys, agg = spec, "mean"
            maps = []
            for i, im in enumerate(test_images):
                p = parts_fn(im)
                deep = test_deep_std[i].astype(np.float32)
                parts_std = [(p[k].astype(np.float32) - stats[k][0]) / stats[k][1] for k in keys]
                branch = np.max(parts_std, axis=0) if agg == "max" else np.mean(parts_std, axis=0)
                fused = deep + 0.5 * branch
                maps.append(roundtrip_map(finalize_map(fused, 5, 99.9), 1.5).astype(np.float16))
                if (i + 1) % 40 == 0:
                    print(f" batch{label} {name} {i+1}/{len(test_images)} {time.perf_counter()-t0:.0f}s", flush=True)
            evaluate_maps(maps, f"{name}_w0.5")
            del maps

    run_batch(COMBOS_A, parts_basic, "A")
    run_batch(COMBOS_B, parts_lab, "B")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
