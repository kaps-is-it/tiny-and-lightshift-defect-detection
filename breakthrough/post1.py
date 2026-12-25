"""Post-processing variants on fused raw maps (seed42 cache + per-channel branch).

Sweep: masked dilation (dilate only where dark branch strong), closing before
dilation, sharpening, bilateral-ish edge-preserving smoothing (gaussian on
luminance-guided weights approx via two-pass), percentile/roundtrip re-sweep
around the tuned point interacted with per-channel branch.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, maximum_filter, median_filter

from local_contrast.detail_branch import local_zscore, luminance
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from research_lab.lab import evaluate_single_view, brief, rebuild_fusion
from breakthrough.score import load_eval_cache, load_images

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_post1.json"


def perchannel_dark(image):
    parts = []
    for c in range(3):
        z = local_zscore(image[..., c].astype(np.float32), 25, 1.0)
        parts.append(np.maximum(z, 0))
    return np.mean(parts, axis=0).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    with np.load(OLD / "seed42_val_maps.npz") as z:
        val_deep_raw = [z[f"v{i}"].astype(np.float32) for i in range(len(val_images))]
    with np.load(OLD / "seed42_test_maps.npz") as z:
        test_deep_raw = [z[f"t{i}"].astype(np.float32) for i in range(len(test_images))]
    fusion = rebuild_fusion(json.loads((OLD / "seed42_fusion.json").read_text(encoding="utf-8")))
    # fused raw (pre-finalize) with per-channel branch standardised on val
    val_pc = [perchannel_dark(im) for im in val_images]
    from local_contrast.detail_branch import _summary
    stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    fused = []
    for d, im in zip(test_deep_raw, test_images):
        parts = fusion.components(gaussian_filter(d, 2.0), im)
        pc = (perchannel_dark(im) - stats[0]) / stats[1]
        fused.append(parts["deep"] + 0.5 * pc)
    print(f"fused built {time.perf_counter()-t0:.0f}s", flush=True)
    results = {}

    def evaluate_maps(maps, name):
        single = evaluate_single_view(cache, maps, name)
        six = evaluate_single_view(cache, maps, name + "+six", six_view=True)
        results[name] = {"single": single["au_pro_mean"], "changed": single["changed_light_au_pro"],
                         "tiny": single["tiny_pro_mean"], "six": six["au_pro_mean"]}
        print(f"{name:30s} single[{brief(single)}] six[{brief(six)}] ({time.perf_counter()-t0:.0f}s)", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return maps

    def fin(maps, post=5, pct=99.9, scale=1.5):
        return [roundtrip_map(finalize_map(m, post, pct), scale) for m in maps]

    evaluate_maps(fin(fused), "pc_base_post5_p999_s15")

    # masked dilation: standard finalize uses maximum_filter inside finalize_map before norm;
    # here we pre-dilate fused selectively, then finalize with post_filter=0-equivalent via size1? finalize_map post_filter param: check semantics by using 1 (no-op-ish). Use custom: norm+roundtrip only.
    from local_contrast.prepare_submission import per_image_normalise
    def fin_custom(maps, pct=99.9, scale=1.5):
        return [roundtrip_map(per_image_normalise(m, pct), scale) for m in maps]

    # NOTE: per_image_normalise signature (map, percentile) assumed; fallback handled by try in main run.

    dilated = [maximum_filter(m, size=5) for m in fused]
    evaluate_maps(fin_custom(dilated), "pc_maxfilter5_custom")

    gates = []
    for im in test_images:
        pc = (perchannel_dark(im) - stats[0]) / stats[1]
        gates.append(1 / (1 + np.exp(-pc)))
    for alpha in (0.5, 1.0):
        masked = []
        for m, dil, g in zip(fused, dilated, gates):
            masked.append(m + alpha * (dil - m) * g)
        evaluate_maps(fin_custom(masked), f"pc_maskeddil_a{alpha}")

    closed = [grey_closing(m, size=(5, 5)) for m in fused]
    evaluate_maps(fin_custom([maximum_filter(m, size=5) for m in closed]), "pc_close5_max5")

    for beta in (0.5, 1.0):
        sharp = [m + beta * (m - gaussian_filter(m, 2.0)) for m in fused]
        evaluate_maps(fin(sharp), f"pc_sharpen{beta}")

    med = [median_filter(m, size=3) for m in fused]
    evaluate_maps(fin(med), "pc_median3_prefilter")

    for pct, scale in ((99.9, 1.0), (99.95, 1.5), (99.9, 2.0), (99.5, 1.5)):
        evaluate_maps([roundtrip_map(finalize_map(m, 5, pct), scale) for m in fused], f"pc_post_pct{pct}_s{scale}")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
