"""Shared helpers to rebuild champion maps from the raw cache and evaluate variants."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

from local_contrast.benchmark import summarise_by_light
from local_contrast.detail_branch import BranchFusion, luminance
from local_contrast.evaluation import ImageResult
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "research_lab" / "cache"

CHAMP_SMOOTH = 2.0
CHAMP_WEIGHT = 0.75
CHAMP_POLARITY = "dark"
POST_FILTER = 5
POST_PERCENTILE = 99.5
ROUNDTRIP_SCALE = 2.0
ENSEMBLE_SEEDS = (42, 7, 99)


def load_meta() -> dict:
    return json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))


def _load_npz(path: Path, key_prefix: str, n: int) -> list[np.ndarray]:
    with np.load(path) as z:
        return [np.asarray(z[f"{key_prefix}{i}"], dtype=np.float32) for i in range(n)]


def load_cache() -> dict:
    meta = load_meta()
    n_val = len(meta["validation"])
    n_test = len(meta["captures"])
    cache = {"meta": meta}
    cache["val_images"] = [np.asarray(a, dtype=np.uint8) for a in np.load(CACHE / "val_images.npz").values()]
    cache["test_images"] = [np.asarray(a, dtype=np.uint8) for a in np.load(CACHE / "test_images.npz").values()]
    present = json.loads((CACHE / "test_mask_present.json").read_text())
    masks_npz = np.load(CACHE / "test_masks.npz")
    test_masks = []
    for i, p in enumerate(present):
        test_masks.append(np.asarray(masks_npz[f"m{i}"], dtype=bool) if p else None)
    cache["test_masks"] = test_masks
    cache["present"] = present
    cache["seeds"] = {}
    for seed in meta["seeds"]:
        fusion_state = json.loads((CACHE / f"seed{seed}_fusion.json").read_text())
        cache["seeds"][seed] = {
            "val_maps": _load_npz(CACHE / f"seed{seed}_val_maps.npz", "v", n_val),
            "test_maps": _load_npz(CACHE / f"seed{seed}_test_maps.npz", "t", n_test),
            "fusion_state": fusion_state,
        }
    return cache


def rebuild_fusion(state: dict) -> BranchFusion:
    fusion = BranchFusion(radius=state["radius"], eps=state["eps"], mode=state["mode"])
    fusion._deep_stats = tuple(state["deep"])
    fusion._branch_stats = {"dark": tuple(state["dark"]), "bright": tuple(state["bright"])}
    fusion._fitted = True
    return fusion


def dark_zscore_map(image_u8: np.ndarray, radius: int = 25, eps: float = 1.0) -> np.ndarray:
    """The project's local dark z-score detail branch, reimplemented for ablation."""
    lum = luminance(image_u8.astype(np.float32))
    mean = uniform_filter(lum, size=radius, mode="reflect")
    mean_sq = uniform_filter(lum * lum, size=radius, mode="reflect")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return (mean - lum) / (np.sqrt(var) + eps)


def champion_final_map(raw_deep: np.ndarray, image_u8: np.ndarray, fusion: BranchFusion,
                       *, smooth: float = CHAMP_SMOOTH, weight: float = CHAMP_WEIGHT,
                       polarity: str = CHAMP_POLARITY, post_filter: int = POST_FILTER,
                       percentile: float = POST_PERCENTILE, scale: float = ROUNDTRIP_SCALE) -> np.ndarray:
    d = gaussian_filter(raw_deep, smooth) if smooth > 0 else raw_deep
    fused = fusion.fuse(d, image_u8.astype(np.float32), weight, polarity)
    return roundtrip_map(finalize_map(fused, post_filter, percentile), scale)


def seed_final_maps(cache: dict, seed: int, index: int, kind: str = "test", **kw) -> np.ndarray:
    raw = cache["seeds"][seed][f"{kind}_maps"][index]
    img = cache["test_images"][index] if kind == "test" else cache["val_images"][index]
    fusion = rebuild_fusion(cache["seeds"][seed]["fusion_state"])
    return champion_final_map(raw, img, fusion, **kw)


def scene_mean(maps_per_capture: list[np.ndarray], scenes: list[str]) -> list[np.ndarray]:
    by_scene = defaultdict(list)
    for i, s in enumerate(scenes):
        by_scene[s].append(i)
    out = [None] * len(maps_per_capture)
    for scene, idxs in by_scene.items():
        mean = sum(maps_per_capture[i] for i in idxs) / len(idxs)
        for i in idxs:
            out[i] = mean
    return out


def evaluate_single_view(cache: dict, maps: list[np.ndarray], name: str = "variant",
                         six_view: bool = False) -> dict:
    meta = cache["meta"]
    captures = meta["captures"]
    scenes = [c["scene"] for c in captures]
    lights = [c["lighting"] for c in captures]
    use = scene_mean(maps, scenes) if six_view else maps
    by_light = defaultdict(list)
    for i, c in enumerate(captures):
        m = use[i]
        light = c["lighting"]
        if six_view:
            light = light  # scene mean applied to every light, as in multiview
        by_light[light].append(ImageResult(
            Path(c["image"]).name, c["scene"], c["lighting"], cache["present"][i],
            float(m.max()), m, cache["test_masks"][i],
        ))
    summary = summarise_by_light(by_light)
    changed = [summary["per_light"][l]["au_pro_05"] for l in summary["per_light"] if l != "regular"]
    summary["changed_light_au_pro"] = float(np.mean(changed)) if changed else float("nan")
    summary["name"] = name
    return summary


def ensemble_seed_maps(cache: dict, seeds=ENSEMBLE_SEEDS, kind: str = "test", **kw) -> list[np.ndarray]:
    n = len(cache["meta"]["captures"]) if kind == "test" else len(cache["meta"]["validation"])
    per_seed = [[seed_final_maps(cache, s, i, kind, **kw) for i in range(n)] for s in seeds]
    return [sum(per_seed[s][i] for s in range(len(seeds))) / len(seeds) for i in range(n)]


def brief(summary: dict) -> str:
    return (f"all={summary['au_pro_mean']*100:6.2f}% changed={summary['changed_light_au_pro']*100:6.2f}% "
            f"worst={summary['au_pro_worst']*100:6.2f}% tiny={summary['tiny_pro_mean']*100:6.2f}% "
            f"dpct={summary['defect_percentile']:6.2f}")
