"""Replay the three-member Can ensemble from cached feature maps."""
from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from research_lab.experiments_cached import combine, finalize, grad_map
from research_lab.lab import (
    CACHE,
    CHAMP_SMOOTH,
    ENSEMBLE_SEEDS,
    ROOT,
    brief,
    evaluate_single_view,
    load_meta,
    rebuild_fusion,
)

FINAL_SETTINGS = {"post_filter": 5, "percentile": 99.9, "scale": 1.5}
MEMBERS = {
    "dark": {"weight": 0.5, "polarity": "dark"},
    "gradient": {"weight": 0.5, "polarity": "dark", "extra": {"grad": 0.25}},
    "both": {"weight": 0.5, "polarity": "both"},
    "both_weight_075": {"weight": 0.75, "polarity": "both"},
}
VARIANTS = {
    "tuned_dark": ("dark",),
    "tuned_gradient": ("gradient",),
    "both_polarities": ("both",),
    "dark_plus_gradient": ("dark", "gradient"),
    "dark_plus_both": ("dark", "both"),
    "diverse_mean": ("dark", "gradient", "both"),
    "diverse_mean_075": ("dark", "gradient", "both_weight_075"),
}


def replay() -> dict:
    meta = load_meta()
    present = json.loads((CACHE / "test_mask_present.json").read_text(encoding="utf-8"))
    with np.load(CACHE / "test_masks.npz") as masks:
        cache = {
            "meta": meta,
            "present": present,
            "test_masks": [masks[f"m{i}"] if has_mask else None for i, has_mask in enumerate(present)],
        }
    fusions = [
        rebuild_fusion(json.loads((CACHE / f"seed{seed}_fusion.json").read_text(encoding="utf-8")))
        for seed in ENSEMBLE_SEEDS
    ]

    member_maps = {name: [] for name in MEMBERS}
    with ExitStack() as stack:
        images = stack.enter_context(np.load(CACHE / "test_images.npz"))
        banks = [
            stack.enter_context(np.load(CACHE / f"seed{seed}_test_maps.npz"))
            for seed in ENSEMBLE_SEEDS
        ]
        for i, _ in enumerate(meta["captures"]):
            image = images[f"arr_{i}"].astype(np.float32)
            gradient = grad_map(image)
            per_bank = {name: [] for name in MEMBERS}
            for bank, fusion in zip(banks, fusions, strict=True):
                deep = gaussian_filter(bank[f"t{i}"].astype(np.float32), CHAMP_SMOOTH)
                components = fusion.components(deep, image)
                components["grad"] = gradient
                for name, settings in MEMBERS.items():
                    per_bank[name].append(finalize(combine(components, **settings), **FINAL_SETTINGS))
            for name, maps in per_bank.items():
                member_maps[name].append(sum(maps) / len(maps))

    results = {}
    for name, members in VARIANTS.items():
        if len(members) == 1:
            maps = member_maps[members[0]]
        else:
            maps = [
                sum(capture_maps) / len(members)
                for capture_maps in zip(*(member_maps[member] for member in members), strict=True)
            ]
        single = evaluate_single_view(cache, maps, name)
        six_view = evaluate_single_view(cache, maps, name + "+six-view", six_view=True)
        results[name] = {"members": members, "single": single, "six_view": six_view}
        print(f"{name:22s} single [{brief(single)}]  six views [{brief(six_view)}]", flush=True)
    return {
        "category": "can",
        "split": "test_public",
        "public_split_tuned": True,
        "seeds": ENSEMBLE_SEEDS,
        "post_processing": FINAL_SETTINGS,
        "members": MEMBERS,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "research_lab" / "diverse_ensemble.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(replay(), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
