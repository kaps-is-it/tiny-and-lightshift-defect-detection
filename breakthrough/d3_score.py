"""Score cached DINOv2 token memmaps: per-layer cosine banks, standardised
layer-map averaging, champion dark fusion. Variants: bank size, layer subsets.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from breakthrough.d3cache import GRID, LAYERS
from breakthrough.score import FeatStore, stitch_maps, load_eval_cache, load_images, nn_distances, report
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "breakthrough" / "cache_dino3s"
RESULTS = ROOT / "breakthrough" / "results_d3.json"


class DinoStore:
    def __init__(self, split: str):
        self.index = json.loads((OUT / f"{split}_index.json").read_text(encoding="utf-8"))
        self.layers = [np.load(OUT / f"{split}_layer{li}.npy", mmap_mode="r") for li in range(len(LAYERS))]
        self.offsets = np.cumsum([0] + [d["n_patches"] for d in self.index])

    def image_layer(self, i: int, li: int) -> np.ndarray:
        s, e = self.offsets[i], self.offsets[i + 1]
        return np.asarray(self.layers[li][s:e])


def layer_maps(store: DinoStore, li: int, bank_tok: np.ndarray) -> list[np.ndarray]:
    import torch
    from breakthrough.score import DEVICE
    bank = torch.from_numpy(bank_tok.astype(np.float32)).to(DEVICE)
    maps = []
    for i in range(len(store.index)):
        meta = store.index[i]
        toks = store.image_layer(i, li)
        d = nn_distances(toks.astype(np.float32), bank, "cosine", 1)
        per_tile = [g.reshape(GRID, GRID) for g in np.split(d, np.cumsum([GRID * GRID] * meta["n_tiles"]))[:-1]]
        maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
    return maps


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    val_store = DinoStore("val")
    test_store = DinoStore("test")
    pools = [np.load(OUT / f"train_pool_layer{li}.npy") for li in range(len(LAYERS))]
    results = {}

    def run(name: str, bank_size: int, use_layers: tuple[int, ...], seed: int = 42):
        rng = np.random.default_rng(seed)
        per_layer_test = []
        per_layer_val = []
        for li in use_layers:
            idx = rng.choice(len(pools[li]), size=min(bank_size, len(pools[li])), replace=False)
            bank = pools[li][idx]
            vt = layer_maps(val_store, li, bank)
            tt = layer_maps(test_store, li, bank)
            # standardise each layer map by val median/(p99.5-med) summary like BranchFusion deep stats
            stats = _summary(np.concatenate([m.ravel() for m in vt]))
            per_layer_val.append([(m - stats[0]) / stats[1] for m in vt])
            per_layer_test.append([(m - stats[0]) / stats[1] for m in tt])
            print(f"  layer{li} done {time.perf_counter()-t0:.0f}s", flush=True)
        deep_val = [np.mean([per_layer_val[l][i] for l in range(len(use_layers))], axis=0) for i in range(len(val_images))]
        deep_test = [np.mean([per_layer_test[l][i] for l in range(len(use_layers))], axis=0) for i in range(len(test_images))]
        # deeps here are already standardised scores (not distances): fuse directly
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, val_images)
        maps = []
        for deep, image in zip(deep_test, test_images, strict=True):
            d = gaussian_filter(deep, 2.0)
            parts = fusion.components(d, image)
            fused = parts["deep"] + 0.5 * parts["dark"]
            maps.append(roundtrip_map(finalize_map(fused, 5, 99.9), 1.5))
        out = report(cache, maps, name)
        results[name] = out
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        return out

    run("dino3_b16384_layers_all", 16384, (0, 1, 2, 3))
    run("dino3_b16384_lastlayer", 16384, (3,))
    run("dino3_b65536_layers_all", 65536, (0, 1, 2, 3))
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
