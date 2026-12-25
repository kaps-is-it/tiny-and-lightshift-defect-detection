"""Score cached tile features under many bank/metric/projection variants.

Pipeline mirrors the champion exactly: per-tile NN distance -> restore ->
Hann stitch -> sigma2 (in predict_map) -> extra sigma2 -> BranchFusion ->
finalize_map -> roundtrip -> project evaluator (research_lab.lab).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from local_contrast.detail_branch import BranchFusion
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import INPUT_SIZE, restore_map
from research_lab.lab import evaluate_single_view, brief

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
OLD = ROOT / "research_lab" / "cache"
DEVICE = "cuda"


def load_eval_cache() -> dict:
    meta = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    present = json.loads((OLD / "test_mask_present.json").read_text(encoding="utf-8"))
    with np.load(OLD / "test_masks.npz") as masks:
        test_masks = [masks[f"m{i}"] if has else None for i, has in enumerate(present)]
    return {"meta": meta, "present": present, "test_masks": test_masks}


def load_images() -> tuple[list[np.ndarray], list[np.ndarray]]:
    val = [a.astype(np.float32) for a in np.load(OLD / "val_images.npz").values()]
    test = [a.astype(np.float32) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


class FeatStore:
    def __init__(self, split: str):
        self.index = json.loads((FEAT / f"{split}_index.json").read_text(encoding="utf-8"))
        self.arr = np.load(FEAT / f"{split}_feats.npy", mmap_mode="r")
        self.offsets = np.cumsum([0] + [d["n_patches"] for d in self.index])

    def image(self, i: int) -> tuple[np.ndarray, list]:
        s, e = self.offsets[i], self.offsets[i + 1]
        return np.asarray(self.arr[s:e]), self.index[i]


def stitch_maps(scores_per_tile: list[np.ndarray], tile_metas: list[dict], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    weighted = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros_like(weighted)
    nominal = max(max(m["bounds"][2] - m["bounds"][0], m["bounds"][3] - m["bounds"][1]) for m in tile_metas)
    nominal = max(nominal, INPUT_SIZE) if nominal <= INPUT_SIZE else nominal
    taper = np.maximum(np.hanning(nominal), 0.1).astype(np.float32)
    window = taper[:, None] * taper[None, :]
    for scores, meta in zip(scores_per_tile, tile_metas, strict=True):
        x, y, end_x, end_y = meta["bounds"]
        w, h = end_x - x, end_y - y
        tile_w = window[:h, :w]
        weighted[y:end_y, x:end_x] += tile_w * restore_map(scores, tuple(meta["frame"]), (w, h))
        weights[y:end_y, x:end_x] += tile_w
    return gaussian_filter(weighted / weights, sigma=2.0)


@torch.no_grad()
def nn_distances(queries: np.ndarray, bank: torch.Tensor, metric: str, k: int = 1) -> np.ndarray:
    """queries (N,D) float32 cpu -> (N,) distances cpu float32."""
    out = []
    bank_t = bank.T.contiguous()
    bank_sq = bank.square().sum(dim=1)
    if metric == "cosine":
        bank_n = torch.nn.functional.normalize(bank, dim=1)
        bank_sq = bank_n.square().sum(dim=1)
        bank_t = bank_n.T.contiguous()
    chunk_rows = max(64, min(1024, int(3e8 // max(len(bank) * 4, 1))))
    for start in range(0, len(queries), chunk_rows):
        chunk = torch.from_numpy(queries[start:start + chunk_rows]).to(DEVICE)
        if metric == "cosine":
            chunk = torch.nn.functional.normalize(chunk, dim=1)
        d = torch.addmm(bank_sq, chunk, bank_t, alpha=-2.0)
        d += chunk.square().sum(dim=1, keepdim=True)
        d.clamp_min_(0)
        if k == 1:
            out.append(d.amin(dim=1).sqrt_().cpu().numpy())
        else:
            out.append(d.topk(k, dim=1, largest=False).values.mean(dim=1).sqrt().cpu().numpy())
    return np.concatenate(out)


class Variant:
    """Bank selection + feature transform + metric."""

    def __init__(self, *, bank_size: int = 4096, seed: int = 42, metric: str = "euclid",
                 k: int = 1, standardize: bool = False, project: np.ndarray | None = None,
                 pool: np.ndarray | None = None, pool_mean: np.ndarray | None = None,
                 pool_std: np.ndarray | None = None):
        rng = np.random.default_rng(seed)
        self.pool = pool
        idx = rng.choice(len(pool), size=min(bank_size, len(pool)), replace=False)
        bank = pool[idx].astype(np.float32)
        self.metric, self.k = metric, k
        self.standardize = standardize
        self.project = project  # (D,D) applied as (x-mu) @ P + mu if mu given via standardize stats
        self.mu = pool_mean
        self.sd = pool_std
        self.bank_t = self._transform(bank)
        self.bank = torch.from_numpy(self.bank_t).to(DEVICE)

    def _transform(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32, copy=True)
        if self.project is not None:
            x = (x - self.mu) @ self.project + self.mu
        if self.standardize:
            x = (x - self.mu) / np.maximum(self.sd, 1e-6)
        return x

    def distances(self, patches: np.ndarray) -> np.ndarray:
        return nn_distances(self._transform(patches), self.bank, self.metric, self.k)


def deep_maps(store: FeatStore, variant: Variant, transform_patches=None) -> list[np.ndarray]:
    maps = []
    for i in range(len(store.index)):
        patches, meta = store.image(i)
        if transform_patches is not None:
            patches = transform_patches(patches, i)
        d = variant.distances(patches)
        per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * meta["n_tiles"]))[:-1]]
        shape = tuple(meta["shape"][:2])
        maps.append(stitch_maps(per_tile, meta["tiles"], shape).astype(np.float32))
    return maps


def finalize_maps(deep_val, deep_test, val_images, test_images, *, weight=0.5, polarity="dark",
                  post_filter=5, percentile=99.9, scale=1.5, smooth=2.0, extra_branch=None):
    """Mirror experiments_diverse: extra sigma2, BranchFusion fit on raw val maps."""
    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(deep_val, val_images)

    def fin(deep, image):
        d = gaussian_filter(deep, smooth) if smooth else deep
        parts = fusion.components(d, image)
        if extra_branch is not None:
            parts.update(extra_branch(image))
        return parts

    def make(deeps, images):
        out = []
        for deep, image in zip(deeps, images, strict=True):
            parts = fin(deep, image)
            if polarity == "dark":
                branch = parts["dark"]
            elif polarity == "bright":
                branch = parts["bright"]
            else:
                branch = parts["dark"] + parts["bright"]
            fused = parts["deep"] + weight * branch
            if "extra" in parts:
                fused = fused + parts["extra"]
            out.append(roundtrip_map(finalize_map(fused, post_filter, percentile), scale))
        return out

    return make(deep_test, test_images), make(deep_val, val_images)


def report(cache: dict, maps: list[np.ndarray], name: str) -> dict:
    single = evaluate_single_view(cache, maps, name)
    six = evaluate_single_view(cache, maps, name + "+six", six_view=True)
    print(f"{name:38s} single[{brief(single)}]  six[{brief(six)}]", flush=True)
    return {"single": single, "six_view": six}
