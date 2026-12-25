"""GLASS-lite: discriminative patch head on cached ResNet-18 features.

Trained on train-subset tile grids with feature-space synthetic anomalies:
ellipse/line/pit regions whose cell features are replaced by donor-tile
features (blended), channel-scaled, or noise-shifted. Patch MLP scores each
stride-8 cell; maps stitched and fused with the champion dark branch, plus
ensembled with the Euclidean-bank deep maps.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from breakthrough.feat2 import extract_subset
from breakthrough.score import FeatStore, Variant, deep_maps, finalize_maps, load_eval_cache, load_images, report, stitch_maps, DEVICE
from local_contrast.detector import PatchDetector

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
DATASET = ROOT / "data" / "mvtec_ad_2"
RESULTS = ROOT / "breakthrough" / "results_glass1.json"
OUT = ROOT / "breakthrough" / "glass1"
TILE = 256


class Head(torch.nn.Module):
    def __init__(self, d=384, h=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(h, 128), torch.nn.GELU(),
            torch.nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def synth_region(rng: np.random.Generator, gh=32, gw=32) -> np.ndarray:
    mask = np.zeros((gh, gw), dtype=np.float32)
    kind = rng.choice(["ellipse", "line", "ellipse", "line"])
    yy, xx = np.mgrid[0:gh, 0:gw]
    if kind == "ellipse":
        cy, cx = rng.uniform(4, 28, 2)
        ry, rx = rng.uniform(1, 5, 2)
        m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    else:
        x0, y0 = rng.uniform(0, 32, 2)
        ang = rng.uniform(0, np.pi); length = rng.uniform(8, 30); thick = rng.uniform(0.6, 1.8)
        t = ((xx - x0) * np.cos(ang) + (yy - y0) * np.sin(ang))
        d = np.abs(-(xx - x0) * np.sin(ang) + (yy - y0) * np.cos(ang))
        m = (t > 0) & (t < length) & (d < thick)
    mask[m] = 1.0
    return mask


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    sd = pool.astype(np.float32).std(0)

    meta_old = json.loads((ROOT / "research_lab" / "cache" / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta_old["training"]][::4]
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    subset = extract_subset(det, train_paths)
    # flatten to tile grids (T,32,32,384) float16 cpu
    grids = []
    for patches, _, metas, _ in subset:
        grids.append(patches.reshape(len(metas), 32, 32, 384).astype(np.float16))
    grids = np.concatenate(grids)
    print(f"train grids {grids.shape} {time.perf_counter()-t0:.0f}s", flush=True)
    mu_t = torch.from_numpy(mu).to(DEVICE)
    sd_t = torch.from_numpy(sd).to(DEVICE)

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    head = Head().to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    def sample_batch(bs_tiles=8):
        idx = rng.integers(0, len(grids), bs_tiles)
        donor_idx = rng.integers(0, len(grids), bs_tiles)
        xs, ys = [], []
        for b in range(bs_tiles):
            g = grids[idx[b]].astype(np.float32)
            donor = grids[donor_idx[b]].astype(np.float32)
            lab = np.zeros((32, 32), dtype=np.float32)
            if rng.random() < 0.75:
                m = synth_region(rng)
                mode = rng.choice(["donor", "donor", "scale", "noise"])
                if mode == "donor":
                    alpha = rng.uniform(0.6, 1.0)
                    g = g * (1 - m[..., None] * alpha) + donor * (m[..., None] * alpha)
                elif mode == "scale":
                    g = g * (1 - m[..., None] * rng.uniform(0.3, 0.7)) + m[..., None] * rng.uniform(-30, 30)
                else:
                    g = g + m[..., None] * rng.standard_normal(g.shape).astype(np.float32) * rng.uniform(5, 20)
                lab = m
            xs.append(g.reshape(-1, 384)); ys.append(lab.ravel())
        x = torch.from_numpy(np.concatenate(xs)).to(DEVICE)
        x = (x - mu_t) / sd_t
        y = torch.from_numpy(np.concatenate(ys)).to(DEVICE)
        return x, y

    for step in range(2500):
        x, y = sample_batch(8)
        opt.zero_grad()
        logits = head(x)
        pos_w = torch.tensor([(y < 0.5).sum() / max((y > 0.5).sum(), 1)], device=DEVICE)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w.clamp(max=50))
        loss.backward(); opt.step()
        if (step + 1) % 500 == 0:
            with torch.no_grad():
                p = torch.sigmoid(logits)
                print(f"step {step+1} loss={loss.item():.4f} pos_rate={y.mean():.4f} "
                      f"meanp_pos={p[y>0.5].mean() if (y>0.5).any() else 0:.3f} meanp_neg={p[y<0.5].mean():.3f} "
                      f"{time.perf_counter()-t0:.0f}s", flush=True)
    torch.save(head.state_dict(), OUT / "head.pt")

    @torch.no_grad()
    def glass_maps(store: FeatStore):
        maps = []
        head.eval()
        for i in range(len(store.index)):
            patches, meta = store.image(i)
            x = torch.from_numpy(patches.astype(np.float32)).to(DEVICE)
            x = (x - mu_t) / sd_t
            d = head(x).cpu().numpy()
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * meta["n_tiles"]))[:-1]]
            maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
        return maps

    glass_val = glass_maps(val_store)
    glass_test = glass_maps(test_store)
    results = {}
    maps_glass, _ = finalize_maps(glass_val, glass_test, val_images, test_images)
    results["glass_alone"] = report(cache, maps_glass, "glass_alone")
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    # ensemble with euclid bank deep maps (finalize both, average final maps)
    base = Variant(pool=pool, pool_mean=mu, bank_size=4096, seed=42)
    ctrl_maps, _ = finalize_maps(deep_maps(val_store, base), deep_maps(test_store, base), val_images, test_images)
    results["ctrl_euclid"] = report(cache, ctrl_maps, "ctrl_euclid")
    for w in (0.3, 0.5):
        blend = [(1 - w) * a + w * b for a, b in zip(ctrl_maps, maps_glass)]
        results[f"blend_glass{w}"] = report(cache, blend, f"blend_glass{w}")
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
