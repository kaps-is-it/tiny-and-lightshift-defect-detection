"""Bottleneck autoencoder on frozen DINOv2 tokens (per layer), residual score.

Trains MLP AE (768->256->768) on train-pool tokens of the dino cache with
token-dropout augmentation; scores val/test tokens by reconstruction residual.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from breakthrough.dino_score import DinoStore
from breakthrough.dino1 import GRID, LAYERS
from breakthrough.post1 import perchannel_dark
from breakthrough.score import load_eval_cache, report, stitch_maps, DEVICE
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "breakthrough" / "cache_dino"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_recon1.json"


class AE(torch.nn.Module):
    def __init__(self, d=768, h=256):
        super().__init__()
        self.enc = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU())
        self.dec = torch.nn.Sequential(torch.nn.Linear(h, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


@torch.no_grad()
def resid_maps(store: DinoStore, li: int, ae: AE, mu_t, sd_t):
    maps = []
    ae.eval()
    for i in range(len(store.index)):
        meta = store.index[i]
        toks = store.image_layer(i, li).astype(np.float32)
        d = []
        for s in range(0, len(toks), 8192):
            x = torch.from_numpy(toks[s:s + 8192]).to(DEVICE)
            xn = (x - mu_t) / sd_t
            rec = ae(xn) * sd_t + mu_t
            d.append((x - rec).norm(dim=1).cpu().numpy())
        d = np.concatenate(d)
        per_tile = [g.reshape(GRID, GRID) for g in np.split(d, np.cumsum([GRID * GRID] * meta["n_tiles"]))[:-1]]
        maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
    return maps


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    val_store, test_store = DinoStore("val"), DinoStore("test")
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    del val_pc
    results = {}
    per_layer_val, per_layer_test = [], []
    for li in range(len(LAYERS)):
        pool = np.load(OUT / f"train_pool_layer{li}.npy").astype(np.float32)
        mu = pool.mean(0); sd = np.maximum(pool.std(0), 1e-6)
        mu_t = torch.from_numpy(mu).to(DEVICE); sd_t = torch.from_numpy(sd).to(DEVICE)
        rng = np.random.default_rng(0)
        torch.manual_seed(0)
        ae = AE(d=pool.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5)
        pool_t = torch.from_numpy(pool).to(DEVICE)
        for step in range(1500):
            idx = torch.from_numpy(rng.integers(0, len(pool), 4096)).to(DEVICE)
            x = pool_t[idx]
            xn = (x - mu_t) / sd_t
            if step % 2 == 0:  # token dropout augmentation on second half of steps visually: mask channels
                mask = (torch.rand_like(xn) > 0.1).float()
                loss_in = xn * mask
            else:
                loss_in = xn
            opt.zero_grad()
            rec = ae(loss_in)
            loss = F.mse_loss(rec, xn)
            loss.backward(); opt.step()
        print(f"layer{li} ae trained loss={loss.item():.4f} {time.perf_counter()-t0:.0f}s", flush=True)
        dv = resid_maps(val_store, li, ae, mu_t, sd_t)
        dt = resid_maps(test_store, li, ae, mu_t, sd_t)
        per_layer_val.append(dv); per_layer_test.append(dt)
        del pool_t, pool

    def eval_deep(name, dv, dt):
        fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(dv, [im.astype(np.float32) for im in val_images])
        maps = []
        for deep, image, pc in zip(dt, test_images, test_pc_std, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
        results[name] = report(cache, maps, name)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{name} {time.perf_counter()-t0:.0f}s]", flush=True)

    for li in range(len(LAYERS)):
        eval_deep(f"recon_layer{li}", per_layer_val[li], per_layer_test[li])
    # mean of standardised layer deeps
    def std_m(maps, ref):
        st = _summary(np.concatenate([m.ravel() for m in ref]))
        return [(m - st[0]) / st[1] for m in maps]
    dv_mean = [np.mean([std_m(per_layer_val[l], per_layer_val[l])[i] for l in range(len(LAYERS))], axis=0) for i in range(len(val_images))]
    dt_mean = [np.mean([std_m(per_layer_test[l], per_layer_val[l])[i] for l in range(len(LAYERS))], axis=0) for i in range(len(test_images))]
    eval_deep("recon_layers_mean", dv_mean, dt_mean)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
