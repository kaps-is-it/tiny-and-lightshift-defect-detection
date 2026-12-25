"""WideResNet-50-2 backbone swap at native tiles (layer2+layer3 concat, 1536-d).

Pool reservoir 150k from train tiles, bank 65536, per-channel fusion.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from breakthrough.post1 import perchannel_dark
from breakthrough.score import load_eval_cache, report, stitch_maps, nn_distances, DEVICE
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import normalize, tiles

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OLD = ROOT / "research_lab" / "cache"
RESULTS = ROOT / "breakthrough" / "results_backbone1.json"
TILE, BATCH = 256, 16
POOL_SIZE, BANK = 150_000, 65536


def load_u8():
    val = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    return val, test


class WRN:
    def __init__(self):
        self.m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT).to(DEVICE).eval()
        self.m.requires_grad_(False)

    @torch.inference_mode()
    def grid(self, x):
        m = self.m
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        s = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        l1 = m.layer1(s); l2 = m.layer2(l1); l3 = m.layer3(l2)
        fine = F.avg_pool2d(l2, 3, 1, 1)
        coarse = F.interpolate(F.avg_pool2d(l3, 3, 1, 1), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((fine, coarse), 1).permute(0, 2, 3, 1)  # (B,32,32,1536)


@torch.inference_mode()
def image_feats(wrn, image):
    crops = list(tiles(image, TILE))
    feats, meta = [], []
    for s in range(0, len(crops), BATCH):
        batch = crops[s:s + BATCH]
        g = wrn.grid(normalize([p for p, _, _ in batch]))
        feats.append(g.flatten(1, 2).reshape(-1, g.shape[-1]).half().cpu())
        for _, frame, bounds in batch:
            meta.append({"frame": list(frame), "bounds": list(bounds)})
    return torch.cat(feats).numpy(), meta


@torch.inference_mode()
def build_pool(wrn, paths):
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    bank = None; keys = None
    for pi, path in enumerate(paths):
        with Image.open(path) as im:
            image = im.convert("RGB")
        crops = list(tiles(image, TILE))
        for s in range(0, len(crops), BATCH):
            batch = crops[s:s + BATCH]
            g = wrn.grid(normalize([p for p, _, _ in batch]))
            flat = g.flatten(1, 2).reshape(-1, g.shape[-1]).float()
            k = torch.rand(len(flat), generator=gen, device=DEVICE, dtype=torch.float64)
            if bank is not None:
                flat = torch.cat((bank, flat)); k = torch.cat((keys, k))
            keys, keep = k.topk(min(POOL_SIZE, len(k)), sorted=False)
            bank = flat[keep]
        if (pi + 1) % 100 == 0:
            print(f"wrn pool {pi+1}/{len(paths)}", flush=True)
    return bank.half().cpu().numpy()


def deep_maps(wrn, bank_t, images_u8):
    maps = []
    for im in images_u8:
        feats, meta = image_feats(wrn, Image.fromarray(im.astype(np.uint8)))
        d = nn_distances(feats.astype(np.float32), bank_t, "euclid", 1)
        per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(meta)))[:-1]]
        maps.append(stitch_maps(per_tile, meta, tuple(im.shape[:2])).astype(np.float32))
    return maps


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_u8()
    meta_old = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta_old["training"]]
    wrn = WRN()
    pool = build_pool(wrn, train_paths)
    print(f"pool {pool.shape} {time.perf_counter()-t0:.0f}s", flush=True)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pool), size=min(BANK, len(pool)), replace=False)
    bank_t = torch.from_numpy(pool[idx].astype(np.float32)).to(DEVICE)
    dv = deep_maps(wrn, bank_t, val_images)
    dt = deep_maps(wrn, bank_t, test_images)
    print(f"deep maps {time.perf_counter()-t0:.0f}s", flush=True)
    val_pc = [perchannel_dark(im) for im in val_images]
    test_pc = [perchannel_dark(im) for im in test_images]
    pc_stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    test_pc_std = [(m - pc_stats[0]) / pc_stats[1] for m in test_pc]
    fusion = BranchFusion(radius=25, eps=1.0, mode="zscore").fit(dv, [im.astype(np.float32) for im in val_images])
    results = {}
    for branch_name in ("perchannel", "lumdark"):
        maps = []
        for deep, image, pc in zip(dt, test_images, test_pc_std, strict=True):
            parts = fusion.components(gaussian_filter(deep, 2.0), image.astype(np.float32))
            branch = pc if branch_name == "perchannel" else parts["dark"]
            maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * branch, 5, 99.9), 1.5))
        key = f"wrn50_b65536+{branch_name}"
        results[key] = report(cache, maps, key)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{key} {time.perf_counter()-t0:.0f}s]", flush=True)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
