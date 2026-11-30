"""Champion recipe on a frozen DINOv3 ConvNeXt-Tiny backbone (single seed 42).

Same tiling, reference budget, dark-detail fusion, post-processing, and
evaluation as the ResNet-18 champion, but context features come from
ConvNeXt stage1 (stride 8) + pooled stage2 (stride 16) via timm DINOv3 weights.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

from local_contrast.benchmark import summarise_by_light
from local_contrast.detail_branch import BranchFusion
from local_contrast.evaluation import ImageResult
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import (
    INPUT_SIZE, MEAN, STD, load_splits, read_image, restore_map, tile_origins, normalize,
)
from local_contrast.run_experiment import training_batches  # noqa

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "research_lab" / "results"
TILE, BATCH = 256, 32
DEVICE = "cuda"
SEED = 42


def native_tiles(image):
    for y in tile_origins(image.height, TILE):
        for x in tile_origins(image.width, TILE):
            end_x, end_y = min(x + TILE, image.width), min(y + TILE, image.height)
            crop = image.crop((x, y, end_x, end_y))
            if crop.size == (TILE, TILE):
                pixels, frame = np.asarray(crop), (0, 0, TILE, TILE)
            else:
                from local_contrast.run_experiment import fit_frame
                pixels, frame = fit_frame(crop)
            yield pixels, frame, (x, y, end_x, end_y)


def stitch_weights(width, height):
    taper = np.maximum(np.hanning(TILE), 0.1).astype(np.float32)
    window = taper[:, None] * taper[None, :]
    weights = np.zeros((height, width), dtype=np.float32)
    for y in tile_origins(height, TILE):
        for x in tile_origins(width, TILE):
            region = weights[y:y + TILE, x:x + TILE]
            region += window[:region.shape[0], :region.shape[1]]
    return window, weights


class ConvNeXtContext:
    def __init__(self, device):
        from timm import create_model
        self.model = create_model("convnext_tiny.dinov3_lvd1689m", pretrained=True, num_classes=0).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.bank = None

    @torch.inference_mode()
    def _context(self, batch):
        b = batch.to(self.device, memory_format=torch.channels_last)
        stem = self.model.stem(b)
        s1 = self.model.stages[1](self.model.stages[0](stem))  # stride 8, 192
        s2 = self.model.stages[2](s1)                            # stride 16, 384
        cf = F.avg_pool2d(s1, 3, 1, 1)
        cc = F.interpolate(F.avg_pool2d(s2, 3, 1, 1), size=cf.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((cf, cc), dim=1).permute(0, 2, 3, 1)  # stride 8

    @torch.inference_mode()
    def fit(self, training):
        rng = torch.Generator(device=self.device).manual_seed(SEED)
        sample = None; prio = None; size = 4096
        for image in training:
            tiles = [p for p, _, _ in native_tiles(Image.fromarray(np.asarray(read_image(image), dtype=np.uint8)))]
            for start in range(0, len(tiles), BATCH):
                batch = normalize(tiles[start:start + BATCH]).to(self.device)
                feats = self._context(batch).flatten(0, 2)
                keys = torch.rand(len(feats), generator=rng, device=self.device, dtype=torch.float64)
                if sample is not None:
                    feats = torch.cat((sample, feats)); keys = torch.cat((prio, keys))
                prio, keep = keys.topk(min(size, len(keys)), sorted=False)
                sample = feats[keep]
        self.bank = sample
        self.bank_norms = sample.square().sum(dim=1)

    @torch.inference_mode()
    def map(self, image):
        from research_lab.experiments_dino import stitch_weights as sw
        window, weights = sw(image.width, image.height)
        merged = np.zeros((image.height, image.width), dtype=np.float32)
        crops = list(native_tiles(image))
        for start in range(0, len(crops), BATCH):
            batch_items = crops[start:start + BATCH]
            batch = normalize([p for p, _, _ in batch_items]).to(self.device)
            grid = self._context(batch)  # N x h x w x C
            queries = grid.flatten(0, 2)
            scores = []
            chunk = max(1, min(4096, (8 * 1024**2) // len(self.bank)))
            for c in queries.split(chunk):
                d = torch.addmm(self.bank_norms, c, self.bank.T, alpha=-2.0)
                d += c.square().sum(dim=1, keepdim=True)
                scores.append(d.amin(dim=1).clamp_min_(0).sqrt_())
            scores = torch.cat(scores).reshape(grid.shape[:3]).cpu().numpy()
            for idx, (_, frame, (x, y, end_x, end_y)) in enumerate(batch_items):
                wdt, hgt = end_x - x, end_y - y
                tw = window[:hgt, :wdt]
                merged[y:end_y, x:end_x] += tw * restore_map(scores[idx], frame, (wdt, hgt))
        merged /= weights
        merged = gaussian_filter(merged, sigma=2.0)
        return merged.astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    training, validation, captures = load_splits(DATASET, "can", SEED)
    print(f"training={len(training)} val={len(validation)} test={len(captures)}", flush=True)
    model = ConvNeXtContext(DEVICE)
    t0 = time.perf_counter()
    model.fit(training)
    print(f"fitted in {time.perf_counter()-t0:.0f}s bank={len(model.bank)} dim={model.bank.shape[1]}", flush=True)

    val_imgs = [np.asarray(read_image(p), dtype=np.float32) for p in validation]
    val_maps = [model.map(Image.fromarray(im.astype(np.uint8))) for im in val_imgs]
    fusion = BranchFusion(radius=None, eps=1.0).fit(val_maps, val_imgs)

    by_light = defaultdict(list)
    for c in captures:
        im = read_image(c.image)
        img = np.asarray(im, dtype=np.float32)
        raw = model.map(im)
        d = gaussian_filter(raw, 2.0)
        fused = fusion.fuse(d, img, 0.75, "dark")
        m = roundtrip_map(finalize_map(fused), 2.0)
        mask = None
        if c.mask:
            with Image.open(c.mask) as t:
                mask = np.asarray(t) != 0
        by_light[c.lighting].append(ImageResult(c.image.name, c.scene, c.lighting, c.mask is not None, float(m.max()), m, mask))
    summary = summarise_by_light(by_light)
    changed = [summary["per_light"][l]["au_pro_05"] for l in summary["per_light"] if l != "regular"]
    summary["changed_light_au_pro"] = float(np.mean(changed))
    summary["name"] = "dinov3_convnext_tiny_champion"
    print(json.dumps({k: summary[k] for k in ("au_pro_mean", "changed_light_au_pro", "au_pro_worst", "tiny_pro_mean", "defect_percentile")}, indent=1), flush=True)
    (OUT / "experiments_dino.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
