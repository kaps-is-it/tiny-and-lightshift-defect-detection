"""DINOv2 ViT tile-memory experiment (Can): native 256 tiles resized to 224,
frozen ViT-B/14 tokens from intermediate blocks, cosine 1-NN memory bank,
per-layer maps standardised on validation then averaged, champion dark fusion.

Caches token memmaps per layer so bank/metric variants are cheap afterwards.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from local_contrast.run_experiment import MEAN, STD, tiles

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OLD = ROOT / "research_lab" / "cache"
OUT = ROOT / "breakthrough" / "cache_dino3s"
DEVICE = "cuda"
TILE = 256
FEED = 256
PATCH = 16
GRID = FEED // PATCH  # 16
LAYERS = (2, 5, 8, 11)
MODEL_NAME = "vit_small_patch16_dinov3_qkvb.lvd1689m"
POOL_PER_LAYER = 200_000
BATCH = 8


def make_model():
    import timm
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, dynamic_img_size=True)
    return model.to(DEVICE).eval()


_MEAN_T = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
_STD_T = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1)


def normalize224(pixels_list: list[np.ndarray]) -> torch.Tensor:
    batch = torch.from_numpy(np.stack(pixels_list).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(DEVICE)
    if batch.shape[-1] != FEED:
        batch = F.interpolate(batch, size=(FEED, FEED), mode="bilinear", align_corners=False)
    return (batch - _MEAN_T) / _STD_T


@torch.inference_mode()
def tile_tokens(model, image: Image.Image) -> tuple[list[torch.Tensor], list]:
    """Return per-layer flat token tensors (total_patches, D) half-cpu, tile meta."""
    crops = list(tiles(image, TILE))
    per_layer: list[list[torch.Tensor]] = [[] for _ in LAYERS]
    meta = []
    for start in range(0, len(crops), BATCH):
        batch = crops[start:start + BATCH]
        x = normalize224([p for p, _, _ in batch])
        feats = model.forward_intermediates(x, indices=list(LAYERS), norm=True,
                                            output_fmt="NLC", intermediates_only=True)
        # feats: list of (B, 1+256, D) with cls token first
        for li, f in enumerate(feats):
            toks = f.reshape(len(batch), -1, f.shape[-1]).half().cpu()
            per_layer[li].append(toks)
        for _, frame, bounds in batch:
            meta.append({"frame": list(frame), "bounds": list(bounds)})
    return [torch.cat(l).view(-1, l[0].shape[-1]).numpy() for l in per_layer], meta


@torch.inference_mode()
def build_pool(model, train_paths: list[Path]) -> list[np.ndarray]:
    # Reservoir kept on CPU (float32) to avoid GPU memory spikes from repeated cats.
    banks = [None] * len(LAYERS)
    keys = [None] * len(LAYERS)
    gen = torch.Generator().manual_seed(777)
    t0 = time.perf_counter()
    for pi, path in enumerate(train_paths):
        with Image.open(path) as im:
            image = im.convert("RGB")
        crops = list(tiles(image, TILE))
        for start in range(0, len(crops), BATCH):
            batch = crops[start:start + BATCH]
            x = normalize224([p for p, _, _ in batch])
            feats = model.forward_intermediates(x, indices=list(LAYERS), norm=True,
                                                output_fmt="NLC", intermediates_only=True)
            for li, f in enumerate(feats):
                toks = f.reshape(-1, f.shape[-1]).float().cpu()
                k = torch.rand(len(toks), generator=gen, dtype=torch.float64)
                if banks[li] is not None:
                    toks = torch.cat((banks[li], toks)); k = torch.cat((keys[li], k))
                keys[li], keep = k.topk(min(POOL_PER_LAYER, len(k)), sorted=False)
                banks[li] = toks[keep]
        if (pi + 1) % 20 == 0:
            print(f"dino pool {pi+1}/{len(train_paths)} {time.perf_counter()-t0:.0f}s", flush=True)
    return [b.half().numpy() for b in banks]


def cache_split(model, split: str, images: list[np.ndarray]) -> None:
    index = []
    stores = [np.lib.format.open_memmap(OUT / f"{split}_layer{li}.npy", mode="w+", dtype=np.float16,
                                       shape=(len(images) * 60 * GRID * GRID, 384)) for li in range(len(LAYERS))]
    totals = [0] * len(LAYERS)
    for i, im in enumerate(images):
        per_layer, meta = tile_tokens(model, Image.fromarray(im.astype(np.uint8)))
        for li, toks in enumerate(per_layer):
            stores[li][totals[li]:totals[li] + len(toks)] = toks
            totals[li] += len(toks)
        index.append({"n_tiles": len(meta), "n_patches": int(per_layer[0].shape[0]), "tiles": meta,
                      "shape": list(im.shape)})
        if (i + 1) % 20 == 0:
            print(f"dino {split} {i+1}/{len(images)}", flush=True)
    for s in stores:
        s.flush()
    (OUT / f"{split}_index.json").write_text(json.dumps(index), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    meta = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    model = make_model()
    print(f"model {MODEL_NAME} loaded {time.perf_counter()-t0:.0f}s", flush=True)
    train_paths = [DATASET / p for p in meta["training"]]
    pools = build_pool(model, train_paths)
    for li, p in enumerate(pools):
        np.save(OUT / f"train_pool_layer{li}.npy", p)
    print(f"pools done {time.perf_counter()-t0:.0f}s", flush=True)
    for split, name in (("val", "val_images.npz"), ("test", "test_images.npz")):
        images = [np.asarray(a) for a in np.load(OLD / name).values()]
        cache_split(model, split, images)
        print(f"{split} cached {time.perf_counter()-t0:.0f}s", flush=True)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
