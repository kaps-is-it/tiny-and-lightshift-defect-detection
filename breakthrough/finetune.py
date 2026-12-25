"""SimCLR-lite fine-tune of ResNet-18 on normal Can tiles (photometric invariance),
then standard bank scoring with the fine-tuned trunk at bank65536 + per-channel.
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
from torchvision.models import ResNet18_Weights, resnet18

from breakthrough.post1 import perchannel_dark
from breakthrough.score import FeatStore, Variant, deep_maps, load_eval_cache, report, DEVICE
from local_contrast.detector import PatchDetector
from local_contrast.detail_branch import BranchFusion, _summary
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import MEAN, STD

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OLD = ROOT / "research_lab" / "cache"
FEAT = ROOT / "breakthrough" / "cache_feat"
RESULTS = ROOT / "breakthrough" / "results_finetune.json"
OUTPT = ROOT / "breakthrough" / "finetune_resnet18.pt"
CROP = 128
STEPS = 2500
BS = 64


def augment(rng: np.random.Generator, tile_u8: np.ndarray) -> torch.Tensor:
    x = tile_u8.astype(np.float32) / 255.0
    # photometric: exposure, gamma, white balance, directional shading, flip
    x = x * rng.uniform(0.6, 1.5)
    x = np.power(np.clip(x, 0, 1.5), rng.uniform(0.6, 1.6))
    wb = rng.uniform(0.85, 1.18, size=3).astype(np.float32)
    x = x * wb
    if rng.random() < 0.5:
        ramp = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.35), x.shape[1], dtype=np.float32)
        x = x * ramp[None, :, None]
    if rng.random() < 0.5:
        x = x[:, ::-1]
    x = np.clip(x, 0, 1)
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class SimCLR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.conv1, self.bn1, self.relu, self.maxpool = m.conv1, m.bn1, m.relu, m.maxpool
        self.layer1, self.layer2, self.layer3 = m.layer1, m.layer2, m.layer3
        self.proj = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 128))

    def trunk(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        return x

    def forward(self, x):
        h = self.trunk(x)
        v = h.mean(dim=(2, 3))
        return F.normalize(self.proj(v), dim=1)


def main() -> None:
    t0 = time.perf_counter()
    meta_old = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta_old["training"]]
    train_imgs = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.append(np.asarray(im.convert("RGB")))
    print(f"loaded {len(train_imgs)} train images {time.perf_counter()-t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = SimCLR().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    def batch(bs):
        views = []
        for _ in range(bs):
            img = train_imgs[rng.integers(len(train_imgs))]
            h, w = img.shape[:2]
            y0 = int(rng.integers(0, h - CROP)); x0 = int(rng.integers(0, w - CROP))
            tile = img[y0:y0 + CROP, x0:x0 + CROP]
            views.append(augment(rng, tile))
            views.append(augment(rng, tile))
        return torch.stack(views).to(DEVICE)

    for step in range(STEPS):
        x = batch(BS)
        z = model(x)
        z = z.view(BS, 2, -1)
        a, b = z[:, 0], z[:, 1]
        zz = torch.cat([a, b], 0)
        sim = zz @ zz.T / 0.2
        n = 2 * BS
        sim.fill_diagonal_(-1e9)
        targets = torch.cat([torch.arange(BS, 2 * BS), torch.arange(0, BS)]).to(DEVICE)
        loss = F.cross_entropy(sim, targets)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 250 == 0:
            print(f"step {step+1} loss={loss.item():.4f} {time.perf_counter()-t0:.0f}s", flush=True)
    OUTPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUTPT)
    print(f"saved {OUTPT}", flush=True)

    # scoring with fine-tuned trunk
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("proj")}
    det.backbone.load_state_dict(sd, strict=False)
    det.backbone.eval()

    from breakthrough.featcache import build_pool, image_tile_features
    import breakthrough.featcache as fc
    fc.POOL_SIZE = 150_000
    pool = build_pool(det, train_paths)
    mu = pool.astype(np.float32).mean(0)
    cache = load_eval_cache()
    val_images = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test_images = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]

    def deep_for(images):
        maps = []
        for im in images:
            feats, tile_meta = image_tile_features(det, Image.fromarray(im.astype(np.uint8)))
            from breakthrough.score import nn_distances, stitch_maps
            d = nn_distances(feats.astype(np.float32), bank_t, "euclid", 1)
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * len(tile_meta)))[:-1]]
            maps.append(stitch_maps(per_tile, tile_meta, tuple(im.shape[:2])).astype(np.float32))
        return maps

    rng2 = np.random.default_rng(42)
    idx = rng2.choice(len(pool), size=min(65536, len(pool)), replace=False)
    bank_t = torch.from_numpy(pool[idx].astype(np.float32)).to(DEVICE)
    dv = deep_for(val_images); dt = deep_for(test_images)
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
        key = f"simclr_b65536+{branch_name}"
        results[key] = report(cache, maps, key)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"  [{key} {time.perf_counter()-t0:.0f}s]", flush=True)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
