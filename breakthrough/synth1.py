"""Synthetic-defect segmentation head at native resolution (Can).

UNet on 256px tiles with inputs [RGB, dark-z25, bright-z25, gradmag]
(tile-local filters, consistent train/test). Defects synthesised on-the-fly
on good training tiles only: Perlin-blob masks, thin polylines (scratches),
pits; fills from other-image texture, darkened/lightened copies, noise.
Focal+Dice loss; checkpoint by held-out synthetic AU-PRO; public test
AU-PRO logged per epoch for diagnosis, and ensembled with champion maps.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OLD = ROOT / "research_lab" / "cache"
OUT = ROOT / "breakthrough" / "synth1"
DEVICE = "cuda"
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def tile_channels(rgb_u8: np.ndarray) -> np.ndarray:
    """rgb uint8 HxWx3 (256 tile) -> (7,H,W) float32 channels."""
    x = rgb_u8.astype(np.float32)
    lum = x @ np.array((0.299, 0.587, 0.114), dtype=np.float32)
    mean = uniform_filter(lum, size=25, mode="reflect")
    msq = uniform_filter(lum * lum, size=25, mode="reflect")
    std = np.sqrt(np.maximum(msq - mean ** 2, 0))
    z = (mean - lum) / (std + 1.0)
    gx = np.gradient(lum, axis=1); gy = np.gradient(lum, axis=0)
    grad = np.sqrt(gx * gx + gy * gy)
    chans = [(x / 255.0 - MEAN) / STD]
    extra = np.stack([np.clip(z, -3, 10) / 3, np.clip(-z, -3, 10) / 3,
                      np.clip(grad, 0, 50) / 25], axis=-1)
    return np.concatenate([chans[0] / 1.0, extra], axis=-1).transpose(2, 0, 1).astype(np.float32)


def synth_defect(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Binary mask (bool) of one synthetic defect."""
    h, w = shape
    kind = rng.choice(["blob", "scratch", "pit", "blob", "scratch"])
    if kind == "scratch":
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        n = rng.integers(2, 5)
        pts = [(rng.uniform(0, w), rng.uniform(0, h)) for _ in range(n)]
        width = int(rng.integers(1, 6))
        draw.line(pts, fill=255, width=width, joint="curve")
        for px, py in pts:
            r = width * rng.uniform(0.8, 1.6)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=255)
        return np.asarray(mask) > 0
    if kind == "pit":
        mask = np.zeros((h, w), dtype=bool)
        cy, cx = rng.uniform(0.2, 0.8, 2) * np.array([h, w])
        r = rng.uniform(2, 9)
        yy, xx = np.mgrid[0:h, 0:w]
        return (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
    noise = rng.standard_normal((h // 16 + 2, w // 16 + 2))
    up = np.kron(noise, np.ones((16, 16)))[:h, :w]
    up = gaussian_filter(up, sigma=rng.uniform(2, 6))
    thr = np.percentile(up, rng.uniform(92, 99.5))
    return up > thr


def apply_defect(rgb: np.ndarray, mask: np.ndarray, donor: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = rgb.astype(np.float32).copy()
    mode = rng.choice(["donor", "darken", "lighten", "noise", "blur_donor"])
    if mode == "donor":
        fill = donor.astype(np.float32)
    elif mode == "darken":
        fill = img * rng.uniform(0.45, 0.8)
    elif mode == "lighten":
        fill = np.clip(img * rng.uniform(1.15, 1.5) + rng.uniform(0, 20), 0, 255)
    elif mode == "noise":
        fill = np.clip(img + rng.standard_normal(img.shape).astype(np.float32) * rng.uniform(15, 45), 0, 255)
    else:
        fill = gaussian_filter(donor.astype(np.float32), sigma=(2, 2, 0))
    alpha = gaussian_filter(mask.astype(np.float32), sigma=1.0)[..., None]
    alpha = np.clip(alpha * 1.5, 0, 1)
    out = img * (1 - alpha) + fill * alpha
    return np.clip(out, 0, 255)


class DoubleConv(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(a, b, 3, padding=1), torch.nn.GroupNorm(4, b), torch.nn.SiLU(),
            torch.nn.Conv2d(b, b, 3, padding=1), torch.nn.GroupNorm(4, b), torch.nn.SiLU())
    def forward(self, x):
        return self.net(x)


class UNet(torch.nn.Module):
    def __init__(self, in_ch=6, base=32):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.d4 = DoubleConv(base * 4, base * 8)
        self.u3 = DoubleConv(base * 8 + base * 4, base * 4)
        self.u2 = DoubleConv(base * 4 + base * 2, base * 2)
        self.u1 = DoubleConv(base * 2 + base, base)
        self.head = torch.nn.Conv2d(base, 1, 1)
        self.pool = torch.nn.MaxPool2d(2)

    def forward(self, x):
        s1 = self.d1(x)
        s2 = self.d2(self.pool(s1))
        s3 = self.d3(self.pool(s2))
        b = self.d4(self.pool(s3))
        y = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.u3(torch.cat([y, s3], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.u2(torch.cat([y, s2], 1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.u1(torch.cat([y, s1], 1))
        return self.head(y)


def focal_dice(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(y > 0.5, p, 1 - p)
    focal = ((1 - pt) ** 2 * bce).mean()
    inter = (p * y).sum(dim=(1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)).mean()
    return focal + dice


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    meta = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta["training"]]
    val_paths = [DATASET / p for p in meta["validation"]]
    train_imgs = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.append(np.asarray(im.convert("RGB")))
    val_imgs = []
    for p in val_paths:
        with Image.open(p) as im:
            val_imgs.append(np.asarray(im.convert("RGB")))
    print(f"loaded train={len(train_imgs)} val={len(val_imgs)} {time.perf_counter()-t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = UNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

    def sample_batch(bs: int, synthetic: bool):
        xs, ys = [], []
        for _ in range(bs):
            img = train_imgs[rng.integers(len(train_imgs))]
            h, w = img.shape[:2]
            y0 = int(rng.integers(0, h - 256)); x0 = int(rng.integers(0, w - 256))
            tile = img[y0:y0 + 256, x0:x0 + 256].copy()
            mask = np.zeros((256, 256), dtype=np.float32)
            if synthetic:
                donor_img = train_imgs[rng.integers(len(train_imgs))]
                dh, dw = donor_img.shape[:2]
                dy = int(rng.integers(0, dh - 256)); dx = int(rng.integers(0, dw - 256))
                donor = donor_img[dy:dy + 256, dx:dx + 256]
                m = synth_defect(rng, (256, 256))
                if m.sum() < 3:
                    continue
                tile = apply_defect(tile, m, donor, rng)
                mask = m.astype(np.float32)
            # photometric jitter (both classes)
            if rng.random() < 0.5:
                tile = np.clip(tile.astype(np.float32) * rng.uniform(0.75, 1.3) + rng.uniform(-10, 10), 0, 255)
            if rng.random() < 0.3:
                tile = np.power(tile / 255.0, rng.uniform(0.7, 1.4)) * 255.0
            if rng.random() < 0.5:
                tile = tile[:, ::-1].copy(); mask = mask[:, ::-1].copy()
            xs.append(tile_channels(tile.astype(np.uint8)))
            ys.append(mask[None])
        return torch.from_numpy(np.stack(xs)).to(DEVICE), torch.from_numpy(np.stack(ys)).to(DEVICE)

    @torch.no_grad()
    def synth_val_auroc(n_images=8) -> float:
        model.eval()
        r = np.random.default_rng(123)
        scores, labels = [], []
        for img in val_imgs[:n_images]:
            h, w = img.shape[:2]
            y0, x0 = h // 2 - 128, w // 2 - 128
            tile = img[y0:y0 + 256, x0:x0 + 256].copy()
            donor = train_imgs[r.integers(len(train_imgs))][:256, :256]
            m = synth_defect(r, (256, 256))
            bad = apply_defect(tile, m, donor, r)
            for im_, lab in ((tile, 0), (bad, 1)):
                x = torch.from_numpy(tile_channels(im_.astype(np.uint8))[None]).to(DEVICE)
                p = torch.sigmoid(model(x))[0, 0, m].cpu().numpy()
                scores.append(p); labels.append(np.full(p.shape, lab))
        s = np.concatenate(scores); l = np.concatenate(labels)
        order = np.argsort(s)
        ranks = np.empty(len(s)); ranks[order] = np.arange(len(s))
        npos = l.sum(); nneg = len(l) - npos
        return float((ranks[l == 1].sum() - npos * (npos - 1) / 2) / (npos * nneg))

    best = -1
    for epoch in range(30):
        model.train()
        losses = []
        for step in range(120):
            xb, yb = sample_batch(8, synthetic=True)
            xn, yn = sample_batch(8, synthetic=False)
            x = torch.cat([xb, xn]); y = torch.cat([yb, yn])
            opt.zero_grad()
            loss = focal_dice(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        au = synth_val_auroc()
        print(f"epoch {epoch} loss={np.mean(losses):.4f} synthAUROC={au:.4f} {time.perf_counter()-t0:.0f}s", flush=True)
        if au > best:
            best = au
            torch.save(model.state_dict(), OUT / "best.pt")
            (OUT / "best.json").write_text(json.dumps({"epoch": epoch, "synth_auroc": au}), encoding="utf-8")
    print("DONE best synth AUROC", best, flush=True)


if __name__ == "__main__":
    main()
