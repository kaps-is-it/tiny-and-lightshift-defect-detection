"""TRACK B (supervised-on-public, protocol change): UNet seg head trained on
grouped scene split (60% scenes train / 40% val, seed 42) with real defects +
synthetic defects. Checkpoint by grouped-val AU-PRO. `--final` retrains on all
scenes for private export (export_sup.py). NOT comparable to unsupervised rows.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from breakthrough.synth1 import UNet, tile_channels, synth_defect, apply_defect, focal_dice
from breakthrough.synth_eval import predict_probs
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import load_splits
from research_lab.lab import evaluate_single_view, brief

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "breakthrough" / "supervised_can"
DEVICE = "cuda"
EPOCHS = 22
STEPS = 140


def load_image_arr(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_mask_arr(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) != 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="train on all scenes (for private export)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _, _, captures = load_splits(DATASET, "can", 42)
    scenes_bad = sorted({c.scene for c in captures if c.mask is not None})
    scenes_good = sorted({c.scene for c in captures if c.mask is None})
    rng = np.random.default_rng(42)
    rng.shuffle(scenes_bad); rng.shuffle(scenes_good)
    if args.final:
        train_scenes = set(scenes_bad) | set(scenes_good)
        val_captures = []
    else:
        nbad = int(round(0.6 * len(scenes_bad))); ngood = int(round(0.6 * len(scenes_good)))
        train_scenes = set(scenes_bad[:nbad]) | set(scenes_good[:ngood])
        val_captures = [c for c in captures if c.scene not in train_scenes]
    train_captures = [c for c in captures if c.scene in train_scenes]
    print(f"train scenes {len(train_scenes)} captures {len(train_captures)} val captures {len(val_captures)}", flush=True)
    # preload train capture images+masks
    train_data = []
    for c in train_captures:
        train_data.append((load_image_arr(c.image), load_mask_arr(c.mask) if c.mask else None))
    rng_t = np.random.default_rng(0)
    torch.manual_seed(0)
    model = UNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    def sample_batch(bs=16):
        xs, ys = [], []
        for _ in range(bs):
            kind = rng_t.choice(["real", "synth", "healthy"], p=[0.4, 0.35, 0.25])
            img, mask = train_data[rng_t.integers(len(train_data))]
            h, w = img.shape[:2]
            lab = np.zeros((256, 256), dtype=np.float32)
            if kind == "real" and mask is not None and mask.any():
                ys_idx, xs_idx = np.nonzero(mask)
                j = rng_t.integers(len(ys_idx))
                cy, cx = int(ys_idx[j]), int(xs_idx[j])
                y0 = int(np.clip(cy - rng_t.integers(32, 224), 0, h - 256))
                x0 = int(np.clip(cx - rng_t.integers(32, 224), 0, w - 256))
                tile = img[y0:y0 + 256, x0:x0 + 256].copy()
                lab = mask[y0:y0 + 256, x0:x0 + 256].astype(np.float32)
            elif kind == "synth":
                y0 = int(rng_t.integers(0, h - 256)); x0 = int(rng_t.integers(0, w - 256))
                tile = img[y0:y0 + 256, x0:x0 + 256].copy()
                donor_img = train_data[rng_t.integers(len(train_data))][0]
                dh, dw = donor_img.shape[:2]
                dy = int(rng_t.integers(0, dh - 256)); dx = int(rng_t.integers(0, dw - 256))
                donor = donor_img[dy:dy + 256, dx:dx + 256]
                m = synth_defect(rng_t, (256, 256))
                if m.sum() >= 3:
                    tile = apply_defect(tile, m, donor, rng_t)
                    lab = m.astype(np.float32)
            else:
                y0 = int(rng_t.integers(0, h - 256)); x0 = int(rng_t.integers(0, w - 256))
                tile = img[y0:y0 + 256, x0:x0 + 256].copy()
                if mask is not None:
                    lab = mask[y0:y0 + 256, x0:x0 + 256].astype(np.float32)
            if rng_t.random() < 0.5:
                tile = np.clip(tile.astype(np.float32) * rng_t.uniform(0.75, 1.3), 0, 255)
                tile = tile.astype(np.uint8)
            if rng_t.random() < 0.5:
                tile = tile[:, ::-1].copy(); lab = lab[:, ::-1].copy()
            xs.append(tile_channels(tile.astype(np.uint8)))
            ys.append(lab[None])
        return torch.from_numpy(np.stack(xs)).to(DEVICE), torch.from_numpy(np.stack(ys)).to(DEVICE)

    def eval_val():
        if not val_captures:
            return -1.0
        images = [load_image_arr(c.image) for c in val_captures]
        masks = [load_mask_arr(c.mask) if c.mask else None for c in val_captures]
        probs = predict_probs(model, images)
        maps = []
        for p in probs:
            mm = np.clip(finalize_map(np.nan_to_num(p.astype(np.float32)), 5, 99.9), -10, 100)
            maps.append(roundtrip_map(mm, 1.5))
        cache = {"meta": {"captures": [{"image": str(c.image), "scene": c.scene, "lighting": c.lighting,
                                        "is_defective": c.mask is not None} for c in val_captures]},
                 "present": [m is not None for m in masks], "test_masks": masks}
        s = evaluate_single_view(cache, maps, "sup_val")
        print(f"  val[{brief(s)}]", flush=True)
        return s["au_pro_mean"]

    best = -1
    history = []
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for step in range(STEPS):
            x, y = sample_batch(16)
            opt.zero_grad()
            loss = focal_dice(model(x), y)
            loss.backward(); opt.step()
            losses.append(float(loss.item()))
        sched.step()
        msg = f"epoch {epoch} loss={np.mean(losses):.4f} {time.perf_counter()-t0:.0f}s"
        if not args.final and (epoch % 2 == 1 or epoch == EPOCHS - 1):
            au = eval_val()
            msg += f" valAU={au*100:.2f}"
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_au_pro": au})
            if au > best:
                best = au
                torch.save(model.state_dict(), OUT / "best.pt")
        else:
            history.append({"epoch": epoch, "loss": float(np.mean(losses))})
        print(msg, flush=True)
        (OUT / ("final_history.json" if args.final else "history.json")).write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.final:
        torch.save(model.state_dict(), OUT / "final.pt")
    print("DONE best val", best, flush=True)


if __name__ == "__main__":
    main()
