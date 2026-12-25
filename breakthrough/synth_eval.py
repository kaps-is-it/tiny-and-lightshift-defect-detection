"""Evaluate trained synth1 UNet on public Can: alone and blended with ctrl."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from breakthrough.score import load_eval_cache, report
from breakthrough.synth1 import UNet, tile_channels
from local_contrast.prepare_submission import finalize_map, roundtrip_map
from local_contrast.run_experiment import tiles
from research_lab.lab import evaluate_single_view, brief, rebuild_fusion
from breakthrough.post1 import perchannel_dark
from local_contrast.detail_branch import _summary

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research_lab" / "cache"
CKPT = ROOT / "breakthrough" / "synth1" / "best.pt"
RESULTS = ROOT / "breakthrough" / "results_synth1.json"
DEVICE = "cuda"
TILE, BATCH = 256, 16


@torch.no_grad()
def predict_probs(model, images_u8):
    model.eval()
    out = []
    taper = np.maximum(np.hanning(TILE), 0.1).astype(np.float32)
    window = taper[:, None] * taper[None, :]
    for im in images_u8:
        image = Image.fromarray(im.astype(np.uint8))
        crops = list(tiles(image, TILE))
        acc = np.zeros((image.height, image.width), dtype=np.float32)
        wsum = np.zeros_like(acc)
        for start in range(0, len(crops), BATCH):
            batch = crops[start:start + BATCH]
            xs = torch.from_numpy(np.stack([tile_channels(p) for p, _, _ in batch])).to(DEVICE)
            probs = torch.sigmoid(model(xs))[:, 0].cpu().numpy()
            for prob, (_, frame, (x, y, x2, y2)) in zip(probs, batch, strict=True):
                # prob is 256x256 model-input; crop padding frame
                h, w = y2 - y, x2 - x
                crop = prob[frame[1]:frame[3], frame[0]:frame[2]]
                crop = np.asarray(Image.fromarray(crop).resize((w, h), Image.Resampling.BILINEAR))
                tw = window[:h, :w]
                acc[y:y2, x:x2] += tw * crop
                wsum[y:y2, x:x2] += tw
        out.append(acc / np.maximum(wsum, 1e-6))
    return out


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images = [np.asarray(a) for a in np.load(OLD / "val_images.npz").values()]
    test_images = [np.asarray(a) for a in np.load(OLD / "test_images.npz").values()]
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    print(f"loaded {CKPT} {time.perf_counter()-t0:.0f}s", flush=True)
    test_probs = predict_probs(model, test_images)
    print(f"test probs {time.perf_counter()-t0:.0f}s", flush=True)

    def fin(maps):
        out = []
        for m in maps:
            mm = np.nan_to_num(m.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            mm = np.clip(finalize_map(mm, 5, 99.9), -10.0, 100.0)
            out.append(roundtrip_map(mm, 1.5))
        return out

    results = {}
    synth_maps = fin(test_probs)
    results["synth_alone"] = report(cache, synth_maps, "synth_alone")

    # partner: seed42 cache deep + per-channel branch
    with np.load(OLD / "seed42_test_maps.npz") as z:
        test_deep_raw = [z[f"t{i}"].astype(np.float32) for i in range(len(test_images))]
    with np.load(OLD / "seed42_val_maps.npz") as z:
        val_deep_raw = [z[f"v{i}"].astype(np.float32) for i in range(len(val_images))]
    fusion = rebuild_fusion(json.loads((OLD / "seed42_fusion.json").read_text(encoding="utf-8")))
    val_pc = [perchannel_dark(im) for im in val_images]
    stats = _summary(np.concatenate([m.ravel() for m in val_pc]))
    ctrl_maps = []
    for d, im in zip(test_deep_raw, test_images):
        parts = fusion.components(gaussian_filter(d, 2.0), im.astype(np.float32))
        pc = (perchannel_dark(im) - stats[0]) / stats[1]
        ctrl_maps.append(roundtrip_map(finalize_map(parts["deep"] + 0.5 * pc, 5, 99.9), 1.5))
    results["ctrl_seed42_pc"] = report(cache, ctrl_maps, "ctrl_seed42_pc")
    for w in (0.25, 0.5):
        blend = [(1 - w) * a + w * b for a, b in zip(ctrl_maps, synth_maps)]
        results[f"blend_synth{w}"] = report(cache, blend, f"blend_synth{w}")
    RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
