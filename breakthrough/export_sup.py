"""Export supervised-can private maps as float16 TIFFs (scale 2) + binary PNGs.

Uses supervised_can/final.pt if present else best.pt. Supervised track only.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from breakthrough.synth1 import UNet
from breakthrough.synth_eval import predict_probs
from local_contrast.prepare_submission import downscale_map

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "breakthrough" / "submission_supervised"
CKPTS = [ROOT / "breakthrough" / "supervised_can" / "final.pt",
         ROOT / "breakthrough" / "supervised_can" / "best.pt"]


def main() -> None:
    ckpt = next((p for p in CKPTS if p.exists()), None)
    if ckpt is None:
        print("no supervised checkpoint; skip", flush=True)
        return
    t0 = time.perf_counter()
    model = UNet().to("cuda")
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    for split in ("test_private", "test_private_mixed"):
        files = sorted((DATASET / "can" / split).rglob("*.png"))
        print(f"{split}: {len(files)} images", flush=True)
        images = []
        for p in files:
            with Image.open(p) as im:
                images.append(np.asarray(im.convert("RGB")))
        probs = predict_probs(model, images)
        for p, prob in zip(files, probs):
            rel = p.relative_to(DATASET / "can" / split)
            small = downscale_map(prob.astype(np.float32), 2.0).astype(np.float16)
            out_t = OUT / "anomaly_images" / "can" / split / rel.with_suffix(".tiff")
            out_t.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(out_t, small)
            bin_small = np.asarray(Image.fromarray((prob > 0.5).astype(np.uint8)).resize(
                (small.shape[1], small.shape[0]), Image.Resampling.NEAREST))
            out_b = OUT / "anomaly_images_thresholded" / "can" / split / rel.with_suffix(".png")
            out_b.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(bin_small).save(out_b)
        print(f"{split} done {time.perf_counter()-t0:.0f}s", flush=True)
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
