"""Estimate the illumination-drift subspace of ResNet-18 context features.

Zero-warp paired photometric views of normal training images (exposure,
gamma, white balance, directional shading, vignette). Same patch location
across views -> paired feature differences. Solve the generalized eigenproblem
C_drift v = lambda (C_struct + beta I) v and save a Wiener-soft projector
P = I - Q diag(w) Q^T with w_i = lambda_i / (lambda_i + 1), Q an orthonormal
basis of the top-r drift directions (TopoVoid-style pre-kNN alignment).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import eigh

from local_contrast.detector import PatchDetector
from local_contrast.run_experiment import normalize, tiles

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "mvtec_ad_2"
OUT = ROOT / "breakthrough" / "cache_feat"
DEVICE = "cuda"
TILE, BATCH = 256, 32
SUBSET_STEP = 6  # every 6th train image (~69 images)


def photometric_variants(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """rgb float32 HxWx3 in [0,1] -> dict of variants (clipped [0,1])."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out: dict[str, np.ndarray] = {"identity": rgb}
    out["gamma055"] = np.power(rgb, 0.55)
    out["gamma170"] = np.power(rgb, 1.70)
    out["expo065"] = rgb * 0.65
    out["expo140"] = rgb * 1.40
    warm = rgb.copy(); warm[..., 0] *= 1.18; warm[..., 2] *= 0.82
    out["wb_warm"] = warm
    cool = rgb.copy(); cool[..., 0] *= 0.85; cool[..., 2] *= 1.20
    out["wb_cool"] = cool
    ramp_x = 0.75 + 0.5 * (xx / max(w - 1, 1))
    out["shade_x"] = rgb * ramp_x[..., None]
    ramp_y = 0.75 + 0.5 * (yy / max(h - 1, 1))
    out["shade_y"] = rgb * ramp_y[..., None]
    cx, cy = w / 2, h / 2
    r2 = ((xx - cx) / (w / 2)) ** 2 + ((yy - cy) / (h / 2)) ** 2
    out["vignette"] = rgb * (1.0 - 0.35 * np.clip(r2, 0, 1.5) / 1.5)[..., None]
    shadow = 1.0 - 0.45 / (1.0 + np.exp(-(xx - 0.55 * w) / (0.03 * w)))
    out["shadow_band"] = rgb * shadow[..., None].astype(np.float32)
    return {k: np.clip(v, 0, 1) for k, v in out.items()}


@torch.inference_mode()
def image_features(det: PatchDetector, image: Image.Image) -> torch.Tensor:
    crops = list(tiles(image, TILE))
    feats = []
    for start in range(0, len(crops), BATCH):
        batch = crops[start:start + BATCH]
        grid = det._feature_grid(normalize([p for p, _, _ in batch]))
        feats.append(grid.flatten(1, 2).float())
    return torch.cat(feats).reshape(-1, feats[0].shape[-1])


def main() -> None:
    t0 = time.perf_counter()
    meta = json.loads((ROOT / "research_lab" / "cache" / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta["training"]][::SUBSET_STEP]
    print(f"drift subset: {len(train_paths)} images", flush=True)
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    D = 384
    # pass 1: global mean from identity features
    mu = torch.zeros(D, device=DEVICE, dtype=torch.float64)
    n = 0
    id_feats = []
    for path in train_paths:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        f = image_features(det, Image.fromarray((rgb * 255).astype(np.uint8)))
        id_feats.append(f)
        mu += f.double().sum(0); n += len(f)
    mu = (mu / n).float()
    print(f"mean over {n} patches {time.perf_counter()-t0:.0f}s", flush=True)

    c_struct = torch.zeros(D, D, device=DEVICE, dtype=torch.float64)
    c_drift = torch.zeros(D, D, device=DEVICE, dtype=torch.float64)
    nd = 0
    for path, f_id in zip(train_paths, id_feats):
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        centered = (f_id - mu).double()
        c_struct += centered.T @ centered
        for name, var in photometric_variants(rgb).items():
            if name == "identity":
                continue
            f_var = image_features(det, Image.fromarray((var * 255).astype(np.uint8)))
            d = (f_var - f_id).double()
            c_drift += d.T @ d
            nd += len(d)
    c_struct /= n
    c_drift /= nd
    print(f"covariances done {time.perf_counter()-t0:.0f}s", flush=True)

    A = c_drift.cpu().numpy()
    B = c_struct.cpu().numpy()
    beta = 1e-3 * np.trace(B) / D
    vals, vecs = eigh(A, B + beta * np.eye(D))  # ascending
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    print("top generalized eigenvalues:", np.round(vals[:12], 3), flush=True)
    np.savez(OUT / "drift.npz", mu=mu.cpu().numpy(), vals=vals, vecs=vecs,
             c_struct=B, c_drift=A)
    print(f"saved drift.npz {time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
