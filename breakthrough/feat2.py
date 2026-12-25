"""Feature-space scoring variants on cached ResNet-18 tile features (Can).

Variants (each produces deep maps -> champion finalize -> AU-PRO):
 A. DePrint-style residual projection: SVD of normal (val) NN residuals,
    project them out of test residuals, rescore by projected norm.
 B. LocalSubspaceAD: KMeans mixture of PCAs on the train pool, min residual.
 C. Per-location diagonal Gaussian (PaDiM-lite) in full-image grid coords,
    fit on a train subset with coordinates.
 D. Neighborhood ridge predictor (PNI-lite): predict centre feature from the
    mean of its 8 neighbors (fit ridge on train subset grids), residual score.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from breakthrough.feat1 import soft_projector  # noqa: F401  (reuse patterns)
from breakthrough.score import FeatStore, Variant, deep_maps, finalize_maps, load_eval_cache, load_images, report, stitch_maps, DEVICE
from local_contrast.detector import PatchDetector
from local_contrast.run_experiment import normalize, tiles

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"
DATASET = ROOT / "data" / "mvtec_ad_2"
RESULTS = ROOT / "breakthrough" / "results_feat2.json"
TILE, BATCH = 256, 32


@torch.inference_mode()
def extract_subset(det: PatchDetector, paths: list[Path]):
    """Return list of (patches float32 (T*1024,384), centers (T*1024,2) image coords, tile meta)."""
    out = []
    for path in paths:
        with Image.open(path) as im:
            image = im.convert("RGB")
        crops = list(tiles(image, TILE))
        feats, metas, centers = [], [], []
        for start in range(0, len(crops), BATCH):
            batch = crops[start:start + BATCH]
            grid = det._feature_grid(normalize([p for p, _, _ in batch]))  # (B,32,32,384)
            feats.append(grid.flatten(1, 2).reshape(-1, 384).cpu().numpy())
            for bi, (pixels, frame, (x, y, x2, y2)) in enumerate(batch):
                metas.append({"frame": list(frame), "bounds": [x, y, x2, y2]})
                # native coords of each of the 32x32 cells (approx via frame crop)
                fw, fh = x2 - x, y2 - y
                cols = x + (np.arange(32) + 0.5) * fw / 32
                rows = y + (np.arange(32) + 0.5) * fh / 32
                yy, xx = np.meshgrid(rows, cols, indexing="ij")
                centers.append(np.stack([yy.ravel(), xx.ravel()], axis=1))
        out.append((np.concatenate(feats), np.concatenate(centers), metas, image.size))
    return out


@torch.no_grad()
def nn_residuals(patches: np.ndarray, bank: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    """Return (distances, residual vectors cpu) for patches vs bank (euclid)."""
    bank_t = bank.T.contiguous()
    bank_sq = bank.square().sum(dim=1)
    dists, resids = [], []
    for start in range(0, len(patches), 1024):
        chunk = torch.from_numpy(patches[start:start + 1024].astype(np.float32)).to(DEVICE)
        d = torch.addmm(bank_sq, chunk, bank_t, alpha=-2.0)
        d += chunk.square().sum(dim=1, keepdim=True)
        d.clamp_min_(0)
        mind, idx = d.min(dim=1)
        nn_vec = bank[idx]
        dists.append(mind.sqrt().cpu().numpy())
        resids.append((chunk - nn_vec).cpu())
    return np.concatenate(dists), torch.cat(resids)


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    val_images, test_images = load_images()
    val_store, test_store = FeatStore("val"), FeatStore("test")
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    results = {}

    def run_deep(name, deep_val, deep_test):
        maps, _ = finalize_maps(deep_val, deep_test, val_images, test_images)
        out = report(cache, maps, name)
        results[name] = out
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"[{name} total {time.perf_counter()-t0:.0f}s]", flush=True)

    def assemble(store: FeatStore, score_fn) -> list[np.ndarray]:
        maps = []
        for i in range(len(store.index)):
            patches, meta = store.image(i)
            d = score_fn(patches.astype(np.float32))
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * meta["n_tiles"]))[:-1]]
            maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
        return maps

    # ---------- A. DePrint residual projection ----------
    base = Variant(pool=pool, pool_mean=mu, bank_size=4096, seed=42)
    print("val residuals for SVD...", flush=True)
    val_res = []
    for i in range(len(val_store.index)):
        patches, _ = val_store.image(i)
        _, r = nn_residuals(patches, base.bank)
        val_res.append(r[::16].cpu())
    R = torch.cat(val_res).float().to(DEVICE)
    U, S, Vh = torch.linalg.svd(R, full_matrices=False)
    print(f"residual SVD top singulars {S[:6].tolist()} {time.perf_counter()-t0:.0f}s", flush=True)
    for rank in (8, 16, 32, 64):
        dirs = Vh[:rank]  # (r,384)

        dirs_cpu = dirs.cpu()

        def make_fn(dirs=dirs_cpu):
            def fn(patches):
                _, resid = nn_residuals(patches, base.bank)
                proj = resid @ dirs.T @ dirs
                return (resid - proj).norm(dim=1).numpy()
            return fn
        fn = make_fn()
        run_deep(f"deprint_r{rank}", assemble(val_store, fn), assemble(test_store, fn))

    # ---------- B. LocalSubspaceAD ----------
    from sklearn.cluster import MiniBatchKMeans
    sample = pool[np.random.default_rng(0).choice(len(pool), 100000, replace=False)].astype(np.float32)
    for k_clusters, tau in ((12, 0.99), (24, 0.99), (12, 0.95)):
        km = MiniBatchKMeans(n_clusters=k_clusters, random_state=0, batch_size=8192, n_init=3).fit(sample)
        labels = km.predict(sample)
        comps = []
        for c in range(k_clusters):
            X = sample[labels == c]
            if len(X) < 500:
                comps.append(None); continue
            m = X.mean(0)
            cov = np.cov((X - m).T)
            vals, vecs = np.linalg.eigh(cov)
            cum = np.cumsum(vals[::-1]) / vals.sum()
            r = int(np.searchsorted(cum, tau) + 1)
            comps.append((m, vecs[:, ::-1][:, :r].astype(np.float32)))
        print(f"LocalSubspace k={k_clusters} tau={tau} sizes={[0 if c is None else c[1].shape[1] for c in comps]}", flush=True)

        def make_fn2(comps=comps):
            mus = torch.stack([torch.from_numpy(c[0]).to(DEVICE) if c else torch.zeros(384, device=DEVICE) for c in comps])
            def fn(patches):
                x = torch.from_numpy(patches).to(DEVICE)
                best = torch.full((len(x),), 1e18, device=DEVICE)
                for ci, c in enumerate(comps):
                    if c is None:
                        continue
                    V = torch.from_numpy(c[1]).to(DEVICE)
                    d = x - mus[ci]
                    resid = d - (d @ V) @ V.T
                    best = torch.minimum(best, resid.norm(dim=1))
                return best.cpu().numpy()
            return fn
        fn2 = make_fn2()
        run_deep(f"localsub_k{k_clusters}_t{tau}", assemble(val_store, fn2), assemble(test_store, fn2))

    # ---------- C/D. need train subset grids ----------
    meta_old = json.loads((ROOT / "research_lab" / "cache" / "meta.json").read_text(encoding="utf-8"))
    train_paths = [DATASET / p for p in meta_old["training"]][::4]  # 103 images
    det = PatchDetector(DEVICE, bank_size=1, seed=0)
    subset = extract_subset(det, train_paths)
    print(f"subset extracted {len(subset)} images {time.perf_counter()-t0:.0f}s", flush=True)

    # C. per-location diagonal Gaussian on image grid (stride-8 bins over 1024x2232)
    H, W = 1024, 2232
    gh, gw = H // 8, W // 8
    cell_sum = np.zeros((gh, gw, 384), dtype=np.float64)
    cell_sq = np.zeros((gh, gw, 384), dtype=np.float64)
    cell_n = np.zeros((gh, gw), dtype=np.float64)
    for patches, centers, _, _ in subset:
        gy = np.clip((centers[:, 0] // 8).astype(int), 0, gh - 1)
        gx = np.clip((centers[:, 1] // 8).astype(int), 0, gw - 1)
        np.add.at(cell_sum, (gy, gx), patches)
        np.add.at(cell_sq, (gy, gx), patches.astype(np.float64) ** 2)
        np.add.at(cell_n, (gy, gx), 1)
    global_mean = cell_sum.sum(axis=(0, 1)) / max(cell_n.sum(), 1)
    global_var = cell_sq.sum(axis=(0, 1)) / max(cell_n.sum(), 1) - global_mean ** 2
    cnt = np.maximum(cell_n, 1)
    cell_mean = np.where(cell_n[..., None] > 20, cell_sum / cnt[..., None], global_mean)
    cell_var = np.where(cell_n[..., None] > 20, np.maximum(cell_sq / cnt[..., None] - cell_mean ** 2, 1e-3),
                         np.maximum(global_var, 1e-3))
    # shrink per-cell stats toward global by count (empirical-Bayes-ish)
    wgt = (cell_n / (cell_n + 200))[..., None]
    cell_mean = wgt * cell_mean + (1 - wgt) * global_mean
    cell_var = wgt * cell_var + (1 - wgt) * np.maximum(global_var, 1e-3)

    def perloc_fn_factory(shape):
        def fn(patches_and_meta):
            pass
        return fn

    def assemble_perloc(store: FeatStore):
        maps = []
        for i in range(len(store.index)):
            patches, meta = store.image(i)
            # centers per tile in order
            centers_all = []
            for tm in meta["tiles"]:
                x, y, x2, y2 = tm["bounds"]
                cols = x + (np.arange(32) + 0.5) * (x2 - x) / 32
                rows = y + (np.arange(32) + 0.5) * (y2 - y) / 32
                yy, xx = np.meshgrid(rows, cols, indexing="ij")
                centers_all.append(np.stack([yy.ravel(), xx.ravel()], axis=1))
            centers = np.concatenate(centers_all)
            gy = np.clip((centers[:, 0] // 8).astype(int), 0, gh - 1)
            gx = np.clip((centers[:, 1] // 8).astype(int), 0, gw - 1)
            m = cell_mean[gy, gx].astype(np.float32)
            v = cell_var[gy, gx].astype(np.float32)
            d = np.sqrt(np.mean((patches - m) ** 2 / v, axis=1)).astype(np.float32)
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * meta["n_tiles"]))[:-1]]
            maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
        return maps

    run_deep("perloc_diag", assemble_perloc(val_store), assemble_perloc(test_store))

    # D. neighborhood ridge predictor: center ~ a * mean(8 neighbors) per channel-group ridge (shared scalar a per dim via diagonal)
    # Fit diagonal scaling: c_hat = alpha * neighbor_mean (per-channel alpha LS on subset grids)
    num = np.zeros(384); den = np.zeros(384)
    for patches, centers, metas, size in subset:
        grids = patches.reshape(len(metas), 32, 32, 384)
        neigh = np.zeros_like(grids)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                neigh += np.roll(np.roll(grids, dy, axis=1), dx, axis=2)
        neigh /= 8
        c = grids.reshape(-1, 384); nm = neigh.reshape(-1, 384)
        num += (c * nm).sum(0); den += (nm * nm).sum(0)
    alpha = (num / np.maximum(den, 1e-9)).astype(np.float32)

    def assemble_pni(store: FeatStore):
        maps = []
        for i in range(len(store.index)):
            patches, meta = store.image(i)
            grids = patches.reshape(len(meta["tiles"]), 32, 32, 384).astype(np.float32)
            neigh = np.zeros_like(grids)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    neigh += np.roll(np.roll(grids, dy, axis=1), dx, axis=2)
            neigh /= 8
            resid = grids - neigh * alpha
            d = np.linalg.norm(resid, axis=-1).reshape(-1)
            per_tile = [g.reshape(32, 32) for g in np.split(d, np.cumsum([1024] * meta["n_tiles"]))[:-1]]
            maps.append(stitch_maps(per_tile, meta["tiles"], tuple(meta["shape"][:2])).astype(np.float32))
        return maps

    run_deep("pni_diag", assemble_pni(val_store), assemble_pni(test_store))
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
