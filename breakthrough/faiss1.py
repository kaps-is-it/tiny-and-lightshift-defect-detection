"""FAISS approximate-NN parity/speed probe at bank 262144 (first 12 test images)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "breakthrough" / "cache_feat"


def main() -> None:
    try:
        import faiss
    except Exception as e:
        print(f"faiss unavailable ({e}); skip", flush=True)
        return
    from breakthrough.score import FeatStore, Variant, nn_distances
    pool = np.load(FEAT / "train_pool.npy")
    mu = pool.astype(np.float32).mean(0)
    v = Variant(pool=pool, pool_mean=mu, bank_size=262144, seed=42)
    bank = v.bank.cpu().numpy()
    store = FeatStore("test")
    patches = []
    for i in range(12):
        p, _ = store.image(i)
        patches.append(p.astype(np.float32))
    q = np.concatenate(patches)
    print(f"queries {q.shape} bank {bank.shape}", flush=True)
    t0 = time.perf_counter()
    exact = nn_distances(q, v.bank, "euclid", 1)
    t_exact = time.perf_counter() - t0
    for kind in ("flat", "ivf"):
        t0 = time.perf_counter()
        if kind == "flat":
            index = faiss.IndexFlatL2(bank.shape[1])
        else:
            quantizer = faiss.IndexFlatL2(bank.shape[1])
            index = faiss.IndexIVFFlat(quantizer, bank.shape[1], 256)
            index.train(bank)
            index.nprobe = 16
        index.add(bank)
        d2, _ = index.search(q, 1)
        approx = np.sqrt(np.maximum(d2[:, 0], 0))
        corr = float(np.corrcoef(exact, approx)[0, 1])
        print(f"{kind}: build+query {time.perf_counter()-t0:.1f}s corr={corr:.5f} (exact {t_exact:.1f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
