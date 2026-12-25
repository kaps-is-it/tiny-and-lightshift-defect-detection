"""Stage-3 greedy ensemble: base = ens1-selected maps reweighted + localsub,
then greedy-add any member maps found on disk (ens1 members, tile128, tile384)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from breakthrough.score import load_eval_cache
from research_lab.lab import evaluate_single_view, brief

ROOT = Path(__file__).resolve().parents[1]
ENS1 = ROOT / "breakthrough" / "ens1_maps.npz"
MEMBER_DIR = ROOT / "breakthrough" / "members"
RESULTS = ROOT / "breakthrough" / "results_ens3.json"
OUTNPZ = ROOT / "breakthrough" / "ens3_maps.npz"


def load_maps(path: Path):
    z = np.load(path)
    keys = sorted(int(k[1:]) for k in z.files if k.startswith("m") and k[1:].isdigit())
    if not keys:
        return None
    return [z[f"m{i}"].astype(np.float32) for i in keys]


def main() -> None:
    t0 = time.perf_counter()
    cache = load_eval_cache()
    results = {}
    z = np.load(ENS1)
    keys = sorted(int(k[1:]) for k in z.files if k.startswith("m") and k[1:].isdigit())
    ens1_maps = [z[f"m{i}"].astype(np.float32) for i in keys]
    # base: ens1 (weight 3) + localsub (weight 1) == ens2 best construction
    loc = load_maps(MEMBER_DIR / "localsub_final.npz")
    if loc is not None:
        current = [(3 * a + b) / 4 for a, b in zip(ens1_maps, loc)]
        n_eff = 4.0
    else:
        current = ens1_maps
        n_eff = 3.0
    s0 = evaluate_single_view(cache, current, "base_ens1+localsub")
    sx0 = evaluate_single_view(cache, current, "base+six", six_view=True)
    results["base"] = {"single": s0["au_pro_mean"], "six": sx0["au_pro_mean"]}
    print(f"base single={s0['au_pro_mean']*100:.2f} six={sx0['au_pro_mean']*100:.2f}", flush=True)
    best = s0["au_pro_mean"]

    candidates: dict[str, list[np.ndarray]] = {}
    # ens1 individual members
    member_names = sorted({re.match(r"member_(.+)_(\d+)$", k).group(1) for k in z.files if k.startswith("member_")})
    for name in member_names:
        keys_m = sorted(int(k.rsplit("_", 1)[1]) for k in z.files if k.startswith(f"member_{name}_"))
        candidates[f"ens1:{name}"] = [z[f"member_{name}_{i}"].astype(np.float32) for i in keys_m]
    for fname, label in (("tile128_final.npz", "tile128"), ("tile384_final.npz", "tile384")):
        p = MEMBER_DIR / fname
        if p.exists():
            candidates[label] = load_maps(p)

    selected = []
    remaining = dict(candidates)
    while remaining:
        trial_best, trial_name, trial_maps = best, None, None
        for name in sorted(remaining):
            cand = [(a * n_eff + b) / (n_eff + 1) for a, b in zip(current, remaining[name])]
            s = evaluate_single_view(cache, cand, name)["au_pro_mean"]
            print(f"  try +{name}: {s*100:.2f}", flush=True)
            if s > trial_best:
                trial_best, trial_name, trial_maps = s, name, cand
        if trial_name is None:
            break
        selected.append(trial_name)
        del remaining[trial_name]
        current = trial_maps
        n_eff += 1
        best = trial_best
        sx = evaluate_single_view(cache, current, "+six", six_view=True)["au_pro_mean"]
        results[f"greedy_{len(selected)}"] = {"added": trial_name, "single": best, "six": sx}
        print(f"selected +{trial_name}: single={best*100:.2f} six={sx*100:.2f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    np.savez_compressed(OUTNPZ, **{f"m{i}": m.astype(np.float16) for i, m in enumerate(current)})
    (ROOT / "breakthrough" / "ens3_selection.json").write_text(
        json.dumps({"added": selected, "n_eff": n_eff, "single": best}, indent=2), encoding="utf-8")
    print("DONE", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
