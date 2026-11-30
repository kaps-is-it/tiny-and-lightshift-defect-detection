"""Combine individually-promising cached variants and check for additive gains.

Baseline champion: weight=0.75, dark, post_filter=5, percentile=99.5,
roundtrip scale=2.0, 3-bank mean, (six-view scene mean optional).
"""
from __future__ import annotations

import json
from pathlib import Path

from research_lab.experiments_cached import precompute, per_seed_final, ensemble, finalize, combine
from research_lab.lab import ENSEMBLE_SEEDS, brief, evaluate_single_view, load_cache

OUT = Path(__file__).resolve().parent / "results"


def main():
    cache = load_cache()
    n = len(cache["meta"]["captures"])
    per_seed = precompute(cache)
    results = {}

    def score(name, combine_kw=None, final_kw=None, six_view=True, ensemble_mode="mean"):
        per = per_seed_final(per_seed, n, combine_kw=combine_kw or {}, final_kw=final_kw or {})
        maps = ensemble(per, ensemble_mode)
        s1 = evaluate_single_view(cache, maps, name)
        line = f"{name:52s} single[{brief(s1)}]"
        rec = {"single": s1}
        if six_view:
            s6 = evaluate_single_view(cache, maps, name + "+sixview", six_view=True)
            rec["six_view"] = s6
            line += f"\n{'':52s} sixview[{brief(s6)}]"
        results[name] = rec
        print(line, flush=True)

    CK = {}
    FK = {}
    # baseline
    score("baseline w0.75 p99.5 f5 sc2", CK, FK)
    # individual
    score("w0.5", {"weight": 0.5}, FK)
    score("p99.9", CK, {"percentile": 99.9})
    score("+grad0.25", {"weight": 0.75, "extra": {"grad": 0.25}}, FK)
    score("sc1.5", CK, {"scale": 1.5})
    score("polarity_both", {"polarity": "both"}, FK)
    # combinations
    score("w0.5 + p99.9", {"weight": 0.5}, {"percentile": 99.9})
    score("w0.5 + grad0.25", {"weight": 0.5, "extra": {"grad": 0.25}}, FK)
    score("w0.5 + p99.9 + grad0.25", {"weight": 0.5, "extra": {"grad": 0.25}}, {"percentile": 99.9})
    score("w0.5 + p99.9 + grad0.25 + sc1.5", {"weight": 0.5, "extra": {"grad": 0.25}}, {"percentile": 99.9, "scale": 1.5})
    score("w0.5 + p99.9 + sc1.5", {"weight": 0.5}, {"percentile": 99.9, "scale": 1.5})
    score("w0.5 + p99.9 + f7", {"weight": 0.5}, {"percentile": 99.9, "post_filter": 7})
    score("w0.5 + p99.9 + grad0.25 + sc1.0", {"weight": 0.5, "extra": {"grad": 0.25}}, {"percentile": 99.9, "scale": 1.0})
    # both-polarity + grad + p99.9
    score("both + p99.9", {"polarity": "both"}, {"percentile": 99.9})
    score("both + grad0.25", {"polarity": "both", "extra": {"grad": 0.25}}, FK)
    # grad weight tuning with w0.5
    for g in (0.1, 0.25, 0.5, 0.75):
        score(f"w0.5 + grad{g}", {"weight": 0.5, "extra": {"grad": g}}, FK, six_view=False)
    # ensemble mode with best combo
    best_ck = {"weight": 0.5, "extra": {"grad": 0.25}}
    best_fk = {"percentile": 99.9}
    for mode in ("mean", "median", "trimmed"):
        score(f"best + ensemble_{mode}", best_ck, best_fk, ensemble_mode=mode)

    (OUT / "experiments_combined.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved {OUT/'experiments_combined.json'}", flush=True)


if __name__ == "__main__":
    main()
