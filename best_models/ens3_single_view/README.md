# Best single-view model: ens3 ensemble (74.01% AU-PRO@5%, public Can)

One photo per prediction. This is the best single-image result from the
December 2026 breakthrough experiments (`breakthrough/EXPERIMENT_LOG.md`).

**Score: 74.01% AU-PRO @ 5% pixel FPR single-view (75.69% with the six-view
mean fusion), up from the project champion's 68.17% / 69.36%.**

## Construction

Equal-weight mean of finished (post-processed) maps from three member groups,
selected greedily on the public split (`ens3.py`):

1. **ens1 trio** (`ens1.py`): per-channel-branch ResNet-18 tile models with
   banks of 131072 (`pc_b131072`, 70.59%), 262144 (`pc_b262144`, 70.07%) and a
   5-seed bagged deep mean at bank 4096 (`pc_bag5`, 67.52%). Greedy result:
   71.65% single / 74.23% six-view.
2. **LocalSubspace member** (`localsub_member.py`): KMeans-12 mixture of PCA
   subspaces (τ=0.95) over the train pool, min-residual deep map +
   per-channel branch (63.87% alone). Added at weight 1/4 → 73.05% / 75.28%.
3. **Tile-128 member** (`msfeat2.py`): native 128px tiles (fit-frame upscaled
   inside the detector) at bank 131072 + per-channel branch (72.74% alone —
   the best single-config single-view result). Added at weight 1/5 → **74.01% / 75.69%**.

Every member shares the same recipe otherwise: frozen ImageNet ResNet-18,
native tiles with Hann stitching, σ=2 smoothing, per-channel RGB dark
z-score branch (radius 25, weight 0.5, standardised on good validation),
5×5 maximum filter, per-image p99.9 normalisation, 1.5× float16 round-trip.

## How to reproduce

From the repository root (the copies here import the shared `breakthrough`
package, which is also committed; feature caches are rebuilt locally and are
not in git):

```sh
python -m breakthrough.featcache      # ResNet tile-feature cache + 300k pool (Can)
python -m breakthrough.localsub_member
python -m breakthrough.msfeat2        # tile128/tile384 pools + cross-scale fusion probes
python -m breakthrough.ens1           # greedy ens1 (writes ens1_maps.npz, ~4.2GB local only)
python -m breakthrough.ens3           # stage-3 greedy -> ens3_maps.npz + ens3_selection.json
```

Per-stage scores: `results_ens1.json`, `results_localsub_member.json`,
`results_msfeat2.json`, `results_ens3.json` in this folder.
Full experiment history: `../../breakthrough/EXPERIMENT_LOG.md`.
