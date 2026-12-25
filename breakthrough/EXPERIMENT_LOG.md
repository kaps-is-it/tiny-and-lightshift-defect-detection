# Breakthrough experiment log (Can, public MVTec AD 2, AU-PRO@5% unless noted)

Purpose: every try gets a name, one-line idea, protocol, and result — so nothing good is lost and nothing bad is retried blindly.
Baselines to beat: project champion 3-bank diverse ensemble **68.17 single / 69.36 six-view**; single-seed tuned-dark controls below (~63.8–64.3 single).
"Single-key" harness A = seed42 cached deep maps + tuned finalize (w0.5, post5, pct99.9, scale1.5). Harness B = fresh tile-feature cache (`cache_feat`), bank4096 seed42 euclid = 64.25/65.69.

| # | Name | Idea in one line | Protocol | Single | Six | Verdict |
|---|---|---|---|---:|---:|---|
| P0 | ctrl_dark25 | Luminance r25 local z-score, dark polarity (champion branch) | A | 63.77 | 64.85 | control |
| P1 | cfar51_11 | Guard-excluded annulus (51−11) mean/std instead of tight box | A | 57.31 | 58.27 | NEG — wider/guarded background loses locality |
| P2 | robust_mad25 | Local MAD-scaled dark residual instead of mean/std z | A | 61.86 | 63.17 | NEG |
| P3 | dog_51_13 | Difference-of-Gaussians (surround51 − centre13)/std25 | A | 33.14 | 33.97 | NEG strong |
| P4 | blackhat31/15 (pixel1) | `grey_opening − lum` (WRONG operator: opening ≤ image) | A | 38.93 | 41.62 | INVALID — rerun corrected (closing) in pixel2 |
| P5 | perchannel_rgb | Mean of per-channel (R,G,B) dark z-scores r25 instead of luminance | A | **65.02** | **66.16** | WIN +1.25 over ctrl; blend with lum worse (64.48) |
| F0 | ctrl_euclid_b4096 | ResNet-18 context NN euclid, bank 4096 (harness B control) | B | 64.25 | 65.69 | control |
| F1 | cosine_b4096 | L2-normalised features + cosine NN | B | 42.29 | 43.68 | NEG strong — feature magnitude carries signal |
| F2 | std_euclid_b4096 | Per-channel standardised (pool μ/σ) Euclidean | B | 60.60 | 62.86 | NEG — raw channel scales carry signal |
| F3 | std_cosine_b4096 | Standardised + cosine | B | 20.85 | 22.55 | NEG strong |
| F4 | euclid_k5_b4096 | Mean distance to 5-NN | B | 64.07 | 65.10 | neutral (tiny ↑0.5) |
| F5 | euclid_b16384 | Bank 4096→16384 uniform | B | **65.47** | **67.33** | WIN +1.22 single / +1.64 six vs F0 |
| F6 | deprint_r8/16/32 | Project top SVD dirs of normal NN-residuals out of test residuals | B | 63.57/62.54/61.96 | 65.23/64.59/64.07 | NEG monotonic in rank |
| F7 | drift_soft4 | Wiener-soft drift projector r=4 (λ₁=13.6 exposure dir damped 0.93) | B | 64.28 | 65.68 | neutral so far (higher r pending) |
| P6 | clipped_annulus | Sigma-clipped (±2σ×2) annulus 51/11 background | A | 56.85 | 57.92 | NEG |
| P7 | sector_median | Median of 8 sector means as background | A | 40.89 | 43.56 | NEG strong — sector median too coarse/noisy |
| P8 | blackhat21 (fixed) | `grey_closing21 − lum` | A | 51.37 | 53.28 | NEG (scaled-by-σ variant 57.15 also NEG) |
| P9 | chan_meanRGB | r25 dark-z on mean(R,G,B) instead of luminance | A | 64.30 | 65.40 | mild WIN +0.53 (perchannel_rgb still better) |
| P10 | chan_G / chan_V / chan_Lstar / lum_blur1 | Single-channel screens | A | 63.72/61.80/63.53/63.68 | 64.87/63.25/64.60/64.94 | ≈ctrl except V NEG |
| P11 | gaussband_max | Gaussian bandpass σ-pairs (1.2,3)(2,5)(3.2,8), per-scale std, max | A | 55.60 | 56.15 | NEG (mean variant killed for RAM, unknown) |
| F8 | cosine_b16384 | Cosine NN, bank 16384 | B | 40.33 | 41.75 | NEG strong |
| F9 | whiten_euclid_b4096 | PCA-whitened (shrinkage .05) Euclidean | B | 64.05 | 66.42 | ≈ctrl single, +0.73 six, tiny 82.25 — ensemble candidate |
| F10 | deprint_r64 | Residual SVD projection rank 64 | B | 63.70 | 65.86 | NEG (r8–32 worse, monotonic-ish) |
| F11 | localsub_k12_t0.99 | KMeans-12 mixture of PCAs (τ=.99), min residual | B | 55.19 | 64.17 | weak single, but six-view tiny-PRO 90.77 (ctrl 81.82) — ensemble candidate for tiny |
| P12 | pc_mean25 (standardised parts) | Per-channel dark-z, each standardised on val, then mean | A | 64.46 | 65.76 | WIN vs ctrl but < raw-mean perchannel (65.02) — standardisation hurts slightly |
| P13 | pc_mean_L / pc_multiradius / pc_r13 | +lum channel / multi-radius / r13 per-channel | A | 64.33/63.80/61.83 | 65.54/65.15/63.47 | NEG vs pc_mean25 |
| G1 | glass_alone | GLASS-lite MLP on cached features, feature-space donor/scale/noise synth | B | 18.53 | 20.13 | NEG strong (meanp_neg 0.27) |
| G2 | blend_glass0.3/0.5 | Final-map blend ctrl×(0.7/0.5)+glass | B | 61.46/55.97 | 62.67/57.69 | NEG (tiny ↑85.1 but AU-PRO ↓) — family closed |
| F12 | localsub_k12_t0.95 / k24_t0.99 | Mixture-of-PCA variants | B | 61.90/56.28 | 66.86/63.44 | t0.95 six-view > ctrl six; ensemble candidate |
| F13 | perloc_diag | Per-location diagonal Gaussian (PaDiM-lite) | B | 50.64 | 52.16 | NEG (rotating can print) |
| F14 | pni_diag | Neighbourhood-mean ridge predictor residual | B | 42.76 | 42.82 | NEG strong |
| P14 | lab_combo / opp_combo / labL_only / pc_plus_opp | Lab a/b abs + opponent channels | A | 58.35/59.77/63.53/63.09 | 60.54/62.14/64.60/64.77 | NEG (chroma adds noise on Can) |
| P15 | pc_r51 | Per-channel r51 | A | (in results_pixel3.json) | — | see json; < pc_mean25 |
| D0 | dino1 v1 | DINOv2-B/14 cache, PIL resize loop | — | — | — | KILLED: stuck in normalize224 PIL loop (py-spy verified); v2 torch-interpolate relaunched |
| F15 | b16384+perchannel | Bank16k × per-channel branch | B | 66.83 | 68.57 | WIN (stacks F5+P5) |
| F16 | bag5x4096+perchannel | 5-seed deep-mean bank4096 × per-channel | B | 67.52 | 68.78 | WIN |
| F17 | b16384_k5+perchannel | Bank16k kNN5 × per-channel | B | 67.01 | 68.07 | WIN < bag5 |
| F18 | b65536+lumdark | Bank 65536 × luminance dark branch | B | 68.46 | 70.60 | WIN — beats champion six (69.36) already |
| F19 | b65536+perchannel | Bank 65536 × per-channel branch | B | **69.34** | **71.45** | **BREAKTHROUGH — beats champion 68.17/69.36 single-bank** |
| F20 | b131072+perchannel / +lumdark | Bank 131072 | B | **70.59**/69.77 | **73.54**/72.76 | WIN — scaling still paying |
| F21 | bag3x65536+perchannel / +lumdark | 3-seed deep-mean bank65536 | B | 70.42/69.27 | 72.83/71.89 | WIN < b131072 single |
| F22 | b262144+perchannel / +lumdark | Bank 262144 (of 300k pool) | B | 70.07/68.94 | **73.95**/72.89 | WIN six-view best; single < b131k (noise-level diff) |
| S1 | synth_alone / blend_synth0.25 | Image-space synth-defect UNet (30ep), alone / blended with seed42-pc ctrl | A/B | 29.62 / 65.05 | 36.07 / 65.39 | NEG alone; blend neutral (ctrl 65.01/66.16) — synth→real transfer weak |
| D1 | dino1 cache | DINOv2-B/14 token cache (pool 200k×3 layers, val/test memmaps) | — | — | — | done; scoring queued in chain |
| E1 | ens1 greedy | pc_b131072 + pc_bag5 + pc_b262144 (equal-weight final-map mean) | B | **71.65** | **74.23** | WIN — new best ensemble; maps in ens1_maps.npz |

## Queued / running (append results as they land)

| Name | Idea | Script | Status |
|---|---|---|---|
| std_euclid / std_cosine | Per-channel standardised Euclidean / cosine | feat1.py | running |
| euclid_k5 | Mean distance to 5-NN instead of 1-NN | feat1.py | queued |
| euclid_b16384 / cosine_b16384 | Bigger bank 16k | feat1.py | queued |
| whiten_euclid | PCA-whitened features (shrinkage 0.05) | feat1.py | queued |
| drift_soft{4,8,16,32,64}, drift_hard{8,16} | TopoVoid step-1: soft/hard projection of lighting-drift subspace (paired photometric views of train normals, generalised eigenproblem; λ₁=13.6) before NN | drift.py + feat_drift.py | soft4 neutral (64.28); rest KILLED for queue speed (16 min/variant under contention) — revisit only if Bures stage pursued |
| drift_soft16_cosine / _b16384 | Drift projection × cosine / bigger bank | feat_drift.py | queued |
| deprint_r{8,16,32,64} | Project top SVD directions of normal NN-residuals out of test residuals | feat2.py | running |
| localsub_k{12,24}_t{0.95,0.99} | KMeans mixture of per-cluster PCA subspaces, min residual | feat2.py | queued |
| perloc_diag | Per-image-location diagonal Gaussian (PaDiM-lite) in native grid coords | feat2.py | queued |
| pni_diag | Neighbourhood ridge predictor (centre from 8-neighbour mean), residual score | feat2.py | queued |
| clipped_annulus | Sigma-clipped (±2σ, 2 iters) annulus 51/11 background | pixel2.py | running |
| sector_median | Median of 8 sector means (integral image) as background | pixel2.py | queued |
| blackhat21/31 (fixed) | `grey_closing − lum` (+/scaled by annulus σ variant) | pixel2.py | queued |
| chan_G/mean/V/Lstar/lum_blur1 | Channel screen at fixed r25 operator | pixel2.py | queued |
| gaussband_max/mean | Gaussian bandpass σ pairs (1.2,3)(2,5)(3.2,8), per-scale standardised | pixel2.py | queued |
| pc_* (pixel3) | Per-channel refinements: multi-radius, Lab a/b abs, opponent, max-vs-mean, ±L channel | pixel3.py | queued after pixel2 |
| frangi | Hessian vesselness dark ridges (skimage) | pixel1.py | KILLED for speed (very slow at native res), result unknown |
| multi-radius lum (pixel1 tail) | r={7,13,25,51} dark-z standardised mean | pixel1.py | KILLED with frangi; superseded by pixel3 pc_multiradius |
| dino_b16384_* | DINOv2 ViT-B/14 tile tokens, cosine bank, layer-standardised average | dino1.py + dino_score.py | caching tokens |
| glass_alone / blend_glass{w} | GLASS-lite MLP head on cached features, feature-space synth defects | glass1.py | script ready, queued |
| synth UNet | Image-space synthetic-defect UNet (RGB+dark/bright/grad channels) | synth1.py | script ready, queued |
| post1 variants | Masked dilation, closing+dilation, sharpen, median prefilter, pct/scale re-sweep with per-channel branch | post1.py | script ready, queued |
| bures (TopoVoid step 2) | Per-frame outlier-trimmed Bures–Monge covariance transport | feat_bures.py (TBD) | planned after drift verdict |
| ens greedy | Greedy ensemble over member final maps (diverse + perchannel + drift + dino + glass) | ens1.py (TBD) | planned after members exist |

## Sequential chain (launched unattended, smoke-tested 55s each)

Smoke: 18/21 started OK. Fixes applied: ens2 NameError (ENSNPZ→ENS1), finetune proj proj-dim 512→256 (layer3 is 256ch). d3_score crash = missing cache (d3cache runs before it in chain). faiss unavailable (graceful skip). export_sup no-checkpoint skip (supervised runs before it).

Chain order: post1 → feat5 (pool300k, bag3x262k) → feat6 (coreset65k/131k) → sixview (order-statistic fusion) → feat7 (hybrid dist, local scaling) → bures (TopoVoid step2) → localsub_member → dino_score → tta1 (flip TTA) → msfeat (tile128/384) → backbone1 (WRN50) → d3cache → d3_score → recon1 (token AE) → partdec (decision rules) → ens2 (greedy stage-2) → transfer (7 cats, bank65k) → export1 (private submission v1) → finetune (SimCLR) → supervised (track B grouped split) → export_sup → faiss1. Results land in breakthrough/results_*.json per script; append verdicts here as they complete.

### Chain-1 harvest (all complete)
| Name | Single | Six | Verdict |
|---|---:|---:|---|
| pc_sharpen0.5 (post1) | 65.47 | 66.43 | tiny WIN over pc_base 65.01 (seed42 harness); masked dilation NEG |
| pool300k+pc / bag3x262144+pc | 68.47/69.48 | 72.97/73.62 | < b131k single; full-pool dilution, bagging no gain at 262k |
| coreset65k/131k+pc | 66.55/67.23 | 72.25/72.44 | NEG vs uniform (greedy outliers); six-view close |
| sixview median (on ens1 maps) | — | 74.61 | WIN +0.37 over mean (74.24) |
| hybrid dist a0.25–1.0 | 64.12→56.22 | — | NEG monotonic |
| localscaling | 7.98 | 15.74 | NEG catastrophic |
| bures_a0.5 (bank4096) | 65.91 | 66.96 | WIN vs ctrl 64.25/65.69 (+1.7/+1.3); a1.0 neutral; drift variant crashed (dtype, fixed) |
| localsub_k12t0.95+pc | 63.87 | 68.73 | member |
| dino_b65536_layers_all | 33.36 | 37.28 | NEG |
| flip TTA orig+flip (b65k) | 69.42 | 71.21 | ≈ neutral vs 69.34/71.45 |
| tile128_alone (b65k) | **71.60** | 72.68 | WIN — best single-config single-view; tile384 crashed (stitch window, fixed) |
| wrn50_b65536+pc | 53.96 | 57.30 | NEG |
| dino3_b65536_layers_all | 36.90 | 40.05 | NEG |
| recon_layers_mean | 46.25 | 49.93 | NEG (layer1 52.21 best slice) |
| partdec rules (pc_b131k maps) | caught 7/75 all rules | — | decisions still weak; top1e3 cuts false rejects 15→4 at same catch |
| ens2: ens1+localsub | **73.05** | **75.28** | WIN — new best; synth/dino members hurt |
| transfer fabric lumdark | 59.19 | 61.81 | WIN (was 45.0/54.2) |
| transfer fruit_jelly lumdark | 49.33 | 50.67 | WIN (was 31.8) |
| transfer rice lumdark | 25.65 | 26.34 | mild WIN (was 21.6) |
| transfer sheet pc_bright | 56.33 | 59.26 | WIN (was 52.6) |
| transfer vial lumdark/pc_dark | 51.14 | 52.27 | WIN (was 38.8) |
| transfer wallplugs lumdark | 50.91 | 56.47 | WIN (was 35.2) |
| transfer walnuts pc_dark | 47.30 | 48.38 | NEG vs old 57.4 context-only |
| export1 | — | — | DONE: breakthrough/submission_v1/ all 8 cats × both private splits (bank65k, per-cat best branch) |
| simclr_b65536+pc | 51.56 | 52.87 | NEG |
| supervised grouped-val best | 30.14 (val AU-PRO) | — | NEG — training unstable; export_sup wrote maps anyway |
| faiss1 | — | — | skip (not installed) |

Chain-2 (follow-ups): msfeat2 (tile128@131k, tile384 fixed, cross-scale fusion, tile128 member) → bures (drift dtype fixed) → ens3 (greedy from ens1+localsub base) → export2 (can private v2 with best blend).

### Chain-2 harvest
| Name | Single | Six | Verdict |
|---|---:|---:|---|
| tile128_b131072+pc | **72.74** | 73.95 | WIN — best single-config single-view |
| tile384_b65536+pc | 49.34 | 52.65 | NEG |
| fuse128+256 (deep-mean) | **74.07** | **75.81** | WIN — tied best |
| tile128_x_ens1_50_50 | 74.05 | 75.47 | WIN |
| bures_a1.0_drift | 64.49 | 65.33 | drift adds nothing over Bures |
| ens3 (ens1+localsub+tile128) | **74.01** | 75.69 | WIN — selected +tile128 only |
| export2 | — | — | DONE: breakthrough/submission_v2/can (both private splits) |

Chain-3: walnuts_fix (branch weight sweep) → bures_big (α0.5 @ bank131k) → sixview2 (median/sharpen on ens3 maps).

### Chain-3 harvest
| Name | Single | Six | Verdict |
|---|---:|---:|---|
| walnuts pc w0.25 (best) | 49.91 | 50.98 | small fix vs w0.5 47.30; still < old-protocol 57.4 (different harness) |
| bures_a0.5_b131072 | 69.29 | 72.03 | NEG vs plain b131k+pc 70.59/73.54 — Bures win was small-bank only |
| ens3 + median six-fusion | — | **76.82** | WIN +1.13 over mean fusion — best six-view |
| ens3 + sharpen0.5 | 74.11 | 75.48 | single +0.10, six −0.21 — neutral |

## Final standings (public Can, AU-PRO@5%)
- Champion (project): 68.17 single / 69.36 six
- Best single-config: fuse128+256 deep fusion 74.07 / 75.81; tile128@131k alone 72.74 / 73.95
- Best ensemble: ens3 (ens1 trio + localsub + tile128) 74.01 / 75.69; +median six-fusion 76.82
- Private exports: submission_v1 (all 8 cats, bank65k), submission_v2 (can, best blend)
- Optional follow-ups: walnuts-private re-export at w0.25; all-cat re-export at bank131k/tile128-fusion protocol (~5h); fuse128+256 saved-member ens4 (marginal).

## Pre-existing project negatives (do not retry blindly; from README/research_lab)
Full-frame downscale (0%), DINOv3-ConvNeXt-Tiny compact/multiscale (16/36%), SuperADD released bank (4.9% public Can by this evaluator; authors report a different binarised metric 51.61), CAT (33.87%), Anomalib at ¼-res (2–7%), fine stride-4 fusion (no gain over context), coreset (mixed), compact ResNet SubspaceAD (62.09), CLAHE/gray-world/white-patch/exposure/Retinex/gamma1.5 photometric (≈neutral/neg; gamma0.5 +2.1 single-seed only), output-level local contrast, median seed-ensemble, bright-only on Can, weight>0.75, percentile100, post_filter>5, SpatialScorer subtract/blend, few-shot score recalibration on Can (mixed).
