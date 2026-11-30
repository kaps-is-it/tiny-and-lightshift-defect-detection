# Project understanding (concise)

**Project:** *Tiny Defects and Changing Light Conditions* — unsupervised, normal-reference **visual anomaly detection for industrial inspection**, focused on **finding tiny defects reliably when lighting changes**. Only good (defect-free) references are needed; output is a **pixel-aligned anomaly heatmap + pass/reject**. Full detail in `research_lab/REPORT.md`; this is the short version.

## Data
- **MVTec AD** (Bottle sanity check) + **MVTec AD 2** (8 categories; **CC BY-NC-SA 4.0**); public + private splits; **scene**-level structure; per-light masks.
- **Can** (headline): **2,232×1,024**; **412 good train + 46 good val**; **test_public 27 scenes (15 bad+12 good) × 6 lights = 162**; lights **regular / overexposed / underexposed / shift_1 / shift_2 / shift_3**; **tiny defects** (25–450 px, median 129; ~9.5 px side; **14/16 darker than surroundings in all lights**).

## Champion pipeline (`local_contrast` + `experiments`)
1. **Frozen ImageNet ResNet-18**, no fine-tune.
2. **Native 256 tiles** (75% overlap + edge cover + reflect-pad; no downscale) — *the* resolution fix.
3. **Single context branch (champion)** = layer2+layer3 3×3-avgpool concat, stride-8, **384-d**; `MultiScaleDetector` adds **stride-4 layer-1 fine** + `s_C/s_F` fusion; optional position weight. (Champion uses **context + pixel detail**.)
4. **Patch memory bank** 4096, **uniform reservoir seeded** (or k-center coreset), **NN Euclidean**, 32 MiB chunk; restore + **Hann stitch** + **σ=2** (+σ=2 again, `smooth=2.0`).
5. **Pixel detail (`BranchFusion`):** **local dark zscore r25** `(mean−L)/(std+ε=1.0)`, signed **dark** (or bright/both), robust per-branch standardization on **good validation**; **fused = deep + w·branch, w=0.75** (mine favors **0.5**); optional **`LearnedFusion`** (logistic on synthetic).
6. **Post:** **5×5 max filter**; **per-image `(x−median)/(p99.5−median)`**; **½-res float16 round-trip (`scale=2.0`)**; binarize p99.5.
7. **Decision:** max (or `local_contrast_score` / `SpatialScorer` / hotspot); **p90 good-validation threshold**; project measures localization & decisions separately; **conformal** considered.
8. **Ensemble:** **3 banks seeds 42/7/99 → mean of finished maps**; optional **6-view scene mean**; few-shot/lighting adaptation optional.

## Evaluation (`local_contrast/evaluation.py`, `benchmark.py`)
**AU-PRO @5% pixel FPR** (region-weighted, 8-conn, 4096-bin, ∫0→0.05 ÷0.05; 5% cap; **30% in older MVTec!**), **tiny-PRO (≤0.01% image)**, **image AUROC/F1/recall/false-reject**, pixel F1, **per-light + per-category equal mean**, worst-light, **defect_percentile**, **fp_agreement**, **scene-level bootstrap + paired sign test**, **trivial Sobel/darkness floors**, **p90** threshold; **`summarise_by_light`.**

## Measured headline *(project + measured here, exact reproduction)*
- **Can public 3-bank single: 66.71 / 66.62 / 81.64**; **six-view 67.53 / 67.53 / 81.82** (AU-PRO@5% / changed / tiny).
- single-seed 64.09/64.99/66.13; single-seed detail model 63.94; native fusion 46.4; **CAT 33.87; SuperADD 4.91; Anomalib PatchCore 6.83; PaDiM 2.14; STFPM 2.08.**
- 8-category ~39.9 mean; Bottle 100% AUROC ~71.5 AU-PRO; Sheet-Metal hotspot 30→50; **DINOv3-ConvNeXt NOT a win here (measured 16.1 vs 66.7); my verified tweak set ~68.8 six-view (public tuning).**
- **Official MVTec leaderboard = separate private split; NOT comparable.**

## Environment (verified)
Python 3.11; **torch 2.11.0+cu128**; torchvision 0.26; **anomalib 2.7.2.dev0**; **timm 1.0.31**; kornia 0.9.2; opencv-headless 5.1; scikit-image 0.26; sklearn 1.8; scipy 1.17; numpy 2.4.4; Pillow 12.2; tifffile; lightning; huggingface_hub. **RTX 5060 8 GiB; Core Ultra 9 275HX 24T; ~47 GB RAM.** No diffusers/transformers/SAM installed (timm can download).

## What's tested & what's NOT champion
Tested: tiling/full; fine/context; Retinex/luma/gamma/CLAHE; augment; coreset; **DINOv3**; Sobel; synthetic; **student-teacher**; spatial norm; hotspot; **SPARC/`support_adaptation`/`feature_adaptation`/`calibrate_lighting`**; **Anomalib; CAT; SuperADD; `LearnedFusion`; INP-lite; conformal(docs);** part scores. **Not champion:** diffusion; VLM/`ADClaw`; SAM; 3D; RAW; polarization; learned intrinsic; **`LearnedFusion`**; `MultiScaleDetector`(fine) [tested-weaker]; `SpatialScorer`[mixed].

## Code map (short)
`local_contrast/`: `detector`, `run_experiment`, `evaluation`, `benchmark`, `detail_branch`, `prepare_submission`, `spatial_scoring`, `part_scoring`, `ensemble_maps`, `multiview`, `inspect_can`, `build_scene_manifest`, `showcase`. `experiments/baselines/`, `experiments/detail/`, `experiments/refinements/`, `anomalib_testing/`, `tools/mvtec_ad2_utils`, `docs/research.md`, `results/`, `artifacts/`. **My additions: `research_lab/`.**
