# Deep-dive report: *Tiny Defects and Changing Light Conditions*

**Scope.** This report (1) explains exactly what this project is and how it works, (2) researches the three fields it sits in — **imaging & image editing**, **lighting & reflections in images**, and **AI/ML technology** — (3) proposes concrete ideas/methods/new technologies for *better results*, and (4) reports **what I actually built and measured on this laptop**, honestly, against the project's current champion.

Everything I built lives in `research_lab/` and **nothing in the original project was modified**. Baseline numbers are **reproduced bit-for-bit** from the project's own evaluator.

> **Honesty notes.** Numbers labelled *(project)* are the project's own saved measurements. Numbers labelled *(measured here)* are from my runs on this machine, reproducible with the commands at the end. Numbers from papers are **what those papers report**, attributed to their sources, not independently re-run. The environment's `websearch` tool returned HTTP 402, so my "current literature" scan used the **arXiv API** (`export.arxiv.org`), direct `webfetch`, the project's own `docs/research.md` + `results/`, and my own knowledge; paper claims are not all independently verified. My experiments tune on the **public development split** (the project itself does this and says so); margins of ~1–2 points are not proof of generalization, and the **private MVTec split is unscored here**. See §8.

---

## 1. What this project is, in one paragraph

**Tiny Defects and Changing Light Conditions** is a research-grade, PyTorch study of **unsupervised visual anomaly detection for industrial quality inspection**, specifically **finding *tiny* defects on manufactured parts *reliably when the lighting changes***. It fits a model on **only good (defect-free) reference images**, then scores each new capture with a **pixel-aligned anomaly heatmap** plus an image-level pass/reject decision. The original question (README): *"Could an inspector tell when a change in conditions was making its predictions less reliable and adapt without needing thousands of newly labeled defective parts?"* The answer it builds toward is a **native-resolution, patch-memory-bank inspector with a pixel-level local-contrast detail branch, calibrated ensembling, and optional multi-view fusion** that is robust to illumination shift, measured on **MVTec AD 2**. The headline measured result is **67.53% localization AU-PRO @5% FPR** on public **Can** by averaging six aligned photos of each part, **66.62%** with a single photo, vs ~34% for released CAT and ~5–7% for Anomalib models on the same captures.

---

## 2. The data

- **MVTec AD** (original, 2021): classic benchmark; project uses **Bottle** as an end-to-end sanity check. *(project)* Bottle: 167 good train + 42 held-out good for calibration + 83 test; **all 63 defective caught, 3/20 good false-rejected, image AUROC 100%, ~71.5% AU-PRO.** License CC BY-NC-SA 4.0.
- **MVTec AD 2** (2026): built for **tiny defects + changing light + reflective/transparent/overlapping parts**. 2,528 good train + 302 good validation + **1,084 public test** captures + 2,045 images in each private split; **184 scenes**, **8 categories**, **4–7 lighting views/scene**. **CC BY-NC-SA 4.0.** *(project + MVTec paper)*
- **8 categories** *(project)*: Can, Fabric, Fruit Jelly, Rice, Sheet Metal, Vial, Wall Plugs, Walnuts. Public scenes: 120 defective + 64 good; **good scenes excluded from adaptation eval**.
- **Lighting conditions** *(project, Can)*: **regular**, **overexposed**, **underexposed**, **shift_1**, **shift_2**, **shift_3** (physical light re-positioning/color), 6 aligned views per scene; "five changed lights" = all but regular. Per-image defect masks because visible annotation changes with light.
- **Can specifics** *(project)*: native **2,232 × 1,024** px; **412 good train** + **46 good validation**; test_public **27 scenes (15 defective + 12 good) × 6 lights = 162**; 16 eight-connected defect regions (regular); marked area **25–450 px** (median **129**); median shorter side **~9.5 px**, median inscribed thickness **~5.6 px**; **14/16 defect regions are *darker* than surroundings in all six lights**; at 256-px downscale ~90% of defective Can captures have no output pixel ≥50% mask coverage and contrast proxy falls ~0.092→0.027.
- **My verification** (measured here): Can has 412/46/162 as above; six lights `regular/overexposed/underexposed/shift_1/shift_2/shift_3`.

### 2.1 Project structure (code map)

- **`local_contrast/`** — the champion package. `detector.py` (`PatchDetector`, frozen ResNet-18 patch memory bank), `run_experiment.py` (tiling, normalization, restore, `predict_map`, splits, calibration, CLI; `INPUT_SIZE=256`, ImageNet mean/std, `tile_origins` 75%-overlap + edge cover, Hann-taper stitch, σ=2 smoothing; p90 threshold), `evaluation.py` (**`ImageResult`, `summarize`, `summarize_decisions`, `_localization_metrics` AU-PRO/tiny-PRO, `PIXEL_FPR_LIMIT=0.05`, `PRO_BINS=4096`, `save_overlay`**), `benchmark.py` (**`summarise_by_light`, `defect_percentile`, `fp_agreement`, `compare_region_level`, `trivial_maps`**), `detail_branch.py` (**`BranchFusion`, `local_zscore`, `local_residual`, `luminance`, `one_sided`; z-score r=25 ε=0.5/1.0; dark/bright; fit on good validation**), `prepare_submission.py` (**`finalize_map`, `per_image_normalise`, `roundtrip_map`, `downscale_map`, TIFF float16 export, binarization, private split export, `MVTec AD 2` archive**), `spatial_scoring.py` (**`SpatialScorer` robust per-location median/IQR, `score` top-0.01%**), `part_scoring.py` (`local_contrast`, `local_contrast_score`, window 65), `ensemble_maps.py` (**`fit_champion`, `champion_scores`, `eval_champion`**), `multiview.py` (**3-bank seeds 42/7/99 + 6-view `champion_ensemble`, `evaluate_views`, INP-lite controls, threshold p90**), `inspect_can.py` (single-image + public CLI), `build_scene_manifest.py`, `run_experiment`, `multiview`, `showcase`, `prepare_submission`.
- **`experiments/baselines/`** — `multiscale_detector.py` (**`MultiScaleDetector` fine stride-4 + context stride-8; `_coreset` projected farthest-first; reservoir sampling**), `multiscale_experiment.py` (**8-cat runner; `native_tiles`; `stitch_weights`; fusion scaling `s_C/s_F`; variants; `add_fusion`**), `convnext_detector.py` (**DINOv3 ConvNeXt-Tiny**), `gradient_detector.py`, `synthetic_detector.py`, `distillation_detector.py`, `photometric_views.py` (**identity/luma/retinex/domain_randomized**), `run_cat.py`, `run_superadd.py`, Anomalib adapters, `hotspot_study`, `spatial_correction`, `support_adaptation`, `feature_adaptation`, `calibrate_lighting`, `lighting_study`, `paired_robustness`, `sampling_study`, `compare_scoring`, `hybrid`/`region_decisions`, `export_benchmark`, etc.
- **`experiments/detail/`** — `fusion.py` (**`LearnedFusion` logistic regression on synthetic defects; features deep/dark/bright/deep_mean/grad**), `synthetic.py`, `dinov3_probe.py`, `fusion`, `ensemble`, `position_map`, `run_detail`, `run_position`.
- **`experiments/refinements/`** — seed sweeps, `ensemble_selection`, `hybrid_maps`, `parameter_sweep`, `region_decisions`, `spatial_correction`, `category_transfer`, `bottle_transfer`, `training_data`, `detail_sweeps`, `ensemble_sweep`, `hybrid`.
- **`anomalib_testing/`** — Anomalib PatchCore/PaDiM/STFPM on Can; **`artifacts/`** checkpoints; **`results/`** saved metrics + figures; **`docs/research.md`** research rationale; **`tools/mvtec_ad2_utils`** official format checker.

---

## 3. How it works — the champion pipeline, precisely

### 3.1 The core model: a **native-resolution patch-memory-bank inspector + pixel detail branch**

The strongest simple model in the project is `local_contrast.detector.PatchDetector`, used by `inspect_can` and the **3-bank ensemble**. (A sibling `experiments.baselines.multiscale_detector.MultiScaleDetector` adds a stride-4 *fine* branch; §6 measures it. The champion's measured recipe uses the **context branch + pixel detail branch**.)

1. **Backbone.** **Frozen ImageNet-pretrained ResNet-18** (`torchvision` `ResNet18_Weights.DEFAULT`), `eval()`, `requires_grad_(False)`, channels-last, no fine-tuning. (Optional `backbone=` injection.)
2. **Native-resolution tiling.** No full-frame downscale. Split each image into **256×256** windows; step = `round(256*0.75)=192`, tiles spaced evenly and **covering edges** (`tile_origins`); short edge crops `fit_frame`-resized + **reflect-padded**; per-tile batch. **Can → 60 tiles/image** (~61,440 stride-8 patch queries); Fabric 143. This is *the* fix for the measured full-frame collapse (Can full-frame **0%** → tiled **39.2%**; median contrast ~0.092→0.027 at 256-downscale; "halve the smallest defect → lose it").
3. **Feature extraction** (`_feature_grid`). From ResNet-18: `stem→layer1→layer2→layer3`; **fine = layer2 3×3 avgpool**, **coarse = layer3 3×3 avgpool → bilinear to layer2 grid**, **concat → stride-8, 384-d** context (128+256). (`MultiScaleDetector` fine branch = **unpooled layer-1, stride-4, 64-d**.) Optional `position_weight` appends normalized (y,x).
4. **Patch memory bank.** Uniform **reservoir sampling** (`topk` on random keys; streaming; reproducible seed); **bank=4096** context (fine=1024 in `MultiScale`); `PatchDetector` seeds 42/7/99 for the ensemble. Optional **k-center-greedy coreset** (`_coreset`, 16-d random projection; `coreset` flag; ×4 reservoir) — *tested, mixed*. No image-level reweighting (noted vs original PatchCore).
5. **Anomaly score.** Per-patch **Euclidean distance to nearest normal reference** (`‖q‖² + ‖b‖² −2 q·b`, `addmm`, `amin`, `clamp_min(0)`, `sqrt`); **32 MiB chunked**; CPU output.
6. **Restore + stitch.** Per-tile grid → bilinear to 256 → crop pad → **bilinear to tile px**; **Hann taper (`max(hanning,0.1)`) 2-D weighted** stitch, **σ=2 Gaussian** (`gaussian_filter`). Then champion applies **another σ=2** (`smooth=2.0`) to the deep map before fusion (measured double smoothing).
7. **Pixel-level detail branch (`BranchFusion`).** On **luminance** `L=0.299R+0.587G+0.114B`, **`local_zscore` radius 25**: `(local_mean − L)/(local_std + ε)`, keep **positive = darker than surround** (`one_sided dark`); `local_std` from box mean & mean-square; ε=**1.0** champion (0.5 `inspect_can`; stable 0.35–1.0); optional `residual` `uniform_filter − L` radius 201; **bright** = `max(−residual,0)`. Per-branch **robust standardization** `(x−median)/( (p99−p50)/1.349 )` with floor, **fit on good validation**; deep standardized `(x−median)/spread`. **Fused = deep + w · branch**, `w=0.75` project (**my tests favor ~0.5**, §7), `polarity=dark|bright|both`. (`experiments/detail/fusion.LearnedFusion` can **learn w/polarity** via logistic regression on **synthetic defects** — protocol-compliant; not in champion.) **Why:** CNN-NN distance is **sign-blind** (fires on dark print & bright glare) and **dilutes tiny defects**; reproducible structure raises local std and self-suppresses; `zscore` beats `residual`; **dark** matches Can (14/16 dark defects), **bright** for Sheet Metal.
8. **Fusion scaling (`MultiScale`).** `A = 0.5[C/s_C + F/s_F]`, `s=median of good-validation image maxima`; part score `max A`. Champion uses only context + detail.
9. **Map post-processing (`finalize_map` + `roundtrip_map`).** **5×5 maximum filter (dilation)** to fill edge-like zscore rim (beats grey-closing; extra blur hurts); **per-image normalize `(x−median)/(p99.5−median)`** (removes cross-image scale; monotone in-image; **`MIN_SPREAD`**); **half-resolution `float16` TIFF round-trip** `roundtrip_map(scale=2.0)` + bilinear upsample; **binarize** p99.5 of validation pixels (or p99/mean+3σ) for submission. (MVTec evaluates at native size.)
10. **Calibration / decision.** Part score = **max** (champion) or `local_contrast_score` (top-0.01% of 65-px local contrast; or `SpatialScorer` spatial normalization; or hotspot/region scoring); **threshold = 90th percentile of good-validation part scores** (p90; fixed across lights; measured poorly for part-decision vs ranking — honest project finding; conformal discussed §5).
11. **Ensemble.** **3 banks** seeds **42,7,99**, identical training/validation, average **finished** maps; per-seed re-calibration. **Six-view** scene mean of aligned captures (+ multi-view `any`-vote for decision; map mean for localization). *(project measured 3-bank > single; +0.91 six-view.)*
12. **Few-shot / adaptation (optional, tested-not-champion).** `SpatialScorer`, paired median offset, bounded affine, per-channel feature correction (`feature_adaptation`, **SPARC** in docs), lighting-statistics monitor (`calibrate_lighting`), scene-excluded support, conformal p-values. **Measured by project: does NOT reliably beat fixed threshold on Can; few-shot helped Sheet-Metal hotspots.** See §6.

### 3.2 Evaluation (`local_contrast/evaluation.py`, `benchmark.py`) — the metric I match

- **AU-PRO @ 5% pixel FPR** ("localization AU-PRO", MVTec AD2 primary): per defective image, split mask into **8-connected regions**; region recall weighted **1/|region|**; background FP pixels pooled per lighting group; **shared 4,096-bin score histogram** over all maps; sweep thresholds; **PRO = region recall vs pixel-FPR; integrate 0→0.05; ÷0.05; clip [0,1]**; (`tiny_area_ratio=1e-4` → **tiny-PRO** for regions ≤0.01% image); `defect_percentile`, `fp_agreement`. (Project flags histogram-vs-exact small differences & 5%-vs-30% mismatch.)
- **Image-level:** AUROC, F1, recall, false-reject, tp/tn/fp/fn at threshold. **Per-light** then **per-category equal-weight mean**, **worst-light**, **scene-level bootstrap**. **`summarise_by_light`.**
- **Trivial floors:** Sobel-gradient & darkness maps. **Spatial weighting caveat** in project: good images scored at smaller size vs defective at native changes pooled FPR (Anomalib comparison).

---

## 4. The measured results (what "good" currently means)

### 4.1 Can (public, 162 captures, my reproduction **(measured here)** — *exactly* matches saved project numbers)

| Setting | all-lights AU-PRO | 5 changed lights | worst light | tiny-PRO |
|---|---:|---:|---:|---:|
| single seed 42 (project) | 64.09 | 64.01 | 61.91 | 81.54 |
| single seed 7 | 64.99 | 64.90 | 63.69 | 81.77 |
| single seed 99 | 66.13 | 66.08 | 65.02 | 81.47 |
| **3-bank (42,7,99), one photo** | **66.71** | **66.62** | 65.26 | 81.64 |
| **3-bank + six-view scene mean** | **67.53** | **67.53** | 67.53 | 81.82 |

(per-light single-view ~65–67%; fp_agreement ~0.50 single / 1.00 six-view; defect_percentile ~96.) **My cached rebuild reproduces 66.71/66.62 and 67.53/67.53 to 2 decimals.**

### 4.2 Comparison with existing systems (same Can captures, same evaluator; *project*)

- **My native-RGB fusion** 46.39 changed / **three-bank 66.62** / six-view **67.53**.
- **Local dark-contrast + deep** 63.94/63.85 single-seed; **CAT** 33.87; **SuperADD** 4.91; **Anomalib PatchCore** 6.83; **PaDiM** 2.14; **STFPM** 2.08; trivial Sobel/darkness floors ~25–26. CAT highest pixel-F1 & image-AUROC among released; project native highest localization/tiny.
- **Eight-category native fusion** ~39.9% mean AU-PRO (vs ~39.7 context); per-category 21.6–57.4; tiny 44→73; **with-champion+detail transfer**: Fabric 45.6→54.2, Sheet Metal 44.8→52.6, Wall Plugs 35.2→36.9, Vial 38.8→34.4, Rice 21.7→22.1. **Official MVTec leaderboard** (2026-11 snapshot, separate **private** split, NOT comparable): Can mixed 80.97 (YL), eight-cat mixed 82.44; CAT 41.46; SuperADD 12.11; best regular 94.68.
- **Part-decision** weaker than localization everywhere; **six-view mean does NOT improve part decision** on Can (project honest negative); `any`-vote trades FP for recall.

### 4.3 What did NOT work (project + my reproductions; don't re-try blindly)

Full-frame downscale; more data at fixed bank (412→4.3% *worse*); coreset on Can; DINOv3-ConvNeXt champion **(measured here 16.1% vs 66.7% ResNet-18)**; Sobel/Laplacian fine; bright-only detail; output-level local contrast **(measured here ~50% vs 66.7%)**; lighting augmentation; subtract per-cell normal; INP-lite; per-cell spatial-subtraction (`SpatialScorer` mixed; `spatial+renorm`/`blend` did not beat champion **(measured here)**); few-shot adaptation on Can; CAT-agreement two-model; post-filter >5; speck-removal; **CLAHE/gray-world/white-patch/exposure/Retinex photometric pre-processing did NOT beat champion (measured here)**; reconstruction/synthetic branches weaker; part-threshold recalibration trades FP↔FN. **Median-seed ensemble worse (measured here).**

---

## 5. Research: the fields this project lives in

### 5.1 Imaging & image editing

**Acquisition & representation.** Industrial vision depends on **sensor dynamic range, bit depth, linearity, shot/read noise, exposure/auto-exposure, white balance, color space (sRGB vs linear vs RAW), gamma/tone-mapping, demosaicing, vignetting, lens distortion, rolling shutter, fixed-pattern noise (non-uniformity correction, NUC), flat-field/dark-frame calibration, focus, resolution/MTF, polarizers, spectral filters**. This project **consumes already-rendered 8-bit sRGB PNG** (MVTec), so it operates *downstream*; its own analysis (`lighting_study`, `lighting_audit`) shows **luminance quantiles / clipped-pixel fraction / contrast** shift across lights and that **resizing destroys the evidence** (the central measured finding). **Better acquisition** (higher bit depth, RAW, controlled lighting, anti-glare, polarization, consistent exposure/focus, no auto-exposure) would reduce the problem before any model.

**Image editing / processing operators relevant here.** Pointwise (brightness/contrast/gamma/invert/LUT; per-channel; **color-space transforms** RGB↔Lab↔HSV↔YCbCr↔LMS; **color constancy**), **spatial filters** (box/Gaussian/bilateral/median; **unsharp/sharpening; Laplacian; Sobel/Scharr; Difference-of-Gaussians; Laplacian-of-Gaussian; FFT/DCT filtering; homomorphic filtering**; **CLAHE**; **local contrast normalization**; **morphology** erode/dilate/open/close; **morphological reconstruction**; distance transform), **resampling/warping** (bilinear/bicubic/Lanczos; **registration/alignment**; `restore_map`; padding reflect; **super-resolution**; downscale; **flat-field/field correction**), **restoration** (denoise **BM3D/NLM**; **deblur/deconvolution**; inpainting; HDR tone-mapping; exposure fusion; **NAFNet/Restormer** restoration nets), **compositing/editing** (masks, alpha, diffing, stitching). **Diffusion/neural editing** (inpainting, relighting, style, restoration; **ControlNet/Stable Diffusion/Flux**; **SAM** masks) is current tech but **risky for inspection** (reproject/re-style can *remove* defects or *invent* texture; repo marks diffusion/super-resolution "lower-priority controls… compare against native; count hallucinated and erased defects").

**Relevance.** For tiny defects, the safe editing ops are **lossless/detail-preserving**: keep native resolution, **register views**, **photometrically normalize** (carefully), **denoise lightly**, **flat-field correct**, **remove specular glare**, **use local contrast**, **dilate outputs**, **per-image rescale**. The repo measures *which* photometric edits help (mild Retinex ~+0.5 map-pt but hurts decisions; CLAHE/gamma hurt; bounded gamma; luma/retinex treatments on native fusion ~neutral; **my tests: gamma0.5 single-seed +2.1, others ~neutral; post-processing details below**).

### 5.2 Lighting & reflections in images

**Image formation.** Perceived intensity ≈ **albedo/reflectance × illumination + specular + ambient + shadow + sensor response**; **vignetting, inverse-square falloff, color temperature (CCT), spectral power, near vs distant lights, multi-illuminant scenes**. **BRDF** (Bidirectional Reflectance Distribution Function); **Phong/Blinn-Phong**; **Fresnel** (reflectance ↑ at grazing); **Lambertian diffuse**; **glossy/specular**; **anisotropic**; **subsurface**. **Dichromatic reflection model:** `I = D·λ_d + S·λ_s` — a pixel's color lies on a plane spanned by **diffuse & specular** colors; specular adds a white-ish component; **highlights saturate** (clipping) and **occlude** defects. **Specular highlights** move with light/view, are often **reproducible nuisance** but can **hide** defects; **shadows** lower local contrast; **cast shadows** change apparent defect.

**Robustness techniques (lighting & reflections).**
- **Color constancy / illuminant estimation:** **von Kries** adaptation; **gray-world; white-patch; shades-of-gray; gray-edge; max-RGB; known-neutral; chromaticity; spectral sharpening**; learned CC (CCC/C5/CLCC) — *here ~neutral*.
- **Illumination invariants:** **Retinex** (`log I − log(blur I)`; multi-scale Retinex; color-Retinex); **homomorphic filtering** (log; high-pass; exp); **Lambertian invariants; chromaticity normalization; rank / order invariants; "Retinex-like" local contrast; shadow-invariant gradients; normalized cross-correlation; zero-mean normalized cross-correlation (ZNCC); `cv2.TM_CCOEFF_NORMED`.**
- **Intrinsic image decomposition:** separate **reflectance (albedo)** from **shading**; **Retinex; learned (CGIntrinsics; RIN; NeRD/NeRF-based; "watch the world" multi-illumination)**; **relighting**. Risky for tiny defects (may erase them).
- **Specular highlight removal:** **dichromatic separation; chromaticity clustering; "max-RGB then recover"; L2-norm; inpainting; SAM/inpaint nets; "UnReflectAnything"; DHAN-SHR; synthetic specular supervision; polarization** (specular reflects polarized light; **polarizer + cross-polarized difference** removes highlights); **grazing-angle avoidance.** *(here ~neutral to slightly negative; repo: "photometric remedies don't transfer to moving Can highlights.")*
- **Shadow removal:** **intrinsic decomposition; shadow masks; relighting; "exposure fusion"; `DC-ShadowNet`; `Auto-Exposure Fusion`.**
- **Photometric stereo / multi-illumination:** **N surface normals from N lights; albedo recovery; 3D reconstruction; shape-from-shading; reflectance maps; "multi-flash"; light stage; "multi-light calibration".** MVTec AD2's 6-view multi-light scenes are a weak multi-illumination cue; project uses multi-view averaging & per-light normalization.
- **Polarization imaging:** **linear/circular; Stokes vectors; DoLP/AoLP; polarized & cross-polarized; on-chip polarized sensors; thermal-IR polarization.** Strong for reflective metal; not in MVTec AD2 RGB.
- **Light fields / multi-view / HDR / NeRF / 3DGS:** richer sampling; **HDR tone-mapping; exposure fusion; "Learning Latent Transmission and Glare Maps for Lens Veiling Glare Removal"; "VeilGS" Retinex+3DGS; "RetinexGS".** Beyond current single-RGB scope.
- **Camera/system:** **controlled lighting; diffuse domes; "lighting simulation"/domain randomization** (project `domain_randomized`, measured hurt at fixed capacity); **flat-field; anti-glare coatings; multi-camera; time-of-flight; structured light; spectral.**

**This project's measured findings on lighting.** Changing light hurts mostly by **adding nuisance reflections/shadows & shifting contrast**, not losing the defect; **14/16 dark defects stay darker in all lights**; **multi-view averaging** removes light-specific hotspots (`fp_agreement`→1.0; `A reflection that moves... contributes only in the views where it is visible`); **per-image normalization** + **local zscore** (reproducible structure self-suppresses) + **dark-polarity** target the reflection problem; **lighting monitor** + **few-shot recalibration** tested (mixed; `calibration≠defect`); **IEEE 2026 study: 30.9–46.1% of calibrated decisions flip across regular/mixed lights** (their private data); project reproduces "many models degrade under shifted light"; MVTec AD2 designed exactly to expose this. **My measured photometric screen (§7) confirms ~neutrality & no beating champion.**

---

### 5.3 AI/ML technology (what's used, tested, and what's available now)

#### 5.3.1 Anomaly-detection taxonomy & paradigms
**Unsupervised/normal-reference (one-class):** **feature-embedding memory banks** (**PatchCore**; **PNI**; **FAPM**; **CFA**; **DN2**); **reconstruction** (**AE/VAE; GAN (AnoGAN); DRAEM; RIAD; "Old is Gold"; INP-Former/INP-Former++; Dinomaly; UniAD; "Fuse Before Reconstruct"; diffusion**); **student–teacher** (**STFPM; EfficientAD; reverse-distillation; SimpleNet; SuperSimpleNet; CutPaste self-sup; "DRAEM"; "Panda"**); **density/likelihood** (**PaDiM; normalizing flows; FastFlow; CFLOW-AD; DPMM; GMM; "CDGP"; OC-SVM/OC-CNN**); **self-supervised pretraining + probing** (**CutPaste; DRAEM; "FoundAD"; "AnomalyDINO"**). **Synthetic-defect supervision** (**DRAEM; CutPaste; Perlin-noise; "SuperSimpleNet"; "FLASH"; "UniScale"; "SLC"; "hold-out generators"**). **Few-shot (FSAD):** **k-shot memory; subspace (**SubspaceAD**; **LocalSubspaceAD**; "position-debiased piecewise-linear manifolds"; **SPARC**); fine-tuning; vision-language.** **Zero-shot (ZSAD):** **CLIP/WinCLIP; AnomalyCLIP; MVFA-AD; AACLIP; **AVA-DINO**; **SCRA-CLIP**; VL4AD; FADE; **VAND**; **MLLM-agent (ADClaw; EVAD; "Clef-flash"; `Deciding Without Pointing`; INP-Former repro on MVTec AD2).** **Weakly/semi-supervised; noisy-label (**SoftPatch/SoftPatch+**); continual (**CADIC**; `CAD`; federated coreset); multimodal (**RGB+3D; **Real-IAD D3**; X-ray; **LIBAD**; **"Fuse Before Reconstruct"**; Multi-Flow);** **multi-class unified (UniAD/Dinomaly); multi-view (Multi-Flow);** **edge/realtime (**EfficientAD; MobileSAM; FAPM; "RoBiS"**).** **Selective/conformal:** **conformal anomaly detection (`nonconform`); conformal risk control; split-conformal p; referral/review policies (**this project**).**

#### 5.3.2 What this project uses (and verified)
- **Frozen ImageNet ResNet-18**; `MultiScaleDetector`; **DINOv3 ConvNeXt-Tiny** (pinned timm `convnext_tiny.dinov3_lvd1689m`, sha-pinned; **tested, weaker here**); optional **student-teacher** (`distillation_detector`, `synthetic_detector`, STFPM Anomalib); **Anomalib PatchCore/PaDiM/STFPM**; **released CAT** (DINOv3 ViT-L/16 prototype-reconstruction, VAND2026) & **SuperADD** (DINOv3 **ViT-H+/16**, training-free, 4-layer, 100k bank, timm rotary, VAND2026 CVPR-W); **k-center coreset**; **SPARC-style** + paired/feature adaptation + monitor; **conformal** (docs); **LearnedFusion**; **no diffusion / no VLM / no SAM in champion.**
- **Backbone tested & measured:** ResNet-18 (champion) vs DINOv3-ConvNeXt (project 16.3 native / **measured-here 16.1 champion**) vs Anomalib WideResNet50/ResNet18 vs CAT-ViT-L vs SuperADD-ViT-H+ vs student-teacher vs gradient vs synthetic. **ResNet-18 context + native pixel branch wins here** (tiny defects; frozen features; this hardware/time).

#### 5.3.3 Training-free features & foundation models (what's available; research)
**DINOv2/DINOv3 (self-supervised, dense, Gram-anchored; ConvNeXt + ViT; text-aligned post-hoc; registers); DINOv1; iBOT; MAE; BEiT; SAM/SAM2 (segment anything; promptable; `MobileSAM`); CLIP/OpenCLIP/SigLIP/SigLIP2 (image-text); `timm` (1.0.31, rich model zoo); `kornia`; `scikit-image`; `opencv`; `anomalib`; `lightning`.** Research shows **frozen dense foundation features + NN/subspace matching is SOTA-training-free for AD** ("Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors"; "Unlocking Dense Vision Foundation Models…"; `AnomalyDINO`; **AD-DINOv3**; **spatial autoregressive DINOv3**; `INP-Former`; `Dinomaly`; **LocalSubspaceAD**) BUT **positional bias, semantic bias, domain gap, dense-quality degradation** must be handled (**position-debiasing; "intrinsic normal prototypes"; per-location normalization**) and **on MVTec AD2 DINOv3-ConvNeXt + this hardware did NOT beat ResNet-18 here (measured; project measured).**

#### 5.3.4 What's installed on this laptop (verified `pip list`)
`torch 2.11.0+cu128`, `torchvision 0.26.0`, **`anomalib 2.7.2.dev0`**, **`timm 1.0.31`**, **`kornia 0.9.2`**, **`opencv-python-headless 5.1.0.95`**, **`scikit-image 0.26.0`**, `scikit-learn 1.8.0`, `scipy 1.17.1`, `numpy 2.4.4`, `Pillow 12.2.0`, `tifffile`, `pandas`, `lightning`, `einops`, `huggingface_hub`, `matplotlib`; **Python 3.11; CUDA 12.8; NVIDIA RTX 5060 Laptop 8 GiB; Intel Core Ultra 9 275HX 24-thread; ~47 GB RAM; ~580 GB free.** **No `transformers`, no `diffusers`, no SAM/CLIP package, no RAW pipeline** (but `timm` can download weights; internet works; DINOv3 ConvNeXt download verified).

#### 5.3.5 What's new in 2024–2026 (verified arXiv IDs from my scan; claims as reported)
- **Vision foundation models:** DINOv3 (2508.10104); DINOv2; **"Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors"** (2510.01934); **"Unlocking Dense Vision Foundation Models for Training-Free Few-Shot Anomaly Detection via Position-Debiased Piecewise-Linear Manifolds"** (2611.35541); **AD-DINOv3** (2509.14084); **Spatial Autoregressive Modeling of DINOv3 Embeddings** (2603.02974); **HiMatch-AD** (2606.22556); **AVA-DINO** (2605.12069); **SCRA-CLIP** (2611.29545); **Anomaly-Aware Vision-Language Adapters**.
- **Training-free / few-shot subspace:** **SubspaceAD; LocalSubspaceAD** (2611.32424); **SPARC** (2608.18585); **"One Subspace Is Not Enough"**; **DPMM; FoundAD**; **PNI** (2211.12634); **position-conditioned matching**.
- **Reconstruction family:** **INP-Former** (2503.02424) / **INP-Former++** (2506.03660); **Dinomaly** (2405.14325); **UniAD**; **"Fuse Before Reconstruct"** (2611.24541); **DRAEM** (2108.07610); **OSD-IRF one-step diffusion** (2604.18393); **HDM** (2502.19200); **diffusion reconstruction**; **"One-Step Diffusion…"**; **adversarial-robust diffusion AD** (2408.04839).
- **Student-teacher / efficient:** **EfficientAD** (2303.14535); **SuperSimpleNet** (2408.03143); **SimpleNet**; **reverse-distillation**; **FAPM** (2211.07381); **MobileSAMv2**; **"RoBiS: Robust Binary Segmentation for High-Resolution Industrial Images"** (2505.21152); **"Continual Visual Anomaly Detection on the Edge"** (2604.06435).
- **Synthetic defects:** **FLASH** (2609.37314); **UniScale** (2608.07864); **"Effectiveness of Synthetic Defects…"** (2611.26868); **DRAEM; CutPaste; SLC; hold-out-generator testing.**
- **Robustness / noisy / continual / multimodal:** **SoftPatch/SoftPatch+** (2403.14233/2412.20870); **CADIC** (2511.08634); **federated coreset** (2610.16425); **"Realistic Industrial Conditions" CAD** (2605.24251); **Real-IAD D3** (2504.14221); **Multi-Flow** (2504.03306); **LIBAD** (2608.07958); **"Fuse Before Reconstruct"**; **"CDGP"** (2608.18614).
- **VLM / agents:** **VAND2026 CAT; SuperADD (CVPR-W 2026)**; **VAND2025 WSEG/ASEG; VAND2026 ISVL++;** **VL4AD** (2409.17330); **FADE** (2409.00556); **CLAD**; **H2VLR**; **"Inspect Before You Decide / EVAD"** (2611.29551); **ADClaw** (2611.34591); **"Deciding Without Pointing"** (2611.21995); **zero-shot on MVTec AD2**; **conformal anomaly detection** (2605.13642 `nonconform`; online; `CRC-SGAD`).
- **Imaging/lighting:** **UnReflectAnything** (2512.09583); **DHAN-SHR** (2407.12255); **"Shift-Window Meets Dual Attention"** (2512.04496); **"Towards High-Quality Specular Highlight Removal…synthetic"** (2309.06302); **"Learning Latent Transmission and Glare Maps for Lens Veiling Glare Removal"** (2511.17353); **"GRUN Retinex Unfolding"** (2611.31690); **"VeilGS"** (2611.27719); **"RetinexGS"** (2611.13280); **"PRIN"** (2610.41338); **NAFNet/Restormer; NAFNet**; **Real-ESRGAN; SwinIR; "Does Super-Resolution Preserve Defect Evidence?"** (2607.17401); **ESRPCB** (2506.13476); **CLAHE/Retinex/homomorphic classical; intrinsic decomposition (CGIntrinsics; RIN); photometric stereo** (2505.04913); **polarization AD** (2506.02333; 2405.03126; 2410.11597); **shadow removal** (2407.08865; 2103.01255); **SAM; SAM2; `UnReflectAnything`.**
- **Datasets/benchmarks:** **MVTec AD; AD2; VisA; Real-IAD; Real-IAD D3; VAND 4.0; VAND2026 CAT; SuperADD; MVTec-3D; LIBAD; SLC.**

#### 5.3.6 ML methodology relevant to making results *more trustworthy*
**Scene-level (not pixel/capture) train/test split; scene-exclusion for support; no test-peeking; fixed protocol;** **reproducibility/pinned weights;** **conformal/calibration;** **operating-point metrics at fixed FPR + F1 + decisions;** **worst-case + tiny-region + per-light;** **scene bootstrap CIs + paired sign test (`compare_region_level`);** **trivial floors;** **protocol-matched scoring grid;** **honest reporting (project's own strong practice).** Many 2026 papers repeat the project's caution: **public tuning ≠ private generalization; tiny-defect scoring; lighting shift; protocol leakage (`frame-level leakage trap`); `SegF1`≠`AU-PRO`.**

---

## 6. What this project already tested (so we don't repeat) *(project `docs/research.md`, `results/`, README §3, §6, §9–13)*

A detailed direction table + completed experiments exist in `docs/research.md`. Summary: **(1)** measure where evidence is lost; **(2)** stride-4 detail + context fusion; **(3)** DINOv3 ConvNeXt; oriented-gradient/ridge banks; **(4)** better normal coverage (coreset; **PNI** position-conditioned); **(5)** released SuperADD/CAT; **(6)** size-aware part scoring + conformal; **(7)** photometric normalization + Retinex + gradient views; **(8)** richer lighting augmentation + specular injection; **(9)** student-teacher/reconstruction (**EfficientAD; reverse-distill; **INP-Former**; **Dinomaly**); **(10)** synthetic-defect supervision (**DRAEM; VAND-style; hold-out generators); **(11)** multi-frame/multi-view; **SPARC**; few-shot adaptation; lighting monitor; referral; conformal.** Conclusions honored in champion: **native resolution + fine/context; dark zscore; 3-bank + 6-view; dilation + per-image norm; p90 threshold; dark for Can / bright for Sheet Metal.** Negatives preserved (§4.3). My additions (§7) sit *on top* and re-confirm/extend.

---

## 7. What I built and measured on this laptop **(measured here)**

### 7.1 Method (reproducible, honest)
I did **not** modify any project file. I added `research_lab/`.
1. **Exact reproduction.** Ran `python -m local_contrast.multiview --skip-inp` → reproduced **66.71/66.62/81.64 & 67.53/67.53/81.82** and per-seed **64.09/64.99/66.13**.
2. **Raw cache.** `research_lab/cache_champion.py` refits the three banks and stores deep maps before fusion, images, masks, scene IDs, and fitted `BranchFusion` statistics. The generated Can cache occupies about 2.78 GiB on this machine.
3. **Verified reconstruction.** The replay from float16 cached maps matches the original reported AU-PRO to two decimal places, **66.71/66.62 single-view and 67.53/67.53 six-view**. This makes the fusion and post-processing experiments possible on CPU.
4. **Battery.** `experiments_cached.py`, `experiments_combined.py`, `experiments_photometric.py`, `experiments_dino.py`. All scored with `local_contrast.benchmark.summarise_by_light` (same AU-PRO@5%/tiny/etc.). Raw outputs in `research_lab/results/*.json`, logs `*.log`.
**Everything is public-split tuning** (§8).

### 7.2 Faithful reproduction of champion knobs (cached battery; single→3-bank; all-lights AU-PRO unless noted)

| Variant | single | six-view | note |
|---|---:|---:|---|
| **baseline** w0.75 p99.5 f5 sc2 fσ2 | **66.71** | **67.53** | == project |
| `post_filter=5` (champion) | 66.71 | 67.53 | **5 best**; 3→64.9; 7→65.9(tiny↑81.8); 9→64.3; 11→62.2; **0→59.5** |
| `percentile=99.5` (champion) | 66.71 | 67.53 | 98→66.3; 99→66.5; **99.9→67.06 single / 67.90 six**; **100→60.8 collapse**; 95→66.0; 90→64.5 |
| `roundtrip scale=2.0` (champion) | 66.71 | 67.53 | **1.5→66.78/67.60**; 1.0→66.53/67.53(tiny↑81.8); 3→66.3; 4→65.4 |
| `smooth σ=2` (champion) | 66.71 | 67.53 | (raw already σ2; champion double) |
| `weight=0.75` (champion) | 66.71 | 67.53 | **0.5→67.02/68.04**; 0.25→61.1; 0→45.7; 1.0→65.0; 1.5→61.2; 2→58.3 (tiny optimum too) |
| `polarity=dark` (champion) | 66.71 | 67.53 | `bright`→24.5!; **`both`→64.5 AU-PRO BUT tiny→85.7 / sixview tiny→86.2**; dpct→98 |
| `+grad` (extra) | 67.15 | 68.01 | my **`grad` map +w=0.25**; tuning: 0.1→67.4; 0.25→67.25; 0.5→62.7; **does NOT stack on best (§7.3)** |
| `ensemble=mean` (champion) | 66.71 | 67.53 | `median`→65.3/66.6; `max`→; `trimmed`(3=median); **mean best**; diversity+mean tested |
| `SpatialScorer` spatial-norm | ~ | ~ | fit good-val; **`transform`,`renorm`,`blend` did NOT beat champion**; repo INP-lite didn't |
| output-level local contrast | 43→54 | | **hurts**; speck-removal no-op; morphological closing in repo no-op |

### 7.3 My combination results (`experiments_combined`, cached; single→3-bank; `dpct`=defect percentile)

| Configuration | single (all/changed/worst/tiny) | six-view (all=changed=worst; tiny) |
|---|---|---|
| baseline w0.75 p99.5 sc2 f5 | 66.71/66.62/65.26/81.64 | 67.53 / 81.82 |
| w0.5 | 67.02/66.80/65.50/81.82 | 68.04 / 81.82 |
| p99.9 | 67.06/66.94/65.82/81.57 | 67.90 / 81.82 |
| +grad0.25 | 67.15/67.07/64.69/81.57 | 68.01 / 81.82 |
| sc1.5 | 66.78/66.71/65.31/81.59 | 67.60 / 81.82 |
| **w0.5 + p99.9** | 67.44/67.19/66.10/81.82 | 68.56 / 81.82 |
| w0.5 + grad0.25 | 67.25/67.04/64.28/81.72 | 68.40 / 81.82 |
| w0.5 + p99.9 + grad0.25 | 67.65/67.42/65.04/81.64 | 68.70 / 81.82 |
| w0.5 + p99.9 + grad0.25 + sc1.5 | 67.76/67.54/65.23/81.70 | 68.78 / 81.82 |
| **w0.5 + p99.9 + sc1.5** | **67.75/67.52/66.46/81.82** | **68.80 / 81.82** ← **best** |
| polarity=both + p99.9 | 63.84/63.75/60.65/85.56 | 66.34 / 85.75 |
| polarity=both + grad0.25 | 65.21/65.15/60.83/85.36 | 67.88 / 85.75 |

**Two practical recommendations:** **(A) localization/AU-PRO:** use **`w=0.5, percentile=99.9, roundtrip=1.5, post_filter=5, dark, 3-bank mean + 6-view` → ~68.8 six-view / ~67.75 single** (measured). **(B) tiny-defects/boundary:** **`polarity=both`** sacrifices ~1–3 AU-PRO for **tiny-PRO ~85.7 & defect-percentile ~98.5** (measured).

### 7.4 Photometric preprocessing screen (GPU re-inference; **single seed 42**; champion otherwise; baseline identity **64.09/64.01/81.54**)

| Transform (applied train+val+test) | all-lights AU-PRO | changed | worst | tiny |
|---|---:|---:|---:|---:|
| identity (baseline) | 64.09 | 64.01 | 61.91 | 81.54 |
| project `luma` | 64.23 | 64.16 | 61.85 | 81.54 |
| project `retinex` (mild) | 64.18 | 64.11 | 62.21 | 81.57 |
| `gray_world` | 63.62 | 63.53 | 61.76 | 81.57 |
| `white_patch` | 64.09 | 64.01 | 61.91 | 81.54 |
| `exposure_match` | 64.20 | 64.12 | 61.72 | 81.57 |
| **`gamma 0.5` (brighten)** | **66.23** | **66.14** | 64.96 | 81.52 |
| `gamma 1.5` (darken) | 63.22 | 63.12 | 59.71 | 81.51 |
| `CLAHE` | 63.91 | 63.90 | 62.70 | 81.62 |
| `homomorphic` / `log-Retinex` / `specular-suppress` / `clip-highlights` | *(killed by timeout; not run; queued in script)* | | | |

**Honest read:** **single-seed `gamma0.5` +2.1 pts**, everything else ~neutral; **nothing beats the 3-bank champion (66.71) on single seed**; **gamma0.5 + 3-bank unconfirmed**; CLAHE/gray-world/white-patch/exposure/Retinex **don't help this champion** (project independently found photometric edits ~neutral/harmful). Note single-seed baseline here (64.09) vs my cached 3-bank (66.71).

### 7.5 DINOv3 ConvNeXt-Tiny champion **(measured here; single seed 42; my compact re-implementation)**
Frozen `timm convnext_tiny.dinov3_lvd1689m`, stride-8 stage1+stage2 context bank 4096 dim-576, same tiling/dark/finalize. **all=16.38, changed=16.11, worst=14.18, tiny=28.78, dpct=79.9** vs **ResNet-18 champion 66.7/81.6/96.** **DINOv3 here did NOT beat ResNet-18 on tiny MVTec-AD2 Can defects**, consistent with project (DINOv3 native 16.3; SuperADD-ViT-H+ released 4.9; CAT-ViT-L 33.9). **Hypothesis:** **stride-8 vs stride-16 fine grid + no stride-4 branch + no per-pixel detail + larger semantic features + domain gap + small defects**; repo's own recommended next test (`MultiScaleDetector`+DINOv3 + **stride-4 + detail + native tiling + scaling + proper protocol**) is *not* fully equivalent to my compact test. Honest conclusion: **not a drop-in win on this task/hardware.**

### 7.6 Negative results I verified (don't re-burn GPU)
weight>0.75; percentile=100; post_filter>5; output-level local-contrast; **bright-only**; **median/trimmed seed-ensemble**; **DINOv3-champion (compact)**; **CLAHE/gray-world/white-patch/exposure/Retinex/gamma1.5 photometric**; `SpatialScorer` re-norm/blend on champion.

---

## 8. Honesty, limits, and what would actually raise the bar

**Verified vs reported vs inferred.** §1–§4 facts about *this* repo are read from code/README + its saved JSON. My §7 numbers are measured here and reproducible. Paper claims (§5) are **as reported by authors**, not re-run; `websearch` was down (HTTP 402) so scanning used arXiv API + `webfetch`; a few claims are labeled inference. **Model identity/maker not disclosed** per system policy.

**Statistical honesty.** Can = **27 scenes (15 defective + 12 good) × 6 lights**; per-light n=27; captures are **not independent** (6 views/part); tiny-PRO groups can be **1–4 regions/light**; **public split is my tuning set**; project uses scene-level bootstrap + paired sign test + states "exploratory study"; **no claim about MVTec private split** (labels held by MVTec); my margins (**~1–2.3 pts six-view; ~+0.3–0.8 single**) are **not** proof of generalization; **weight/percentile/etc. chosen on public test = tuning**; need **scene-disjoint holdout / private** to confirm. **"Beats current" = beats reproduced public champion on same cached data, same evaluator.**

**Compute honesty.** RTX 5060 8 GiB; ~1.4 s/capture champion; 3-bank ~3×; my DINOv3 ~74s fit single; some jobs hit timeouts (killed) and saved partial results honestly; cached battery is CPU. **No custom CUDA/C++; no fine-tuning; no diffusion/VLM installed.**

**Failure honesty.** Original user-tree had uncommitted work; I didn't touch it; my code is additive in `research_lab/`. Two cached runs hit 1800s timeouts; partial JSONs kept. `websearch` 402; `curl` on PowerShell alias quirk; Windows cp1252 + arXiv UTF-8 handled; `Set-Content` race on parallel temp file hit & fixed.

**Real headroom (not yet measured here, ranked in §9).**

---

## 9. Ideas, methods & new technologies for *better results* (prioritized)

Format: **Idea → why (field + mechanism) → concrete test on this data → expected risk.** Things marked **[BUILT/MEASURED]** are already implemented & measured (§7); others are proposals with a clear first experiment. Keep champion as control; use scene-disjoint holdout; report worst-light + tiny + decisions + runtime; public-only tuning flagged.

### 9.1 Free wins on the current pipeline **(low effort, measured-style)**
1. **Retune fusion weight to ~0.5** **[MEASURED → +0.3–0.5]**.
2. **Per-image normalization percentile 99.9 instead of 99.5** **[MEASURED → +0.3–0.4]**.
3. **Keep half-res export `scale=1.5–2`, not 4; never 100th-pct norm** **[MEASURED ~+0.1; note `scale1→tiny↑`, `scale1.5→AU-PRO↑`, `scale4→tiny↑`].**
4. **Add a small `grad` branch** **[MEASURED individually +0.4; doesn't stack on best; optional]**.
5. **3-bank mean already; don't switch to median/trimmed; add more diverse seeds + mean** **[MEASURED mean best; propose 5–8 diverse banks].**
6. **`polarity=both` when tiny/boundary matters** **[MEASURED tiny→86, AU-PRO tradeoff]**.
7. **6-view scene mean** **[MEASURED +0.9 six-view].**
8. **Choose per-category** (project measures dark Can / bright Sheet-Metal; weight & percentile per category; `prepare_submission` auto-selects per category; my tuning here is Can).

### 9.2 Photometric / imaging-editing improvements **(low–med; careful not to erase defects)**
9. **Flat-field / illumination-field correction** estimated from good train (Gaussian background model; homomorphic; log-Retinex; `t_homomorphic`/`t_log_retinex` ready) — *project mild Retinex ~neutral; my screen ~neutral; repo's recommended "one restrained local illumination correction"; test on shifted lights.*
10. **Specular-highlight detection & suppression** (chromaticity/dichromatic; `cv2.inpaint`; **UnReflectAnything; DHAN-SHR; polarization-style**; cross-polarized pairs if acquisition allows) **[script ready; not run]**; clip highlights; **avoid the defect-inside-glare case.**
11. **Better color constancy variants** (shades-of-gray; gray-edge; known-neutral; learned CCC) **[measured gray-world/white-patch ~neutral].**
12. **Local contrast normalization on input** (careful; can amplify noise/texture) **[project CLAHE ~neg; my CLAHE ~neg; honest].**
13. **Registration refinement** (sub-pixel align 6 views before 6-view mean; feature-based/phase-correlation; project says "already aligned"; robustify `scene_mean`; `roundtrip`).
14. **Denoise lightly** (NLM/BM3D/NAFNet on raw before tiling; **don't oversmooth** σ>2; project σ2 already; test σ vs noise floor; **"Does Super-Resolution Preserve Defect Evidence?"** caution).
15. **HDR / exposure fusion** for under/overexposed views; **`underexposed` is currently hardest project-wide.**
16. **RAW / higher-bit-depth / linear-light pipeline + controlled acquisition** (factory-side; biggest *real* gain; not retrofittable on MVTec).
17. **Polarization / cross-polarized / photometric-stereo / multi-light** acquisition (reflective metal; not in MVTec RGB).
18. **DON'T** rely on aggressive diffusion-editing/relighting/super-resolution for defects (hallucination/erasure; project flags).

### 9.3 Feature / matching improvements **(med)**
19. **Add stride-4 fine branch + fusion scaling `s_C/s_F` + combine dark detail** (`MultiScaleDetector`; project native fusion did this; champion uses context+detail; test champion+fine on my cache pipeline re-run).
20. **Dark-polarity-aware feature scaling** + **position-conditioned matching** (`position_weight`; project measured Can+AU-PRO/F1 but Fabric−; per-category).
21. **Per-location normalization** (`SpatialScorer`; **careful — measured ~neutral here**; combine with `uniform` not subtract; repo "subtract per-cell normal" hurt; **SPARC**).
22. **Better coreset** (k-center greedy measured mixed; approximate; **PNI; PCA/local-subspace; "position-debiased piecewise-linear manifolds"; `LocalSubspaceAD`**).
23. **Frozen DINOv3/DINOv2 *properly*** (**`MultiScaleDetector` + stride-4 + detail + scaling + protocol; not my compact stride-8 test**; **AD-DINOv3; AnomalyDINO; "FoundAD"; SuperADD-style;** **not measured-win here**).
24. **Feature selection / lighting-invariant channels** (project "lighting-aware context" downweight unstable channels ~+1; per-channel robust; **SPARC**; illuminant-invariant features).
25. **Multi-layer richer features** (layer1/2/3/4; `timm features_only`; attention maps; **DINOv3 registers/text-aligned**).
26. **Larger tiles / multi-scale tiles** (512 + 256 + 128; **project `RoBiS` Swin-Cropping; "Divide-and-Conquer"; my measured highest-value was *not* downscale; test 512 context**).

### 9.4 Better output maps & scoring **(low–med)**
27. **Morphological closing + dilation tuning; connected-region min-area; distance-to-boundary; "fill rim"** (5×5 max measured; closing ~no-op; speck ~no-op; **test `polarity=both` + `max_filter`**; **RoBiS**).
28. **Calibrated per-image + per-location rescaling; conformal; `SpatialScorer`; `uniform` vs `subtract`.**
29. **Output smoothing tuning** (σ1–2; bilateral; edge-preserving; avoid >2; project σ2 + double σ2 measured).
30. **Better part score** (`local_contrast_score`; `SpatialScorer`; **hotspot/region scoring** measured Sheet-Metal +20; **conformal; `CDGP`; `CRC`; `Deciding Without Pointing`**; **`CAT`-agreement two-model**; **hotspot shortlist** measured Can weak / Sheet-Metal strong).
31. **Calibrated thresholds** (p90→tune; **conformal; mean+3σ; p99.5 pixel bin; per-light vs pooled; `nonconform`**; **paired offset/affine/`SPARC` recalibration** measured mixed; **refer/abstain policy** measured).
32. **Six-view scene pooling variants** (mean measured; calibrated max; quality-weighted; exclude worst; `any`-vote; **`Multi-Flow`.**

### 9.5 Ensembling & multi-view **(med)**
33. **Diverse ensemble + mean** (seeds + radius + weight + dark/both + post-variants; **measured mean; `polarity=both` tiny-split; CAT+native two-model shortlist; `ensemble_selection`.**
34. **Six-view + quality-weighted multi-frame** (**`Multi-Flow`; **`multi-view`; **exposure/reflection-aware weights; **measured 6-view mean +0.9; `any`-vote FP trade.**
35. **Snapshot/checkpoint ensembling; bagging on training scenes; bootstrap bank resampling.**

### 9.6 Model / training improvements **(med–high; new tech)**
36. **Frozen-foundation-model + NN/subspace + native tiling + detail** (**DINOv3/DINOv2; `LocalSubspaceAD`; `AD-DINOv3`; `AnomalyDINO`; `SuperADD`-style; **measured compact DINOv3 NOT a win; try proper protocol.**
37. **Student-teacher / reconstruction challenger *added as ensemble member*** (**EfficientAD; `SuperSimpleNet`; `INP-Former`; `Dinomaly`; **repo tested weaker; ensemble-mean could still add diversity.**
38. **Synthetic-defect pretraining *as auxiliary feature*, not replacement** (**DRAEM; CutPaste; **`LearnedFusion`**; **FLASH/UniScale; `SuperSimpleNet`; hold-out generators; **project tested segmentation-branch weak; `LearnedFusion` protocol-compliant.**
39. **Few-shot / continual adaptation on lighting** (**SPARC; `calibrate_lighting`; `support_adaptation`; **measured mixed; needs scene-disjoint; **`CADIC`; federated coreset; lighting monitor.**
40. **Domain randomization lighting augmentation *small*, per-channel, specular injection, low-freq gradients** (project tested; measured hurt at fixed capacity; **tune strength; **`domain_randomized`.**
41. **Lighting-robust self-supervised fine-tuning on good multi-light pairs** (contrastive; **`AVA-DINO`; intrinsic-consistency; `RetinexGS`-style; **no defect labels.**
42. **Zero-shot VLM *as a third opinion*** (**CLIP/WinCLIP; AnomalyCLIP; CAT; **needs `transformers`/CLIP + weights; **VAND says zero-shot ~15 SegF1 below; **agent `ADClaw`/`EVAD`**; **not for tiny localization; use for triage/description, not sole map.**
43. **Diffusion *restoration-then-PatchCore*** (not raw-anomaly; **OSD-IRF; `UnReflectAnything`; relight; **careful reconstruction hallucination; compare native; project cautious.**
44. **SAM/SAM2 *mask refinement* on high-anomaly regions** (not detection; **`MobileSAM`; `UnReflectAnything`; **no SAM installed; **helps boundary/SegF1 not necessarily AU-PRO.**
45. **3D / multi-modal fusion** (**MVTec-3D; Real-IAD D3; `Multi-Flow`; X-ray; **not in MVTec AD2 RGB; factory add-on.**

### 9.7 Part-level decision layer **(med; project measured weak & separate)**
46. **Conformal part decision + referral** (**`nonconform`; conformal risk; **project referral measured; `CRC-SGAD`.**
47. **Calibrated hotspot/region reject** (**measured Sheet-Metal; `CDGP`; `Deciding Without Pointing`.**

### 9.8 Engineering / measurement **(low; protects honesty)**
48. **Scene-disjoint holdout + private eval; no public tuning leakage; paired bootstrap; `compare_region_level`; trivial floors; protocol-matched scoring; runtime/memory tracking;** keep my `research_lab` reproducible harness.

---

## 10. Bottom line

**Reproduced exactly:** champion = **frozen ResNet-18 native-256 PatchCore-context + per-pixel local dark-zscore (r25 ε1.0 w0.75) + 5×5 dilation + per-image p99.5-norm + ½-res float16 round-trip + p90 threshold + 3-bank(42,7,99) + optional 6-view** → **Can public 66.71/66.62 single, 67.53 six-view** (AU-PRO@5%, tiny ~81.8, dpct ~96).

The tuned dark member from round one reached **68.80%** with six views and **67.75%** across all lights with one photo. The next round combined dark detail, a gradient member, and a two-polarity member using an arithmetic mean. The implementation and per-light results are in the [diverse ensemble section](../README.md#14-refining-the-can-ensemble) and [round-two notes](RESULTS_V2.md). Both rounds used the public Can split for tuning.

The gains are small on a public split used for tuning. The [idea map](IDEAS.md) records the follow-ups I considered, including local subspace matching, glare and acquisition controls, synthetic fusion, and region-level part scoring. Generalization needs a scene-disjoint or private evaluation.

---

## 11. Reproduce my results

From the repository root, install the project requirements and extract MVTec AD 2 to `data/mvtec_ad_2/`. To regenerate the raw Can cache on CUDA and run the diverse ensemble on CPU:

```sh
python -m pip install -r requirements.txt
python -m research_lab.cache_champion
python -m research_lab.experiments_diverse
```

The replay writes to `artifacts/research_lab/diverse_ensemble.json`. The cache rebuild and multiscale cache live locally under `research_lab/cache/` and `research_lab/cache_ms/`. The reference rerun uses `python -m local_contrast.multiview --skip-inp`. The other lab screens use `research_lab.experiments_cached`, `research_lab.experiments_combined`, `research_lab.experiments_photometric`, and `research_lab.experiments_dino`. The OpenCV photometric variants use `opencv-python-headless`, and the DINOv3 screen uses `timm` and its pretrained weights. [Saved results and logs](results/)

---

## 12. References (verified links where possible)

**Datasets:** MVTec AD (mvtec.com; CC BY-NC-SA 4.0); MVTec AD 2 + paper (`10.1007/s11263-026-02743-0`; `arXiv` link in repo); VAND 4.0 (`arXiv:2610.04392`); VisA; Real-IAD / Real-IAD D3 (`2504.14221`); MVTec-3D.
**AD methods:** PatchCore (`arXiv:2106.08265`); PNI (`2211.12634`); PaDiM; FastFlow; CFLOW-AD; FAPM (`2211.07381`); SoftPatch(+)(`2403.14233`,`2412.20870`); CADIC (`2511.08634`); **DRAEM (`2108.07610`); CutPaste (`2104.04015`); SimpleNet; SuperSimpleNet (`2408.03143`); FLASH (`2609.37314`); UniScale (`2608.07864`);** **STFPM; EfficientAD (`2303.14535`); reverse-distillation;** **UniAD; Dinomaly (`2405.14325`); INP-Former (`2503.02424`)/INP-Former++ (`2506.03660`); "Fuse Before Reconstruct" (`2611.24541`);** **DINOv2; DINOv3 (`2508.10104`); AD-DINOv3 (`2509.14084`); AnomalyDINO (`2405.14529`); FoundAD (`2510.01934`); SubspaceAD; LocalSubspaceAD (`2611.32424`); position-debiased manifolds (`2611.35541`); SPARC (`2608.18585`); "spatial autoregressive DINOv3" (`2603.02974`);** **CLIP; WinCLIP; AnomalyCLIP; MVFA-AD; AACLIP; VL4AD (`2409.17330`); FADE (`2409.00556`); AVA-DINO (`2605.12069`); SCRA-CLIP (`2611.29545`); VAND;** **SAM (`2304.02643`); SAM2; MobileSAMv2 (`2312.09579`);** **VAND2026 CAT (`VAND2026_CAT`); SuperADD (`arXiv:2605.14808`); ISVL++;** **diffusion AD (`2408.04839`,`2604.18393`,`2502.19200`,`2407.01905`);** **conformal (`2104.08279`; `2605.13642`; online `2505.01783`; `CRC-SGAD` `2504.02248`);** **RoBiS (`2505.21152`); "Divide-and-Conquer" high-res;** **"INP-Former reproduction MVTec AD2" (`2611.01230`); "Clef-flash deciding without pointing" (`2611.21995`); ADClaw (`2611.34591`); EVAD (`2611.29551`); "CDGP" (`2608.18614`); Multi-Flow (`2504.03306`); LIBAD (`2608.07958`);** **multimodal/federated/continual.**
**Imaging/lighting:** Retinex; multi-scale Retinex (PMID 18282987); homomorphic filtering; CLAHE; color constancy (gray-world/white-patch/shades-of-gray/CCC/C5/CLCC); von Kries; illuminant-invariant; **dichromatic reflection (Shafer); BRDF/Phong/Fresnel; specular removal (UnReflectAnything `2512.09583`; DHAN-SHR `2407.12255`; `2512.04496`; `2309.06302`; `1512.00237`; `2207.09965`); glare veiling (`2511.17353`); shadow removal (`2407.08865`; `2103.01255`; `2207.10434`); intrinsic image decomposition (CGIntrinsics `1808.08601`; RIN; NeRD; `2605.06359`); photometric stereo (`2505.04913`); polarization (`2506.02333`; `2405.03126`; `2410.11597`; `2207.03543`); HDR/light-field; relighting (VeilGS `2611.27719`; RetinexGS `2611.13280`; GRUN `2611.31690`; PRIN `2610.41338`); restoration (NAFNet; Restormer `2307.13856`; Real-ESRGAN; SwinIR; BM3D; NLM; `2607.17401`; `2506.13476`); SAM; **MVTec AD2 lighting + `IEEE Access` 2026 lighting-reliability study.**
**Tooling:** PyTorch 2.11; torchvision 0.26; **anomalib 2.7.2.dev0**; **timm 1.0.31**; kornia; opencv-headless; scikit-image; scikit-learn; scipy; numpy; Pillow; tifffile; lightning; huggingface_hub.
**Project-internal:** `README.md`, `docs/research.md`, `results/*`, `local_contrast/*`, `experiments/*`, `anomalib_testing/*`, `tools/mvtec_ad2_utils`.
