# Ideas & new technologies for better results (ranked)

**Read first:** current champion reproduced exactly; my verified tweak set; negatives preserved. Full evidence & citations in `research_lab/REPORT.md` §5–§9. **Public-split tuning flagged; need scene-disjoint/private holdout to confirm.** "Measured" = implemented & measured here (`research_lab/`).

## A. Free wins on current pipeline (low effort)
- **w=0.5 dark** **[measured +0.3–0.5]**; **percentile 99.9** **[measured +0.3–0.4]**; **half-res round-trip 1.5–2 (not 4; never pct=100)** **[measured]**; **5×5 max (not >5, not 0; closing~noop; speck~noop)** **[measured]**; **small `grad` +0.25** **[measured indiv.; doesn't stack]**; **σ=2 (+σ=2 champion); not >2**; **3-bank→mean; diverse+mean; not median/trimmed** **[measured]**; **6-view scene mean +0.9** **[measured]**; **`polarity=both` when tiny/boundary (tiny~86/dpct~98, AU-PRO tradeoff)** **[measured]**; **per-category weight/percentile/dark-bright**; **`LearnedFusion`** (synthetic, no labels) instead of hand weight.
- **Tuned dark map, 68.80% six-view and 67.75% single-view all-lights AU-PRO.** `w=0.5, percentile=99.9, scale=1.5, post_filter=5` over three banks.
- **Mean of dark, gradient, and two-polarity members, 69.36% six-view and 68.17% single-view all-lights AU-PRO.** The public-split replay used 0.75 for the two-polarity member. [Measured combinations](RESULTS_V2.md#6-mean-of-different-heatmap-members)

## B. Imaging / photometric editing (low–med; don't erase defects)
- **Flat-field / illumination correction; homomorphic; log-Retinex; mild Retinex** **[project~neutral; measured~neutral; script ready]**; **don't aggressive Retinex/CLAHE** **[measured neg]**.
- **Specular-highlight removal (dichromatic; chromaticity; `cv2.inpaint`; UnReflectAnything/DHAN-SHR; cross-polarized; clip highlights)** **[script ready; not run; ~neutral here in screen]**.
- **Color constancy (gray-world/white-patch→shades-of-gray/gray-edge/known-neutral/learned CC)** **[measured~neutral]**; **`gamma0.5` brighten** **[measured single-seed +2.1; not confirmed 3-bank]**; `gamma1.5` **[neg]**.
- **Registration/sub-pixel align before 6-view**; **light denoise (NLM/BM3D/NAFNet; no over-smoothing)**; **HDR/exposure-fusion for underexposed**; **better acquisition (RAW/high-bit/linear/controlled/anti-glare; polarization; multi-light)**; **don't trust diffusion-editing/super-res to preserve tiny defects.**

## C. Feature / matching (med)
- **Add stride-4 fine + context scaling + dark** (`MultiScaleDetector`; champion+fine test pending); **larger/multi-scale tiles (512+256+128; `RoBiS`; Divide-and-Conquer)**; **position-conditioned matching** **[project Can+/Fabric−; per-category]**; **`SpatialScorer` per-location normalize** **[measured~neutral; not subtract]**; **SPARC; lighting-invariant channels** **[project+~1; SPARC]**; **better coreset / local-subspace / PCA / `LocalSubspaceAD` / position-debiased manifolds / PNI**; **richer layers / `timm features_only` / attention / DINOv3 registers**.
- **Proper frozen DINOv3/DINOv2 + native + stride-4 + detail + scaling + protocol** **[my compact DINOv3 = 16.1 NOT win; project DINOv3~16; SuperADD-ViT-H+~5; CAT-ViT-L~34; try properly]**; **AD-DINOv3 / AnomalyDINO / FoundAD / SuperADD-style**; **NOT confirmed win on tiny MVTec-AD2 Can.**

## D. Output maps & scoring (low–med)
- **`polarity=both` + max; region/min-area; distance-to-boundary; rim-fill** **[measured]**; **calibrated per-image + per-location; conformal; `uniform` vs `subtract`.**
- **Part score:** `local_contrast_score`; `SpatialScorer`; **hotspot/region** **[Sheet-Metal +20; Can weak; `CDGP`; `Deciding Without Pointing`]**; **two-model `CAT`+native agreement** **[shortlist +; CAT-alone better part]; conformal; `CRC-SGAD`.**
- **Thresholds:** tune p90→; **conformal (`nonconform`); mean+3σ; p99.5 pixel; per-light/pooled; paired-offset/affine/`SPARC` recalibration** **[project mixed; `ShiftSplit-AD` caution]; referral/abstain** **[project measured].**

## E. Ensemble & multi-view (med)
- **Diverse ensemble + mean** (seeds/radius/weight/polarity/post); **snapshot/bagging; `CAT`+native; `ensemble_selection`.**
- **6-view + quality-weighted multi-frame + registration; calibrated max; `Multi-Flow`; `any`-vote; exclude worst light** **[6-view mean +0.9 measured].**

## F. Models & training (med–high; new tech)
- **Frozen foundation + NN/subspace + native + detail**; **student-teacher / reconstruction as *ensemble member* (`EfficientAD; SuperSimpleNet; INP-Former; Dinomaly`; project weaker-alone); synthetic-augmented *auxiliary* + `LearnedFusion` (`DRAEM/CutPaste/FLASH/UniScale/SuperSimpleNet`; hold-out generators; project weak-alone);** **few-shot/continual lighting adaptation (`SPARC; calibrate_lighting; CADIC; federated coreset; lighting monitor`; project mixed; scene-disjoint);** **small lighting domain-randomization (project measured hurt; tune);** **lighting-robust contrastive self-supervised on good multi-light pairs.**
- **Zero-shot VLM *as triage/3rd opinion* (CLIP/WinCLIP/AnomalyCLIP/CAT; needs `transformers`+weights; VAND zero-shot ~15 below; `ADClaw/EVAD`; NOT sole tiny map); diffusion *restoration→PatchCore* (`OSD-IRF; UnReflectAnything`; anti-hallucination; NOT raw-anomaly); SAM/SAM2 *mask refine* (not detection; SegF1; no SAM installed); 3D/multimodal (MVTec-3D; Real-IAD D3; Multi-Flow; X-ray; LIBAD; factory add-on).**

## G. Part-level decision layer (med)
- **Conformal + referral; calibrated hotspot/region reject; `CDGP; CRC; Deciding Without Pointing; paired-view any-vote.`**

## H. Engineering / honesty (low; protects results)
- **Scene-disjoint holdout + private; no public-tuning leakage; paired bootstrap; `compare_region_level`; trivial floors; protocol-matched scoring-grid; runtime/memory; pinned weights; my reproducible `research_lab` harness.**

## Not re-try blindly (measured negatives)
weight>0.75; percentile=100; post_filter>5; output-level local-contrast; bright-only; median/trimmed ensemble; compact DINOv3; CLAHE/gray-world/white-patch/exposure/Retinex/gamma1.5 photometric; `SpatialScorer` re-norm/blend on champion; full-frame downscale; more data at fixed bank; **champion coreset (mixed); few-shot on Can (mixed); six-view part-decision (no); diffusion/VLM for tiny localization (unproven); `polarity=bright` on Can.**

## Biggest real-world lever
The current public Can gain is modest. The split was used for tuning, so any larger claim depends on a separate evaluation. The ideas above keep acquisition experiments, feature matching, and part-score calibration tied to the recorded results.
