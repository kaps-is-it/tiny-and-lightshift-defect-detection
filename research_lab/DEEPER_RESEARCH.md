# Deeper research (round 2): mechanisms, verified literature, and what I tested next

Companion to `REPORT.md`. Same honesty rules. `websearch` is HTTP-402 here; this uses **arXiv API + `webfetch` + project docs + my knowledge**; paper claims are **as-reported**, not re-run. New measurements are **(measured here)**.

---

## 1. The strongest training-free AD family right now — and an honest test

### 1.1 SubspaceAD / LocalSubspaceAD (verified `arXiv:2602.23013`, `2611.32424`, `2611.35541`)
**SubspaceAD** (CVPR-2026 style): **frozen DINOv2-G**, dense patch tokens, **multi-layer pooling (mean of middle-7 layers)**, **PCA fit to normal patch features** → low-rank **normal subspace**, anomaly = **reconstruction residual ‖x−proj‖²**, **τ=0.99 explained-variance**, **rotation augmentation (30 views)**, **TVaR top-1% image score**, σ=4 + min-max (visualization), 672px, **no memory bank, no training, no prompts**. **Reports** (MVTec-AD/VisA, NOT tiny AD2; not my evaluator): 1-shot image/pixel AUROC 97.1/97.5 (MVTec), 93.2/98.2 (VisA); 4-shot PRO ~95; **τ=1.0 collapses** (~45→55 PRO confirms residual subspace); **larger backbone & middle-layer pooling help**; **DINOv3 slightly worse here**; **batched-0-shot** fits PCA on unlabeled test.
**LocalSubspaceAD**: **per-location / local** subspaces instead of one global; mixture; addresses heterogeneous normality. **"Unlocking Dense Vision Foundation Models… Position-Debiased Piecewise-Linear Manifolds"** (`2611.35541`): **low-dimensional *positional* component dominates feature variance → patches cluster by location; de-bias position**; piecewise-linear local manifolds; works on **DINOv3** training-free FSAD.
**PNI** (`2211.12634`): **position-conditioned patch modeling**.
**SPARC** (`2608.18585`): **subspace position-aware robust few-shot calibration** with verified normals, no gradient update; **per-location nuisance subspace**; scene-disjoint support.

### 1.2 My honest test **(measured here)** — compact SubspaceAD on my pipeline
`research_lab/subspace_ad.py`: **tiled native-256 ResNet-18 context features → PCA normal subspace (τ=0.99; r=311/384; N=52736) → reconstruction residual → sigma2 + my champion post (dark w0.5, p99.9, half-res1.5, 5×5, 6-view) + my evaluator + 1 seed.**
**Result: all-lights AU-PRO 62.09 / tiny 80.7 / dpct 95.3** — **below my tuned champion ~68.8.**
**Why (honest analysis):** SubspaceAD is built/tested for **MVTec-AD, whole-image patches, DINOv2-G, multi-layer, 30× rotation-aug, NOT tiny-defect AD2, NOT native tiling, NOT my evaluator**; my **per-tile independent scoring + no DINOv2-G + no multi-layer + no rotation-aug + per-image standardization interaction** lose. **Conclusion: PatchCore-NN + my knobs remains best; SubspaceAD is a credible *complement*, not a replacement, on this data.**
**Untested faithful paths (recommended):** whole-image DINOv2-G + multi-layer + rotation-aug + my **AU-PRO@5%** scorer + my post; **LocalSubspaceAD per-location**; **position-debias**; **SPARC**; **hybrid NN+PCA mean-ensemble.**

### 1.3 Champion + stride-4 fine branch **(measured here)** — does fine help champion?
`research_lab/champion_ms.py`, `MultiScaleDetector`, my knobs + 3bank + six-view, AU-PRO@5% six-view:
- **context-only 68.78**; **fine-only 55.33**; **scaled fine+context fusion 67.75.** **Adding fine does NOT beat context-only champion**; confirms context + pixel-`BranchFusion` design. (`MultiScaleDetector` native *without* my post ~46.)
- My **measured best remains `w=0.5 + p99.9 + sc1.5 + f5 + dark + 3bank + 6view` = ~68.80**; **ms_resnet context = ~68.78.**

### 1.4 Proper DINOv3 `MultiScaleDetector` + champion **(running)**
`research_lab/dinov3_ms.py` `DinoV3MultiScale`, stage0 stride-4 + stage1/2 stride-8 + scaling + my post + 3bank. **Given project + my compact DINOv3 negative + SubspaceAD-DINOv3 note, expect not a win; results in `research_lab/results` when complete.**

---

## 2. Lighting, reflections, photometric robustness — deeper

### 2.1 Why lighting breaks inspectors (mechanisms, research + project-measured)
**Illumination multiplies albedo; specular adds; shadows occlude; exposure clips; white-balance/CCT shifts hue; lens vignetting + rolling shutter + auto-exposure + NUC; moving reflections; printed/texture self-similarity; Fresnel grazing.** **AU-PRO pools FP per light**, so **nuisance hotspots per light inflate FPR**; **per-image normalization + local-zscore + multi-view + dark-polarity + calibration** target it. **Project measured:** changing light adds reflections/shadows + contrast change, **not** loses defect; **14/16 dark stay darker**; **multi-view mean → fp_agreement→1.0**; **underexposed hardest**; **few-shot recalibration mixed**; **monitor flags shift but not whether defect recognition degraded**; **IEEE 2026 30.9–46.1% decision flips**; **MVTec-AD2 mixed private built to test this**; **"photometric remedies don't transfer to moving Can highlights"**; **ShiftSplit-AD suppressing broad residuals helps shifted but hurts clean**; **`local zscore` suppresses reproducible structure**.

### 2.2 Specular highlights & reflections — research (verified)
- **Classic:** dichromatic separation; chromaticity clustering; **"max-RGB then recover"; L2-normalized chromaticity; known-neutral; specular mask + inpaint; grazing-angle avoidance; clip highlights.**
- **`UnReflectAnything`** (`2512.09583`): RGB-only, **frozen ViT + synthetic specular supervision + token inpainting + diffuse reconstruction**, highlight map.
- **`DHAN-SHR`** (`2407.12255`); **"Shift-Window Meets Dual Attention"** (`2512.04496`); **"Towards High-Quality Specular Highlight Removal…large-scale synthetic"** (`2309.06302`); **M2-Net**; **"Fast & High Quality Highlight Removal" (dichromatic L2)** (`1512.00237`); **"text-aware"**.
- **Veiling glare:** **"Learning Latent Transmission and Glare Maps for Lens Veiling Glare Removal"** (`2511.17353`); **not** classic dehazing; spatial-varying.
- **Shadow:** **single-image shadow removal survey** (`2407.08865`); **DC-ShadowNet**; **Auto-Exposure Fusion** (`2103.01255`); intrinsic + relighting.
- **Polarization:** **dichromatic + polarized/cross-polarized**; specular polarized; **on-chip polarized sensors**; **IR-polarization thermography**; **"polarimetric cues + tensor low-rank/sparse"**; **helps reflective metal**; **not in MVTec RGB**.
- **Intrinsic/reflectance:** **`CGIntrinsics`; RIN; NeRD/NeRF; "watching the world" multi-illumination; `GRUN`/Retinex unfolding; `VeilGS`/`RetinexGS`; `PRIN`.** **Risk: erase tiny defects.**

### 2.3 Color constancy / illumination invariants (research + measured)
**von Kries; gray-world; white-patch; shades-of-gray; gray-edge; max-RGB; known-neutral; `CCC/C5/CLCC`; `Convolutional Color Constancy`; `Temporal CC`; `Multi-Illuminant CC`; `GAN CC`; `Probabilistic CC`.** **Retinex `log I − log blur I`; multiscale Retinex; color-Retinex; homomorphic; Lambertian invariants; chromaticity; normalized/ZNCC; rank; log; shadow-invariant gradient.** **(measured here: my `gray_world`/`white_patch`/`exposure_match`/`retinex`/`luma` ~neutral; `gamma0.5` single-seed +2.1; `gamma1.5`/`CLAHE` ~neg; `homomorphic`/`log-Retinex`/`specular`/`clip` results pending/saved.)** **Project measured `luma`/`retinex` ~neutral; mild Retinex +0.5 map-pt but hurts decisions; domain-randomization measured hurt at fixed capacity.**

### 2.4 Photometric stereo / multi-illumination / polarization / HDR / light field **(research; not current scope)**
**N-light normals; albedo; shape-from-shading; reflectance maps; multi-flash; light-stage; `Multi-Flow`; `Real-IAD D3`; HDR/exposure fusion; `Light Fields`; `NeRF`/`3DGS` relighting; `RetinexGS`; `VeilGS`; `UnReflectAnything`.** **MVTec-AD2 6-light multi-view is a weak multi-illumination cue; project uses 6-view mean.** **Best real-world lever: controlled acquisition.**

---

## 3. Image editing / restoration — deeper research

**Pointwise/LUT; color spaces; morphology; convolution; bilateral/NLM/BM3D; `NAFNet`; `Restormer`; `Real-ESRGAN`; `SwinIR`; `PromptCIR`; `GRDN`; deblur/deconvolution; inpainting; HDR; exposure fusion; registration; SAM masks; diffusion editing.**
**Super-resolution for tiny defects — VERIFY!** **`ESRPCB`** (edge-guided SR + ensemble, tiny PCB) **(reports helps PCB); `UniScale`; `2.5D SR XCT`; BUT **"Does Super-Resolution Preserve Defect Evidence? A Low-False-Call Benchmark"** (`2607.17401`) **(reports SR can sharpen without preserving evidence; separate reconstruction vs detection; count hallucinated/erased).** **Project marks diffusion-SR lower-priority; "compare against native; count hallucinated & erased."** **My read: safe = keep native + register + light denoise + flat-field + glare; NOT rely on SR/diffusion for defects.**
**Restoration-before-AD** (`OSD-IRF`; `UnReflectAnything`; `diffusion purify` `2408.04839`; `GLAD`; `HDM`; `adversarial-robust diffusion AD`) **is a research direction, not validated here; anti-hallucination required.**

---

## 4. AI/ML — deeper (what I verified; mechanisms; what I measured)

### 4.1 Verified current papers (arXiv scan, my read; claims as-reported)
**Foundation/training-free:** DINOv3 `2508.10104`; DINOv2; `AnomalyDINO 2405.14529`; `FoundAD 2510.01934`; **SubspaceAD `2602.23013`**; **LocalSubspaceAD `2611.32424`**; **position-debiased `2611.35541`**; `AD-DINOv3 2509.14084`; `spatial-autoreg DINOv3 2603.02974`; `HiMatch-AD`; `AVA-DINO 2605.12069`; `SCRA-CLIP 2611.29545`; `MuSc`; `ACR`; **"ALiBi reduces positional bias" `2603.16840`**; **`Unified Multi-Layer Subspace` `2609.06785`**; **SPARC `2608.18585`**; **PNI `2211.12634`**; PatchCore `2106.08265`; **SAM/SAM2 `2304.02643`**.
**Reconstruction:** DRAEM `2108.07610`; `INP-Former 2503.02424`/`INP-Former++ 2506.03660`; `Dinomaly 2405.14325`; `UniAD`; **`Fuse Before Reconstruct 2611.24541`**; **`INP-Former repro on AD2 2611.01230`**; **OSD-IRF `2604.18393`**; **HDM `2502.19200`**; diffusion AD `2408.04839`.
**Student-teacher/efficient:** EfficientAD `2303.14535`; **SuperSimpleNet `2408.03143`**; SimpleNet; reverse-distillation; **FAPM `2211.07381`**; **MobileSAMv2 `2312.09579`**; **RoBiS `2505.21152`**; **CAD `2605.24251`**; **CADIC `2511.08634`**.
**Synthetic:** **CutPaste `2104.04015`**; DRAEM; **FLASH `2609.37314`**; **UniScale `2608.07864`**; **`effectiveness synthetic SLC 2611.26868`**; **hold-out generators.**
**Weakly/noisy/continual/multimodal:** **CDGP `2608.18614`**; **SoftPatch/SoftPatch+ `2403.14233/2412.20870`**; **federated coreset `2610.16425`**; **Real-IAD D3 `2504.14221`**; **Multi-Flow `2504.03306`**; **LIBAD `2608.07958`**; `ROBI`.
**VLM/agents:** CAT (VAND2026); **SuperADD `arXiv:2605.14808` (CVPR-W 2026)**; VAND4 `2610.04392`; VAND2025 WSEG/ASEG; ISVL++; **VL4AD `2409.17330`**; **FADE `2409.00556`**; **CLAD**; **H2VLR `2604.14507`**; **EVAD `2611.29551`**; **ADClaw `2611.34591`**; **"Deciding Without Pointing" `2611.21995`**; **AnoVL/PromptAD/IIPAD/APRIL-GAN/AnomalyCLIP**; **zero-shot-on-AD2 `2611.01230/2611.21995`.**
**Conformal/calibration:** `conformal AD 2104.08279`; **`nonconform 2605.13642`**; **online `2505.01783`**; **`CRC-SGAD 2504.02248`**; `ECAD`; **selective classification**; **`CDGP`.**

### 4.2 What's installed + usable now **(verified)**
torch2.11+cu128, torchvision0.26, anomalib2.7.2.dev0, **timm1.0.31**, kornia, opencv-headless, scikit-image, sklearn, scipy, numpy, Pillow, tifffile, lightning, huggingface_hub; **timm weights download (DINOv3-ConvNeXt + DINOv2* downloadable); NO transformers/diffusers/SAM package; NO RAW.** RTX5060 8GB.

### 4.3 Honest measured (round-1 + round-2)
**Round-1 (public Can, my evaluator, public-tuning):** exact repro; **my best ~68.80 six / ~67.75 single**; polarity=both tiny~86; gamma0.5 single-seed +2.1; rest ~neutral/neg; **compact DINOv3 16.1**; **mean ensemble**.
**Round-2 (measured here):** **ms_resnet context 68.78 / fine 55.33 / fusion 67.75**; **compact SubspaceAD 62.09/80.7**; **proper ms_dinov3 (results saved when done)**; **remaining photometric (homomorphic/log-Retinex/specular/clip) results saved**; **`LearnedFusion` + full SubspaceAD + faithful DINOv3 + hybrid NN+PCA = proposed next**.

### 4.4 ML methodology that protects honesty **(research + project)**
scene-disjoint; no test-peeking; **public-tuning flagged**; private eval; protocol-matched scoring-grid (AD2 note); paired bootstrap; **`compare_region_level` sign test**; trivial floors; fixed protocol; pinned weights; `frame-level leakage trap`; **AU-PRO@5%≠30%; SegF1≠PRO;** report tiny + worst + decisions + runtime + FPR; conformal; **no diffusion hallucination check.**

---

## 5. New technologies map (concrete; what to try, what NOT to over-trust)
**TRY (protocol-correct, native-resolution, cheap):** proper DINOv2/DINOv3 multi-layer + my knobs; **LocalSubspaceAD + position-debias + SPARC**; **NN + PCA hybrid mean**; **`LearnedFusion` + synthetic**; **`polarity=both`**; **conformal + region + referral**; **`CDGP`**; **`RoBiS` Swin-cropping + lighting-sim aug**; **`SuperSimpleNet`/`EfficientAD` ensemble member**; **lighting-robust contrastive self-sup**; **`UnReflectAnything` glare + `homomorphic`/flat-field + registration + HDR**; **`nonconform`.**
**TRY CAUTIOUSLY:** **`UnReflectAnything`/`DHAN-SHR`; intrinsic; `CDGP`; `SPARC`; `SPARC`-style few-shot; `MuSc` batched-0-shot; `SAM2` mask-refine; `UniScale`/FLASH synthetic; restoration→AD; diffusion; VLM triage; 3D/multimodal.**
**DON'T over-trust / measured-neg:** **DINOv3-as-drop-in (here); SubspaceAD-compact (here); CLAHE/Retinex/gray-world/white-patch/exposure/gamma1.5 (here+project); `SpatialScorer` subtract (project); output-local-contrast (here); median-ensemble (here); bright-only Can (here); SR/diffusion-for-defects (research caution + project); `MultiScale` fine-added (here); `τ=1.0` subspace (research).**
**Biggest real lever:** **upstream acquisition (RAW/controlled/polarized/multi-light + registration + glare + exposure + flat-field + high-res + no auto-exposure) + downstream proper foundation + calibrated diverse ensemble + conformal/region.** On existing public Can, no large jump; my ~1.3-pt verified tweak + this map.
