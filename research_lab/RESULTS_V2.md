# Round-2 results (measured here, honest)

All results below use public MVTec AD 2 **Can** and the project evaluator. The cache replay reproduced the original displayed baseline at **66.71 / 66.62 / 81.64** for one photo and **67.53 / 67.53 / 81.82** for six views (all-light AU-PRO, changed-light AU-PRO, and tiny-region overlap). The tuned dark member from round one reached **68.80%** with six views and **67.75%** across all lights with one photo. The same public split was used for tuning. [Round-one report](REPORT.md)

## 1. Champion + `MultiScaleDetector` (fine stride-4 + context stride-8 + scaling) — `research_lab/champion_ms.py`
**ResNet-18 `MultiScaleDetector`, my knobs + 3bank + six-view, AU-PRO@5% six-view:**
- **context-only 68.78 / 81.82** (~tie my 68.80; vs champion 67.53)
- **fine-only 55.33 / 79.57**
- **scaled fine+context fusion 67.75 / 81.36**
**=> fine branch does NOT add over context-only champion; context + `BranchFusion` is right.** (`MultiScaleDetector` native w/o my post ~46.)

## 2. Compact **SubspaceAD** (arXiv:2602.23013) on my pipeline — `research_lab/subspace_ad.py`
**Tiled native-256 ResNet-18 context → PCA normal subspace τ=0.99 (r=311/384, N=52736) → reconstruction residual → σ2 + my champion post + my evaluator + 6-view, 1 seed.**
**Result all-lights AU-PRO 62.09 / tiny 80.7 / dpct 95.3** (six-view). **Below ~68.8.**
**Honest analysis:** SubspaceAD targets **MVTec-AD whole-image + DINOv2-G + multi-layer + 30× rotation-aug**, not tiny-defect AD2 native-tiling; my per-tile scoring + no DINOv2-G + no multi-layer + no aug + interaction with per-image normalization lose. **PatchCore-NN + my knobs remains best.** Faithful `DINOv2-G + multi-layer + aug + my scorer + LocalSubspaceAD/position-debias + NN+PCA hybrid` untested (recommended).

## 3. Proper **DINOv3 ConvNeXt-Tiny `MultiScaleDetector` + champion** — `research_lab/dinov3_ms.py`
**timm `convnext_tiny.dinov3_lvd1689m`, stage0 stride-4 + stage1/2 stride-8 + scaling + my post + 3bank + my evaluator:**
| variant | six-view | single |
|---|---:|---:|
| context | **12.79 / 18.14** | 11.97 / 18.61 |
| fusion (fine+context) | **36.04 / 62.12** | 32.83 / 60.07 |
(+ my **compact** stride-8-only DINOv3 earlier: **16.38/28.78**; + project DINOv3 native **~16.3**; + released **SuperADD-ViT-H+ 4.91**, **CAT-ViT-L 33.87**.)
**=> DINOv3-ConvNeXt is NOT a drop-in win on tiny MVTec-AD2 Can; `MultiScaleDetector` fine + scaling helps DINOv3 (12.8→36.0) but NOT enough; ResNet-18 context + pixel detail wins.** (Caveat: SubspaceAD reports DINOv3 slightly worse; VAND/`AD-DINOv3` DINOv3-for-anomaly use different protocols/reconstruction; not contradicted, not confirmed on *this* task.)

## 4. **`LearnedFusion`** (`experiments/detail/fusion.py` + `run_detail.py`, synthetic defects, no defect labels) — ran `python -m experiments.detail.run_detail can --synthetic 96 --weights 0.5 0.75`
**Simpler `run_detail` protocol (`PatchDetector` raw + `BranchFusion`, no my post/3bank/6view), single seed, AU-PRO@5% mean/worst/tiny:**
- control_deep_only **39.19/32.64/60.38**
- **learned_combiner 44.88/40.69/67.53** (+5.7; region-level 54/96 p=0.26)
- **hand_dark_w0.5 53.02/50.25/72.44** (+13.8; region-level 73/96 p~3e-7) ← **still best; `w=0.5` re-confirmed**
- hand_both_w0.5 47.69; hand_dark_w0.75 52.05; hand_both_w0.75 46.81; hand_bright_* ~18–25 (neg); trivial ~25.
**combiner coeffs (mine): deep 3.09, dark 2.92, bright 3.49, deep_mean 2.89, grad −0.19, intercept −6.40** (learns +bright, ~0 grad). **`LearnedFusion` beats control but not hand-tuned dark; NOT yet combined with my full champion post.**

## 5. Photometric **round-2** (single seed-42 champion; baseline identity **64.09/64.01/61.91/81.54**)
- **homomorphic 63.60/63.55/62.80/81.31**; **log-Retinex 63.60** (≡ homomorphic out); **specular-suppress (inpaint) 64.11/64.04/62.39/81.62** (~neutral; slight worst↑); **clip-highlights 64.09** (==identity after per-image norm). **No beat.**
- Round-1: `gamma0.5` **66.23 (+2.1 single-seed)**; others ~neutral; `gamma1.5`/`CLAHE` ~neg. **No photometric edit beats my ~68.8 champion.**

## 6. Mean of different heatmap members

Each member averages three reference banks (42, 7, 99), uses a 5 × 5 maximum filter, p99.9 per-image normalization, and a 1.5× float16 round trip. Both dark members use detail weight 0.5. The gradient member also adds a 0.25-weight luminance gradient. The third member uses both dark and bright local contrast, with weights of 0.5 and 0.75 tested separately.

| Blend | One photo, all lights | One photo, changed lights | Six aligned views |
| --- | ---: | ---: | ---: |
| Tuned dark detail | 67.75% | 67.52% | 68.80% |
| Dark detail + gradient members | 68.11% | 67.88% | 69.04% |
| Dark detail + both-polarity members | 67.28% | 67.03% | 68.83% |
| All three members, both-polarity weight 0.5 | 67.99% | 67.75% | 69.30% |
| All three members, both-polarity weight 0.75 | **68.17%** | **67.98%** | **69.36%** |

The original three-member recipe reached **69.30%**. The replay with the two-polarity member at weight 0.75 gained another **0.06 points**, for **1.83 points** over the original three-bank model with six views. The best six-view tiny-region overlap was **81.82%**, and the defect percentile was **97.97**. The public Can split was used to choose the settings. [Replay code](experiments_diverse.py) · [Saved per-light results](results/diverse_ensemble.json)

## 7. Scope and follow-ups

The multiscale DINOv3, compact SubspaceAD, homomorphic, glare, fine-branch, and LearnedFusion results describe the configurations above. The [idea map](IDEAS.md) records follow-up experiments such as faithful subspace matching, calibrated region scoring, and acquisition controls for glare and lighting. A scene-disjoint or private split is needed to confirm the gains.
