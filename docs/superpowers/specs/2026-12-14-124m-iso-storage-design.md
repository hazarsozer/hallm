# 124M iso-storage baseline: a dense 6-layer model against the W+Wᵀ 12-layer model

> **Status: pre-registration (Hazar's go 2026-12-14).** Written and committed before any run. Answers the top-ranked
> question of the persona review (docs/thesis/review/QUESTION-BANK.md, cluster 1): Experiment 14 compares W+Wᵀ only
> with the unshared model that stores twice the weights; the project's own question since 2026-09-14 is fixed
> storage. Nothing here changes an earlier rule or result.

## 1. Question

At the GPT-2-small width and the same stored weights, is W+Wᵀ at depth 12 better or worse than an unshared model at
depth 6, across training length? (At L8 vs L4 the dense smaller model won: halving depth cost 12.0% against W+Wᵀ's
14.4%, QUESTION-BANK cluster 8.)

## 2. Run

**124M-L6-A0-s1337**: arm A0 (unshared), 6 layers, otherwise the 124M shape (width 768, 12 heads, FFN 3072, context
1024, tied embeddings, no bias): 81,861,120 parameters against 124M-A2's 81,870,336 (non-embedding 42,477,312 vs
42,486,528; the 9,216 difference is A2's six extra LayerNorm pairs). Same stored weights to 0.01%.

- Same recipe, data and order as Experiment 14: GPT-3 Small optimiser settings, WSD with cooldown branches, seed 1337,
  the same FineWeb-Edu sample-100BT stream (`configs/big/groups-100bt.json`, sha-pinned registry), 524,288 tokens per
  step. The loader takes windows `[step·512, step·512 + 512)` regardless of the GPU split, so the run sees exactly the
  pair's windows in the same order. 4 GPUs × micro-batch 32 × grad-accum 4 (the pair used 2 × 32 × 8 per arm).
- **Measuring points: T = 16, 32, 64, 160**, counted on the pair's A0 parameter count (`--n-params-ref 124337664`), so
  each branch ends at exactly the same step and token count as the pair's: 3,794 / 7,589 / 15,178 / 37,945 steps.
  320 and 640 are left out for compute (possible extension on the same branch bases).
- UHeM `htdmta`, one a100x4q node, est. ~5 node-hours (~1,300 CPU-hours). Hub: `hallm-thesis/hallm-124m/124M-L6-A0-s1337/`.
- A ~20-minute smoke run (T = 0.3, `_smoke-L6`) first.

## 3. Reading rule

Metric: test perplexity, context 1024 (`test_1024`), as Experiment 14. Iso-storage cost of sharing at point T:

    h(T) = 100 · (ppl[124M-A2, T] − ppl[124M-L6-A0, T]) / ppl[124M-L6-A0, T]   (percent; positive = W+Wᵀ worse)

Noise band (one seed per arm, corrected per the review's statistics finding): the single-run SD of the cost implied by
L16's three seeds at 4× (SE 0.24 · √3 = 0.42), for a difference of two single runs × √2 = 0.59; band = 2 × 0.59 =
**1.2 points**.

- **Dense smaller model better:** h(T) > +1.2. **W+Wᵀ better:** h(T) < −1.2. **No difference shown:** otherwise.
- Verdict per T; **headline T = 160**. Also reported: the trend of h over T (sign of the LS slope on log2 T,
  descriptive).

## 4. Reported alongside (descriptive)

Compute per token (L6 ≈ half of A2); the same zero-shot suite (Exp 15) and RTN quantization (Exp 16) on the four
checkpoints if time allows; the existing pair's A0 for reference.

## 5. Limits

One seed; recipe tuned for the 12-layer unshared model; stops at 160 tokens per parameter, below the pair's plateau
region (320–640).

## 6. Extension to T = 320 (amendment 2026-12-15 ~22:00, before any T = 320 number exists)

**Decided after seeing the T = 16–160 results** (h = +13.98, +6.14, +1.52, −1.12; headline "no difference shown"), on
Hazar's go, because h fell at every point and T = 160 landed just inside the band. The report must state that the
extension was chosen after the 160 result.

- Run: the same `124M-L6-A0-s1337`, resumed from its main checkpoint at step 30,356 with measuring points
  16, 32, 64, 160, **320** (branch 60,712 → end 75,890, the pair's exact 320 step and token count). Nothing about the
  earlier points changes.
- Rule: unchanged (h as §3, band ±1.2). Verdict at T = 320 reported on its own; the T = 160 headline stays as read.
- **Prediction (written before the run):** h(320) ≈ −2% (W+Wᵀ better, just outside the band). Basis: A2 improves
  22.81 → 21.77 (−4.57%) from 160 to 320; if L6 improves no more than A0 did over the same step (−3.90%), L6 ≈ 22.17
  and h ≈ −1.8%. A smaller L6 gain (saturation) makes h more negative; a larger one (L6 ≥ A2's −4.6%) keeps it in the band.
- Cost: ~45.5k steps, ~7–8 h on one a100x4q node, ~2,000 CPU-hours.
