# RTN quantization of the 124M pair: outcome

Spec (pre-registration): `docs/superpowers/specs/2026-12-14-rtn-quantization-124m-design.md` (commit 8e93fc1, before any
quantized evaluation). Code: `hallm.quant` (Exp 13's quantizer, unchanged), `scripts/run_quant_124m.py` (runner and
reader). Run: RTX 4070 SUPER, 2026-12-14 14:12 → 16:44, torch 2.13.0+cu130, fp32 compute. Artifacts:
`results/quant124m/124M-<arm>-s1337-tpp<T>.json`. Tables printed by `uv run --group eval python scripts/run_quant_124m.py --read`.

> **Status: complete.** 12 of 12 checkpoints × 4 conditions = 48 evaluations. The fp32 gate passes in all 12 (largest
> difference from the stored bf16-autocast `test_1024`: 0.08%). Reading rules applied as written.

## One-line summary

**At 124M, 8-bit storage beats sharing at every training length (P1), but at the 4-bit point the answer flips with
training: up to 64 tokens/param the unshared model at int4 wins, from 160 on the W+Wᵀ model at int8 wins (by 7.93% at
640), because round-to-nearest int4 costs the long-trained unshared model 24% perplexity. The shared model is again
far more fragile at int4 (61% vs 24% at 640).**

## 1. Results

Test perplexity (context 1024, fp32 compute) per condition:

| tok/param | A0 fp32 | A0 bf16 | A0 int8 | A0 int4 | A2 fp32 | A2 bf16 | A2 int8 | A2 int4 |
|---|---|---|---|---|---|---|---|---|
| 16 | 29.040 | 29.040 | 29.044 | 30.261 | 37.873 | 37.873 | 37.878 | 40.159 |
| 32 | 24.227 | 24.227 | 24.231 | 25.976 | 29.704 | 29.704 | 29.711 | 32.140 |
| 64 | 21.708 | 21.708 | 21.715 | 24.228 | 25.657 | 25.658 | 25.667 | 29.315 |
| 160 | 19.655 | 19.656 | 19.667 | 23.248 | 22.797 | 22.798 | 22.818 | 30.353 |
| 320 | 18.886 | 18.886 | 18.897 | 23.289 | 21.752 | 21.752 | 21.775 | 32.337 |
| 640 | 18.206 | 18.206 | 18.219 | 22.640 | 20.946 | 20.947 | 20.977 | 33.782 |

Bytes (non-embedding linear weights, scales included): A0 bf16 169.87 / int8 86.26 / int4 43.79 MB; A2 bf16 84.93 /
int8 43.13 / int4 21.90 MB. P1 = A0 int8 vs A2 bf16 (A0 +1.6% bytes), P2 = A0 int4 vs A2 int8 (A0 +1.5%).

## 2. Verdicts (noise bands from Exp 13's 4× seed SE: P1 0.20, P2 0.34, int8 0.012, int4 7.60)

| tok/param | Q1 P1 m (%) | Q1 P2 m (%) | Q2 F int8 (pt) | Q2 F int4 (pt) |
|---|---|---|---|---|
| 16 | −23.31 fewer bits wins | −20.11 fewer bits wins | −0.000 no difference | +1.83 no difference |
| 32 | −18.43 fewer bits wins | −12.57 fewer bits wins | +0.005 no difference | +0.98 no difference |
| 64 | −15.37 fewer bits wins | −5.60 fewer bits wins | +0.005 no difference | +2.65 no difference |
| 160 | −13.73 fewer bits wins | **+1.88 sharing wins** | +0.031 more fragile | +14.87 no difference |
| 320 | −13.13 fewer bits wins | **+6.95 sharing wins** | +0.047 more fragile | +25.34 more fragile |
| **640** | **−13.02 fewer bits wins** | **+7.93 sharing wins** | +0.071 more fragile | **+36.92 more fragile** |

Headline cells (T = 640): **P1 fewer bits wins; P2 sharing wins; int4 sharing more fragile.**

Degradation from bf16 (deg, %): int8 A0 0.01–0.07, A2 0.01–0.14 (both near lossless); int4 A0 4.21 → 24.35, A2 6.04 → 61.28
from 16 to 640 tokens/param.

## 3. Reading

1. **The 16-vs-8-bit comparison (P1) is unchanged from L16**: the unshared model at int8 beats the shared model at bf16
   by 13–23% at every training length. If 8-bit storage is acceptable, sharing never pays.
2. **The 8-vs-4-bit comparison (P2) flips with training.** It is not that W+Wᵀ gets better; it is that int4 RTN gets
   worse for the unshared model as it trains longer (4.2% → 24.4% loss), while int8 stays near lossless for both arms.
   L16 already trended this way (Exp 13 P2: −8.20 → −5.93 → −3.66% from 1× to 4×); 124M carries the trend past zero
   between 64 and 160 tokens per parameter.
3. **Longer-trained models are harder to quantize, and the shared model much more so.** int4 loss grows with training
   for both arms (A0 ×5.8, A2 ×10 from 16 to 640), in line with reports that over-trained models degrade more under
   post-training quantization [Kumar et al., "Scaling Laws for Precision"]. Each stored W+Wᵀ weight is used twice,
   which fits the shared model losing more.
4. **What this means for the thesis claim.** "Quantization beats W+Wᵀ at matched memory" holds for 8-bit storage at
   every size and length we tested. At ~43 MB, a well-trained W+Wᵀ model stored in int8 beats an unshared model stored
   in RTN int4. This is the only cell in the project where W+Wᵀ wins a matched-resource comparison, and it depends on
   the quantizer: calibration-based int4 methods (GPTQ, AWQ) typically lose far less than RTN, which would likely move
   the cell back. That test was not run.

## 4. Limits

One seed (noise bands borrowed from L16). One quantizer (RTN, weight-only, no calibration). The P2 flip is measured,
but whether it survives a better int4 quantizer is open.
