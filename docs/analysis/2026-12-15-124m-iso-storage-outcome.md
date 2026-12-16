# 124M iso-storage baseline (dense 6 layers vs W+Wᵀ 12 layers): outcome

Spec: `docs/superpowers/specs/2026-12-14-124m-iso-storage-design.md` (5670023). Run `124M-L6-A0-s1337`: UHeM `htdmta`,
a100x4q, job 594925 (crashed at step ~1,430 on a data stall: the shard writer's per-document writes crawled on the
cluster filesystem; fixed in 639fcf4, bytes identical) and job 595010 (resumed exactly from step 1,000; 2026-12-15
11:58 → ~21:40, COMPLETED). Same data windows, order and branch steps as the 124M pair (token counts asserted equal).
Artifacts: hf.co/hallm-thesis/hallm-124m `124M-L6-A0-s1337/` (results, finals, branch bases, metrics).

## Results (test perplexity, context 1024)

| tokens/param | A0, 12 layers (2× storage) | **L6, 6 layers (same storage as A2)** | A2, W+Wᵀ 12 layers | h = A2 vs L6 |
|---|---|---|---|---|
| 16 | 29.046 | 33.236 | 37.881 | **+13.98%** |
| 32 | 24.234 | 27.994 | 29.713 | **+6.14%** |
| 64 | 21.718 | 25.285 | 25.669 | **+1.52%** |
| 160 | 19.668 | 23.073 | 22.814 | **−1.12%** |

Context 512: +13.75 / +6.01 / +1.47 / −1.12%. Validation (1024): +13.51 / +5.88 / +1.36 / −1.22%.

## Verdicts (pre-registered: band ±1.2 points; headline T = 160)

- T = 16, 32, 64: **dense smaller model better** (h > +1.2; at 64 only just, +1.52).
- **T = 160 (headline): no difference shown** (h = −1.12, inside ±1.2; W+Wᵀ nominally ahead).
- Trend (descriptive): h falls at every point, 13.98 → 6.14 → 1.52 → −1.12; LS slope on log2 T negative.

## Reading

At equal stored weights, W+Wᵀ starts far behind the plain half-depth model but catches up with training, and by 160
tokens per parameter the two are level within single-run noise, W+Wᵀ nominally 1.1% better. W+Wᵀ spends twice the
compute per token to get there. The half-depth model's gap to the full model stays flat (14.4% → 17.3%), so the
movement is W+Wᵀ improving faster, not the dense model stalling. This revises the small-scale reading (at L8, halving
depth cost 12.0% against W+Wᵀ's 14.4%): at 124M and enough training, W+Wᵀ is at least as good a way to halve stored
weights as halving depth, at double the compute. It is still far from the full model (A2 16.0% behind A0 at 160), and
both are beaten at matched bytes by 8-bit quantization of the full model (Exp 16–17). Whether W+Wᵀ pulls clearly ahead
beyond 160 is untested (L6 stops at 160; A2 alone continues to 640).

## Limits

One seed per arm; recipe tuned for the 12-layer unshared model; stops at 160 tokens/param.

## Extension to T = 320 (prereg §6, ab3f9f8; decided after the 160 result)

Job 595642, 2026-12-15 22:00 → 2026-12-16 04:31 (COMPLETED), resumed from main step 30,356; branch end 75,890 = the
pair's 320 step and token count (asserted equal).

| tokens/param | A0 | L6 | A2 | h = A2 vs L6 |
|---|---|---|---|---|
| 160 | 19.668 | 23.073 | 22.814 | −1.12% |
| **320** | 18.897 | 22.236 | 21.769 | **−2.10%** |

Context 512: −2.11%; validation: −2.09%.

**Verdict at T = 320: W+Wᵀ better** (h = −2.10 < −1.2). Prediction written before the run: ≈ −1.8%. L6 improved −3.63%
from 160 to 320, slightly less than A0 (−3.92%) and A2 (−4.58%); its gap to A0 keeps widening (17.31% → 17.67%).

**Reading, scoped:** at the GPT-2-small width, with enough training (≥ 320 tokens per parameter here), a W+Wᵀ model
beats an unshared model with the same stored weights (half the depth), by 2.1%, at twice its compute per token. One
seed per arm; the extension to 320 was chosen after seeing 160; the margin is just outside the single-run band.
