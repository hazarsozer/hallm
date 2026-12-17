# E2 weight analysis of the 124M pair: outcome

Spec: `docs/superpowers/specs/2026-12-14-e2-weight-analysis-124m-design.md` (a54bfdd). Code: `src/hallm/weight_analysis.py`,
`scripts/weight_analysis_124m.py`. Run: RTX 4070 SUPER, 2026-12-14 19:52 → 19:59. Artifact:
`results/analysis/weight-analysis-124m.json` (per-layer values); summary table in `runs/overnight/e2.log`.

> **Status: complete.** A2's FFN Jacobians are symmetric to machine precision (antisymmetric share ≤ 2.3e-32), as the
> tie requires; the script's exactness check passed.

## The question

The tied FFN, Wᵀ·GELU(Wz), has a symmetric Jacobian Wᵀ·diag(GELU′)·W: it can only represent gradient fields. Do trained
*untied* FFNs use the antisymmetric part that the tie forbids?

## Result (FFN Jacobian on real test tokens; antisymmetric share: 0 = symmetric, ≈ 0.5 = random)

| model | antisymmetric share, mean over 12 layers | per-layer range | layers ≥ 0.25 |
|---|---|---|---|
| A0, random init | 0.500 | — | — |
| A0, 16 tokens/param | 0.471 | 0.454–0.494 | 12 / 12 |
| A0, 640 tokens/param | **0.378** | 0.288–0.492 | **12 / 12** |
| A2 (any T) | ≤ 2.3e-32 | — | 0 |

**Pre-registered reading: support.** At 640 tokens/param A0's antisymmetric share is ≥ 0.25 in all 12 layers. Trained
untied FFNs keep a large antisymmetric component (it shrinks with training, most in the middle layers, 0.29–0.34, but
stays far from 0), which W+Wᵀ cannot represent. This is a measured, mechanism-level account of what the tie removes;
it does not by itself show how much perplexity that component is worth.

Descriptive: effective rank per dimension of the attention and FFN matrices is similar between the arms (W_Q 0.70 vs
0.72, FFN 0.93 vs 0.94 at 640), so the tie does not show up as a rank collapse; the negative-eigenvalue fraction of the
symmetric part is ~0.6 in both at 640.
