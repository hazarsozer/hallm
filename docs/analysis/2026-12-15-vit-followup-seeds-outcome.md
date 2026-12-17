# ViT follow-up seeds (the fired 2026-09-18 trigger): outcome

Spec: `docs/superpowers/specs/2026-12-14-vit-followup-seeds-design.md` (execution only; runs and rule pre-registered
2026-09-16/18). Runs: seeds 1338 and 1339 of `V4-A0`, `V8-A2`, `V8-A1u4` on ImageNet-1k (pass-matched recipe), RTX 4070
SUPER, 2026-12-14 23:05 → 2026-12-15 05:59. Artifacts: `results/runs/V*-s133[89]-in1k.json`.

| top-1 (%) | s1337 | s1338 | s1339 | mean |
|---|---|---|---|---|
| V4-A0 (shallow unshared, same storage) | 39.27 | 38.34 | 39.39 | 39.00 |
| V8-A2 (W+Wᵀ) | 31.33 | 30.92 | 30.41 | 30.89 |
| V8-A1u4 (looped, same storage and compute as A2) | 41.38 | 41.33 | 41.40 | 41.37 |

Paired differences (points, mean ± SE over three seeds):
- V8-A2 − V4-A0: −7.94, −7.42, −8.98 → **−8.11 ± 0.46**. W+Wᵀ is below the same-storage shallow model in every seed:
  **H-C not supported for W+Wᵀ in vision** (sign holds in all three seeds).
- V8-A1u4 − V8-A2: +10.05, +10.42, +10.99 → **+10.48 ± 0.27**: **looping beats W+Wᵀ** at matched storage and compute
  (sign in all three seeds, |mean| > 2 SE).
- V8-A1u4 − V4-A0: +2.11, +2.99, +2.01: looping beats the same-storage shallow model in every seed (H-C supported for
  looping).

**Verdict: the one-seed vision reading of Experiment 9 now stands under its own pre-registered rule, at three seeds**:
the language ordering (looping > unshared same-storage > W+Wᵀ) holds in our ViTs. Scope (unchanged): our short,
pass-matched recipe (~10 epochs, 112 px, crop and flip), not HaLViT's long recipe; it does not rule out that a
HaLViT-length schedule changes the picture. No run trips the overfitting flag (best − final ≤ 0.71 points).
