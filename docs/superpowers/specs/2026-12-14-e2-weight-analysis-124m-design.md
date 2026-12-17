# E2 — What the tie constrains, measured inside the 124M weights

> **Status: pre-registration, 2026-12-14.** Written before any GPU run of the analysis. Settles
> `docs/thesis/review/EXPERIMENTS.md` E2 (review cluster 9; Q021, Q141, Q005, Q018). Evaluation only, descriptive:
> no verdict changes a headline. It gives the derivation in FIXES F09 a measured companion.
>
> **Disclosure.** A CPU dry-run on one test window and 4 positions per layer was run to check the code before this
> was written; its numbers are not evidence and are not stored in `results/`.

## 1. Question

A tied FFN y = Wᵀ GELU(W u) = ∇_u Σᵢ G(wᵢᵀu) (G′ = GELU) is a gradient field: its Jacobian J = Wᵀ D(u) W is
symmetric, and its eigenvalues can be negative only through neurons with GELU′ < 0 (pre-activation below ≈ −0.75).
An untied FFN W₂ GELU(W₁u) has no such constraint. **How much of the unconstrained part do trained untied FFNs use,
and what does the tied FFN look like instead?**

## 2. Models and inputs

- `124M-A0-s1337` and `124M-A2-s1337` at `final_tpp640.pt` (headline) and `final_tpp16.pt` (comparison).
- Random-initialisation calibration: both arms built from the same `model_cfg`, `torch.manual_seed(0)`, N(0, 0.02).
- Inputs: the first 8 windows of Exp 14's `test_1024` split (`data/fineweb/test.bin`, 8 × 1024 tokens); per layer the
  FFN's real input u = LN2(x); the same 256 positions (seed 0) for every layer and model.

## 3. Measures (`src/hallm/weight_analysis.py`, `scripts/weight_analysis_124m.py`; float64)

1. **Spectra.** Singular values of every 2-D block matrix (A0: W_Q, W_K, W_V, W_O, W₁, W₂; A2: W_q, W_kv, W), with
   the entropy effective rank exp(−Σ pᵢ log pᵢ), pᵢ = σᵢ/Σσ (as a fraction of min(shape)), and the stable rank.
2. **Distance from symmetric.** Per position, antisymmetric share ‖½(J − Jᵀ)‖²_F / ‖J‖²_F (as `hallm.symmetry`) and
   its square root, the relative Frobenius distance from the symmetric matrices.
3. **Negative curvature.** Eigenvalues of the symmetric part S = ½(J + Jᵀ) (for A2, S = J = WᵀDW): fraction negative
   and their share of Σ|λ|; plus the fraction of neurons with GELU′ < 0.
4. **Check (a test, not a finding):** A2's antisymmetric share must be ≤ 1e-20 at every position of every layer; the
   script stops otherwise. Covered on a small model by `tests/test_weight_analysis.py`.

## 4. What would count as support for the gradient-field account (written before any number exists)

The account: W+Wᵀ costs perplexity partly because the tie forbids the non-symmetric part of the FFN's Jacobian,
which an untied FFN uses.
- **Support:** at T = 640, A0's mean antisymmetric share is far from 0 — **≥ 0.25** (half the random-init value of
  ≈ 0.5) — in most layers (≥ 9 of 12). Then trained untied FFNs use the part the tie removes. The T = 16 value
  is reported beside it without a threshold.
- **Against:** A0's share at T = 640 is **≤ 0.05** in most layers: trained untied FFNs are themselves nearly
  symmetric, so the tie removes little that training would use, and the cost must come from elsewhere.
- Between: reported as partial; no claim either way.
- **Descriptive, no threshold:** A2's negative-eigenvalue fraction (how far the tied FFN is from a monotone,
  convex-potential map) and its change from random init and T = 16 to T = 640; the effective ranks of A2's W
  against A0's W₁ and W₂ (does serving two roles push W's spectrum flatter or more peaked?).
- The L8 measurements (rotation share 0.449–0.477 in `results/analysis/ffn-symmetry.json`) are the pilot-scale
  reference; this is the first 124M measurement.

## 5. Cost and outputs

Six models × 12 layers × 256 positions of 768 × 768 float64 Jacobians and eigendecompositions, plus SVDs:
≈ **0.3 GPU-hour** (estimate). Output `results/analysis/weight-analysis-124m.json` (meta + per model: per-matrix
spectra, per-layer FFN measures), written after each model; `--read` prints the summary table.

## 6. Limits

Descriptive; one seed; 256 positions from 8 windows; Jacobians in the u = LN2(x) basis only (the x̂ basis of
spec 2026-09-15 §5 is not repeated); attention ties have no comparable Jacobian argument and are measured only
through their spectra; correlation with the perplexity cost is not tested.
