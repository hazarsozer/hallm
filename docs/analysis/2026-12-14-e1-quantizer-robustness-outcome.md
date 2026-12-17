# E1 quantizer robustness at 124M: outcome

Spec: `docs/superpowers/specs/2026-12-14-e1-quantizer-robustness-124m-design.md` (a54bfdd), amendment §4a (c3bc795, the
GPT-2 gate; made before any quantized GPT-2 number existed). Code: `hallm.quant` variants, `scripts/run_quant_variants_124m.py`.
Run: RTX 4070 SUPER, 2026-12-14 18:03 → 19:52 (one restart after the GPT-2 gate stop). Artifacts: `results/quant124m-e1/`;
full tables in `runs/overnight/e1.log` (regenerate with the script's reader). Noise bands: twice the single-run SD
(three-seed SE × √3): P2 1.18%, P1 0.69%, int4 fragility F 26.3 points.

> **Status: complete.** All gates pass (ours: fp32 vs stored; reproduction of Exp 16's int4 g128 cells exact; GPT-2:
> bf16-autocast 27.6288 vs 27.63).

## Test perplexity (context 1024)

| tpp | arm | bf16 | int4 g128 sym (Exp 16) | int4 g128 asym | int4 g64 sym | int4 g32 sym | int4 g128 MSE-clip | int4 g128 FFN only | int4 g128 attn only | int4 g128 dim0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 160 | A0 | 19.656 | 23.248 | 21.863 | 22.140 | 21.502 | 24.184 | 21.531 | 20.784 | 24.798 |
| 160 | A2 | 22.798 | 30.353 | 26.855 | 27.453 | 25.903 | 50.394 | 26.294 | 25.421 | 31.048 |
| 640 | A0 | 18.206 | 22.640 | 20.745 | 21.244 | 20.327 | 25.660 | 20.545 | 19.533 | 27.153 |
| 640 | A2 | 20.947 | 33.782 | 27.353 | 28.815 | 26.003 | 58.973 | 26.090 | 25.289 | 72.751 |

int8 under every variant stays within 0.15% of bf16 for both arms. GPT-2 124M (fp32 27.2701): int8 27.2918, int4 g128
sym 31.3616 (+15.0%).

## Verdicts (pre-registered rules)

- **R1, P2 (A0 int4 vs A2 int8 at matched bytes): "sharing wins from 160" WITHDRAWN.** With a better int4 quantizer the
  unshared model wins at 160 under asymmetric g128 (−4.15%), g64 (−2.93%) and g32 (−5.71%); at 640 under g32 (−3.01%),
  with asymmetric g128 inside the band (−1.04%) and g64 marginal (+1.33%). (g32 gives A0 5.9% more bytes than A2's int8.)
  The MSE-clip variant favours sharing (+5.99%, +22.32%) because clipping outliers hurts both arms badly. The Exp 16
  win was an artefact of the weakest quantizer.
- **R2, grouping axis: not the cause.** Grouping A2 along the stored first dimension makes it far worse (int4 loss
  61% → 247% at 640), so A2's extra int4 loss is not a grouping artefact.
- **Fragility under better quantizers:** A2 still loses about twice A0's percentage (g32: 24.1% vs 11.7%; asymmetric:
  30.6% vs 14.0%), but every better-quantizer F (12.5–20.9 points) is inside the honest single-run band of 26.3, so
  "more fragile" holds only under the plain g128 and MSE variants by the rule; the direction is the same everywhere.
- **R3, GPT-2: undecided by the rule.** GPT-2 loses 15.0% under the same g128 RTN, A0 at 640 24.4%. Our quantizer is
  harsh in general (15% on a standard model), and long training makes it harsher still; neither reading wins by the
  pre-set thresholds (⅓ and ⅔).

## What changes

Exp 16's "the one matched-resource comparison W+Wᵀ wins" no longer stands. With any of three standard improvements to
int4 rounding, storing the unshared model in fewer bits beats W+Wᵀ at matched memory at 160 tokens/param, and at 640
under the best one, so **no matched-resource comparison in the project favours W+Wᵀ**. Places that state the Exp 16
win must be corrected (RESULTS conclusions 15, Exp 16; report Summary, Contribution 5, Ch5 §5.6, Ch6 item 4).
