# RTN quantization of the 124M pair — sharing vs fewer bits at the largest size

> **Status: pre-registration (Hazar's go 2026-12-14).** Written and committed before any quantized evaluation of a
> 124M checkpoint. Extends Experiment 13 (spec `2026-12-02-rtn-quantization-design.md`, Alper; asked for by
> Prof. Töreyin) from L16 to the 124M pair of Experiment 14. Same quantizer, same conditions, same questions;
> only the models, the context length and the noise rule (one seed here) differ. No training, no UHeM.

## 1. Question

Does Experiment 13's answer hold at 124M and across 16 → 640 tokens/param?
- **Q1, matched memory:** at the same bytes, is A0 with fewer bits or A2 with more bits better?
- **Q2, fragility:** does A2 lose more perplexity from quantization than A0?

## 2. Models

The 12 checkpoints `124M-<arm>-s1337/final_tpp<T>.pt` (hf.co/hallm-thesis/hallm-124m), arm ∈ {A0, A2},
T ∈ {16, 32, 64, 160, 320, 640}. GPT-2-small shape (12 × 768, FFN 3072, context 1024, tied embeddings, no bias).

## 3. Memory accounting

Quantized: every 2-D parameter in `blocks.*` (`hallm.quant.quantized_param_names`), as in Exp 13. Embeddings,
position embeddings and LayerNorm gains stay fp32 in every condition (identical in size for both arms).

| | linear weights | bf16 | int8 g128 | int4 g128 |
|---|---|---|---|---|
| A0 | 84,934,656 | 169.87 MB | **86.26 MB** | **43.79 MB** |
| A2 | 42,467,328 | **84.93 MB** | **43.13 MB** | 21.90 MB |

P1 = A0@int8 vs A2@bf16 (A0 +1.6% bytes); P2 = A0@int4 vs A2@int8 (A0 +1.5% bytes).

## 4. Quantizer and evaluation (fixed)

- Quantizer: `hallm.quant.rtn_fake_quant` / `apply_condition` unchanged (symmetric RTN, groups of 128 along the
  stored last dim, fp16 scales; A2's shared tensor quantized once and used as W and Wᵀ). 768 and 3072 are multiples
  of 128.
- Conditions per checkpoint: fp32, bf16, int8, int4, each on a freshly loaded model.
- Evaluation: test perplexity on `data/fineweb/test.bin`, the same non-overlapping windows as Exp 14's `test_1024`
  (`hallm.big.trainer.eval_ppl` window logic, context 1024, batch 4), but **fp32 compute, no autocast** (as Exp 13;
  bf16 compute would blur int8-sized effects). RTX 4070 SUPER.
- **Gate:** the fp32 condition must reproduce the stored `test_1024` ppl within **0.5%** relative (the stored
  numbers were computed with bf16 autocast on A100s, so a slightly wider band than Exp 13's 0.1%). A miss stops the
  run for that checkpoint; the gate is not loosened.

## 5. Reading rules

One seed, so no seed SE of its own. Noise band = the seed SE of the same quantity in Exp 13 at its longest budget
(4×), as Exp 14 borrowed its ε from L16:
SE_P1 = 0.20, SE_P2 = 0.34 (Q1, % ppl); SE_int8 = 0.012, SE_int4 = 7.60 (Q2, points).

- **Q1** per T: m = 100·(ppl[A0 quantized] − ppl[A2 side]) / ppl[A2 side]. *Fewer bits wins* if m < −2·SE;
  *sharing wins* if m > +2·SE; else *inconclusive*.
- **Q2** per T and bit width: deg = 100·(ppl[q] − ppl[bf16]) / ppl[bf16]; F = deg(A2) − deg(A0). *Sharing more
  fragile* if F > 2·SE; *more robust* if F < −2·SE; else *no difference shown*.
- **Headline cells:** T = 640 for P1, P2 and Q2-int4. The other T are reported with equal prominence.

## 6. Reported alongside (descriptive)

deg per arm and bit width at every T (does fragility grow with training, as in Exp 13: A0 5.7 → 8.1%, A2 13.8 →
33.6% at int4?); the fp32/bf16 condition difference.

## 7. Limits

One seed; one quantizer (RTN, no calibration); weight-only. GPTQ/AWQ may narrow int4 losses for both arms.
