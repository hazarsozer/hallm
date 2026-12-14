# E1 — Quantizer robustness at 124M: is the one W+Wᵀ win a property of the quantizer?

> **Status: pre-registration, 2026-12-14.** Written before any GPU evaluation of the variants below. Settles
> `docs/thesis/review/EXPERIMENTS.md` E1 (review clusters 4 and 11; Q015, Q010, Q098, Q115, Q062, Q071, Q025).
> Extends Exp 16 (`2026-12-14-rtn-quantization-124m-design.md`) with quantizer variants; same checkpoints, same
> windows, same evaluation code. No training, no UHeM.
>
> **Disclosure.** Before this rule was written, a CPU dry-run of the pipeline evaluated a subset of the
> conditions on **one** 1,024-token test window (`--dry-run --windows 1`) to check that the code runs. Those
> numbers are not evidence, are not stored in `results/`, and the thresholds below were fixed from the review's
> questions and Exp 13's noise, not from them.

## 1. Questions

- **R1 (cluster 4).** Exp 16's one W+Wᵀ win — P2 = A0@int4 vs A2@int8, "sharing wins" at T = 160, 320, 640
  (+1.88, +6.95, +7.93%) — was measured under plain symmetric absmax RTN g128. Does it survive better
  calibration-free int4 quantizers?
- **R2 (cluster 11).** A2's shared matrix is grouped along its stored last dim; for the Wᵀ role (FFN down,
  values, output projection) the groups then run along the output axis. Is A2's int4 fragility (deg 61.3% vs A0's
  24.4% at T = 640) an artefact of that group axis?
- **R3.** Is our RTN weak on a GPT-2-small-shaped model in general (A0@640 loses 24% at int4, where weight-only
  g128 int4 usually costs a few percent)?

## 2. Models

`124M-A0-s1337` and `124M-A2-s1337`, `final_tpp160.pt` and `final_tpp640.pt` (hf.co/hallm-thesis/hallm-124m, local
cache). GPT-2 124M, `openai-community/gpt2` (local cache), for R3 only. Weight statistics (§6) use all six T.

## 3. Quantizer variants (code: `src/hallm/quant.py`, next to the unchanged `rtn_fake_quant`)

Quantized set as Exp 16: every 2-D parameter in `blocks.*`; embeddings, positions and LN gains stay fp32. A2's
shared tensor is one parameter, quantized once, used as W and Wᵀ. All variants are weight-only and calibration-free.

| name | what | stored bits / weight | A0@int4 vs A2@int8 bytes |
|---|---|---|---|
| `int*-sym-g128` | Exp 16's quantizer (reproduced as a check) | b + 16/128 | 43.79 vs 43.13 MB (+1.5%) |
| `int*-asym-g128` | asymmetric RTN, fp16 scale + b-bit integer zero-point per group | b + (16+b)/128 | 44.13 vs 43.46 MB (+1.5%) |
| `int*-sym-g64` | symmetric RTN, groups of 64 | b + 16/64 | 45.12 vs 43.79 MB (+3.0%) |
| `int*-sym-g32` | symmetric RTN, groups of 32 | b + 16/32 | 47.78 vs 45.12 MB (+5.9%) |
| `int*-mse-g128` | symmetric RTN g128, per-group clip ratio α ∈ {1.00, 0.99, …, 0.50} minimising ‖w − ŵ‖² | b + 16/128 | 43.79 vs 43.13 MB (+1.5%) |
| `int4-sym-g128-dim0` | Exp 16's quantizer with groups along the stored **first** dim (both arms; for A2 the Wᵀ role's reduction axis) | 4 + 16/128 | — |
| `int4-sym-g128-ffn` / `-attn` | Exp 16's quantizer on FFN matrices only / attention matrices only, rest fp32 | — | — |

Every byte difference favours A0 (it gets more bytes), so a variant that keeps "sharing wins" does so against a
slightly richer A0.

GPT-2: Conv1D stores (in, out) and computes x·W, the transpose of `nn.Linear`. Its four block matrices
(`c_attn`, `attn.c_proj`, `c_fc`, `mlp.c_proj`; 84,934,656 weights, as A0) are quantized with groups along the
stored first dim, i.e. along the input (reduction) axis, matching our models. Embeddings stay fp32.

## 4. Evaluation (fixed)

`scripts/run_quant_variants_124m.py`, which imports `ppl_fp32` from `scripts/run_quant_124m.py`: test perplexity
on `data/fineweb/test.bin` (Exp 14's `test_1024` windows), context 1024, batch 4, fp32 compute, no autocast, RTX
4070 SUPER. Each condition on a freshly loaded model. Conditions per checkpoint (both arms): fp32, bf16, int4-sym-g128,
int8/int4 × {asym-g128, sym-g64, sym-g32, mse-g128}, int4-sym-g128-{ffn, attn, dim0} (14). GPT-2: fp32, bf16,
int8, int4 (sym g128, input axis).

**Gates (stop on failure, not loosened):** fp32 within 0.5% of the stored `test_1024` ppl (Exp 16's gate); our
`int4-sym-g128` within 0.1% of Exp 16's stored int4 number (same code path, same windows); GPT-2 fp32 within 0.5%
of 27.63 (`docs/analysis/2026-11-23-124m-long-training-outcome.md` §1, bf16 on the 4070).

## 5. Reading rules (written before any number exists)

**Noise band.** One seed. Exp 16 borrowed Exp 13's three-seed SE of the *mean*; a single run's noise is the per-seed
SD = SE·√3, and the review (cluster 12) showed the SE understates it by √3. Band = 2·SD:
P2: 2·0.34·√3 = **1.18%**; P1: 2·0.20·√3 = 0.69%; F int4: 2·7.60·√3 = **26.3 points**; F int8: 0.042 points.
This band answers "would another seed plausibly flip the sign"; quantizer-vs-quantizer differences on one checkpoint
are deterministic and are read as effect sizes (R2).

**R1 — the P2 cell.** For each of the four better quantizers q ∈ {asym-g128, sym-g64, sym-g32, mse-g128}, per T:
P2_q = 100·(ppl[A0, int4_q] − ppl[A2, int8_q]) / ppl[A2, int8_q] (A2's side uses the same quantizer family at 8 bits).
- **Stands** at T iff P2_q > +1.18 for **every** q.
- **Withdrawn — fewer bits wins** at T if any q gives P2_q < −1.18.
- Otherwise **withdrawn as a method claim** at T (inconclusive under some q): kept only as "under absmax RTN".
- **"P2: sharing wins from 160 tok/param" is kept** (with its conditions: RTN family, weight-only, one seed,
  ≥ 160 tok/param) **iff it stands at both T = 160 and T = 640.** Otherwise it is withdrawn from the Summary,
  Contribution 5 and Ch6 item 4 (FIXES F04), and the report says which quantizer took it back.
- Taking the best of four quantizers favours A0; that is the question being asked (can a better quantizer take the
  win back), not a bias to correct.

**R2 — the group axis (T = 640 headline; 160 reported alongside).** deg = 100·(ppl[q] − ppl[bf16]) / ppl[bf16];
F = deg(A2) − deg(A0, int4-sym-g128).
- **Grouping artefact** iff deg(A2, int4-sym-g128-dim0) ≤ ½·deg(A2, int4-sym-g128) **and** F under dim0 ≤ 26.3
  while F under the standard grouping > 26.3. The fragility verdict is then restated as a grouping artefact.
- **Partly grouping** iff deg(A2, dim0) ≤ ¾·deg(A2, standard) without meeting the above: the verdict stands with
  the confound stated next to it.
- Otherwise **not the group axis**: the verdict stands; the confound is reported as tested.
- `dim0` hurts A2's W role while helping its Wᵀ role (one stored tensor cannot be grouped for both); A0's `dim0`
  (every matrix grouped against its reduction axis) is the control for how much a wrong axis costs by itself.
  The FFN-only / attention-only rows say which sublayer carries A2's loss (descriptive). F under each better
  quantizer is reported with the 26.3 band ("A2 more fragile under q" if F > 26.3).

**R3 — GPT-2.** deg_GPT2 = int4 degradation of GPT-2 under the same RTN, against deg(A0@640, int4-sym-g128):
- deg_GPT2 ≤ ⅓·deg(A0@640): **quantizer not weak per se** on this architecture; A0@640's loss is a property of our
  trained weights. Together with R1 "stands", the cell is kept with its conditions.
- deg_GPT2 ≥ ⅔·deg(A0@640): **the quantizer is weak on this architecture**; the 24% is reported as mostly the
  quantizer's, whatever R1 says.
- In between: undecided.
GPT-2's token budget is not published, so R3 separates "weak quantizer" from "fragile weights", not long training
from anything else.

## 6. Reported alongside (descriptive, CPU)

Per matrix, both arms, all six T: per-group max|w|/RMS along the last and the first dim (mean, p99, max over groups)
and excess kurtosis (`--stats`, `results/quant124m-e1/weight-stats.json`). If outliers grow with T in the way the
int4 losses do, that is reported as consistent with outlier growth under absmax scaling, not as a measured cause.

## 7. Cost and outputs

56 evaluations of our checkpoints + 4 of GPT-2 at ≈100 s each (Exp 16 measured 97–103 s) ≈ **1.7 GPU-hours**;
statistics a few CPU-minutes. Outputs: `results/quant124m-e1/124M-<arm>-s1337-tpp<T>.json` (written per condition;
resumable), `gpt2.json`, `weight-stats.json`; `--read` prints the tables and the verdicts above.

## 8. Limits

One seed; calibration-free weight-only quantizers only (no GPTQ/AWQ/QAT; GPTQ needs calibration data and is
UHeM-or-later); MSE clipping minimises weight error, not output error, and may lose to plain RTN in perplexity;
smaller groups buy accuracy with bytes (A0 +3.0% / +5.9% at g64 / g32); GPT-2 differs in data, recipe, biases and
activation (tanh GELU).

## 4a. Amendment (2026-12-14 19:50, before any quantized GPT-2 number existed)

The GPT-2 gate stopped the run: fp32 gave 27.2701 against the stored 27.63. The stored value was measured with bf16
autocast (wait note 2026-11-20 12:00, "4070, bf16 autocast"), so an fp32 measurement was never expected to match it
within 0.5%; the gate compared unlike quantities. Amended gate, same purpose (right model, data and windows): GPT-2
is re-measured with bf16 autocast exactly as on 2026-11-20 (`hallm.big.trainer.eval_ppl`, batch 4) and must match
27.63 within 0.5%. If it passes, the fp32 value (27.2701) is GPT-2's reference for every quantized condition, as for
our models. The 0.5% tolerance is unchanged. No other rule changes; no quantized GPT-2 condition had been evaluated.
