# RTN quantization of the L16 FineWeb models: outcome

Spec (pre-registration): `docs/superpowers/specs/2026-12-02-rtn-quantization-design.md`, merged as PR #25
before any quantized evaluation. Code: `src/hallm/quant.py`, `scripts/run_quant.py`,
`scripts/read_quant.py`, merged as PR #26. Run: the local RTX 3070 Ti Laptop GPU, 2026-12-03,
02:28 → 05:22 (2 h 54 min), commit 2a8517e, torch 2.13.0+cu130. Artifacts: `results/quant/<run-id>.json`,
one per checkpoint. The tables below are printed by `uv run python scripts/read_quant.py`.

> **Status: complete.** 18 of 18 checkpoints × 4 conditions = 72 evaluations. The fp32 gate passes in
> all 18: the laptop reproduces every stored `test_ppl` exactly (0.0000% difference). Test-split sha256
> matches in all 18. Reading rules applied as written: **Q1, fewer bits wins** in all 6 cells; **Q2,
> sharing is more fragile** in 5 of 6 cells, no difference shown in 1.

## One-line summary

**At the same weight memory, an unshared model with fewer bits beats a W+Wᵀ model with more bits, in
every budget and both pairs (by 10.8% at 16-vs-8 bit and 3.7% at 8-vs-4 bit, 4× budget). The shared
model is also more fragile: at int4 it loses 34% perplexity (4×) against 8% for the unshared one. At int8
both lose under 0.06%, and the gap between them is negligible in size.**

## 1. Q1: matched memory (spec §6)

m = 100 · (ppl[A0 quantized] − ppl[A2 reference side]) / ppl[A2 reference side], in percent. Negative
means the unshared, lower-precision model has the lower perplexity. **In both pairs A0 has 1.6% more
bytes** (51.12 vs 50.33 MB and 25.95 vs 25.56 MB, spec §4).

| pair | budget | A0 vs A2 | s1337 | s1338 | s1339 | mean ± SE | verdict |
|---|---|---|---|---|---|---|---|
| P1 | 1× | A0@int8 vs A2@bf16 | −13.07 | −12.89 | −13.44 | −13.13 ± 0.16 | Fewer bits wins |
| P1 | 2× | A0@int8 vs A2@bf16 | −11.07 | −11.48 | −12.07 | −11.54 ± 0.29 | Fewer bits wins |
| **P1** | **4×** | A0@int8 vs A2@bf16 | −10.45 | −11.13 | −10.90 | **−10.83 ± 0.20** | **Fewer bits wins** |
| P2 | 1× | A0@int4 vs A2@int8 | −8.21 | −7.72 | −8.68 | −8.20 ± 0.28 | Fewer bits wins |
| P2 | 2× | A0@int4 vs A2@int8 | −5.46 | −5.86 | −6.47 | −5.93 ± 0.29 | Fewer bits wins |
| **P2** | **4×** | A0@int4 vs A2@int8 | −3.61 | −4.28 | −3.10 | **−3.66 ± 0.34** | **Fewer bits wins** |

Bold rows are the pre-registered headline cells (4× budget). Every seed is negative in every cell, and
the smallest |mean| / SE is 10.8 (P2 4×). The 1.6% byte difference cannot plausibly account for gaps of
3.7–13.1%.

## 2. Q2: fragility (spec §6)

deg = 100 · (ppl[q] − ppl[bf16]) / ppl[bf16], and F = deg(A2) − deg(A0), in percentage points. Positive
means the shared model loses more.

| bits | budget | s1337 | s1338 | s1339 | mean ± SE | verdict |
|---|---|---|---|---|---|---|
| int8 | 1× | +0.036 | +0.018 | +0.020 | +0.025 ± 0.006 | Sharing is more fragile |
| int8 | 2× | +0.002 | +0.058 | +0.009 | +0.023 ± 0.017 | No difference shown |
| int8 | 4× | +0.025 | +0.056 | +0.016 | +0.032 ± 0.012 | Sharing is more fragile |
| int4 | 1× | +7.846 | +8.940 | +7.486 | +8.091 ± 0.437 | Sharing is more fragile |
| int4 | 2× | +8.992 | +17.251 | +10.219 | +12.154 ± 2.573 | Sharing is more fragile |
| **int4** | **4×** | +39.934 | +22.201 | +14.238 | **+25.457 ± 7.595** | **Sharing is more fragile** |

**Read the int8 rows by size, not only by label.** The rule fires at 1× and 4× because all three seeds
are positive and the seed spread is tiny. But the effect is about 0.03 percentage points: A2 loses
0.04–0.05% at int8 and A0 0.01–0.02%. In practice, int8 RTN is close to lossless for both arms. The int4
rows are the substantive result: the shared model loses 2.4× (1×) to 4.1× (4×) as much as the unshared
one.

## 3. Descriptive (spec §7, not part of the rules)

**Degradation vs bf16, mean ± SE over seeds (%):**

| arm | budget | int8 | int4 | bf16 vs fp32 |
|---|---|---|---|---|
| A0 | 1× | +0.014 ± 0.002 | +5.729 ± 0.132 | +0.0002 ± 0.0010 |
| A0 | 2× | +0.017 ± 0.001 | +6.400 ± 0.027 | −0.0000 ± 0.0001 |
| A0 | 4× | +0.021 ± 0.005 | +8.114 ± 0.353 | +0.0003 ± 0.0008 |
| A2 | 1× | +0.039 ± 0.005 | +13.820 ± 0.569 | +0.0034 ± 0.0008 |
| A2 | 2× | +0.040 ± 0.017 | +18.555 ± 2.592 | +0.0014 ± 0.0009 |
| A2 | 4× | +0.053 ± 0.008 | +33.572 ± 7.327 | +0.0020 ± 0.0026 |

- **bf16 is lossless here.** Every bf16 perplexity is within 0.01% of fp32.
- **Longer training makes int4 hurt more, in both arms.** A0 goes from 5.7% to 8.1% and A2 from 13.8% to
  33.6% between 1× and 4×. This is in the direction Kumar et al. (2024, *Scaling Laws for Precision*)
  report; with three budgets and one size it is a comparison, not a test of that claim.
- **A2's int4 loss varies a lot between seeds at longer budgets.** Per seed: 13.5 / 14.9 / 13.0% at 1×,
  15.3 / 23.7 / 16.6% at 2×, and 47.7 / 30.0 / 23.1% at 4×. A0's stays within a point (7.7 / 7.8 / 8.8%
  at 4×). So the F > 0 verdict at 4× is robust in sign (all seeds ≥ +14 points) but its size is not
  well pinned down.
- **Why P2's gap narrows with budget.** m(P2) moves from −8.2% to −3.7% between 1× and 4×. Two things
  contribute: W+Wᵀ's own cost at bf16 falls (15.1 → 12.2%, as in Experiment 12), and A0's int4 loss
  rises (5.7 → 8.1%), while A2's int8 loss stays near 0.05%. Neither is a sign that sharing catches up
  under quantization; whether the narrowing continues past 4× is not measured.

**Unmatched pairs (labelled unmatched: the byte counts differ):** 100 · (A2 − A0) / A0, mean ± SE.

| comparison | A2 / A0 bytes | 1× | 2× | 4× |
|---|---|---|---|---|
| A2@bf16 vs A0@bf16 (the sharing cost) | 0.50 | +15.13 ± 0.21 | +13.07 ± 0.37 | +12.16 ± 0.24 |
| A2@int8 vs A0@int8 | 0.50 | +15.16 ± 0.21 | +13.09 ± 0.37 | +12.20 ± 0.25 |
| A2@int4 vs A0@int4 | 0.50 | +23.94 ± 0.28 | +25.98 ± 2.77 | +38.59 ± 7.69 |
| A2@int4 vs A0@int8 | 0.25 | +31.02 ± 0.45 | +34.02 ± 2.97 | +49.76 ± 7.93 |

The bf16 row reproduces Experiment 12's cost of W+Wᵀ (15.13 / 13.06 / 12.16%) from the laptop numbers.

**All 72 perplexities:**

| run | stored | fp32 | bf16 | int8 | int4 |
|---|---|---|---|---|---|
| L16-A0-s1337-fw1x | 43.8842 | 43.8842 | 43.8847 | 43.8902 | 46.3658 |
| L16-A2-s1337-fw1x | 50.4858 | 50.4858 | 50.4867 | 50.5113 | 57.3021 |
| L16-A0-s1338-fw1x | 43.9069 | 43.9069 | 43.9061 | 43.9138 | 46.5347 |
| L16-A2-s1338-fw1x | 50.4071 | 50.4071 | 50.4092 | 50.4271 | 57.9337 |
| L16-A0-s1339-fw1x | 43.9949 | 43.9949 | 43.9955 | 44.0006 | 46.4363 |
| L16-A2-s1339-fw1x | 50.8303 | 50.8303 | 50.8324 | 50.8484 | 57.4579 |
| L16-A0-s1337-fw2x | 40.6712 | 40.6712 | 40.6713 | 40.6788 | 43.2522 |
| L16-A2-s1337-fw2x | 45.7421 | 45.7421 | 45.7427 | 45.7522 | 52.7588 |
| L16-A0-s1338-fw2x | 40.5143 | 40.5143 | 40.5142 | 40.5205 | 43.1206 |
| L16-A2-s1338-fw2x | 45.7730 | 45.7730 | 45.7730 | 45.8065 | 56.6141 |
| L16-A0-s1339-fw2x | 40.6320 | 40.6320 | 40.6320 | 40.6387 | 43.2413 |
| L16-A2-s1339-fw2x | 46.2171 | 46.2171 | 46.2185 | 46.2303 | 53.9097 |
| L16-A0-s1337-fw4x | 38.8442 | 38.8442 | 38.8448 | 38.8559 | 41.8493 |
| L16-A2-s1337-fw4x | 43.3914 | 43.3914 | 43.3912 | 43.4144 | 64.0752 |
| L16-A0-s1338-fw4x | 38.6400 | 38.6400 | 38.6403 | 38.6446 | 41.6503 |
| L16-A2-s1338-fw4x | 43.4828 | 43.4828 | 43.4825 | 43.5118 | 56.5231 |
| L16-A0-s1339-fw4x | 38.7786 | 38.7786 | 38.7781 | 38.7868 | 42.1978 |
| L16-A2-s1339-fw4x | 43.5288 | 43.5288 | 43.5319 | 43.5486 | 53.5687 |

## 4. What this licenses, and what it does not

- **Licensed:** for these L16 FineWeb-Edu models under RTN with groups of 128, storing the unshared
  model in fewer bits gives lower perplexity than W+Wᵀ at the same weight bytes, at both 51 MB and 26 MB
  and at every training budget tested. The shared model also loses much more at int4. As a way to shrink
  stored weights, W+Wᵀ is dominated by plain weight quantization here.
- **Not shown (spec §7):** one model size, one dataset, one quantizer. Calibration-based methods (GPTQ,
  AWQ) cut int4 error a lot in general, and might narrow the int4 fragility gap; P1 (16 vs 8 bit) is
  unlikely to change, since int8 RTN is already near lossless for A0.
- **Not shown:** which matrices make A2 fragile. One plausible reason, from the spec, is that each
  stored W is used twice (as W and as Wᵀ), so its rounding error enters the forward pass twice. This
  study does not test that.
- **Not shown:** whether sharing and quantization combine well beyond these pairs. A2@int4 is the
  smallest model here (12.98 MB) but has no matched A0 partner, so it is reported only as unmatched.

## 5. Run notes

- **First launch ran on the CPU and was stopped.** `uv run` re-synced the environment to the CPU-only
  torch wheel, so the first launch (2026-12-02, 20:53) ran on the CPU and had not finished one
  checkpoint after 3 hours. It was stopped with no result file written. The CUDA wheel
  (torch 2.13.0+cu130) was reinstalled, the quant tests re-run (28 passed), and the evaluation restarted
  with `uv run --no-sync`. Every result here comes from that second, GPU run.
- **Time:** 2 h 54 min for 72 evaluations, within the spec's 2–3 h estimate. No training, no UHeM, no
  new checkpoints, no HF upload.
- **Deterministic settings:** the evaluation ran in fp32 with TF32 off and without the training-time
  deterministic-algorithm flags. The fp32 gate shows this did not matter: all 18 reproduce exactly.
