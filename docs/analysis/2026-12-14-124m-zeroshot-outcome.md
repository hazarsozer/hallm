# Zero-shot benchmarks of the 124M pair: outcome

Spec: `docs/superpowers/specs/2026-11-19-124m-long-training-design.md` §3, "reported alongside, descriptive only":
zero-shot HellaSwag, LAMBADA, PIQA, ARC-Easy and BLiMP for both arms at every T, with GPT-2 (124M) and GPT-3 Small
as reference rows. No reading rule was set; nothing here is a verdict. Code: `src/hallm/zeroshot.py`,
`scripts/zeroshot_eval.py`, `scripts/read_zeroshot.py` (tables + figure `docs/thesis/figures/f8-zeroshot.png`).
Run: RTX 4070 SUPER, 2026-12-14 13:00 → 14:00, lm-eval-harness 0.4.13, torch 2.13.0+cu130, fp32, 0-shot.
Artifacts: `results/zeroshot/*.adapter.fp32.json`, one per model.

> **Status: complete.** 13 of 13 models (12 checkpoints `final_tpp<T>.pt` from hf.co/hallm-thesis/hallm-124m +
> GPT-2), 192,498 scored continuations each.

## Method checks (before the run)

- **Adapter = lm-eval's own backend.** Our models are not Hugging Face models, so they go through a small
  `TemplateLM` adapter (`LogitsLM`). GPT-2 scored through the adapter and through lm-eval's `hf` backend, 300 items
  per task on HellaSwag, PIQA, ARC-E, LAMBADA and two BLiMP paradigms: **identical on every metric in fp32**.
  In bf16 1–5 items in 300 flip between the two (rounding near ties), so all runs use fp32.
- **Checkpoints load correctly.** `final_tpp640.pt` reproduces the stored `test_1024` perplexity for both arms
  (A0 18.2176 vs 18.2167, A2 20.9609 vs 20.9607).
- **GPT-2 matches its commonly reported lm-eval scores** (HellaSwag acc_norm 31.1, LAMBADA 32.6% / ppl 40.06, BLiMP
  82.2).

## Results

Accuracy in %, LAMBADA perplexity as is. HellaSwag uses acc_norm (length-normalised, lm-eval's headline); PIQA, ARC-E,
LAMBADA use acc; BLiMP is the mean over its 67 paradigms. Chance: HellaSwag 25, PIQA 50, ARC-E 25, BLiMP 50.

| model | tok/param | HellaSwag | PIQA | ARC-E | LAMBADA | LAMBADA ppl | BLiMP |
|---|---|---|---|---|---|---|---|
| A0 | 16 | 28.53 | 61.64 | 48.40 | 17.95 | 313.81 | 76.84 |
| A2 | 16 | 27.18 | 58.81 | 43.06 | 14.24 | 839.84 | 72.61 |
| A0 | 32 | 30.27 | 62.89 | 52.36 | 22.76 | 154.37 | 78.83 |
| A2 | 32 | 28.76 | 60.28 | 47.73 | 18.34 | 324.87 | 74.62 |
| A0 | 64 | 32.47 | 63.71 | 53.96 | 26.64 | 89.28 | 79.65 |
| A2 | 64 | 29.81 | 61.37 | 50.97 | 21.06 | 175.23 | 76.88 |
| A0 | 160 | 34.60 | 65.67 | 55.81 | 29.61 | 64.19 | 80.21 |
| A2 | 160 | 31.12 | 63.17 | 52.10 | 24.04 | 122.52 | 78.27 |
| A0 | 320 | 36.32 | 65.13 | 55.89 | 29.73 | 59.44 | 80.75 |
| A2 | 320 | 32.42 | 63.00 | 54.42 | 24.98 | 98.53 | 79.06 |
| A0 | 640 | **37.25** | **66.21** | **57.83** | **31.61** | **46.89** | **81.61** |
| A2 | 640 | **33.08** | **63.82** | **54.76** | **26.76** | **85.32** | **79.74** |
| GPT-2 124M (same harness) | — | 31.14 | 62.89 | 43.81 | 32.56 | 40.06 | 82.15 |
| GPT-3 Small (paper) | 2,400 | 33.7 | 64.6 | 43.6 | 42.7 | 18.6 | — |

GPT-3 Small: zero-shot column of the GPT-3 paper's Appendix H table (arXiv 2005.14165, checked in the PDF), its own
prompt formats and splits (HellaSwag, PIQA dev; ARC-E, LAMBADA test; its ARC-E test has 2,268 items, lm-eval's 2,376).
2,400 = 300B training tokens ÷ 125M. Reference only, as is GPT-2 (WebText, different recipe).

A2 − A0 in points (LAMBADA ppl: A2/A0 − 1). In brackets the larger of the two per-model standard errors; the
difference of two independent scores has SE ≈ 1.4× that (an upper bound, since both arms answer the same items).

| tok/param | HellaSwag | PIQA | ARC-E | LAMBADA | LAMBADA ppl | BLiMP |
|---|---|---|---|---|---|---|
| 16 | −1.35 (0.45) | −2.83 (1.15) | −5.35 (1.03) | −3.71 (0.53) | +168% | −4.23 (0.15) |
| 32 | −1.51 (0.46) | −2.61 (1.14) | −4.63 (1.02) | −4.42 (0.58) | +111% | −4.21 (0.15) |
| 64 | −2.66 (0.47) | −2.34 (1.14) | −2.99 (1.03) | −5.59 (0.62) | +96% | −2.77 (0.14) |
| 160 | −3.49 (0.47) | −2.50 (1.13) | −3.70 (1.03) | −5.57 (0.64) | +91% | −1.94 (0.14) |
| 320 | −3.89 (0.48) | −2.12 (1.13) | −1.47 (1.02) | −4.75 (0.64) | +66% | −1.70 (0.14) |
| 640 | −4.17 (0.48) | −2.39 (1.12) | −3.07 (1.02) | −4.85 (0.65) | +82% | −1.88 (0.14) |

## Reading (descriptive)

1. **W+Wᵀ is behind on every benchmark at every training length: 30 of 30 accuracy cells.** The deficit is more$
   than 2 SE (unpaired bound) on HellaSwag, LAMBADA and BLiMP at every point, and on ARC-E at five of six. PIQA has the same sign
   everywhere but each difference is under ~2 SE.
2. **The perplexity gap shows up as a capability gap, and it does not close.** At 640 tokens/param A2 trails by 4.2
   (HellaSwag), 2.4 (PIQA), 3.1 (ARC-E), 4.9 (LAMBADA) and 1.9 (BLiMP) points. Across training the deficit grows on
   HellaSwag (1.4 → 4.2, as A0 pulls away from chance), stays flat on PIQA and LAMBADA, and narrows on BLiMP
   (4.2 → 1.9, where both arms approach GPT-2's 82%) and roughly on ARC-E (noisy).
3. **A2 at 640 tokens/param scores where A0 was at 64.** HellaSwag 33.08 vs A0@64 32.47, PIQA 63.82 vs 63.71, ARC-E
   54.76 vs 53.96, LAMBADA 26.76 vs 26.64, BLiMP 79.74 vs 79.65; test perplexity 20.96 lies between A0@64 (21.72) and
   A0@160 (19.67). On all five benchmarks, **the shared model needs about 10× the training tokens to reach the
   unshared model's scores** (4–10× by perplexity). One seed, so the factor is approximate.
4. **Data shapes the absolute numbers.** Trained on FineWeb-Edu, A0@640 beats GPT-2 and the GPT-3 Small paper row on
   HellaSwag (37.3), PIQA (66.2) and ARC-E (57.8, +14 points), but trails GPT-2 on LAMBADA (31.6 vs 32.6; ppl 46.9 vs
   40.1) and BLiMP (81.6 vs 82.2). LAMBADA's passages are fiction, which an educational web corpus covers poorly;
   that the FineWeb-Edu filter lifts knowledge/reasoning benchmarks is its authors' own claim (Penedo et al., 2024).
   The comparison that matters is A0 vs A2, same data and recipe.

## Limits

One seed per arm (benchmark standard errors cover item sampling, not training seed). Zero-shot only, one prompt format
per task (lm-eval defaults). Five benchmarks chosen before the run; none tuned. At 124M the best scores sit only
12 (HellaSwag) to 33 (ARC-E) points above chance, enough to separate the arms but not to say anything about larger models.
