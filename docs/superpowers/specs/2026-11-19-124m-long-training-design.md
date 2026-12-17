# 124M long training — does W+Wᵀ's cost close when an LM is trained far past Chinchilla?

> **Status: pre-registration draft (Hazar, 2026-11-19), not yet approved.** Written before any 124M run.
> Companion: L16 budget grid on FineWeb-Edu (issue #20, Alper). Nothing here changes an earlier
> pre-registered question, rule or result.

## 1. Why

W+Wᵀ costs our LMs 12–15% in perplexity, while HaLViT pays −2.6 → −1.1 points top-1 at 300 → 600
epochs. Every LM we trained so far sat at 8–64 tokens per parameter (total params), at or below
Chinchilla's ~20; the 11-07 data-reuse test showed the cost falling as training grew (15.4 → 12.4% at
16 → 64 tokens/param, repeated data). This run asks the question in the regime real LMs are trained
in: GPT-2-small size, fresh data, up to 640 tokens/param.

**Hypothesis.** W+Wᵀ's cost keeps shrinking as tokens per parameter grow.

## 2. Runs

One pair, seed 1337: **A0** (unshared) and **A2** (W+Wᵀ in FFN and attention), identical otherwise.

- Shape: 12 layers, width 768, 12 heads, FFN 4×, context 1024, GPT-2 BPE (50,257), tied embeddings, no
  bias, no dropout. A0 124.3M params total (~85M non-embedding); A2 shares half of the layer weights.
- Recipe (GPT-3 Small, not swept): AdamW β 0.9/0.95, weight decay 0.1 on 2-D weights, grad clip 1.0,
  bf16, peak lr 6e-4, min lr 6e-5, warmup 700 steps, batch 2 GPUs × 8 accum × 32 × 1024 = 524,288
  tokens/step, torch.compile. Same recipe for both arms.
- Schedule: WSD. The main run warms up and holds 6e-4. Each measuring point T is a branch: from the
  main run at 0.8·T tokens/param, a 1-sqrt cooldown to 6e-5 ending exactly at T.
- **Measuring points T (tokens per A0 total parameter): 16, 32, 64, 160, 320, 640.** Both arms
  branch at the same steps and see the same tokens in the same order.
- Data: FineWeb-Edu `sample/100BT`, about one epoch, windows of 1025 tokens, never repeated within
  the run. Documents of `sample/10BT/013_00000.parquet` (the held-out shard) removed; shard sha256s
  pinned to the local build (`configs/big/reference-sha256-100bt.json`).
- Compute: UHeM `htdmta`, a100x4q, ~64 node-hours estimated (measured 409k tokens/s per arm).

## 3. Reading rule

Metric: test perplexity on `data/fineweb/test.bin` (5M tokens, held out) at context 1024,
`test_1024` in `result_tpp<T>.json`. Cost at point T:

    g(T) = 100 · (ppl[A2, T] − ppl[A0, T]) / ppl[A0, T]   (percent)

Noise band ε: the seed SE of the cost from the L16 grid (#20) at its largest budget; if #20 is not
finished, ε = 0.5 points (the largest per-budget SE in the 11-07 test was 0.37).

- **Closes:** g(640) ≤ 2.0 (the project's standing viability bar).
- **Shrinks:** not "closes", g(640) < g(16) − 2ε, and the least-squares slope of g on log2(T) over all
  six points is negative.
- **Does not shrink:** g(640) ≥ g(16) − 2ε.
- Anything else: **inconclusive**.

If "shrinks": report where the fitted line reaches 2%, labelled as an extrapolation.

Reported alongside, descriptive only: g(T) at context 512 (same windows as the L4–L16 ladder, for
one plot with #20); val perplexities; whether A0 is still improving at 640; zero-shot HellaSwag,
LAMBADA, PIQA, ARC-Easy and BLiMP for both arms at every T, with GPT-2 (124M) and GPT-3 Small as
reference rows (different data and recipes: reference, not comparison).

### Schedule rehearsal (UHeM job 566326, 2026-11-19; rule fixed before the run)

L4 pair, seed 1337, 50k steps on FineWeb-Edu (`data/fineweb`, sha-checked), cosine vs a WSD branch at
16 tokens/param. Rule: WSD within ±2% of cosine per arm AND the A2 gap moves < 1 pt. **Result: FAIL,
because WSD is better** (test ppl, context 512):

| | cosine | WSD | WSD vs cosine |
|---|---|---|---|
| A0 | 55.07 | 53.47 | −2.9% |
| A2 | 62.80 | 60.07 | −4.4% |
| gap g | 14.05% | 12.34% | −1.71 pt |

Not an evaluation artifact: both evaluators (`hallm.eval`, `hallm.big.trainer.eval_ppl`) score all four
checkpoints within 0.06% of each other (4070, 2026-11-20).

Decision (Hazar, 2026-11-20): keep WSD. Consequences fixed here, before the 124M run:
- The reading rule above compares WSD points with WSD points only; it is unchanged.
- Any comparison of 124M gaps with cosine runs (the WikiText ladder, the reuse test, #20's L16 grid)
  states the measured schedule offset (−1.7 pt at L4, one seed) next to it.
- If a cross-size claim needs it, the smaller sizes are re-run with WSD (Hazar's stated fallback).

## 4. What this cannot show

- One seed. The seed SE comes from L16 (#20), not from this size.
- One recipe, tuned for unshared models (GPT-3 Small); A2 might prefer another lr. The branch-base
  states (`base_tpp<T>/main.pt` on the Hub) let a later cooldown or lr check be run from any point.
- One size and one corpus. "Does not shrink at 124M up to 640" is not "does not work for LLMs".
- 640 tokens/param is still far below current small models (SmolLM2: ~10,000).

## 5. Outputs

`hf.co/hallm-thesis/hallm-124m`: per arm, `final_tpp<T>.pt` + `result_tpp<T>.json`, branch bases,
metrics. Outputs acknowledge UHeM grant 4029032026 (and 4029252026 if Alper's reserve is used).
