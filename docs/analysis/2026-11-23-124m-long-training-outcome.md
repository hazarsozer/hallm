# 124M long training (WSD, 16 → 640 tokens/param): outcome

Spec (pre-registration): `docs/superpowers/specs/2026-11-19-124m-long-training-design.md` (commit 5d20f36,
amended a20734d after the schedule rehearsal; Hazar approved it at launch, 2026-11-20 04:39). Code: `hallm.big`
(branch `hazar/124m-data`). Runs: UHeM project `htdmta` (grant 4029032026), `a100x4q`, 2 A100-SXM4-80GB per arm,
jobs 566529 → 566530 → 567227 → 567543 (exact resumes; the chain was interrupted by two disk-quota incidents,
fixed in 52ed48d and 0746dfd), 2026-11-20 04:39 → 2026-11-23 02:53. Artifacts: `hf.co/hallm-thesis/hallm-124m`,
per arm `124M-<arm>-s1337/`: `result_tpp<T>.json`, `final_tpp<T>.pt`, branch bases `base_tpp<T>/main.pt`,
`metrics.jsonl` (to step 151,778), `plan.json`. Written up 2026-12-14 from those files.

> **Status: complete.** Both arms reached all six measuring points, 151,779 steps each (79.6B tokens, about
> 0.8 epoch of FineWeb-Edu sample-100BT, no window repeated). Reading rule applied as written: **shrinks**.
> Checkpoint check (2026-12-14, RTX 4070 SUPER): `final_tpp640.pt` reproduces the stored `test_1024`
> perplexity for both arms (A0 18.2176 vs 18.2167, A2 20.9609 vs 20.9607).

## One-line summary

**Training the GPT-2-small-shaped pair from 16 to 640 tokens per parameter (fresh data, WSD) brings W+Wᵀ's
cost down from 30.4% to 15.1% in test perplexity, but almost all of the fall happens by 160 tokens/param;
from 160 to 640 it moves only 0.9 points. Both arms keep improving at the same rate, so the gap flattens at
about 15% instead of closing toward the 2% bar.**

## 1. Results

Test perplexity, `data/fineweb/test.bin` (5M held-out tokens), context 1024 (`test_1024`). Cost
g(T) = 100 · (ppl[A2] − ppl[A0]) / ppl[A0]. One seed (1337).

| T (tokens/param) | step | tokens | A0 | A2 | g (%) |
|---|---|---|---|---|---|
| 16 | 3,794 | 2.0B | 29.05 | 37.88 | 30.42 |
| 32 | 7,589 | 4.0B | 24.23 | 29.71 | 22.60 |
| 64 | 15,178 | 8.0B | 21.72 | 25.67 | 18.19 |
| 160 | 37,945 | 19.9B | 19.67 | 22.81 | 15.99 |
| 320 | 75,890 | 39.8B | 18.90 | 21.77 | 15.19 |
| 640 | 151,779 | 79.6B | **18.22** | **20.96** | **15.06** |

Descriptive (same checkpoints), g (%) at 16 / 32 / 64 / 160 / 320 / 640:

| eval | g | LS slope (pt per doubling) |
|---|---|---|
| test, context 1024 (rule metric) | 30.42 / 22.60 / 18.19 / 15.99 / 15.19 / 15.06 | −2.66 |
| test, context 512 | 29.92 / 22.22 / 17.88 / 15.80 / 14.95 / 14.80 | −2.61 |
| val, context 1024 | 29.51 / 21.90 / 17.49 / 15.16 / 14.45 / 14.17 | −2.66 |
| val, context 512 | 28.97 / 21.51 / 17.27 / 14.99 / 14.28 / 13.99 | −2.60 |

Reference: GPT-2 124M (`openai-community/gpt2`) on the same test windows scores 27.63 at context 1024 and
30.14 at 512 (4070, bf16, 2026-11-20). Both our arms pass it from T = 32 (A0) and T = 64 (A2) on. It was
trained on different data (WebText) with a different recipe, so this is a reference, not a comparison.

## 2. Reading rule (prereg §3)

Noise band ε = the seed SE of the cost at L16's largest budget (#20): **0.24 points** (#20 finished
2026-11-20, before this readout; the 11-22 wait note used the 0.5 fallback, which gives the same verdict).

- Closes (g(640) ≤ 2.0): **no**, 15.06.
- Does not shrink (g(640) ≥ g(16) − 2ε = 29.94): **no**.
- Shrinks (not closes, g(640) < 29.94, LS slope of g on log2 T over all six points < 0): **yes**, slope
  −2.66 points per doubling.

**Verdict: shrinks.**

Required by the rule when "shrinks": the fitted line reaches 2% at **~9,900 tokens/param** (extrapolation
from all six points). The points do not lie on that line: over the last three (160 → 640) the slope is
−0.47 points per doubling, and that line would not reach 2% in any trainable budget. Read together, the
line-crossing number overstates how close the gap comes to closing.

## 3. What else the run shows

- **Both arms are still improving at 640.** From 320 to 640, A0 falls 18.90 → 18.22 (−3.6%) and A2 21.77 →
  20.96 (−3.7%): the same relative gain, which is why g stops moving. Before 160, A2 gained more per
  doubling than A0, as in the L16 grid (#20).
- **The early fall is mostly an under-training effect.** At 16 tokens/param the shared model is further
  from its own limit than A0; by 160 both are in the regime where each doubling buys a similar relative
  gain, and the cost settles near 15%.
- **Context length does not change the picture**: context 512 runs 0.2–0.5 points below 1024 at every point.
- **Val runs ~0.7–0.9 points below test** at every point, the same direction as the 8.4% val/test offset seen
  in Experiments 8 and 12.

## 4. Relation to the smaller models (descriptive)

| study | size | schedule | data | budget range | cost |
|---|---|---|---|---|---|
| Exp 11 data reuse | L4 (12.6M non-emb.) | cosine | WikiText-103, repeated | 5–20 passes | 15.4 → 12.4% |
| Exp 12 L16 grid (#20) | L16 (50.4M non-emb.) | cosine | FineWeb-Edu, ≤ 1 pass | 1× → 4× steps | 15.1 → 12.2% |
| **this run** | **124M** | **WSD** | FineWeb-Edu, ≤ 1 pass | 16 → 640 tok/param | **30.4 → 15.1%** |

Schedules differ: the L4 rehearsal (job 566326) measured WSD lowering the cost by 1.7 points against cosine
(one seed), so cross-size numbers carry that offset. The shared reading: longer training lowers W+Wᵀ's cost
at every size we tried, then the fall slows; at 124M it levels off near 15%, far above 2%.

## 5. Limits

- One seed. The seed SE is borrowed from L16.
- One recipe (GPT-3 Small, tuned for unshared models, not swept for A2).
- One size, one corpus. 640 tokens/param is still far below current small models (SmolLM2 ~10,000).
- The branch bases on the Hub allow a later cooldown or lr check from any point without retraining.

Zero-shot benchmarks: Experiment 15 (`docs/analysis/2026-12-14-124m-zeroshot-outcome.md`). Quantization: Experiment 16.
