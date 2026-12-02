# Post-training RTN quantization of the L16 FineWeb models — sharing vs fewer bits

> **Status: pre-registration, approved by Alper 2026-12-02.** Written and merged before any quantized
> evaluation below is run. Requested by Prof. Töreyin (2026-12-02), who shared the survey
> *Mixed-Precision Quantization for Language Models* (ACM Computing Surveys, 2026; DOI 10.1145/3848510).
> Uses only the 18 existing checkpoints of the L16 FineWeb-Edu grid (spec `2026-11-19-l16-fineweb-budget-design.md`,
> RESULTS.md Experiment 12). **No training. No UHeM.** Nothing here changes an earlier pre-registered
> question, rule or result.
>
> **Scope change.** `docs/PROJECT.md` §4 lists quantization as out of scope (future work). This spec is
> a deliberate, advisor-requested exception, limited to the post-training check described here. A
> DECISIONS.md entry records it; other quantization methods, pruning and distillation stay out.

---

## 1. What and why

W+Wᵀ halves the non-embedding weights by **storing fewer numbers**. Quantization shrinks them by
**storing each number in fewer bits**. Two questions:

- **Q1 — matched memory.** At the same number of bytes, which is better: a shared model at higher
  precision, or an unshared model at lower precision?
- **Q2 — fragility.** Does the shared model lose more perplexity from quantization than the unshared
  one? (Plausible: each stored W is used twice, as W and as Wᵀ, so its rounding error enters the
  forward pass twice.)

The byte counts line up almost exactly (§4): A2 at 16 bits ≈ A0 at 8 bits, and A2 at 8 bits ≈ A0 at
4 bits. So one grid of evaluations answers both questions.

## 2. Goals, non-goals, anti-goals

**Goals:** the two verdicts in §6, per training budget, with three paired seeds; the descriptive table in §7.

**Non-goals:** speed, latency or real low-bit kernels (all quantization is simulated: quantize, then
dequantize to fp32 and evaluate); calibration-based methods (GPTQ, AWQ, SmoothQuant); mixed precision
or per-layer bit allocation; activation or KV-cache quantization; quantizing embeddings; other model
sizes or the L4 / WikiText models; any training or fine-tuning (no QAT). Any of these is a later,
separately pre-registered step.

**Anti-goals (would make this a failure even if it runs):** a quantizer that treats A0 and A2
differently in any way other than the stored tensors themselves; reading the verdicts before this
spec is merged; tuning group size, bit widths or the rounding rule after seeing any result.

## 3. Models (18 checkpoints, all local)

`runs/ladder/L16-<arm>-s<seed>-fw<b>x/L16-<arm>-s<seed>-fw<b>x.pt`, arm ∈ {A0, A2}, seed ∈ {1337, 1338,
1339}, b ∈ {1, 2, 4}. Shape `s30x2` (d 512, 16 layers, FFN 2048, bias False, tied embeddings).
The checkpoint dict has keys `model`, `model_cfg`, `train_cfg`; weights are fp32.

Stored matrices per block:
- **A0:** `attn.q`, `attn.k`, `attn.v`, `attn.proj` (4 × 512×512) and `mlp.fc` (2048×512),
  `mlp.proj` (512×2048).

`head.weight` also appears in the state dict but is the same tensor as `tok_emb.weight` (tied); it is
not quantized.
- **A2:** `attn.w_q`, `attn.w_kv` (2 × 512×512) and `mlp.w` (2048×512). Each is used twice in the forward
  pass (W and Wᵀ; `src/hallm/model/sharing.py`).

## 4. Memory accounting

Only the **non-embedding linear weights** are quantized: every 2-D weight tensor inside `blocks.*`.
Kept at the reference precision in every condition: `tok_emb` (tied to the LM head), `pos_emb`, and all
LayerNorm gains. These are identical in size for A0 and A2 (25.99M params, plus 16,896 LayerNorm gains),
so they shift both arms equally and are reported, not compared.

| | linear weights | bf16 (16 bit) | int8 g128 (8.125 bit) | int4 g128 (4.125 bit) |
|---|---|---|---|---|
| A0 | 50,331,648 | 100.66 MB | **51.12 MB** | **25.95 MB** |
| A2 | 25,165,824 | **50.33 MB** | **25.56 MB** | 12.98 MB |

The effective bit width includes one fp16 scale per group of 128 weights (+0.125 bit/weight).
(The result JSONs' `nonemb_weight_bytes_bf16` also counts LayerNorm gains, so it is 33,792 bytes larger
than the bf16 column here; not comparable directly.)

**Matched pairs:** P1 = A0@int8 vs A2@bf16 (51.12 vs 50.33 MB); P2 = A0@int4 vs A2@int8 (25.95 vs
25.56 MB). In both pairs A0 gets **1.6% more bytes**; reported with every P1/P2 number.

## 5. Quantizer and evaluation (fixed)

**RTN, weight-only, symmetric, per group.** For each quantized tensor W (shape out × in, as stored):
- Groups: contiguous runs of **128 along the last (stored) dimension**. Every quantized dimension here
  (512, 2048) is a multiple of 128.
- Per group, in this order: `s32 = max|w| / (2^(b−1) − 1)` computed in fp32; `s = fp16(s32)` (the stored
  scale, matching the count in §4), cast back to fp32; `q = clamp(round(w / s), −(2^(b−1) − 1), 2^(b−1) − 1)`;
  `ŵ = q · s`. The division uses the fp16-rounded `s`; the clamp absorbs any value pushed past the range by
  that rounding. Rounding: `torch.round` (round half to even). If `s` is 0 (an all-zero group, or fp16
  underflow), ŵ = 0 for that group.
- b ∈ {8, 4}.
- The **same rule** for both arms. For A2, the shared tensor is quantized **once** and the dequantized
  tensor serves both the W and the Wᵀ role (in-place on the one `nn.Parameter`), so the stored-bytes
  count is honest.

Note on orientation: with RTN there is no calibration, so the dequantized matrix does not depend on
which role uses it. The only orientation choice is which weights share a scale; "groups along the
stored last dimension" is fixed for every tensor of both arms.

**Conditions per checkpoint (4):**
1. `fp32` — weights as stored. **Sanity gate:** must reproduce `test_ppl` in `results/runs/<run-id>.json`
   within 0.1% relative (those were computed on UHeM A100s with the same `evaluate_perplexity` call; TF32
   is not enabled anywhere, so only small kernel-order differences are expected). The gate checks that
   the right checkpoint, data and eval path are loaded; every §6 verdict uses only numbers measured in
   this run on the laptop, never the stored JSON. If any checkpoint misses the gate, stop and report to
   Alper; do not loosen the gate or run further conditions.
2. `bf16` — only the quantized tensors (same set as §4) cast to bf16 and back to fp32; embeddings and
   LayerNorm gains stay fp32, exactly as in conditions 3–4. This is the 16-bit reference for §6.
3. `int8` — RTN b=8.
4. `int4` — RTN b=4.

**Evaluation:** test perplexity on `data/fineweb/test.bin` (sha256 must equal `test_split_sha256` in the
run's result JSON), with the existing `hallm.eval.evaluate_perplexity` unchanged: non-overlapping 512-token
windows, batch size 8, fp32 compute, no autocast, `model.eval()`. Each condition loads a fresh copy of
the checkpoint. Run on the local RTX 3070 Ti laptop.

## 6. Reading rules (pre-registered)

All differences are paired by seed (same seed, same budget). SE = sample SD across the 3 seeds / √3.

**Q1 — matched memory.** For pair P ∈ {P1, P2} and budget b:
`m(b, s) = 100 · (ppl[A0 quantized] − ppl[A2 reference side]) / ppl[A2 reference side]`,
where P1 compares A0@int8 to A2@bf16 and P2 compares A0@int4 to A2@int8.
- **Fewer bits wins:** m < 0 in every seed **and** |mean m| > 2 SE.
- **Sharing wins:** m > 0 in every seed **and** |mean m| > 2 SE.
- **Inconclusive:** anything else.

**Q2 — fragility.** For bits q ∈ {int8, int4}, arm a, budget b, seed s:
`deg(a, q, b, s) = 100 · (ppl[a, q] − ppl[a, bf16]) / ppl[a, bf16]`;
`F(q, b, s) = deg(A2, q, b, s) − deg(A0, q, b, s)` (percentage points).
- **Sharing is more fragile:** F > 0 in every seed **and** mean F > 2 SE.
- **Sharing is more robust:** F < 0 in every seed **and** |mean F| > 2 SE.
- **No difference shown:** anything else.

The rules are deliberately strict for n = 3 (same form as the H-C and L16 rules), so "inconclusive" /
"no difference shown" is an expected, reportable outcome, especially at int8.

Verdicts are given for every (pair or bit width) × budget cell. **Headline cells:** budget 4× (the
longest-trained models) for P1, P2 and Q2-int4. The others are reported with equal prominence in the
tables but are not the headline.

## 7. Reported alongside (descriptive only, no verdicts)

- test_ppl for all 72 (checkpoint, condition) evaluations; `fp32` vs the result-JSON number.
- `bf16` vs `fp32` per checkpoint (is 16-bit storage lossless here?).
- deg(a, q, b) mean ± SE: does quantization hurt more as training gets longer (1× → 4×)? Background:
  longer-trained models are reported to be harder to quantize (Kumar et al., 2024, *Scaling Laws for
  Precision*), so this is a comparison worth showing, not a claim.
- A2@int4 vs A0@int8 etc. (unmatched pairs), labelled as unmatched.
- The 1.6% byte advantage A0 has in P1 and P2.

**What it cannot show:** one model size, one dataset, one quantizer (RTN). A verdict against W+Wᵀ here
does not rule out calibration-based quantization changing it; a verdict for fragility does not say
*which* matrices are fragile.

## 8. Deliverables

- `src/hallm/quant.py`: the RTN fake-quantizer (§5) and the bit/byte accounting (§4). Separate from the
  training path; no change to model, sharing, eval or data code.
- `tests/test_quant.py`: written first. At minimum: round-trip error bounds per group; integer range;
  group axis is the stored last dim; a shared A2 tensor is modified once and both roles see the same
  dequantized values; A0 and A2 go through the identical function; byte counts in §4 reproduce
  exactly from a real `s30x2` model.
- `scripts/run_quant.py`: loops the 18 checkpoints × 4 conditions, checks the test-split sha256 and the
  fp32 gate, writes one JSON per checkpoint to `results/quant/<run-id>.json` (all four perplexities,
  bytes per condition, git commit, device name).
- Outcome doc `docs/analysis/<date>-rtn-quant-outcome.md`, RESULTS.md entry, CHANGELOG entry, written
  after the run, via a results PR.
- This spec, a DECISIONS.md scope entry, and a one-line PROJECT.md §4 note pointing here: merged first,
  as the pre-registration PR.

No HF upload: no new checkpoints are produced. No `configs/` changes.

**Running:** the 72 evaluations are evaluation only (no training), but they occupy the laptop GPU for an
estimated 2–3 hours, so they start only on Alper's explicit go-ahead in the session, after this spec is
merged.

## 9. Left to the builder

Script structure, logging, how the fresh model copy is built per condition (re-load vs deepcopy), and
batching of runs, as long as §5 is followed exactly.
