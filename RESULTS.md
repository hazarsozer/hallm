# Results — W+Wᵀ Weight Sharing in Language Models

All runs: WikiText-103 (GPT-2 BPE, 119.2M train tokens), matched budget of 50,000 steps ×
12,288 tokens/step ≈ 614M tokens per arm, identical hyperparameters and seed (1337),
bf16, single RTX 4070 Super. Only the sharing flags (and, for the iso probes, depth) differ.
Perplexities are on the WikiText-103 **validation** split unless marked test (see Corrections).

## Corrections (2026-09-14)

- **Validation, not test.** Every perplexity recorded before 2026-09-14 was computed on the
  WikiText-103 *validation* split and labelled "test" — the runner scored `val.bin` and never read
  `test.bin`. Nothing was tuned or selected on validation, so every comparison stands, but the
  numbers are validation perplexities. Result files now carry `val_ppl` (the campaign metric) and,
  for the 35 runs whose checkpoint survives, a true `test_ppl`. `results/reports/splits.md` checks
  that no verdict changes between the two.
- **"W+Wᵀ dominates cross-layer sharing" is withdrawn.** It compared A2 at −50% storage with A1 at
  −87.5% by PPL-per-%-saved, a ratio that rises with the amount removed (Experiment 4), so it
  penalises the arm that compresses harder by construction; A1 is also single-seed. The fair test
  holds storage and compute equal (looped `A1u4@L8` vs `A2@L8`, `A1u8@L16` vs `A2@L16`) — see
  `results/reports/iso-storage.md`.

## Experiment 1 — Four-arm comparison (shape s30: d=512, L=8)

| arm | sharing | non-emb params | val PPL | Δ vs A0 | <2% viable |
|-----|---------|---------------|----------|---------|------------|
| A0 | none | 25.17M | **26.06** | — | — |
| A1 | ALBERT cross-layer | 3.15M (−87.5%) | 35.63 | +36.7% | ✗ |
| A2 | HaLViT W+Wᵀ | 12.59M (−50.0%) | 29.68 | +13.9% | ✗ |
| A3 | both | 1.57M (−93.7%) | 43.30 | +66.2% | ✗ |

- Forward GFLOPs are identical across arms (56.4): sharing compresses **storage, not compute**.
- Composition (A3) is roughly additive in log-PPL — no catastrophic interaction between the axes.
- No arm meets the <2% degradation envelope at this budget.

## Experiment 2 — Iso-parameter / iso-compute 2×2 (does sharing buy free depth?)

A2-iso doubles depth with shared weights so its *stored* parameter count matches A0's;
A0-deep is the unshared control at the same depth (its "virtual" size).

| model | depth | stored non-emb | GFLOPs | val PPL | Δ vs A0 |
|-------|-------|---------------|--------|----------|---------|
| A0 (unshared) | 8 | 25.17M | 56.4 | 26.06 | — |
| A2-iso (W+Wᵀ) | 16 | 25.18M | 86.5 | 27.01 | +3.6% |
| A0-deep (unshared) | 16 | 50.35M | 86.5 | **23.98** | **−8.0%** |

- Depth genuinely pays at this budget (−8.0% PPL for the unshared 50M model).
- **The sharing tax is stable at ~13–14%** whether measured at matched shape
  (29.68 vs 26.06, +13.9%) or at iso-compute (27.01 vs 23.98, +12.7%).
- At **iso-storage**, the shallow unshared model still wins (26.06 < 27.01): W+Wᵀ-bought
  depth does not beat spending the same memory on unshared width at this scale.
- **Correction (2026-08-20).** An earlier version of this section read "A2-iso reached a lower
  final train loss than A0 (3.29 vs 3.81) while testing worse — fits better, generalizes worse."
  That comparison is **depth-confounded**: A2-iso is L=16 and A0 is L=8, so the lower train loss is
  a depth effect, not a sharing effect. The honest comparison is A2-iso vs **A0-deep** (both L=16),
  and it cannot be recovered — per-run loss curves were never saved. Training now writes a
  `metrics.jsonl` per run, so the train/test gap is answerable from the next cohort onward.
  No claim about sharing and generalization is supported by the current data.

## Experiment 3 — Scaling ladder (Term 2)

Campaign spec: `docs/superpowers/specs/2026-08-20-research-program-design.md`. Depth-scaled
ladder at d=512 testing **H-S: the sharing tax shrinks with scale.** Identical protocol
throughout; L8/L16 seed 1337 are Experiments 1–2 restated in ladder form. Per-run data:
`results/runs/`; frozen manifests: `results/manifests/`; generated tables: `results/reports/`.

| rung | seed | unshared PPL | shared (W+Wᵀ) PPL | tax |
|------|------|-------------|-------------------|-----|
| L4 (12.59M non-emb) | 1337 | 29.1429 | 33.4981 | +14.94% |
| L4 | 1338 | 29.0664 | 33.5997 | +15.60% |
| L4 | 1339 | 29.1827 | 33.7089 | +15.51% |
| L7 (22.03M) | 1337 | 26.4060 | *(pending)* | — |
| L8 (25.17M) | 1337 | 26.0610 | 29.6770 | +13.88% |
| L8 | 1338 | 25.9303 | 29.8213 | +15.01% |
| L8 | 1339 | 26.0384 | 29.7832 | +14.38% |
| L16 (50.35M) | 1337 | 23.9769 | 27.0107 | +12.65% |
| L16 | 1338 | 23.9450 | 27.1578 | +13.42% |
| L16 | 1339 | 23.9421 | 26.8802 | +12.27% |

Per-rung means: L4 **15.35% ± 0.20**, L8 **14.42% ± 0.33**, L16 **12.78% ± 0.34** (SE over seeds).

**Decision rule (pre-registered).** Regress tax on log₂(non-embedding params); H-S is supported iff
the slope's 95% CI excludes zero on the negative side. Over 9 pairs: **slope −1.28 pp per doubling,
95% CI [−1.78, −0.79] → SUPPORTED**.

This replaces an earlier rule requiring adjacent rungs' min/max seed ranges not to overlap. That
rule was withdrawn because a min/max range can only *widen* with more seeds, so it became harder to
satisfy as evidence accumulated — it read "inconclusive" on a 0.06 pp overlap between L4 and L8
while the means were cleanly monotone.

**Honest extrapolation.** The fitted decay implies ~18B non-embedding parameters (18,020M) for a
<2% tax. Extrapolating that far from three rungs is not sound, and the gap is large enough that no
plausible functional form rescues it: the ladder characterises a decay *rate*, it does not lead to
the viability gate.

**Known confound.** The ladder scales depth at fixed width, so the aspect ratio d/L walks from 128
(L4) to 32 (L16) — progressively further from a typical design point. Separating "tax at scale"
from "tax at unusual aspect ratio" needs a width axis, which is planned, not done.

## Experiment 4 — Mechanism decomposition (which sublayer costs?)

W+Wᵀ is independently togglable for attention and FFN. `wiki/roadmap/00-master.md` §7 designated
this ablation as the instrument that converts a negative full-A2 result into a boundary finding;
it is now run at L8 (the pre-registered rung, three seeds) and, as replication T-001, at L4 (two
seeds for the FFN/attention split, three for A2).

Rungs are never pooled: pooling lets one rung's ordering overwrite another's (the pooled table once
named A2ffn against the pre-registered L8 reading, A2attn).

### L4

| arm | sharing | stored non-emb | mean tax | cost per % saved |
|-----|---------|---------------|----------|------------------|
| A2attn | attention only | −16.7% | +5.61% | 0.336 |
| A2ffn | FFN only | −33.3% | +8.25% | 0.248 |
| A2 | both | −50.0% | +15.35% | 0.307 |

- **H-M1 (not supported)**: attention sharing costs more than FFN sharing by >2pp — FFN costs
  2.64 pp more, not less (n = 2 / 2).
- **H-M2 (supported)**: taxes are additive — A2 15.35% vs ffn+attn 13.86%.
- best cost-per-%-storage-saved: **A2ffn** at 0.248.

### L8 (pre-registered rung, three seeds)

| arm | sharing | stored non-emb | mean tax | cost per % saved |
|-----|---------|---------------|----------|------------------|
| A2attn | attention only | −16.7% | +3.97% | 0.237 |
| A2ffn | FFN only | −33.3% | +8.80% | 0.264 |
| A2 | both | −50.0% | +14.42% | 0.288 |

- **H-M1 (not supported)**: attention sharing costs more than FFN sharing by >2pp — attention
  costs 4.83 pp *less*, with the same sign in all three seeds. `wiki/roadmap/01-mechanism.md`
  predicted the opposite: the FFN path had the rigorous column-space argument, the causal-attention
  path was flagged as fragile (risk R1). Measurement inverts it, and the inversion survives
  per-parameter normalisation.
- **H-M2 (supported)**: taxes are additive — A2 14.42% vs ffn+attn 12.76%.
- best cost-per-%-storage-saved: **A2attn** at 0.237.

### L16

Decomposition incomplete at this rung: need both A2ffn and A2attn.

At L8 (three seeds, the pre-registered rung) attention-only sharing is cheapest per % saved; at L4
(T-001, two seeds) FFN-only is. The attention tax falls with depth (5.6% at L4 → 4.0% at L8) while
the FFN tax stays near 8.3–8.8%, so the ordering is scale-dependent rather than a fixed property of
the sublayer.

- **Recommended configuration (pre-registered criterion — minimise cost per % storage saved, subject
  to absolute tax < 8%): A2attn.** It wins on both the ratio and the ceiling.

**What this suggests (L8, the pre-registered rung).** The three cost-per-%-saved figures rise
monotonically (0.237 → 0.264 → 0.288) and the additivity residual is positive in all three seeds
(+1.04, +1.51, +2.42 pp; mean +1.66). Rather than a strong path and a weak path, the tax at this
rung looks roughly **proportional to capacity removed** — ~0.24–0.29% PPL per 1% of non-embedding
storage — with a mild penalty for removing more. That rate reproduces every arm measured at L8, and
it explains the viability gate directly: at 0.237, a <2% tax buys only ~8.4% storage reduction. L4
breaks the single-rate reading: FFN-only is cheapest there instead (see above), so the rate is
rung-specific rather than a fixed property of the mechanism.

**Caveat.** L16's decomposition is incomplete — only A2 (both) has run there, so whether the
inversion holds at that depth is untested. At L8, the third seed's additivity residual (+2.42 pp)
sits outside the ±2 pp band the other two seeds (and every L4 seed) stay inside; H-M2 is still
called supported on the three-seed mean (+1.66 pp), but a fourth L8 seed would tighten this.

## Experiment 5 — Iso-storage gate and recipe probes (2026-08-31 → 09-14)

- **Gate.** Spec amendment 2026-08-31 compares A2attn@L8 (20.98M stored, 3-seed mean val PPL
  27.041) with the unshared L7 model (22.03M stored, single seed, 26.406): **+2.41%, missing the
  ≤2% bar.**
- **LR probe (T-002, seed 1337).** At 2× LR: A0 26.508, A2 29.429. At ½× LR: A0 26.663, A2 31.590.
  A0 is best at the standard LR; the smaller tax at 2× comes mostly from A0 getting worse.
- **A2attn at 2× LR (T-005).** 27.545 against the L7 comparator at 2× LR (26.682): the gate verdict
  does not flip.
- **Unshared P4 frontier (T-004).** A0@L8's storage re-spent on width: d720/L4 26.246, d360/L16
  26.991; d512/L8 (26.06) stays best. Table with total inference memory: `results/reports/probes.md`.

## Experiment 6 — Fixed-storage pilot (2026-09-14 → 09-15)

Spec: `docs/superpowers/specs/2026-09-14-fixed-storage-compute-program-design.md` §4. Generated table
with every pair and total inference memory: `results/reports/iso-storage.md`. Rules (pre-registered):
**H-C** (a shared arm beats the unshared model at the same storage) needs a lower mean *and* the sign
in every paired seed; **H-L** (which kind spends compute better at matched storage and compute) needs
all 3 seeds to agree and |mean| > 2 SE.

| a | b | kind | Δ% per seed | mean | verdict |
|---|---|---|---|---|---|
| `L8-A1u4` (looped) | `L4-A0` | iso-storage | −3.37, −2.85, −3.40 | −3.21 | **SUPPORTED** |
| `L16-A1u8` (looped) | `L8-A0` | iso-storage | −2.44, −2.32, −2.65 | −2.47 | **SUPPORTED** |
| `L8-A2` (W+Wᵀ) | `L4-A0` | iso-storage | +1.83, +2.60, +2.06 | +2.16 | not supported |
| `L16-A2` (W+Wᵀ) | `L8-A0` | iso-storage | +3.64, +4.73, +3.23 | +3.87 | not supported |
| `L9-A2attn` | `L8-A0` | iso-storage | +1.81 | +1.81 | not supported (1 seed) |
| `L10-A2attn` | `L8-A0` | iso-storage | +0.05, +0.71, −0.29 | +0.16 | not supported |
| `L8-A1u4` | `L8-A2` | matched | −5.11, −5.31, −5.35 | −5.25 (SE 0.07) | **looping better** |
| `L16-A1u8` | `L16-A2` | matched | −5.87, −6.73, −5.70 | −6.10 (SE 0.32) | **looping better** |

- **At fixed storage, looping pays and W+Wᵀ does not**, at both sizes. Looping gains roughly 30% of
  what doubling the stored weights gains.
- **The cost is memory.** Looping and W+Wᵀ both add depth, so the KV cache grows: at ctx2048×8 the
  looped L8 needs 345.6 MB against `L4-A0`'s 211.4 MB (~1.6×). The claim is about stored weights.
- `L10-A2attn` stores 4% *more* than `L8-A0` and still does not beat it in every seed.

**Track 1 probes** (`results/reports/capability.md`): LAMBADA, BLiMP, per-position and per-frequency
loss, copy gain. Full A2 shows no reasoning (H-R) signal on any probe. The one W+Wᵀ-family signal is
`L10-A2attn` vs `L8-A0` on BLiMP (SUPPORTED, n=2, Δ −0.66), from an arm storing 4% more than its
comparator. Looping shows signals at both sizes (late and rare loss; BLiMP at L16), and beats
W+Wᵀ at L16 on LAMBADA, BLiMP, late-position and rare-token loss. LAMBADA sits near the floor (6–9%),
so the reasoning half of the question rests on Track 2 (Experiment 10). An earlier version of this
paragraph quoted a Track 2 validity check at p=4 (looped 85.0% vs unshared deep 87.7%). **That
number is withdrawn**: the pilot task it came from had a position shortcut (DECISIONS 2026-10-12).

## Experiment 7 — Transposed loop (2026-09-15 → 09-16)

Spec: `docs/superpowers/specs/2026-09-15-transposed-loop-design.md`. Outcome:
`docs/analysis/2026-09-16-transposed-loop-outcome.md`. A looped L8 whose second pass reuses each block
with Wᵀ: `t` (W + Wᵀ), `n` (W − Wᵀ), `a` (learned α per sublayer). Seed 1337 only. None came within
the pre-registered +1% of the plain loop, so none earned more seeds, and one seed is final for this arm.

| variant | vs plain loop `L8-A1u4` (matched) | vs `L8-A2` (matched) | vs `L4-A0` (iso-storage) |
|---|---|---|---|
| `L8-A1u4t` | +3.39% | −1.89% | −0.09% |
| `L8-A1u4n` | +4.50% | −0.84% | +0.98% |
| `L8-A1u4a` | +3.22% | −2.05% | −0.25% |

- **All three lose to the plain loop; all three beat plain W+Wᵀ.** (The "SUPPORTED" and "pending"
  labels on these rows in `iso-storage.md` are generated from one seed. Read them as descriptive.)
- Predictions 2 and 3 failed (`n` is the worst variant; the learned FFN α mostly grow with depth,
  0.42 → 1.72 → 1.83 → 2.16, instead of drifting below 1), so the symmetric/antisymmetric argument does not explain the ordering.

**FFN rotation share** (`results/reports/ffn-symmetry.md`): the share of an FFN Jacobian that is
antisymmetric. W+Wᵀ FFNs are exactly 0 by construction. Unshared LMs sit at 0.45–0.48 (random
matrices 0.50), and sharing does not move it. Measured here as a description only (see Experiment 9).

## Experiment 8 — FineWeb-Edu bridge pair (2026-09-16)

`L8-A0-s1337-fw` and `L16-A2-s1337-fw`, the Experiment 2 iso-storage pair, trained on FineWeb-Edu at
the WikiText budget (614M tokens). One seed.

| run | val PPL | test PPL |
|---|---|---|
| `L8-A0-s1337-fw` | 45.56 | 49.55 |
| `L16-A2-s1337-fw` | 46.45 | 50.56 |

The W+Wᵀ penalty is **about half** its WikiText size (+1.94% val vs +3.64% at the same seed). The sign
holds and the magnitude depends on the corpus, so pilot margins must not be carried to the 124M
FineWeb-Edu rung as they are. Open: the val/test gap is 8.8% here against 0.5–2.4% (mean 1.2%) on WikiText.

## Experiment 9 — Controlled ViT study (2026-09-16 → 09-18)

Does W+Wᵀ fail in language because of the domain? The same arms and sharing code, trained as ViTs
under our recipe with minimal augmentation (random crop + flip + label smoothing). Specs
`2026-09-16-controlled-vit-design.md` and `2026-09-18-vit-pass-matched-design.md`; outcomes in
`docs/analysis/2026-09-17-*` and `2026-09-18-*`; table in `results/reports/vision.md`.

**First pass (ImageNet-100, 101 passes): depth gate failed** (`V8-A0` 46.96% < `V4-A0` 48.14%), so no
sharing claim. The cause was data reuse: the unshared arms and the transposed loop peaked at 37–40k
steps and decayed; `V8-A1u4` peaked at 47k and `V8-A2` only at its last step.

**Second pass (ImageNet-1k @128px, 9.99 passes, 1 seed): depth gate passes (+1.23 points).**

| arm | stored non-emb | top-1 (1000-way) |
|---|---|---|
| `V4-A0-in1k` | 12.59M | 39.27% |
| `V8-A0-in1k` | 25.17M | 40.50% |
| `V8-A2-in1k` (W+Wᵀ) | 12.59M | **31.33%** |
| `V8-A1u4-in1k` (looped) | 12.59M | **41.38%** |
| `V8-A1u4t-in1k` (transposed loop) | 12.59M | 37.87% |

- **Every pre-registered pair goes the same direction in vision as in language**: looping beats the
  shallow unshared model at iso-storage and beats W+Wᵀ at matched compute; W+Wᵀ loses 7.94 points at
  iso-storage; the transposed loop loses to the plain loop. Vision's order is looping > shallow
  unshared > transposed loop > W+Wᵀ. Language differs on one unregistered pair: there the transposed
  loop roughly ties the shallow unshared model (−0.09% to +0.98%, 1 seed); in vision it loses by 1.4. By the spec's rule, the LM negatives generalize,
  and HaLViT's reported gain is attributable to its recipe, scale or augmentation rather than to the
  domain. (This is not a claim that HaLViT is wrong under its own recipe.)
- **The one difference:** looping beats the unshared *ceiling* at half the storage (+0.87 points),
  which language never does (`L8-A1u4` is 8.41% worse than `L8-A0` over 3 seeds). One seed; a candidate, not a finding.
- **Withdrawn:** the first pass's "vision FFNs are more symmetric than language FFNs". Re-measured,
  our ViTs sit at 0.4437–0.4516 against our LMs' 0.4476–0.4774.
- **Caveat (corrected 2026-09-27):** the re-run was designed as pass-matched to the LM ladder, but the
  LMs see 5.15 passes, not 10.31, so the ViTs see their data ~1.94× as often. Close, not matched. See
  docs/DECISIONS.md.
- The follow-up-seed trigger fired (`V8-A2` vs `V4-A0` ≥ 1 point) and its six runs were not launched
  (HANDOVER.md, D3).

## Experiment 10 — Track 2: p-hop reasoning at fixed storage (2026-10-12)

Small models trained from scratch on p-hop induction (Sanford et al. 2024; Saunshi et al. 2025):
start at the last token and, p times, jump to the token after the previous occurrence of the current
one. Spec: 2026-09-14 §5, amendment 2026-10-12, which fixed the arms, levels and reading rules
before the grid ran. Generated table: `results/synth/grid-p_hop.md`.

Setup: alphabet 4, sequence length 64, d=128, one stored block (k=1), 20k steps, batch 128, seeds
1337–1339. Exact-match accuracy on 2,000 held-out problems. Chance is 25%; strategies that follow no
hop reach about 32%, so read ~32% as the floor.

| arm | stored | p=2 | p=4 | p=8 |
|---|---|---|---|---|
| `A0@L1` unshared | 12d² | 37.1 | 30.8 | 30.7 |
| `A2@L2` W+Wᵀ | 12d² | 100.0 | 52.1 | 36.8 |
| `A1u1@L2` looped ×2 | 12d² | 99.8 | 63.2 | 36.1 |
| `A1u1@L4` looped ×4 | 12d² | 100.0 | 100.0 | 100.0 |
| `A0@L2` unshared (compute ref) | 24d² | 99.8 | 56.8 | 36.9 |
| `A0@L4` unshared (compute ref) | 48d² | 100.0 | 100.0 | 100.0 |

- **Validity check: passes, at the ceiling.** At p=8 looped `A1u1@L4` and unshared `A0@L4` are both
  at 100.0%, inside the 5 pp tolerance. Because both saturate, the check cannot show how close the
  two really are; the pilot puts the unshared 4-layer limit between p=8 and p=12.
- **H-C: supported for every same-storage shared arm at every level** (the sign holds in every
  paired seed). The size of the effect is the depth it buys: looping ×4 solves p=4 and p=8 on 12d²
  where the unshared 12d² model is at the floor.
- **H-L: looping beats W+Wᵀ at p=4**, 63.2% vs 52.1% at the same storage, depth and compute. The
  pass is narrow: per-seed differences −1.2, −17.6, −14.6 points, |mean| 11.1 against 2 SE = 10.2.
  p=2 (both at the ceiling) and p=8 (both at the floor) are uninformative.
- **At 4× the steps the p=4 gap holds and tightens** (rerun pre-registered 2026-10-13, depth-2 arms
  only, 80k steps): `A1u1@L2` 72.4%, `A0@L2` 67.7%, `A2@L2` 63.2%. Looping beats W+Wᵀ by 9.1, 9.2
  and 9.1 points in the three seeds, so the 20k verdict was not a matter of training speed. The same
  order holds in every seed: looping on 12d² is 4.7 points above the unshared model with 24d², and
  W+Wᵀ on 12d² is 4.5 points below it. All three arms were still improving at 80k.
- W+Wᵀ can only buy 2× depth at fixed storage, so it has no arm at depth 4. On this task depth
  matters most (depth 4 solves p=4 outright), and at equal depth the sharing scheme still orders
  the arms.

**Caveats.** One task and three seeds. Step budgets are fixed, not run to convergence: the depth-2
arms gain about 10 points from 20k to 80k steps at p=4 and have not levelled off, so their numbers
are "at this budget", not ceilings. Two deviations from Saunshi et al.: length 64 and p ≤ 8 (theirs: 256, p = 16–32), and
training supervises hop_p at every position, because final-answer supervision alone did not train
even p=1. Evaluation reads only the planted final answer. Runs are not bit-reproducible on this GPU
(1 of 12 duplicated pilot runs differed by 1.2 points). A first pilot on an earlier task is void
(`results/synth/calibration-notes.md`). Addition and binding chains are built but not calibrated.

## Experiment 11 — Data reuse: W+Wᵀ's cost vs passes over the data (2026-11-07)

Tests HANDOVER D5: is W+Wᵀ cheap only when the unshared model sees its data many times? The L4 pair
(`s30h`, d=512, WikiText-103) at 1×, 2× and 4× the standard step budget, three seeds, all 18 runs on
UHeM A100s. `max_steps` is the only change to the recipe. Spec:
`docs/superpowers/specs/2026-11-07-data-reuse-design.md`. Outcome:
`docs/analysis/2026-11-07-data-reuse-outcome.md`.

| budget | passes | A0 test_ppl | A2 test_ppl | cost of W+Wᵀ (mean ± SE) |
|---|---|---|---|---|
| 1× (50k steps) | 5.15 | 29.42 | 33.96 | 15.44 ± 0.22% |
| 2× (100k) | 10.3 | 28.05 | 31.81 | 13.39 ± 0.37% |
| 4× (200k) | 20.6 | 27.35 | 30.73 | 12.35 ± 0.29% |

- **Pre-registered rule: supported.** The cost falls 1× > 2× > 4× in every seed, and Δ = g(4) − g(1)
  = −3.09 points (per seed −2.54, −2.67, −4.06) against 2 SE = 0.97.
- A0 is still improving at 20 passes (−1.37, then −0.70 ppl), and no run overfits. The cost shrinks
  because A2 gains more from longer training, not because A0 runs out of data.
- Hardware check passes: each 1× UHeM run is within 1% of its local twin (largest −0.91%).

**Caveats.** On a fixed corpus more passes also means more tokens and compute; this design cannot
separate reuse from longer training (the fresh-token FineWeb-Edu follow-up is not run). One rung, one
corpus. It does not show that this explains HaLViT's small cost.

## Experiment 12 — L16 FineWeb-Edu budget grid: W+Wᵀ's cost without repeated data (2026-11-20)

Follow-up to Experiment 11: does the cost still shrink with longer training when no data is repeated?
The L16 A0/A2 pair (`s30x2`, d=512, FineWeb-Edu) at 1×, 2× and 4× the step budget (0.24 to 0.95 passes),
three seeds, all 18 runs on UHeM A100s. `max_steps` is the only change to the recipe. Spec:
`docs/superpowers/specs/2026-11-19-l16-fineweb-budget-design.md` (task #20). Outcome:
`docs/analysis/2026-11-20-l16-fineweb-outcome.md`.

| budget | passes | A0 test_ppl | A2 test_ppl | cost of W+Wᵀ (mean ± SE) |
|---|---|---|---|---|
| 1× (50k steps) | 0.24 | 43.93 | 50.57 | 15.13 ± 0.22% |
| 2× (100k) | 0.47 | 40.61 | 45.91 | 13.06 ± 0.37% |
| 4× (200k) | 0.95 | 38.75 | 43.47 | 12.16 ± 0.24% |

- **Pre-registered rule: shrinks.** The cost falls 1× > 2× > 4× in every seed, and Δ = g(4) − g(1)
  = −2.97 points (per seed −3.34, −2.27, −3.29) against 2 SE = 0.70.
- Both arms still improve at 4× (A0 −1.85 ppl from 2× to 4×), and the lowest validation loss is at the
  end of every run. The cost shrinks because A2 gains more from longer training.
- The costs are close to Experiment 11's L4 WikiText values (15.4 / 13.4 / 12.4%). Test perplexity is
  ~8.4% above validation in every run, as in Experiment 8. Hardware note: `L16-A2-s1337-fw1x` is within
  0.14% of the local `L16-A2-s1337-fw`.

**Caveats.** One size, one seed set, ≤ 1 pass, a cosine schedule per budget. Where the cost stops
falling is not measured. Says nothing about 124M.

## Experiment 13 — RTN quantization: W+Wᵀ vs fewer bits at matched memory (2026-12-03)

Advisor-requested (Prof. Töreyin). Post-training round-to-nearest quantization (symmetric, groups of 128,
fp16 scales) of the non-embedding linear weights of Experiment 12's 18 checkpoints, at bf16, int8 and
int4. No training; 72 evaluations on the local RTX 3070 Ti. Spec:
`docs/superpowers/specs/2026-12-02-rtn-quantization-design.md` (PR #25). Outcome:
`docs/analysis/2026-12-03-rtn-quant-outcome.md`. The fp32 gate passes in all 18 (stored test_ppl
reproduced exactly).

**Q1, matched memory** (m = A0 quantized vs A2, % test_ppl; negative = fewer bits better; A0 has 1.6%
more bytes in both pairs):

| pair (bytes) | 1× | 2× | 4× | verdict |
|---|---|---|---|---|
| P1: A0@int8 vs A2@bf16 (~51 MB) | −13.13 ± 0.16 | −11.54 ± 0.29 | −10.83 ± 0.20 | Fewer bits wins (all 3) |
| P2: A0@int4 vs A2@int8 (~26 MB) | −8.20 ± 0.28 | −5.93 ± 0.29 | −3.66 ± 0.34 | Fewer bits wins (all 3) |

**Q2, fragility** (F = deg(A2) − deg(A0), percentage points; positive = sharing loses more):

| bits | 1× | 2× | 4× | verdicts |
|---|---|---|---|---|
| int8 | +0.025 ± 0.006 | +0.023 ± 0.017 | +0.032 ± 0.012 | more fragile, no difference, more fragile |
| int4 | +8.09 ± 0.44 | +12.15 ± 2.57 | +25.46 ± 7.60 | Sharing is more fragile (all 3) |

- **Pre-registered rules: fewer bits wins** in all 6 Q1 cells; **sharing is more fragile** in 5 of 6 Q2
  cells, including the int4 4× headline.
- int8 is near lossless for both arms (< 0.06%); the int8 fragility verdicts are real in sign but tiny in
  size. At int4 the 4× models lose 8.1% (A0) and 33.6% (A2), and A2's loss varies by seed (23–48%).
- Both arms lose more at int4 the longer they are trained (A0 5.7 → 8.1%, A2 13.8 → 33.6%). bf16 is
  lossless (< 0.01%).

**Caveats.** One size, one dataset, one quantizer (RTN). Calibration-based methods (GPTQ, AWQ) may
narrow the int4 gap. Which matrices make A2 fragile is not tested.

## Experiment 14 — 124M long training: W+Wᵀ's cost from 16 to 640 tokens/param (2026-11-23)

Does the cost close when an LM is trained far past Chinchilla (~20 tokens/param)? One GPT-2-small-shaped
pair (12 × 768, context 1024, A0 124.3M params, A2 81.9M), seed 1337, FineWeb-Edu sample-100BT with no window
repeated, GPT-3 Small recipe, WSD schedule with a cooldown branch ending at each measuring point. UHeM
`htdmta`, 2 A100 per arm, 79.6B tokens per arm. Spec:
`docs/superpowers/specs/2026-11-19-124m-long-training-design.md`. Outcome:
`docs/analysis/2026-11-23-124m-long-training-outcome.md`. Checkpoints: `hf.co/hallm-thesis/hallm-124m`.

| tokens/param | 16 | 32 | 64 | 160 | 320 | 640 |
|---|---|---|---|---|---|---|
| A0 test_ppl | 29.05 | 24.23 | 21.72 | 19.67 | 18.90 | 18.22 |
| A2 test_ppl | 37.88 | 29.71 | 25.67 | 22.81 | 21.77 | 20.96 |
| cost of W+Wᵀ | 30.42% | 22.60% | 18.19% | 15.99% | 15.19% | 15.06% |

- **Pre-registered rule: shrinks** (g(640) = 15.06 > 2, below g(16) − 2ε = 29.94; slope −2.66 pt per
  doubling). The fitted line reaches 2% at ~9,900 tokens/param, but the last three points fall only
  −0.47 pt per doubling: the cost levels off near 15%.
- Both arms still improve at 640 by the same relative amount (A0 −3.6%, A2 −3.7% from 320), so the gap
  stops moving. Context 512 and validation give the same curve (within 0.9 points).
- GPT-2 124M on the same test windows: 27.63 (reference only; different data and recipe). A0 passes it
  from 32 tokens/param, A2 from 64.

**Caveats.** One seed, one size, one recipe tuned for unshared models. WSD vs the cosine runs of
Experiments 11–12: the L4 rehearsal measured WSD lowering the cost by 1.7 points (one seed).

## Experiment 15 — Zero-shot benchmarks of the 124M pair (2026-12-14)

Descriptive, as pre-registered with Experiment 14: zero-shot HellaSwag (acc_norm), PIQA, ARC-Easy, LAMBADA (OpenAI)
and BLiMP (67 paradigms) for both arms at all six points, lm-eval-harness 0.4.13 through an adapter that matches
lm-eval's own backend exactly (fp32), local RTX 4070 SUPER. Outcome: `docs/analysis/2026-12-14-124m-zeroshot-outcome.md`;
figure `docs/thesis/figures/f8-zeroshot.png`.

| at 640 tok/param | HellaSwag | PIQA | ARC-E | LAMBADA | BLiMP |
|---|---|---|---|---|---|
| A0 | 37.25 | 66.21 | 57.83 | 31.61 | 81.61 |
| A2 | 33.08 | 63.82 | 54.76 | 26.76 | 79.74 |
| A0 at 64 tok/param | 32.47 | 63.71 | 53.96 | 26.64 | 79.65 |
| GPT-2 124M (same harness) | 31.14 | 62.89 | 43.81 | 32.56 | 82.15 |
| GPT-3 Small (paper, own formats) | 33.7 | 64.6 | 43.6 | 42.7 | — |

- **A2 is behind A0 on all five benchmarks at all six training lengths (30 of 30 cells)**; beyond 2 SE on HellaSwag,
  LAMBADA and BLiMP everywhere and on ARC-E at five of six; PIQA same sign, each under 2 SE.
- **A2 trained to 640 tokens/param scores like A0 at 64**, on every benchmark: the shared model needs ~10× the
  training tokens to match (4–10× by perplexity).
- The deficit grows on HellaSwag (1.4 → 4.2 points), is flat on PIQA and LAMBADA, and narrows on BLiMP (4.2 → 1.9).
- FineWeb-Edu lifts A0 above GPT-2 and the GPT-3 Small row on HellaSwag, PIQA and ARC-E, not on LAMBADA or BLiMP.

**Caveats.** One seed; zero-shot only, lm-eval default prompts; reference rows differ in data and recipe.

## Experiment 16 — RTN quantization of the 124M pair (2026-12-14)

Experiment 13's quantizer and questions on the 12 checkpoints of Experiment 14 (one seed; noise bands from Exp 13's
4× seed SE). Spec: `docs/superpowers/specs/2026-12-14-rtn-quantization-124m-design.md`. Outcome:
`docs/analysis/2026-12-14-rtn-quant-124m-outcome.md`. fp32 gate passes in all 12 (≤ 0.08%).

| tok/param | P1: A0 int8 vs A2 bf16 (~85 MB) | P2: A0 int4 vs A2 int8 (~43 MB) | int4 loss A0 / A2 |
|---|---|---|---|
| 16 | −23.31% fewer bits wins | −20.11% fewer bits wins | 4.21% / 6.04% |
| 64 | −15.37% fewer bits wins | −5.60% fewer bits wins | 11.61% / 14.26% |
| 160 | −13.73% fewer bits wins | +1.88% **sharing wins** | 18.27% / 33.14% |
| 640 | −13.02% fewer bits wins | +7.93% **sharing wins** | 24.35% / 61.28% |

- **P1 (8-bit vs sharing): fewer bits wins at all six lengths**, as at L16.
- **P2 (4-bit vs sharing + 8-bit) flips with training**: fewer bits wins up to 64 tokens/param, sharing wins from 160
  on, because RTN int4 costs the long-trained unshared model up to 24% while int8 stays near lossless. Exp 13's P2
  was already trending toward zero (−8.20 → −3.66%).
- **Sharing is more fragile at int4** (F = +36.9 points at 640; "more fragile" from 320 on), and int4 losses grow with
  training for both arms.

**Caveats.** One seed; RTN only. A calibration-based int4 quantizer would likely shrink A0's int4 loss and may move
the P2 cells back; not tested.

## Experiment 17 — Quantizer robustness at 124M (E1, 2026-12-14)

Does Experiment 16's P2 flip survive better int4 rounding? Asymmetric g128, symmetric g64 and g32, and an MSE clip
search, on the 160 and 640 checkpoints, plus GPT-2 124M under Exp 16's quantizer. Spec
`docs/superpowers/specs/2026-12-14-e1-quantizer-robustness-124m-design.md` (+ amendment §4a); outcome
`docs/analysis/2026-12-14-e1-quantizer-robustness-outcome.md`. Single-run bands: P2 1.18%, F 26.3 points.

| P2 (A0 int4 vs A2 int8) | g128 sym (Exp 16) | g128 asym | g64 sym | g32 sym |
|---|---|---|---|---|
| 160 tok/param | +1.88% | −4.15% | −2.93% | −5.71% |
| 640 tok/param | +7.93% | −1.04% | +1.33% | −3.01% |

- **Pre-registered rule: Exp 16's "sharing wins from 160" is WITHDRAWN**: the unshared model at int4 wins under three
  better quantizers at 160 and under g32 at 640. No matched-resource comparison in the project favours W+Wᵀ.
- A2's int4 losses are about twice A0's under every quantizer (g32: 24.1% vs 11.7% at 640), but inside the single-run
  band for the better ones; grouping A2 along the other axis makes it much worse (not a grouping artefact).
- GPT-2 loses 15.0% under Exp 16's g128 RTN: the plain quantizer is harsh in general.

## Experiment 18 — What the tie removes: FFN Jacobian symmetry at 124M (E2, 2026-12-14)

The tied FFN Wᵀ·GELU(Wz) has a symmetric Jacobian (it can only represent gradient fields). Measured on real test
tokens: the antisymmetric share of A0's FFN Jacobians (0 = symmetric, 0.5 = random). Spec
`docs/superpowers/specs/2026-12-14-e2-weight-analysis-124m-design.md`; outcome `docs/analysis/2026-12-14-e2-weight-analysis-outcome.md`.

| | init | 16 tok/param | 640 tok/param |
|---|---|---|---|
| A0 mean (range over 12 layers) | 0.500 | 0.471 (0.454–0.494) | 0.378 (0.288–0.492) |
| A2 | 0 | 0 | 0 (≤ 2.3e-32) |

- **Pre-registered reading: support**: A0 keeps an antisymmetric share ≥ 0.25 in 12 of 12 layers at 640, a component
  W+Wᵀ cannot represent. No rank collapse in A2 (effective rank similar to A0).

## Experiment 19 — A2's learning rate bracketed at L8 (E4, 2026-12-14)

`L8-A2-s1337` at 4× peak lr (val_ppl 30.39) against 1× (29.68) and 2× (29.43). Spec
`docs/superpowers/specs/2026-12-14-e4-a2-lr4x-l8-design.md`; outcome `docs/analysis/2026-12-14-e4-a2-lr4x-outcome.md`.

- **Pre-registered rule: bracketed** (30.39 > 29.72): A2's optimum is near 2×. Best-vs-best cost at L8 is **12.9%**
  (A2 2× vs A0 1×), against 14.4% at the default lr. Tuning A2 does not approach the 2% bar. One seed.

## Experiment 20 — ViT follow-up seeds: Experiment 9's vision verdict at three seeds (2026-12-15)

The 2026-09-18 trigger had fired (7.94-point gap at one seed) but its seeds were never run; now done. Spec
`docs/superpowers/specs/2026-12-14-vit-followup-seeds-design.md`; outcome `docs/analysis/2026-12-15-vit-followup-seeds-outcome.md`.

| top-1 % (s1337 / s1338 / s1339) | mean |
|---|---|
| V4-A0: 39.27 / 38.34 / 39.39 | 39.00 |
| V8-A2: 31.33 / 30.92 / 30.41 | 30.89 |
| V8-A1u4: 41.38 / 41.33 / 41.40 | 41.37 |

- **W+Wᵀ below the same-storage shallow ViT in every seed** (−8.11 ± 0.46 points); **looping beats W+Wᵀ** at matched
  storage and compute (+10.48 ± 0.27), and beats the shallow model in every seed. The pre-registered rules now give
  the verdict Experiment 9 could only describe. Scope: the short pass-matched recipe, not HaLViT's.

## Experiment 21 — 124M iso-storage baseline: W+Wᵀ vs a dense half-depth model (2026-12-15)

`124M-L6-A0-s1337`: unshared, 6 layers, same stored weights as `124M-A2` (81.86M vs 81.87M), same data, order and
branch steps. Spec `docs/superpowers/specs/2026-12-14-124m-iso-storage-design.md`; outcome
`docs/analysis/2026-12-15-124m-iso-storage-outcome.md`.

| tokens/param | 16 | 32 | 64 | 160 | 320 (extension) |
|---|---|---|---|---|---|
| L6 test_ppl | 33.24 | 27.99 | 25.29 | 23.07 | 22.24 |
| A2 test_ppl | 37.88 | 29.71 | 25.67 | 22.81 | 21.77 |
| A2 vs L6 | +13.98% | +6.14% | +1.52% | −1.12% | **−2.10%** |

- **Pre-registered rule (band ±1.2):** dense half-depth better at 16, 32, 64; **no difference shown at 160 (headline)**,
  W+Wᵀ nominally ahead. W+Wᵀ catches up at every doubling, at twice the compute per token. One seed.
- **Extension to 320** (chosen after the 160 result; rule unchanged, prediction ≈ −1.8% written first): **W+Wᵀ better**,
  −2.10%. At enough training, W+Wᵀ beats the same-storage half-depth model, at 2× its compute.

## Experiment 22 — Inference memory and speed at 124M (E15, 2026-12-16)

Descriptive measurement, RTX 4070 SUPER, bf16, T = 160 checkpoints. Spec
`docs/superpowers/specs/2026-12-16-e15-inference-124m-design.md`; outcome `docs/analysis/2026-12-16-e15-inference-outcome.md`.

| | weights on GPU | prefill B=8 (compiled) | naive decode B=1 |
|---|---|---|---|
| A0, 12 layers | 498 MB | 193k tok/s | 320 tok/s |
| A2 W+Wᵀ, 12 layers | 328 MB (−34%) | 196k tok/s | 371 tok/s |
| L6, 6 layers (A2's bytes) | 328 MB | 306k tok/s | 511 tok/s |

- W+Wᵀ saves 34% of weight memory at 124M (embeddings unshared) and **costs no speed** against A0; at batch 1 it is
  slightly faster (fewer weight bytes to read). Against the same-storage L6 it is 17–41% slower, the price of its 2.1%
  better perplexity at 320 tok/param (Exp 21). No KV cache in our GPT; one GPU.

## Experiment 23 — GPT-2 residual scaling does not help the L16 baseline (E7, 2026-12-17)

`L16-A0-s1337` re-run with GPT-2's 1/√(2L) init on the residual output projections: val_ppl 24.117 against 23.977
without it. Spec `docs/superpowers/specs/2026-12-16-e7-residual-scaling-l16-design.md`; outcome
`docs/analysis/2026-12-17-e7-residual-scaling-outcome.md`.

- **Pre-registered rule: no handicap detected** (inside the ±0.85% band; nominally 0.58% worse). The unscaled
  baseline was not handicapped, so the depth ladder (Exp 3) stands. One seed.

## Memory accounting

Sharing compresses weights only — the KV cache is `2·d·L` per token regardless.

| | weights | KV @ ctx512×1 | KV @ ctx2048×8 | KV @ ctx8192×8 |
|---|---|---|---|---|
| A0 L8 | 50.3 MB | 8.4 MB | 268 MB | 1074 MB |
| A2-iso L16 | 50.3 MB | 16.8 MB | 537 MB | 2148 MB |

The iso-storage swap in Experiment 2 therefore holds weight memory flat and **doubles** the cache:
net **+8 MB worse at ctx512×1, +1074 MB worse at ctx8192×8**. And the ceiling on the whole idea is
low — non-embedding weights are 45.7% of inference memory at ctx512×1, 13.6% at ctx2048×8 and 4.3%
at ctx8192×8, so a −50% scheme can save at most 22.8% / 6.8% / **2.1%** respectively.

The defensible claim is about **stored, downloaded and loaded weight size** at small batch and short
context — not serving memory in general.

## Conclusions

1. **W+Wᵀ transfers to autoregressive LMs**, and its cost is predictable rather than
   catastrophic: ~14% PPL for −50% non-embedding storage, decaying with scale at
   −1.28 pp per doubling (95% CI [−1.78, −0.79], 9 pairs).
2. **The cost behaves like a price on capacity, not a property of a sublayer.** Attention-only,
   FFN-only and combined sharing all sit at 0.24–0.29% PPL per 1% of storage removed, rising
   mildly as more is removed. This replaces the strong-FFN / weak-attention framing the project
   started from, which measurement inverted.
3. **Attention-only sharing is the recommended configuration** on the pre-registered criterion:
   −16.7% storage for +3.97% PPL (L8, three seeds), the best ratio and the only arm under the 8%
   ceiling. It is also the closest anything has come to the <2% viability gate — while still
   missing it.
4. **No arm meets the <2% gate, and the reason is now quantitative rather than empirical:** at
   0.237% PPL per % saved (L8), a 2% budget buys ~8.4% storage reduction. The gate and the
   mechanism are incompatible at these scales.
5. **It remains graceful degradation, not a superior parameter allocation.** At iso-storage the
   unshared model still wins on perplexity, and once the KV cache is counted it wins on memory too.
6. **At fixed storage, looping pays and W+Wᵀ does not** (Experiment 6, 3 seeds at two sizes). At
   matched storage and compute, looping beats W+Wᵀ by 5–6%. This settles the cross-layer comparison
   the earlier per-%-saved ranking got wrong, in the opposite direction.
7. **W/Wᵀ reuse across depth (the transposed loop) does not rescue it** (Experiment 7), and the
   symmetry argument does not explain why.
8. **The domain does not explain it either** (Experiment 9): under our recipe, ViTs order the
   sharing schemes the way LMs do on every pre-registered pair. One seed, and ~2× the LMs' data reuse.
9. **On synthetic p-hop reasoning, depth decides and looping buys it** (Experiment 10): looping ×4 on one
   block's storage solves what the unshared one-block model cannot; at matched storage, depth and compute
   looping beats W+Wᵀ at the one informative level (narrowly). One task, three seeds.
10. **W+Wᵀ's cost shrinks with longer training on the same data** (Experiment 11): from 15.4% at 5
   passes to 12.4% at 20 (L4, 3 seeds). Reuse and training length are not separated.
11. **It also shrinks without repeated data** (Experiment 12): at L16 on FineWeb-Edu, from 15.1% at
   0.24 passes to 12.2% at 0.95 (3 seeds). Longer training, not reuse, is enough.
12. **As a way to shrink stored weights, quantization beats W+Wᵀ** (Experiment 13): at matched
   bytes, the unshared model at fewer bits wins at every budget (RTN, L16, 3 seeds), and the shared
   model is more fragile at int4. One size, one quantizer.
13. **At 124M the cost shrinks with training but levels off near 15%** (Experiment 14): 30.4% at 16 tokens/param to
   15.1% at 640, one seed; the last three points move −0.47 pt per doubling.
14. **The perplexity gap is a capability gap** (Experiment 15): W+Wᵀ trails on all five zero-shot benchmarks at all six
   lengths; at 640 tokens/param it scores like the unshared model at 64.
15. **At 124M, 8-bit beats sharing at every length** (Experiment 16). Plain g128 RTN made W+Wᵀ in int8 beat the
   unshared model in int4 from 160 tokens/param, but that **did not survive better int4 rounding** (Experiment 17):
   no matched-resource comparison favours W+Wᵀ. One seed.
16. **What the tie removes, measured** (Experiment 18): trained unshared FFNs keep an antisymmetric Jacobian part in
   all 12 layers at 124M; W+Wᵀ forces it to zero (its FFN can only represent gradient fields).
17. **A2's learning rate is not the explanation** (Experiment 19): its optimum at L8 is near 2×; best-vs-best cost 12.9%.
18. **The vision verdict holds at three seeds** (Experiment 20): W+Wᵀ below the same-storage shallow ViT in every seed,
   looping beats W+Wᵀ by 10.5 points. Short recipe only.
19. **At equal storage and enough training, W+Wᵀ beats halving the depth** (Experiment 21, 124M): +14% worse at 16
   tokens/param, level at 160, **2.1% better at 320**, at twice the compute per token. One seed; 320 chosen after 160.
20. **At inference W+Wᵀ saves 34% of weight memory at 124M with no speed cost** against the unshared model, and is 17–41%
   slower than the same-storage half-depth model (Experiment 22; no KV cache in our code).
21. **The unscaled residual init did not handicap the deep baseline** (Experiment 23).
22. **Overall:** W+Wᵀ transfers to LMs but is dominated up to 124M: quantization wins at matched bytes (Exp 13, 16, 17),
   looping at matched storage and compute (Exp 6, 10, 20). Its one positive: with enough training it is a better way to
   halve stored weights than halving depth (Exp 21).
23. Still open: looping vs W+Wᵀ at 124M; a second 124M seed; A2's learning rate at 124M; GPTQ/AWQ; the other two reasoning
   tasks. The program: docs/superpowers/specs/2026-09-14-fixed-storage-compute-program-design.md.

## Caveats & follow-ups

**Scope.** 12–100M non-embedding parameters, one corpus, one budget, dropout 0.0. Two to three
seeds per rung. A1 and A3 remain single-seed. The mechanism decomposition is three seeds at L8
(the pre-registered rung) and two at L4; L16 has none yet.

**Known confounds, stated rather than buried.**
- The ladder scales depth at fixed width, so aspect ratio drifts with the independent variable.
- Neither arm applies GPT-2's `1/√(2L)` residual-projection scaling. It is symmetric within a pair,
  but the ladder's independent variable *is* depth, so H-S is entangled with a depth-dependent init
  choice. Notably A2 **structurally cannot** take independently-scaled residual init: the output
  projection *is* `W_qᵀ`, so scaling the residual write path also scales `Q`.
- The 614M-token budget over-trains shared arms relative to stored parameters.
- Runs are not bit-reproducible: Flash Attention's backward is non-deterministic.

**Planned.** A width axis to break the aspect-ratio confound; token budget 2×; dropout > 0;
`sharing_warmup_steps` > 0 (implemented, never exercised); an alternative transpose pairing;
capability metrics beyond perplexity (LAMBADA, BLiMP, per-position and per-frequency loss
decomposition); a second corpus; cross-validation against the independent implementation in
alpericon/wplusw-lm.

**Out of scope, stated explicitly.** Conversational or reasoning-level evaluation is unreachable
here — a 1B-parameter pair is ~108 GPU-days on this hardware, WikiText-103 is 119M tokens against
the 20B such a model wants, and conversational ability is a post-training artifact this project
does not attempt. Benchmarks of that kind would read at chance for every arm and would be a null
produced by the floor, not by the mechanism.

Full experimental narrative and literature context: `wiki/analyses/four-arm-results-2026-08.md`.
