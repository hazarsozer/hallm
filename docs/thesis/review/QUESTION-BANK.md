# Question bank: mock jury r1, chaired synthesis

Prepared 2026-12-14 from the eight persona reviews (`docs/thesis/review/r1/*.md`), the anonymised pool
(`pool.md`, 145 questions), the eight anonymous rankings (`r1/rank-*.md`) and the Borda aggregate (`ranking.md`).
All paths are relative to the repository root `/home/hazarsozer/Dev/hallm-team/thesis`. Every number below was
read from a result file or recomputed from one (scratch scripts: ladder, 124M fits, cluster scores); jurors'
arithmetic was not trusted.

**This file is review material, not report text.** The answer notes are facts and reasoning for the two of you
to say in your own words. Do not paste them into the report (faculty rule on generative AI, see cluster 20 and
FIXES.md G1).

**How clusters were scored.** Score = best Borda score of any member question + number of distinct personas
who raised a member. Vote splitting penalises questions that many jurors asked in different words (the data-reuse
contradiction, cluster 22, is in every content reviewer's weak-spot list but scores only 15). Where that happens it
is said in the cluster.

Status key: **ANSWERED-BY-EVIDENCE** (existing files answer it; you only need to say it), **PARTLY** (part answered,
part conceded or untested), **OPEN** (needs a new measurement or an outside source; see EXPERIMENTS.md).

---

## Premise check summary

Every factual premise checked across the top 30 clusters, with the verdict and the evidence. "Report" means
`docs/thesis/report/`.

| # | Premise (question) | Verdict | Evidence |
|---|---|---|---|
| P1 | 80k p-hop: looping beats W+Wᵀ by 9.1 / 9.2 / 9.1 points (Q093) | CONFIRMED | `results/synth/synth-p_hop-p4-L2-{A1u1,A2}-s133{7,8,9}-80k.json`: 70.85−61.75 = 9.10, 73.20−64.05 = 9.15, 73.10−63.95 = 9.15 |
| P2 | The tight spread suggests a bug: same checkpoint or stream reused (Q093) | WRONG | Same 9 files: distinct final accuracies and train losses per seed (A2: 61.75 / 64.05 / 63.95; losses 0.098 / 0.081 / 0.067); all scored on one shared eval stream (`eval_seed` 999, 2,000 problems), so item noise is shared within a seed |
| P3 | A2 improves at 2× LR (29.68 → 29.43) while A0 degrades (Q137, Q110) | CONFIRMED | `results/runs/L8-A2-s1337{,-lr2x,-lrhalf}.json` val 29.677 / 29.429 / 31.590; `L8-A0-s1337{,-lr2x,-lrhalf}.json` 26.061 / 26.508 / 26.663 |
| P4 | Best-vs-best LR moves the L8 cost to at most 12.9% (Q137) | CONFIRMED | 29.429 / 26.061 = +12.92% (val, seed 1337) |
| P5 | No LR check of any kind at 124M (Q137, Q108) | CONFIRMED | Report Ch4 l.195–198, Ch5 l.545–546; spec `docs/superpowers/specs/2026-11-19-124m-long-training-design.md` l.25 |
| P6 | Quantizer is symmetric, zero-point-free, fp16 absmax scale, g128, no clipping search, 15 int4 levels (Q010, Q015) | CONFIRMED | `src/hallm/quant.py` l.33–46 (qmax = 7 → levels −7…7) |
| P7 | g128 int4 RTN on a GPT-2-class 124M "usually costs a few percent" (Q015) | PARTLY | Not measurable from our files (no GPT-2 int4 run exists). Our own A0 loses 4.21% at 16 tok/param but 24.35% at 640 (`results/quant124m/124M-A0-s1337-tpp{16,640}.json`) |
| P8 | GPT-2 124M was trained on 300B+ tokens (Q098) | WRONG | 300B is GPT-3 Small; GPT-2 used WebText (flagged in `r1/rank-systems.md`) |
| P9 | int4 groups run along the reduction axis for W but along the output axis for the Wᵀ role (Q115, Q062, Q071) | CONFIRMED | `quant.py` l.41 (`reshape(-1, group)` on the stored last dim); `src/hallm/model/sharing.py` l.63–64 (FFN down role uses `self.w.t()`), l.114 (`V = w_kv.t()`), l.137 (`Out = w_q.t()`). A0's `nn.Linear` weights are (out, in), so every A0 group runs along the input |
| P10 | "Levels off" was not pre-registered; the rule could not detect a plateau (Q140, Q067, Q089) | CONFIRMED | Report Table 3-3 124M row; spec 2026-11-19 §3; outcome `docs/analysis/2026-11-23-124m-long-training-outcome.md` §2 |
| P11 | Last-three-point slope is −0.47 per doubling, from one seed and branches of one main run (Q067) | CONFIRMED | Recomputed −0.465 from `results/quant124m/*` `stored_test_1024`; `plan.json` on the Hub shows all branches leave one main run |
| P12 | N_eff ≈ 74M from Chinchilla constants, below A2's 81.9M (Q140) | PARTLY | Arithmetic reproduces (73.9M), but A = 406.4, α = 0.34 were fitted on other data and tokenizer; do not repeat this number |
| P13 | Per stored parameter, W+Wᵀ gets less efficient with size: ρ ≈ 0.89 → 0.74 (Q125, one seed, reconstructed L4-A0) | CONFIRMED | Recomputed on all three seeds from `results/runs/L{4,8,16}-{A0,A2}-s133*.json`: ρ at L8 0.893 / 0.856 / 0.884, at L16 0.743 / 0.669 / 0.769 |
| P14 | Halving the dense model costs ~12% (L8→L4) and ~8.6% (L16→L8), i.e. 0.24 and 0.17 per % (Q095, Q029, Q045) | CONFIRMED | Same files: L4-A0 / L8-A0 −1 = +11.83 / +12.09 / +12.08% (mean of means +12.00%); L8-A0 / L16-A0 −1 = +8.69 / +8.29 / +8.76% (+8.58%) |
| P15 | "Halving depth costs about 11.5%", L4-A0 ≈ 29.05 (Q066) | PARTLY | +12.0% read upward (L4 over L8) or −10.7% read downward; L4-A0 seed 1337 is 29.143, not 29.05 |
| P16 | The ladder fit predicts ≈11.8% at 85M non-embedding (Q016, Q144) | PARTLY | Fit gives 11.93% at 84.95M, but the fit is at 8–16 tok/param, cosine, 12k batch, so it predicts nothing for 124M at 160–640 (`r1/rank-scaling.md`) |
| P17 | At equal tok/param the 124M cost is far above the ladder (Q016, Q111, Q043) | CONFIRMED | 124M at 32 tok/param 22.60% vs L16 4× (32.2 tok/param) 12.16%; step-aligned 15.99% (124M, 37,945 steps) vs 15.13% (L16, 50k) — report Table 5-17, 5-16, l.568 |
| P18 | The H-S CI from nine seed pairs is pseudo-replicated (Q099, Q135) | CONFIRMED | OLS on 9 points: slope −1.285, 95% CI [−1.78, −0.79]; on the 3 rung means (df 1): CI [−3.89, +1.32], crosses zero. Within-seed slopes −1.15 / −1.09 / −1.62, t(2) = 7.6, CI [−2.01, −0.56] |
| P19 | ε = 0.24 is the SE of a three-seed mean applied to single runs (Q072, Q118, Q008) | CONFIRMED | Report Table 5-16 (12.16 ± 0.24); per-seed SD = 0.24·√3 = 0.42; band for two single values ≈ 2·√2·0.42 = 1.18 |
| P20 | At 160 tok/param int4 fragility F = 14.87 misses 2 SE = 15.2 (Q008) | CONFIRMED | Table 5-23: 33.14 − 18.27 = 14.87; 2 × 7.60 = 15.20 |
| P21 | The 124M quantization extension was pre-registered the same day, after the 124M and L16 results were known, with no directional prediction (Q008) | CONFIRMED | Commits 8e93fc1 (prereg, 2026-12-14 15:23) and de192a7 (results, 16:45); spec `2026-12-14-rtn-quantization-124m-design.md` §5–6 has rules only |
| P22 | "The stated reason for dropping 1/√(2L) is wrong" (Q103) | PARTLY | Report Ch4 l.22–23 is literally true for weight-init scaling, but a branch multiplier on the residual write would scale the output without the queries; `src/hallm/model/gpt.py` l.8–10 shows the omission began as a deferral, justified later in spec `2026-08-20-research-program-design.md` l.88–91 |
| P23 | The no-scaling choice was made because A2 cannot take it (Q114) | PARTLY | Same sources: deferred first, rationalised later |
| P24 | The advisor co-authored HaLViT (Q102) | CONFIRMED | `docs/thesis/report/references.bib` l.5: Koyun, Onur Can and Töreyin, Behçet Uğur |
| P25 | "The report never says so" (Q102) | PARTLY | Only the bibliography entry; no disclosure sentence anywhere in the text (grep) |
| P26 | ViT study is one seed; the follow-up trigger fired; the six runs were not launched (Q028) | CONFIRMED | Report Ch5 l.438–439; and stronger: spec `2026-09-18-vit-pass-matched-design.md` l.159 ("No verdict is claimed from this pass") and l.287–288 ("the §6 trigger is the only path to a verdict") |
| P27 | ViTs at 39–41% top-1, ~10 passes, 112 px crop/flip, no arm overfits (Q035, Q113) | CONFIRMED | Report Table 5-12, l.391; `results/runs/V*-in1k.json` |
| P28 | "One point at 2×" for HaLViT is not a controlled ViT twin (Q039, Q064) | CONFIRMED | Report Ch2 l.150–156: the headline is HaLViT-T² 11.1M vs PVTv2-B1 14.0M (different architectures); the one-point figure matches the ResNet50 pair (75.1 vs 76.1) |
| P29 | Ch5 Discussion and Ch6 contradict each other on data reuse (Q001, Q032, Q143, Q119) | CONFIRMED | Report Ch6 l.58–61 vs Ch5 l.770–773 |
| P30 | L10-A2attn ties L8-A0 "at equal storage" (Q042) | PARTLY | +0.16% (+0.05, +0.71, −0.29), but it stores 4% more (26.23M vs 25.17M, Ch4 l.124) |
| P31 | The L7 comparator stores 5% more than L8-A2attn (Q040) | CONFIRMED | 22.03M / 20.98M = 1.050 (Ch4 l.123; Table 4-1) |
| P32 | L4 per-% costs are 0.336 / 0.248 / 0.307 and cross-hardware noise is comparable to the 2.6-point effect (Q134) | PARTLY | Rates CONFIRMED (Table 5-5); the hardware comparison mixes units: 0.91% in perplexity moves g by ~0.9 points, a third of the effect |
| P33 | Composability: log-ppl costs A1 0.313, A2 0.130, A3 0.508, excess ≈ 6.7% (Q012) | CONFIRMED | ln(35.63/26.06) = 0.313, ln(29.68/26.06) = 0.130, ln(43.30/26.06) = 0.508; excess 0.065 nats = +6.7% |
| P34 | H-M2 residuals +1.04 / +1.51 / +2.42: mean 1.66, SE 0.41, t 4.1, TOST upper bound 2.84 (Q090) | CONFIRMED | Recomputed from Ch5 l.141 |
| P35 | p-hop H-L at 20k: t = −2.21, p ≈ 0.16 (Q057) | CONFIRMED | `results/synth/synth-p_hop-p4-L2-{A2,A1u1}-s133*.json`: −1.2, −17.65, −14.6 |
| P36 | W+Wᵀ beats the same-storage unshared model on p-hop (100.0 vs 37.1 at p = 2) (Q079) | CONFIRMED | Table 5-11; H-C "supported for every same-storage shared arm" (Ch5 l.326); contradicted by Ch5 l.754–756 |
| P37 | \|t\| > 2 at df 2 means p ≈ 0.18 (Q129) | CONFIRMED | p = 1 − 2/√6 = 0.18 |
| P38 | Seed 1338 has the largest cost at every rung (Q135) | CONFIRMED | Table 5-3 (15.60, 15.01, 13.42) and Table 5-8 (+2.60, +4.73) |
| P39 | Perplexity interpolation gives ≈7×, not 10× (Q033) | CONFIRMED | A2 at 640 (20.961) equals A0 at ≈89 tok/param by log-log interpolation between 64 (21.72) and 160 (19.67): factor 7.2 |
| P40 | A2 at 640 scores above A0 at 64 on all five benchmarks, so 10× is an upper bound (Q074) | CONFIRMED | Table 5-19: 33.08/32.47, 63.82/63.71, 54.76/53.96, 26.76/26.64, 79.74/79.65 |
| P41 | "Beyond 2 SE" uses the per-model SE, not the SE of the difference (Q056) | CONFIRMED | Table 5-20 caption, Ch5 l.603–604 |
| P42 | Embeddings are 67% of L4 and 32% of 124M; L4 1× is ≈49 tokens per non-embedding parameter (Q088, Q094) | CONFIRMED | Table 4-1: 25.99/38.58, 39.38/124.34; 614.4M / 12.59M = 48.8 |
| P43 | 124M uses a 43× batch at the same peak LR; T = 16 is 3,794 steps with 700 warmup (Q083) | CONFIRMED | 524,288 / 12,288 = 42.7; Hub `plan.json`: branch at 3,035, decay 759 (18% warmup, 62% stable, 20% cooldown) |
| P44 | Adding the WSD offset puts the plateau near 16.8% on a cosine footing (Q044) | PARTLY | 15.06 + 1.71 = 16.77, but the offset is one seed at L4, 16 tok/param; whether it transfers is unknown |
| P45 | 124M cost ≈ 280 A100-hours and ≈ 94B tokens, not 79.6B (Q030) | PARTLY | Wall clock 2026-11-20 04:39 → 11-23 02:53 = 70.2 h × 4 GPUs = 281 A100-h (upper bound); logs give 79.6B seen + 14.7B in discarded cooldowns = 94.3B processed per arm. 79.6B is the right "tokens seen" |
| P46 | Throughput per arm was never compared (Q060) | CONFIRMED (answerable) | Hub `metrics.jsonl`: median 398.7k tok/s (A0) vs 398.0k (A2); report says "about 409k" (Ch4 l.251), the pre-run benchmark |
| P47 | Whole-file reduction is 34% at bf16; embeddings ≈ 64% of the bytes at the P2 point (Q041, Q063) | CONFIRMED | (124.34 − 81.87)/124.34 = 34.2%; 78.8 MB bf16 embeddings vs 43.1 MB int8 linear |
| P48 | Weights are 4–46% of inference memory; 85 MB saved at 124M (Q017, Q070) | CONFIRMED | Ch5 l.188–189; Table 4-1 (169.91 − 84.97 MB) |
| P49 | Test perplexity sits 8.4% above validation, cause unknown (Q026) | CONFIRMED | Ch5 l.170–172, l.800–801; also g differs by 0.7–0.9 points between val and test at 124M (outcome 2026-11-23 §1 table) |
| P50 | Contribution split is a TODO (Q116, Q131) | CONFIRMED | Ch3 l.245 |
| P51 | GQA makes the K/V tie ill-typed; "incompatible with every deployed model" (Q107) | PARTLY | Type argument correct; the FFN tie and Q/O tie still apply |
| P52 | A dense iso-storage 124M costs ≈ 2/3 of A2's non-embedding FLOPs (Q073) | PARTLY | 6 vs 12 layers at d = 768 is 1/2 on non-embedding FLOPs; 2/3 only with the LM head counted |
| P53 | Tied FFN Jacobian WᵀDW is symmetric, so rotation share 0 is forced by algebra (Q018, Q022, Q053) | CONFIRMED | Derivation; report Ch5 l.291–293 reports the measured 0 without the reason |
| P54 | Wᵀ discards the part of F(Wx) outside col(W), so the argument shows only non-linearity (Q123) | CONFIRMED | Linear algebra (ker Wᵀ = col(W)^⊥); report Ch1 l.32–34, Ch2 l.133–137 |
| P55 | The tie's forward scales differ by 2× at init, specific to the tie (Q101, Q019) | WRONG | A0's W₁ and W₂ have the same N(0, 0.02²) init and fan-ins (`gpt.py` l.75–81), so this is not tie-specific (`r1/rank-halvit.md`) |
| P56 | HaLViT\* (67.6%) contradicts our "looping beats W+Wᵀ" in vision (Q055) | PARTLY | HaLViT\* stacks all layers (k = 1, with W+Wᵀ), closer to our A3/A1 than to A1u4 at k = L/2; our A1 costs +36.7% and A3 +66.2% (Table 5-1) |
| P57 | V8-A2 was within 1 point of V4-A0 at 101 passes (Q037) | CONFIRMED | 48.14 − 47.32 = 0.82 (Ch5 l.363–365) |
| P58 | A2 is more schedule-sensitive (−4.4% vs −2.9% from WSD) (Q137) | CONFIRMED | Table 4-3 |
| P59 | A second seed at short T was cheap; the borrowed band "had no power" (Q118) | PARTLY | 2–8B tokens per arm, CONFIRMED; "no power" is the wrong word, the threshold is lenient (`r1/rank-statistics.md`) |
| P60 | A0 at 64 in int8 matches A2 at 640 in bf16 at equal bytes (Q138) | PARTLY | Benchmarks equal (P40), but perplexity: A0@64 int8 21.715 vs A2@640 bf16 20.947, A0 3.7% worse (`results/quant124m/`) |
| P61 | Two allocations, "about 25k CPU-hours" spent after August (Q046) | PARTLY | 25,000 is the `htdmta` allocation; 17,492 used per Ch4 l.279; `htdm01` used ~8,450 (2,880 + 5,570) |

Tally: **CONFIRMED 41, WRONG 3, PARTLY 17** (61 premises).

---

## 1. No iso-storage baseline at 124M (score 74)

**Strongest phrasing (Q073).** "Your flagship 124M run tests the question you abandoned in September: A2 against
A0, which stores twice as much. Where is the unshared model with A2's bytes at 124M, or a looped one?"
Also: Q038, Q138, Q127. Asked by: scaling, systems, halvit.

**Premise check.** P52 PARTLY (1/2 not 2/3 of FLOPs), P60 PARTLY. The core premise (no iso-storage arm at 124M)
is CONFIRMED: report Table 5-17 has only A0/A2; Ch3 l.221–226 records that the fixed-storage 124M plan
(three arms, three seeds) was replaced by the training-length pair.

**Answer notes.**
- Concede the fact: the 124M pair answers "does the same-shape cost close with training", chosen after the data-reuse
  result (design `docs/superpowers/specs/2026-11-19-124m-long-training-design.md`); it does not re-test fixed storage.
- The existing-number argument: at both pilot rungs W+Wᵀ at depth 2L loses to the dense model at depth L with the
  same bytes (+2.16% and +3.87%, Table 5-8), and the gap widened with size. At both rungs W+Wᵀ costs more than
  halving the dense model (cluster 8). Nothing in the 124M data suggests that sign flips, but it is not measured.
- Pareto angle (Q138), stated carefully: A2 at 640 matches A0 at 64 on benchmarks (P40), and A0 at 64 stored in int8
  has about A2-bf16's linear bytes (86.3 vs 84.9 MB) with one tenth of the training tokens. In perplexity A0@64 int8
  is 3.7% worse (21.715 vs 20.947), so "dominated" holds on benchmarks and on training compute, not on perplexity.
- Width reinvestment (Q127) was never run for A2; Experiment 5 only re-shaped A0 (width 720 depth 4: 26.246; width 360
  depth 16: 26.991; `results/runs/L4-A0-s1337-d720.json`, `L16-A0-s1337-d360.json`).
- What would settle it: a dense ~82M-total model (e.g. 6 layers at d = 768) on the same WSD schedule. One point
  (T = 16) fits on the local GPU overnight; the full curve is UHeM-scale (EXPERIMENTS.md X1, U1).

**Status: PARTLY.** Report change: yes, scope the Summary's "up to 124M … better uses of the same storage"
(FIXES F10).

## 2. The 80k p-hop seeds agree to 0.1 points (score 72)

**Strongest phrasing (Q093).** "In the 80k p-hop re-run, looping beats W+Wᵀ by 9.1, 9.2 and 9.1 points. With 2,000
test problems, how is a spread of 0.1 points possible? Is the same checkpoint or test stream reused?"
Asked by: statistics.

**Premise check.** P1 CONFIRMED (9.10 / 9.15 / 9.15), P2 WRONG.

**Answer notes.**
- The three seeds are distinct runs: A2 ends at 61.75 / 64.05 / 63.95%, looping at 70.85 / 73.20 / 73.10%, with
  different final train losses (`results/synth/synth-p_hop-p4-L2-*-80k.json`).
- The agreement is in the *difference*. Seed 1337 is lower for both arms by about 2.3 points; the seed effect is
  shared, so it cancels in the paired difference.
- All seeds and arms are scored on the same 2,000 problems (`eval_seed` 999). Item difficulty is therefore shared
  too, so the paired difference has less evaluation noise than an unpaired ±1 point.
- Honest part: per-item predictions were not stored, so the disagreement counts the juror asks for cannot be shown.
  The accuracy curves fluctuate by several points between evaluations (A2 s1337: 57.0, 52.6, 56.2, 60.0, 57.8% at
  40k–72k steps), so a 0.05-point spread at the final step is partly luck.
- If pressed: re-scoring the nine final checkpoints with item-level output is minutes (EXPERIMENTS.md E8).

**Status: ANSWERED-BY-EVIDENCE.** Report change: no (optionally give the per-seed accuracies, FIXES F16).

## 3. The learning rate was tuned for A0, never for A2 (score 71)

**Strongest phrasing (Q137).** "Your own LR probe shows A2 improves at 2× the learning rate while A0 degrades. Why is
A2's optimum not bracketed, and why was there no LR check at 124M?"
Also: Q110, Q133, Q065, Q108, Q101, Q019. Asked by: scaling, compression, halvit, outsider, course, theory.

**Premise check.** P3, P4, P5, P58 CONFIRMED; P55 WRONG (the init-scale point is not tie-specific).

**Answer notes.**
- The numbers: A2 val ppl 31.59 (½×), 29.68 (1×), 29.43 (2×), still improving; A0 26.66, 26.06, 26.51, best at 1×.
  At each arm's best probed rate the L8 cost is 12.9%, not 13.9%.
- The report's sentence ("mostly from A0 getting worse") is arithmetically true (A0 +1.7%, A2 −0.8%) but omits that
  A2 improved. Concede the one-sided reading.
- What it does not change: a 1-point move leaves the cost six times the 2% bar; the fixed-storage and quantization
  verdicts have margins of 2–13%.
- What it might change: the 124M plateau level. A2's tied tensor gets the sum of two roles' gradients and one weight
  decay; WSD helped A2 more than A0 in the rehearsal (−4.4% vs −2.9%). A shared-arm LR effect at 124M is plausible and
  untested. Say "under the GPT-3 Small recipe" when quoting 15%.
- A2attn at 2× got worse (27.07 → 27.54), so the effect is not uniform across arms.
- Cheap local check: A2 at 4× (and A0 at 2× for seeds 1338/1339) at L8, about 2 GPU-hours per run (EXPERIMENTS.md
  E4). A 124M LR check is UHeM-scale (U2).

**Status: PARTLY** (L8 answered and conceded; 124M open). Report change: yes (FIXES F07).

## 4. The one W+Wᵀ win rests on a weak int4 quantizer (score 66)

**Strongest phrasing (Q015).** "Your int4 RTN baseline loses 24% at 124M. Weight-only g128 int4 usually costs a few
percent. Is the one cell W+Wᵀ wins a property of the method or of your quantizer?"
Also: Q010, Q098, Q120, Q104, Q002. Asked by: compression, systems, scaling, outsider, halvit.

**Premise check.** P6 CONFIRMED, P7 PARTLY, P8 WRONG, P21 CONFIRMED.

**Answer notes.**
- The quantizer is plain symmetric RTN: per group of 128, one fp16 absmax scale, no zero-point, no clipping search,
  levels −7…7 (`src/hallm/quant.py` l.33–46). It was chosen as the simplest calibration-free baseline, the same for
  both arms.
- The absolute numbers point at the quantizer meeting long-trained weights: A0's int4 perplexity stops improving after
  160 tok/param (23.25, 23.29, 22.64 while bf16 goes 19.66 → 18.21), and A2's int4 perplexity gets *worse* with
  training (29.32 at 64, 33.78 at 640) (`results/quant124m/*.json`). That pattern is what outlier growth under
  absmax scaling would produce; it is not a measured cause.
- The flip is real for this quantizer at every T ≥ 160 and survives a correct single-run noise band (+1.88, +6.95,
  +7.93 against ≈1.2; cluster 12).
- Concede: the report already says "a better int4 quantizer may take it back" (Ch6 l.55–56), but the Summary states
  the win without "RTN, one seed, ≥160 tok/param" (Summary l.22–23). The hedge is also one-sided (Q104): the losses are
  not hedged with "an LR sweep may take them back".
- Not done: GPT-2 124M under the same quantizer, asymmetric/zero-point, g32, MSE clipping, GPTQ, QAT. The first four
  are minutes on stored checkpoints (EXPERIMENTS.md E1).
- QAT/BitNet (Q002): out of scope by the advisor's framing (Ch3 l.227–231: one PTQ check requested); say so.

**Status: OPEN** (needs E1). Report change: yes (FIXES F04).

## 5. "Levels off near 15%" is a post-hoc headline (score 55)

**Strongest phrasing (Q140).** "'Levels off near 15%' was not pre-registered. Isn't a constant gap exactly what a
Chinchilla-form L(N, D) predicts for a model with fewer effective parameters?"
Also: Q067, Q089, Q027, Q068. Asked by: scaling, statistics, halvit, outsider.

**Premise check.** P10, P11 CONFIRMED; P12 PARTLY (do not quote 74M).

**Answer notes.**
- The registered verdict is "shrinks" (30.42 → 15.06, slope −2.66 per doubling over six points). "Levels off" is a
  descriptive reading of the last three points, all one seed and branches of one main run.
- Uncertainty of that reading: last-three slope −0.47, SE 0.19 with one residual df, 95% CI [−2.9, +2.0]: it cannot
  be told apart from zero or from a steeper fall.
- Fits on the six points (exploratory, one seed): g(T) = g∞ + c·T^−γ gives g∞ = 14.5 (formal SE 0.2), γ ≈ 1.0,
  residuals ≤ 0.23 points; a pure power law without a floor fits the six points badly (residuals up to 3.9) but
  fitted to the last four predicts 11.7% at T = 10,000. So the data favour a floor but cannot exclude slow decay.
- Per-arm L(T) = E + B·T^−β fits give asymptotes 2.848 (A0) and 2.992 nats (A2), a gap of 0.145 nats (≈15.5%):
  consistent with the juror's point that a constant gap is the default expectation, not a surprise.
- Agree with Q068: Exp 3 calls its 18B extrapolation unsound, while Exp 14 uses a three-point slope to say "would not
  reach 2% in any trainable budget". Drop that phrase or give the CI.
- Both arms improve by the same relative amount from 320 to 640 (−3.6%, −3.7%), which is the descriptive fact the
  plateau rests on.

**Status: PARTLY.** Report change: yes (FIXES F03).

## 6. The 124M point contradicts the size trend (score 44)

**Strongest phrasing (Q016).** "Your one out-of-sample test of the size trend failed: the ladder predicts about 12% at
85M, the 124M pair measured 15–30%. Why do you still call the cost 'predictable' and 'falling with size'?"
Also: Q043, Q111, Q144. Asked by: statistics, compression, scaling, theory.

**Premise check.** P16 PARTLY, P17 CONFIRMED, P18 CONFIRMED.

**Answer notes.**
- The ladder (Exp 3) varies depth at width 512, one token budget (614M tokens, 8–16 tok/param), cosine, 12k batch. The
  124M pair changes width, batch (43×), context, schedule and data. It was never a test point of the ladder.
- Concede the wording: at matched tok/param the 124M cost is higher (22.60% vs 12.16% at 32), and at matched optimizer
  steps it is no lower (15.99% vs 15.13%). On no alignment does 124M continue the ladder's fall.
- The ladder slope itself: −1.28 per doubling. The reported CI [−1.78, −0.79] treats nine points as independent; on the
  three rung means it is [−3.9, +1.3]. A within-seed analysis keeps the sign: slopes −1.15, −1.09, −1.62, t(2) = 7.6,
  95% CI [−2.01, −0.56]. Quote that one if asked.
- Depth vs width (Q144): the ladder cannot separate them; a width axis was planned and not run (Ch5 l.98–99).
- Note the extrapolation crossing (18B non-embedding, Ch5 l.96) is already called unsound in the report; do not repeat it.

**Status: PARTLY** (scope conceded; statistics answered). Report change: yes (FIXES F05).

## 7. Per stored parameter, W+Wᵀ gets less efficient with size (score 44)

**Strongest phrasing (Q125).** "Express each shared model as the unshared model it is worth. Doesn't the efficiency of a
shared parameter fall with size, even though g falls?"
Asked by: theory.

**Premise check.** P13 CONFIRMED on three seeds.

**Answer notes.**
- Method (say it explicitly): interpolate log val perplexity linearly in log N on each seed's own A0 ladder, using the
  doubling just above the stored size.
- Result: L8-A2 (12.59M stored) is worth 0.86–0.89 of its stored parameters; L16-A2 (25.18M stored) 0.67–0.77
  (mean 0.88 → 0.73).
- Both readings are true at once: g (same-shape cost) falls 15.4 → 12.8%, while ρ falls too, because the dense model's
  own return per doubling falls (12.0% → 8.6%). g is the registered measure; ρ is the measure a compression reader
  expects.
- Caveat: uses the local slope of a two-point dense curve; if A0-L16 is handicapped by the missing residual scaling
  (cluster 14), the L8→L16 slope is understated and ρ at L16 is biased low.
- Do not claim more than "on this ladder, by this measure".

**Status: ANSWERED-BY-EVIDENCE** (and it goes against the report's H-S framing). Report change: yes (FIXES F06).

## 8. W+Wᵀ is a worse way to get a smaller model than a smaller model (score 44)

**Strongest phrasing (Q095).** "Your 'price on capacity' of 0.24–0.29% per 1% storage is the dense model's own price.
Halving the dense model costs 12%; W+Wᵀ costs 14.4% for the same halving at twice the compute. Doesn't the Wᵀ path buy
nothing?"
Also: Q029, Q045, Q066, Q075. Asked by: compression, halvit, outsider, scaling.

**Premise check.** P14 CONFIRMED, P15 PARTLY.

**Answer notes.**
- Dense halving: L8 → L4 costs +12.0% (seeds 11.8–12.1), L16 → L8 +8.6% (8.3–8.8), i.e. 0.24 and 0.17 per % of
  storage removed (`results/runs/L{4,8,16}-A0-s133*.json`).
- W+Wᵀ halving at the same shape costs +14.4% (L8) and +12.8% (L16), i.e. 0.29 and 0.26 per %.
- The report already contains the iso-storage version (Table 5-8: L8-A2 is +2.16% above L4-A0, L16-A2 +3.87% above
  L8-A0), at about twice the forward FLOPs of the shallow model (56.4 vs 41.4 GFLOPs at L8/L4; Table 4-1).
- So yes: in this setting the transposed reuse returns less than zero capacity relative to simply having the smaller
  dense model. This is the plainest one-sentence result; agree with it rather than defend "price on capacity" as a
  property of W+Wᵀ.
- Rankers (`rank-course.md`) note this is a framing gap, not a missing result: the number is in Table 5-8.

**Status: ANSWERED-BY-EVIDENCE.** Report change: yes, add the comparison (FIXES F06).

## 9. The column-space argument, and the tied FFN as a gradient field (score 39)

**Strongest phrasing (Q123 + Q018).** "Wᵀ has kernel col(W)^⊥, so Wᵀ F(Wx) throws away exactly the part of F(Wx) that
'leaves the column space'. What does the argument prove? And your tied FFN is the gradient of a scalar potential, with a
symmetric Jacobian; your own Table 5-10 measured its rotation share as exactly 0. Why is that not the explanation?"
Also: Q022, Q053. Asked by: theory, halvit, compression.

**Premise check.** P53, P54 CONFIRMED.

**Answer notes.**
- The argument (HaLViT's; report Ch1 l.32–34, Ch2 l.133–137) shows only that Wᵀ F(Wx) is not the linear map WᵀW. It says
  nothing about how close the tied map class is to an untied one. An unshared W₂ can read directions outside col(W₁);
  the tie forbids it.
- The tied FFN: Wᵀ GELU(Wz) = Σᵢ wᵢ GELU(wᵢᵀz) = ∇_z Σᵢ G(wᵢᵀz) with G′ = GELU. Jacobian WᵀD(z)W is symmetric. Each
  neuron reads and writes along the same direction. The measured rotation share of exactly 0 (Ch5 l.291–293) is forced
  by this algebra, not an empirical finding.
- Be precise about what failed: the transposed-loop S/A predictions failed (Table 5-10 rows 2–3), which says the
  first-order S/A argument does not explain the *transposed-loop* results. It does not refute the gradient-field
  constraint as a reason for W+Wᵀ's cost; that was never tested.
- The attention ties have no column-space justification (no nonlinearity between K = W_kv z and V = W_kvᵀ z); the pairing
  is inherited from HaLViT (Q051).
- Possible cheap measurement on existing checkpoints (fraction of negative eigenvalues of WᵀDW on real tokens; distance
  of A0's FFN Jacobian from symmetric) in EXPERIMENTS.md E2. A zero-parameter fix (fixed permutation between W and Wᵀ,
  Q022) is a training run (E9).
- Rankers' fairness note (`rank-statistics.md`): the argument is HaLViT's; the fair criticism is that it was repeated
  as motivation without stating its limit.

**Status: ANSWERED-BY-EVIDENCE** (a derivation; concede the gap). Report change: yes (FIXES F09).

## 10. "What did you design?" (score 37; course gate)

**Strongest phrasing (Q139).** "This reads like a research study. YZV 4902 projects must be design-focused with multiple
design constraints. Ch3 opens by saying the project is not a deployed product. What did you design?"
Also: Q050, Q086, Q121, Q122, Q106, Q145. Asked by: course (one persona, but it is the first gate the jury applies).

**Premise check.** CONFIRMED: Ch3 l.3–4, Ch1 l.24–25; no figures in Ch1–4 (figures start at `f2-`); FR/NFR have no
verification column (Table 3-3 lists research criteria only); constraints C1–C8 have no economic/environmental item;
standards appear twice (Ch2 l.201, Ch3 l.66).

**Answer notes.**
- Two designed artefacts exist and can be named: (a) a configurable model family plus matched training harness plus
  cluster pipeline that met hard constraints (48 h jobs, 25 GB quota, exact resume, add-only artefact store, two quota
  incidents fixed in code); (b) a design-space answer: for a storage budget, which compression route to use (8-bit
  storage or looping over W+Wᵀ; W+Wᵀ+int8 beats RTN int4 only on long-trained models).
- Requirements are verifiable from existing evidence: NFR-1 cross-hardware ≤1% (largest 0.91%); NFR-2 exact resume
  (CPU bit-identity tests; four-job GPU chain); NFR-3 SHA-256 checks; NFR-5 two incidents, fixed. Have the mapping ready.
- Economic constraint numbers exist: htdm01 ≈ 8,450 CPU-h used; htdmta 17,492 of 25,000; the 124M run ≈ 263–281 A100-h
  (cluster appendix, Q030).
- Courses used: be ready to name them (the report does not).

**Status: PARTLY** (answerable orally; the report needs restructuring). Report change: yes (FIXES G2, G3).

## 11. int4 fragility may be the group axis, not sharing (score 36)

**Strongest phrasing (Q115).** "In A2 the shared matrix is grouped along its stored last dimension. For the Wᵀ role the
groups then run along the output dimension. Did you check this asymmetry doesn't cause the 'fragility'?"
Also: Q062, Q071, Q025. Asked by: compression, systems, statistics, theory.

**Premise check.** P9 CONFIRMED.

**Answer notes.**
- In the code, every A0 group of 128 lies along the reduction (input) axis. In A2 that holds for the W role; in the
  Wᵀ role (FFN down, values, output projection) each group spans 128 output channels and the reduction axis has no
  group structure.
- What we can say: per-weight rounding error is the same whichever role reads the weight; what differs is whether
  group scales line up with the outlier structure each role sees. Direction of the effect is unknown.
- Supporting hint, not proof: A2's int4 loss grows from 6.0% to 61.3% with training (Table 5-23) while its int8 loss
  stays under 0.15%; whatever drives it grows with training.
- The report's own suggested reason ("rounding error enters twice", Ch5 l.686) is also untested.
- Settling it is minutes per checkpoint: re-quantize A2 with groups along the other axis, per-sublayer (FFN only /
  attention only), and compare per-group max/RMS (EXPERIMENTS.md E1).

**Status: OPEN.** Report change: yes, state the confound next to the fragility verdict (FIXES F04).

## 12. Single-seed noise bands borrowed from another regime (score 30)

**Strongest phrasing (Q072).** "You borrow ε = 0.24, the SE of a three-seed mean, and apply it to single-seed 124M
values. A single run's noise is the per-seed SD, about 0.42, and comparing two single values needs about 1.2 points.
Why is 2ε = 0.48 the right band?"
Also: Q118, Q008, Q061. Asked by: statistics, scaling, course.

**Premise check.** P19, P20, P21 CONFIRMED; P59 PARTLY.

**Answer notes.**
- Concede the SE/SD mix-up. The rule's band should be about 1.2 points for g(640) − g(16).
- No verdict changes: the 124M drop is 15.4 points. P2 at 124M: +1.88 (160), +6.95, +7.93 against an SD-based band of
  ≈1.2 (P2 seed SD 0.34·√3 = 0.59); all three still pass. P1 cells (−13 to −23%) pass by far.
- Why 0.24 (4×) and not 0.37 (2×): the prereg named "the L16 grid's largest budget" before that value existed; the
  outcome doc records a 0.5 fallback used while waiting (`docs/analysis/2026-11-23-124m-long-training-outcome.md` §2).
- The int4 fragility cell at 160 (F = 14.87 vs 15.2) should read "undecided", not "no difference".
- Do not use "30/30 zero-shot cells" as independent support for the 124M gap (cluster 29); one seed pair is one seed
  pair.
- A second 124M seed of the short points (T ≤ 64, ≈8B tokens per arm) is UHeM-scale (U3).

**Status: ANSWERED-BY-EVIDENCE** (verdicts survive; rule statement conceded). Report change: yes (FIXES F12).

## 13. The ViT study cannot rule out the domain (score 28)

**Strongest phrasing (Q113 + Q028).** "Your ViTs run 10 epochs at 112 px to 31–41% top-1, the under-trained regime where
your own hypothesis says W+Wᵀ should lose. It is one seed, its pre-registered follow-up trigger fired and the six runs
were not launched. How can it say 'the language negatives generalise' and that HaLViT's gain is 'attributable to its
recipe'?"
Also: Q035, Q058, Q087, Q037. Asked by: compression, statistics, halvit, outsider, scaling.

**Premise check.** P26, P27, P57 CONFIRMED. P26 is worse than the juror says: the pre-registration states that no
verdict is claimed from this pass and that the trigger is the only path to a verdict
(`docs/superpowers/specs/2026-09-18-vit-pass-matched-design.md` l.159, l.287–288), yet the report states a verdict
(Ch5 l.419–421) and puts it in Contribution 3.

**Answer notes.**
- Concede the protocol deviation plainly; it is the one place where the report reads past its own pre-registration.
- What the study does show, at one seed: under the same recipe, every pre-registered pair has the same direction in
  vision as in language (Table 5-13), and the W+Wᵀ iso-storage loss is large (−7.94 points).
- What it cannot show: domain is confounded with training regime (all arms best at their last step, no overfitting).
  HaLViT trains 600 epochs; the ViTs saw ~10 passes.
- Why not HaLViT's regime: ImageNet does not fit the UHeM 25 GB quota (`docs/superpowers/specs/2026-11-07-data-reuse-design.md`
  l.21–22); locally one 10-epoch V8 run took ~1.07 h at 112 px (`2026-09-16-controlled-vit-design.md` l.126).
- The fired trigger is cheap to honour: six runs (V8-A2, V4-A0, V8-A1u4 × seeds 1338, 1339), ≈5.3 GPU-hours on the
  4070, ImageNet-1k already on disk (EXPERIMENTS.md E5). A 4× budget triple is ≈11 h (E6).
- The 101-pass first pass (V8-A2 only 0.82 below V4-A0) is the one no-cost point, but its depth gate failed, so it
  carries no evidential weight.

**Status: OPEN** (the verdict needs the six runs or must be withdrawn). Report change: yes (FIXES F02).

## 14. Residual scaling dropped for both arms (score 28)

**Strongest phrasing (Q103 + Q114).** "You say A2 cannot take GPT-2's 1/√(2L) residual scaling because Wq is tied to the
queries. A fixed scalar on the branch output does it without touching the queries. Why move the A0 baseline away from
the GPT-2 recipe, on a ladder whose variable is depth?"
Also: Q011. Asked by: theory, scaling, halvit.

**Premise check.** P22, P23 PARTLY.

**Answer notes.**
- Literal claim holds: scaling the *weight* W_q at init also scales Q (Ch4 l.22–23). A branch multiplier c·W_qᵀŷ is a
  different intervention: equal at init, different under AdamW (effective step size). Both rankers who flagged
  "mathematically false" called the label too strong.
- Concede: an alternative existed, and the history is that the scaling was first deferred (`src/hallm/model/gpt.py`
  l.8–10) and later justified by A2 (spec `2026-08-20-research-program-design.md` l.88–91).
- The confound is already admitted (Ch5 l.99–101, Threats l.793). It matters most for H-S and ρ (cluster 7): a
  handicapped A0-L16 would shrink g for the wrong reason.
- Test: A0-L16 with 1/√(2L) on W_O and W₂ (A0 can take it), ≈3 GPU-h per seed (EXPERIMENTS.md E7).

**Status: PARTLY.** Report change: yes (FIXES F11).

## 15. Partial sharing and the "2% buys 8.4%" extrapolation (score 24)

**Strongest phrasing (Q042 + Q084).** "Attention-only sharing at L10 roughly ties the unshared L8 (+0.16%, signs split)
and Exp 4 recommends A2attn. Why did 124M use full sharing, and why does the conclusion say 'at least 12% at every
size'? And '2% buys 8.4%' divides by a rate measured only at 16.7% or more removed."
Also: Q132, Q134, Q040. Asked by: halvit, theory, statistics, outsider.

**Premise check.** P30 PARTLY, P31 CONFIRMED, P32 PARTLY.

**Answer notes.**
- L10-A2attn stores 4% *more* than L8-A0 (26.23M vs 25.17M) and is +0.16% (+0.05, +0.71, −0.29): not a win, not a
  clear loss.
- The Exp 5 gate (+2.41%) compares A2attn with an L7 that stores 5% more, one seed against a three-seed mean, no band.
  Read it as "missed by roughly the storage difference", not decisively.
- "At least 12%" (Ch6 l.35) is true of full A2 only; A2attn costs 3.97% at L8. Scope it.
- 8.4% = 2 / 0.237: a straight line through the origin below the smallest measured fraction (16.7%). L8 rates rise
  with the amount removed (0.237, 0.264, 0.288); L4 rates are 0.336, 0.248, 0.307 (not monotone, two seeds). The rate
  could be convex and near-free at small s; untested.
- Why full A2 at 124M: the question at 124M was whether the full mechanism's cost closes with training; partial
  variants were in the dropped fixed-storage 124M plan (Ch3 l.221–226).
- Test: W+Wᵀ in attention of half the layers at L8 (s ≈ 8%), needs a per-layer flag (EXPERIMENTS.md E10).

**Status: PARTLY.** Report change: yes (FIXES F08, F21).

## 16. What is HaLViT's own cost, in units comparable with yours? (score 21)

**Strongest phrasing (Q039).** "Where does 'about one point of top-1 at 2× compression' come from? A controlled
shared/unshared twin, or HaLViT-T² against PVTv2-B1, a different architecture?"
Also: Q064, Q054, Q055. Asked by: halvit, theory, outsider.

**Premise check.** P28 CONFIRMED; P56 PARTLY.

**Answer notes.**
- In the report the HaLViT headline is HaLViT-T² (11.1M) vs PVTv2-B1 (14.0M), different architectures; the same-
  architecture evidence is ResNet50 75.1% vs 76.1% (13.4M vs 25.6M). The "one point" matches the ResNet pair (Ch2
  l.150–156).
- The design docs quote "−2.6 points top-1, −1.1 at 600 epochs" (`2026-11-07-data-reuse-design.md` l.12) with no table
  reference, and the report has a TODO for exactly this (Ch5 l.777–778). Before the jury: read HaLViT's ablation table
  and know the comparison type of each number.
- Units: if HaLViT's claim is iso-accuracy at fewer parameters, the language analogue is our iso-storage gap (+2.16% /
  +3.87%), not the 12–15% same-shape cost. The 2% bar is from the charter (C2), chosen with the advisor.
- HaLViT\* (all-layer stacking, 67.6%) maps to our A1/A3 (k = 1), which are also far worse (+36.7%, +66.2%); our
  looping win is k = L/2 at doubled depth. No contradiction in kind, but the report should map it.
- One-sentence translation of 14% for a non-specialist: the shared model needs about 4–10× the training tokens to match
  (cluster 29).

**Status: OPEN** (needs the HaLViT paper's tables). Report change: yes (FIXES F19).

## 17. The advisor co-authored HaLViT (score 20)

**Strongest phrasing (Q102).** "Your advisor is a co-author of HaLViT and the report never says so. How did you keep
the evaluation independent, and why does the vision verdict read 'this is not a claim that HaLViT is wrong'?"
Asked by: outsider (halvit's weak spot 11 raises it too).

**Premise check.** P24 CONFIRMED, P25 PARTLY.

**Answer notes.**
- State it first, plainly: Prof. Töreyin is HaLViT's second author (`references.bib` l.5). The bib names him; the text
  never says it.
- Independence safeguard: every reading rule was fixed and committed before its run, and the outcome is negative for
  the method across the programme. Pull up the pre-registration commits (cluster 21) if asked.
- The advisor's one intervention in the method was to ask for the quantization comparison (Ch3 l.227–231), which made
  the result *less* favourable to W+Wᵀ.
- The hedged sentence: it is a scope statement (HaLViT's own recipe was not run), not deference. Q080 will follow:
  why not run HaLViT's recipe (cluster 18).

**Status: ANSWERED-BY-EVIDENCE.** Report change: yes, one disclosure (FIXES F20).

## 18. Fidelity to HaLViT's implementation; never reproduced HaLViT (score 18)

**Strongest phrasing (Q004 + Q080).** "Did you verify your W+Wᵀ block against HaLViT's own code: pairing, head split,
biases, init? You thank the HaLViT authors for their code and had A100 hours; why never run HaLViT with sharing on and
off under its own recipe?"
Also: Q047, Q082, Q105, Q091. Asked by: compression, halvit, theory, course.

**Premise check.** CONFIRMED: no equivalence test against HaLViT's code exists in the repository (grep of
`docs/`, `RESULTS.md`, `CHANGELOG.md`); `RESULTS.md` l.566–567 planned a cross-check against a different
implementation (`alpericon/wplusw-lm`), not HaLViT's. The models have no biases (report Ch4 l.21), while the
HaLViT FFN in Ch2 l.139–141 carries b₁, b₂. The head split is described as a consequence of splitting after the
projections (Ch4 l.53–56), not as HaLViT's choice.

**Answer notes.**
- Be honest: the block follows HaLViT's equations as published; it was not checked line by line against the code.
- Known differences to list: no biases (HaLViT's equation has them), GPT-2 pre-LN block vs HaLViT-T²'s PVT-style
  hierarchical block (Q105: depthwise conv / spatial-reduction attention not present in ours), K/V tied across heads
  by the post-projection split.
- Why not reproduce: ImageNet does not fit the UHeM quota (cluster 13); 600 epochs at HaLViT's resolution was beyond
  the local GPU; the domain study held the recipe fixed on purpose.
- Cheapest real answer: a CPU equivalence test of our block against HaLViT's module on identical weights (needs their
  code; not in this workspace). No GPU.

**Status: OPEN.** Report change: yes, a short "HaLViT vs this project" difference list (FIXES F19).

## 19. 124M recipe confounds: batch, WSD offset, cooldown floor (score 15)

**Strongest phrasing (Q083).** "The 124M run uses a 43× larger batch at the same peak LR. Its first point is 3,794 steps,
700 of them warmup. Isn't the 30% at 16 tok/param a recipe artifact? Your own Figure 5-6b says cost tracks optimizer
steps."
Also: Q044, Q130. Asked by: scaling, statistics.

**Premise check.** P43 CONFIRMED, P44 PARTLY.

**Answer notes.**
- Numbers: 524,288 vs 12,288 tokens per step; T = 16 branch leaves at step 3,035 with 759 cooldown steps (Hub
  `plan.json`): 18% warmup, 62% stable, 20% cooldown.
- Agree: the 16 and 32 tok/param costs (30.42%, 22.60%) should not be read as the size of the cost; Ch5 l.570–573
  already says the early cost likely reflects few optimizer steps.
- WSD offset: one seed at L4 (−1.71 points). Adding it to the 124M plateau gives ≈16.8% on a cosine footing, i.e. 124M
  would not "meet" the ladder. Figure 5-6b should show that.
- Cooldown ends at 6×10⁻⁵ (0.1× peak), not zero. Branch bases are stored on the Hub, so a decay-to-zero cooldown is
  possible; at T = 16 it is local-scale (≈6 GPU-h, EXPERIMENTS.md E11), at T ≥ 160 it is UHeM-scale.

**Status: PARTLY.** Report change: yes (FIXES F23).

## 20. "Did you use generative AI to write this report?" (score 15; course policy)

**Strongest phrasing (Q013).** As written. Asked by: course.

**Premise check.** The course reviewer quotes guideline §2 ("STRICTLY prohibited"; grammar tools allowed).
Relevant fact from the repository: all 10 commits that touch `docs/thesis/report/` carry a "Co-Authored-By: Claude"
trailer (`git log -- docs/thesis/report`); none is pushed to `origin` yet, and the repository is public.

**Answer notes.**
- Answer truthfully. Do not prepare a denial.
- Before submission, clear with the advisor what the course allows for this project, and make sure the submitted text is
  your own writing.
- Each of you must be able to explain every paragraph, number and figure without notes; this bank is meant for that.

**Status: OPEN** (decision for the two of you and the advisor). Report change: yes (FIXES G1).

## 21. Pre-registration deviations and forking paths (score 15)

**Strongest phrasing (Q023).** "After the first ViT pass failed its gate, you changed the dataset until it passed; the
ladder rule was replaced after it read 'inconclusive'; the p-hop rerun happened because a verdict was narrow; WSD was
kept after its rehearsal failed. How is that different from a garden of forking paths? Are the timestamps verifiable?"
Also: Q049, Q046. Asked by: statistics, outsider.

**Premise check.** CONFIRMED for each listed deviation: ViT re-run (spec c39a345, 2026-09-18, before the runs);
ladder rule replaced (Ch5 l.90–92); WSD kept (Ch4 l.266–270); ViT trigger not run (cluster 13); p-hop rerun pre-registered
2026-10-13 (f5fd92f) after the narrow 20k result. P61 PARTLY (CPU-hours).

**Answer notes.**
- Have one list ready: deviation, date, before or after outcome data, direction it moved a verdict. Most were written
  down before the run they govern (ViT re-run, p-hop rerun, WSD consequences fixed before the 124M run).
- The ladder-rule replacement came after the data; argue it on its merits (a min/max overlap rule gets harder with more
  seeds), and note the within-seed analysis keeps the sign (cluster 6).
- The ViT trigger is the one deviation that decided a headline; concede it (cluster 13).
- Timestamps: most preregs went through GitHub PRs (e.g. #20, #25), whose server-side times are verifiable; the
  124M-quantization prereg commit 8e93fc1 exists only locally (not on any remote branch).
- Stopping point (Q046): each continuation tested an explanation that could have reversed the answer (domain, training
  length, a competing technique); say what result would have changed the conclusion.

**Status: PARTLY.** Report change: yes, one deviations table (FIXES F33).

## 22. Ch5 and Ch6 contradict each other on data reuse (score 15; in all 7 content reviews)

**Strongest phrasing (Q143).** "Your discussion says the data-reuse mechanism 'is not what we observe'. Your conclusion
says 'our reading of why HaLViT succeeds … is the data-reuse hypothesis'. Which one do you stand behind?"
Also: Q001, Q032, Q119. Asked by: theory, halvit, scaling, outsider (and weak spot #1 or #2 for compression, statistics,
systems). Low score only because four phrasings split the votes.

**Premise check.** P29 CONFIRMED.

**Answer notes.**
- The position the evidence supports is Ch5.8's: training length narrows the gap (Exp 11, 12, 14); the proposed
  mechanism (an unshared model unable to use its capacity on repeated data) was not observed: A0 kept improving at every
  longest budget, and Exp 12 shows the same fall with no repetition.
- Reuse and length are not separated in Exp 11; HaLViT's 600-epoch regime was not run.
- Data-constrained scaling (Muennighoff et al. 2023) is the literature for the many-pass question (Q119); not cited.

**Status: ANSWERED-BY-EVIDENCE.** Report change: yes, it is the top text fix (FIXES F01).

## 23. p-hop: the reasoning claim is narrow, and W+Wᵀ actually wins H-C there (score 10)

**Strongest phrasing (Q079 + Q057).** "Table 5-11 has W+Wᵀ at 100% where the same-storage unshared model is at 37%, yet
the discussion says W+Wᵀ loses at equal storage 'on p-hop reasoning'. And your H-L verdict at 20k has t = −2.21,
p ≈ 0.16."
Also: Q052. Asked by: outsider, statistics, compression.

**Premise check.** P35, P36 CONFIRMED.

**Answer notes.**
- On p-hop any way of buying depth at fixed storage beats the one-block unshared model; H-C is supported for W+Wᵀ too.
  Ch5 l.754–756 says otherwise; correct it. Looping simply buys more depth (and at equal depth beats W+Wᵀ).
- The 20k H-L pass is narrow (per seed −1.2, −17.65, −14.6; |mean| 11.1 vs 2 SE 10.2). The claim rests on the 80k rerun
  (9.1 points every seed; cluster 2). Lead with that.
- One task, one informative level (p = 4); the validity check saturated at 100% and could not fail in the intended way.

**Status: ANSWERED-BY-EVIDENCE.** Report change: yes (FIXES F16).

## 24. Who did what? (score 8)

**Strongest phrasing (Q131).** "What exactly did each of you build, and what came from the advisor's group? The split is
still a TODO, and one of you 'moved his focus to another project' in September."
Also: Q116. Asked by: outsider, course.

**Premise check.** P50 CONFIRMED; Ch3 l.216 wording CONFIRMED.

**Answer notes.**
- Prepare a component table (harness, sharing module, pilot studies, L4 replication and LR probes, p-hop track, data
  reuse, L16 grid, quantization, 124M pipeline and run, zero-shot, report chapters) with lead/support; Ch3 l.242–245 is
  the starting point, pending Alper's confirmation.
- What came from outside: HaLViT code from Ahmet Nuri Yılmaz (acknowledgement); say what, if anything, was reused.
- Each of you should be able to explain the other's part at a high level; the jury will ask separately.

**Status: OPEN** (needs your agreement). Report change: yes (FIXES G6).

## 25. Who is the user? (score 8)

**Strongest phrasing (Q017).** "Sharing saves only stored weights: same compute, same KV cache, and at 124M the saving is
85 MB. Name one setting where storage binds, compute does not, and retraining from scratch is acceptable."
Also: Q070, Q096, Q100. Asked by: outsider, systems, compression.

**Premise check.** P48 CONFIRMED.

**Answer notes.**
- Honest framing: this is a mechanism question with a practical yardstick (stored bytes), scoped to research (Ch1
  l.24–25); the motivation paragraph overreaches with "edge hardware".
- Numbers: non-embedding weights are 45.7%, 13.6%, 4.3% of inference memory at ctx512×1, 2048×8, 8192×8 (Ch5 l.188),
  so halving them saves at most 22.8% / 6.8% / 2.1%.
- Settings where stored bytes matter alone: download size, on-device flash, many fine-tuned copies. Training-time upside
  (Q100): A2 halves non-embedding gradient and AdamW state (≈42.5M fewer parameters at 124M); measured throughput is
  the same per arm (398.7k vs 398.0k tok/s, Hub `metrics.jsonl`).
- Iso-storage arms double depth, so they double FLOPs and roughly double the KV cache (Q096); the report states the KV
  part (Ch5 l.246–248), not latency.

**Status: PARTLY.** Report change: yes (FIXES F27).

## 26. The unexplained test/validation offset (score 5)

**Strongest phrasing (Q026).** "Your FineWeb-Edu test split sits 8.4% above validation, cause unknown, and every 124M
number uses it. How do you know the evaluation pipeline has no bug?"
Asked by: systems.

**Premise check.** P49 CONFIRMED.

**Answer notes.**
- The offset is the same across every FineWeb-Edu run of Exp 12 (Ch5 l.170–172), so it belongs to the split.
- It is not perfectly arm-neutral: at 124M, g on validation is 0.7–0.9 points lower than on test at every T (14.17% vs
  15.06% at 640; outcome doc §1). No verdict depends on that difference.
- Both splits come from one held-out shard (`sample/10BT/013_00000.parquet`), consecutive 5M-token slices (Ch4
  l.159–161): a domain or document-length difference between the two slices is the likely first suspect.
- Cheap check: per-split document-length and EOT statistics (CPU), and g on a slice of a second held-out shard
  (EXPERIMENTS.md E12).

**Status: PARTLY.** Report change: optional (FIXES F28).

## 27. Missing prior work (score 5)

**Strongest phrasing (Q128 + Q112).** "Tying a matrix to its transpose is old: tied-weight autoencoders, RBMs, input/output
embedding tying in your own models. And MobileLLM studied block-wise sharing at 125M. On what basis is the gap 'no
published work had tested this'?"
Asked by: outsider, compression (scaling's weak spot 11 adds μP, critical batch size, data-constrained scaling).

**Premise check.** CONFIRMED: none of MobileLLM, Takase & Kiyono, Press & Wolf, tied autoencoders, Muennighoff et al.,
μP, McCandlish et al., or PyTorch appears in `references.bib` (60 entries).

**Answer notes.**
- The novelty claim is narrow and still holds as stated: W+Wᵀ intra-layer sharing (HaLViT's scheme) in causal LMs.
  Tied autoencoders and embedding tying are the same algebraic move in other places; acknowledge them as ancestors.
- The looping result is a controlled replication of known work (the report already says looping is prior work, Ch5
  l.258); MobileLLM is the closest at this scale.
- Know the date of your last literature search.

**Status: PARTLY.** Report change: yes (FIXES F25).

## 28. Composability is answered from one seed and is super-additive (score 4)

**Strongest phrasing (Q090 + Q012).** "H-M2 is 'supported' while the additivity residual is positive in all three seeds
(t ≈ 4.1), and the one-seed A3 is about 6.7% beyond additive. Isn't the honest reading 'mildly super-additive'?"
Also: Q069, Q097. Asked by: statistics, theory, halvit, compression.

**Premise check.** P33, P34 CONFIRMED.

**Answer notes.**
- Agree. H-M2 passes its ±2-point band on the mean (+1.66) but the residual is systematically positive (+1.04, +1.51,
  +2.42); a TOST-style 90% interval reaches 2.84.
- Exp 1: log-ppl costs A1 0.313 + A2 0.130 = 0.443 vs A3 0.508; excess +0.065 nats (+6.7% perplexity), one seed, one
  size, k = 1 only.
- "Do not interact destructively" overstates both; "approximately additive with a positive excess" is what the data say.
- Two more seeds of A1 and A3 at L8 ≈ 8 GPU-h (EXPERIMENTS.md E13).

**Status: ANSWERED-BY-EVIDENCE** (concede). Report change: yes (FIXES F17).

## 29. Zero-shot: "30 of 30" and "ten times the training" (score 3)

**Strongest phrasing (Q056 + Q074).** "The six lengths are branches of one run, one seed per arm, and the benchmarks are
correlated: how many independent comparisons is '30 of 30'? And A2 at 640 scores slightly above A0 at 64 on all five,
so isn't 'ten times' an upper bound?"
Also: Q142, Q033. Asked by: statistics, outsider, scaling.

**Premise check.** P39, P40, P41 CONFIRMED.

**Answer notes.**
- One seed pair, item-level uncertainty only; the study was pre-registered as descriptive (no rule).
- The 2-SE statements use the larger per-model SE; the SE of the difference is up to √2 larger, smaller if paired by
  item. HellaSwag, LAMBADA and BLiMP deficits pass even with the √2 factor at every T.
- Token factor: by perplexity A2@640 ≈ A0@89 (×7.2); by benchmarks A2@640 is just above A0@64, so the crossover lies
  between 64 and 160: 4–10×. The report's Ch5 l.623–624 already says "4–10× by perplexity"; the Summary and
  Contribution 6 say "about ten times".

**Status: ANSWERED-BY-EVIDENCE.** Report change: yes (FIXES F18).

## 30. Why this attention pairing (K with V, Q with O)? (score 3)

**Strongest phrasing (Q009 + Q024).** "The natural analogue of the FFN up/down pair is V with O (the OV circuit). Your
pairing couples what a head attends to with what it writes, and ties K to V across heads. Did you try V/O and Q/K?"
Also: Q051. Asked by: compression, halvit, theory.

**Premise check.** CONFIRMED: the pairing is K = W_kv z, V = W_kvᵀ z, Q = W_q z, Out = W_qᵀŷ (`sharing.py` l.112–137);
`RESULTS.md` l.562 lists "an alternative transpose pairing" as planned, never run.

**Answer notes.**
- The reason is fidelity: it is HaLViT's published pairing (Ch2 l.143–145). Say that as the reason, not a derivation;
  the column-space argument does not justify either attention tie (cluster 9).
- Consequence worth knowing: per-head Q/O tie; K/V tied across heads (a per-head K/V transpose is dimensionally
  impossible); logit scale and output gain are coupled through the shared factors.
- The "attention is cheaper than FFN" inversion may be specific to this pairing.
- Test: one L8 seed each of O = Vᵀ and K = Q pairings, ≈2 GPU-h each plus a small code change (EXPERIMENTS.md E14).

**Status: OPEN.** Report change: yes, state the reason (FIXES F19).

---

## Remaining clusters (score ≤ 2), one line each

- **Tokens per parameter counts embeddings (Q088, Q094):** P42 CONFIRMED; L4 1× is ≈49 tokens per non-embedding
  parameter, 124M T = 16 is ≈23. ANSWERED; FIXES F22.
- **Rule leniency, pairing, pseudo-replication (Q129, Q007, Q099, Q135, Q126):** P18, P37, P38 CONFIRMED; large effects
  survive any rule; marginal ones (int8 fragility, H-M2, 20k p-hop, ViT gate) do not. PARTLY; FIXES F12, F32.
- **Serving reality (Q031, Q076, Q077, Q124, Q060):** no latency or engine measurement; equal training throughput
  measured (P46). OPEN; EXPERIMENTS E15 (decode tokens/s, minutes).
- **Modern components (Q020, Q107):** P51 PARTLY; under GQA only the K/V tie fails; SwiGLU saves a third of the FFN.
  ANSWERED; FIXES F31.
- **No look inside the weights (Q021, Q141, Q005):** CONFIRMED; rotation share is uncalibrated (trained ≈ 0.45–0.48 vs
  random 0.50). OPEN; EXPERIMENTS E2.
- **Whole-file size (Q041, Q063):** P47 CONFIRMED. ANSWERED; FIXES F26.
- **What would you do differently (Q006, Q059, Q003):** prepare three items: quantization baseline first, reproduce one
  HaLViT number before the domain study, a second 124M seed over extra pilot arms. ANSWERED orally.
- **Low-rank and 2:4 baselines (Q092, Q109):** not run; SparseGPT 2:4 on stored L16 checkpoints is post-hoc. OPEN;
  EXPERIMENTS E16; FIXES F25 (scope sentence).
- **Transposed-loop notation (Q036):** CONFIRMED conflict (Ch4 l.85–86 vs Ch5 l.262–263); FIXES F15.
- **Zero-shot on quantized models (Q136):** not run; ≈1–2 GPU-h; EXPERIMENTS E3.
- **Numbering and deliverables (Q117, Q085):** CONFIRMED; FIXES F14, G11.
- **One sentence and one plot (Q048), did the project fail (Q034), plan management (Q078):** oral prep; the zero-shot
  "A2 at 640 ≈ A0 at 64" sentence is the one jurors liked.
- **Knowledge capacity (Q081):** rare-token loss split at 124M is eval-only; EXPERIMENTS E17.
- **Gauge-invariant capacity (Q014):** theoretical; the juror's recomputed rates were not checked here. OPEN.
- **Compute actually used (Q030):** P45 PARTLY; ≈263 A100-h of compute (94.3B tokens per arm at ≈398.7k tok/s on 2
  GPUs, 65.7 h per arm) within a 70.2 h, 4-GPU wall window (≤281 A100-h). FIXES F29.
