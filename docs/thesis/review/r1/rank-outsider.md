# Ranking of the pooled questions: the outsider (Prof. A., data engineering / signal processing)

My own questions, skipped in the ranking: Q003, Q006, Q017, Q046, Q049, Q054, Q058, Q065, Q066, Q079, Q089, Q102,
Q120, Q128, Q131, Q132, Q141, Q142, Q143.

Ranking criterion: damage if the authors cannot answer well. An important question that the report already answers,
or that one sentence fixes, ranks below one that exposes a real gap in the evidence or a factual error.

## 1. Top 15

1. **Q139**: the course requires a design-focused project, and Ch1/Ch3 say outright "research only, not a deployed
   product". This is the one question that decides admissibility, not just the grade. The authors hand the jury the
   argument against themselves.
2. **Q013**: generative-AI use is "STRICTLY prohibited" by the guideline. A hesitant or inconsistent answer from
   either author is worse than any technical gap, and each must be able to defend every paragraph unaided.
3. **Q093**: a 9.1 / 9.2 / 9.1 per-seed spread, after 16 points of spread at 20k steps, looks like a reused checkpoint
   or a reporting slip. If it is a bug, the strongest p-hop claim falls, and the report's reputation for care
   falls with it.
4. **Q015**: 24% loss from int4 g128 RTN on a 124M model is unusually large, and the only cell W+Wᵀ wins depends on
   it. Running the quantizer on GPT-2 124M would expose a weak quantizer in minutes. Not knowing is the damage.
5. **Q115**: the shared matrix's int4 groups run along the output axis in the Wᵀ role, so "sharing is more fragile
   (61% vs 24%)" may be an artefact of how the groups are laid out. It is a confound in a headline verdict, cheap to
   test and untested.
6. **Q016**: the one out-of-sample check of the size trend (124M) comes out above the ladder's prediction, yet the
   Summary still says the cost is "predictable" and "falling with size". The headline claim conflicts with the
   largest model.
7. **Q137**: A2 improves at 2× the learning rate, and the text reads that as "A0 got worse". No A2 learning-rate
   check was done at 124M. That puts the "plateau at 15%" headline on an untuned recipe, and the reading of the
   probe looks like spin.
8. **Q023**: a failed gate was followed by a redesign until it passed, a rule was replaced after it read
   "inconclusive", and a narrow verdict was re-run. Together these undercut "every study was pre-registered", which
   is the report's main claim to rigour. Git dates can be set by hand.
9. **Q073**: the flagship 124M run compares only A2 with A0, which stores twice as much. So it answers the question
   the project dropped in September, and the fixed-storage verdict at the largest scale rests on 25–50M pilots.
10. **Q035**: by the project's own training-length results, a 10-epoch ViT at 40% top-1 is the regime in which W+Wᵀ
    must lose. The domain study therefore cannot separate domain from training length, and the vision verdict is
    circular. This is sharper than my own Q058.
11. **Q022**: the report measured that a tied FFN has an exactly symmetric Jacobian (it is a gradient field), but it
    treats this as a descriptive number rather than as a structural limit that the algebra forces. A specialist
    juror will ask why the most likely mechanism is buried, and a zero-parameter fix (a permutation between W and Wᵀ)
    was never tried.
12. **Q072**: the 124M noise band takes the SE of a three-seed *mean* and uses it as the noise of a *single* seed, so
    the band is about 2.5× too narrow. The verdict survives, but the same error recurs in the 124M quantization
    bands, and it is a plain statistics mistake in a pre-registered rule.
13. **Q103**: the stated reason for dropping GPT-2's 1/√(2L) residual scaling, that A2 "cannot" take it, is false: a
    scalar multiplier on the branch output does the job. This handicaps the baseline in every pair, and the
    justification is mathematically wrong.
14. **Q026**: FineWeb-Edu test perplexity sits 8.4% above validation "for an unknown reason". The offset is as large
    as the effects being measured. To an engineer an unexplained offset in the evaluation pipeline is a red flag
    until it is explained, even if it cancels within a pair.
15. **Q092**: low-rank factorisation at 50% storage halves compute as well. It is the obvious same-storage
    competitor, it sits in the report's own taxonomy (Ch2), it would take about 2 GPU-hours, and it is absent.
    "Out of scope" will sound weak next to the 64 node-hours spent on the 124M pair.

Just outside: Q126 (does seed-pairing pair anything when the init tensors differ?), Q122 (no system or mechanism
diagram in a design report; it folds into Q139), Q140 (a plateau is the default Chinchilla expectation), Q123
(the column-space argument, stated correctly, proves very little), Q129 (the "2 SE" rule is about p ≈ 0.18 at
n = 3).

## 2. Duplicates

- **Data-reuse contradiction between 5.8 and Ch6**: Q001, Q032, Q119, Q143.
- **Weak int4 quantizer / the one W+Wᵀ win**: Q010, Q015, Q098, Q104, Q120; Q002 (QAT/BitNet variant).
- **Int4 group axis of the shared matrix**: Q062, Q071, Q115; Q025 (tail statistics, same target).
- **Tied FFN = symmetric Jacobian / gradient field**: Q018, Q022, Q053; Q021 (the same gap, measurement side).
- **Attention pairing choice (K/V, Q/O, head split)**: Q009, Q024, Q051, Q047, Q082.
- **Fidelity to HaLViT and reproducing it**: Q004, Q047, Q080, Q091, Q105.
- **ViT study under-trained / one seed**: Q028, Q035, Q058, Q087, Q113.
- **HaLViT's cost in comparable units**: Q039, Q064.
- **W+Wᵀ vs simply a smaller dense model (effective parameters)**: Q029, Q045, Q066, Q075, Q095, Q125; Q138 is the
  cost-axis (Pareto) version.
- **124M contradicts the size trend**: Q016, Q043, Q111, Q144.
- **"Levels off near 15%" is post hoc**: Q027, Q067, Q068, Q089, Q108, Q140.
- **Learning rate / recipe tuned for A0**: Q019, Q065, Q101, Q108, Q110, Q133, Q137; Q130 (cooldown variant), Q083
  (batch-size variant).
- **30 of 30 benchmark cells**: Q056, Q142.
- **"Ten times the training tokens"**: Q033, Q074.
- **8.4% / price-on-capacity extrapolation**: Q084, Q132, Q134.
- **Composability and additivity**: Q012, Q069, Q090, Q097.
- **Borrowed noise band at 124M**: Q008, Q072, Q118.
- **Leniency of the reading rules**: Q007, Q052, Q057, Q129.
- **Pre-registration deviations**: Q023, Q049.
- **Each member's contribution**: Q116, Q131.
- **Who is the user / impact**: Q017, Q070, Q096, Q145.
- **Serving memory, bandwidth, kernels**: Q031, Q076, Q077, Q124.
- **Whole-file size, embeddings**: Q041, Q063.
- **What would you do differently**: Q006, Q059.
- **Missing structural baselines at fixed storage**: Q038, Q073, Q092, Q109, Q127.
- **Tokens per parameter counts embeddings**: Q088, Q094.
- **Residual scaling dropped**: Q011, Q103, Q114.
- **Missing prior work**: Q112, Q128.
- **Course-format items (design, standards, verification, diagrams)**: Q050, Q086, Q121, Q122, Q139.
- **Continuing after August / quantization first**: Q003, Q046.
- **Advisor and HaLViT authorship**: Q091, Q102.

## 3. Wrong or unfair

- **Q030**: "about 94B token-steps per arm, not the 79.6B quoted". 151,779 steps × 524,288 tokens = 79.6B tokens
  seen by the final model. The extra compute is in the cooldown branches, which add training compute but not
  tokens seen. The question conflates compute with training length. Its request for actual A100-hours is fair.
- **Q093**: the argument that evaluation noise makes a 0.1-point spread "implausible" assumes independent test
  samples per seed. If all seeds are scored on the same 2,000 held-out problems, item noise is shared and partly
  cancels in the paired difference. The spread is still worth checking, but "looks like a bug" overstates it.
- **Q134**: comparing the 0.91% cross-hardware perplexity tolerance with "the 2.6-point effect" mixes units: a 0.91%
  perplexity shift moves g by about 0.9 points, a third of the effect, not "comparable".
- **Q107**: "structurally incompatible with every model people deploy today" is overstated. Under GQA the K/V tie
  fails to type-check, but the Q/O tie and an up/down FFN tie (one third of a SwiGLU FFN) still apply. The fair
  form is "most of the saving disappears".
- **Q118**: "the rule had no real power" is the wrong word: a low threshold makes "shrinks" easy to *pass*, which is
  leniency, not low power. The point behind it (the band is borrowed from another regime) is fair.
- **Q061**: the suggested answer leans on "30/30 same sign" as independent evidence, which Q056/Q142 rightly
  say it is not. If the authors use that answer, they invite the follow-up.
- **Q125**: built on one seed and a reconstructed L4-A0 value. The questioner says so, so it is fair as a
  question, but the authors should not treat ρ = 0.89 → 0.74 as established until it is recomputed on three seeds.
