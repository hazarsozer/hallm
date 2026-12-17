# Ranking of pooled questions: statistics and research design (Prof. D.)

My own questions, skipped from the ranking: Q007, Q008, Q016, Q023, Q028, Q040, Q044, Q056, Q057, Q067, Q068, Q071, Q072, Q074, Q090, Q093, Q126, Q129, Q134, Q135.

Ranking criterion: how badly an unprepared answer would damage the defence. A question the report already answers, or that a one-sentence fix disposes of, ranks lower than one that exposes a gap in the evidence.

## 1. Top 15

1. **Q125.** It recomputes the one positive scaling claim (H-S) in effective-parameter units and suggests the opposite reading: a falling g is what any fixed-fraction handicap shows under a power-law loss. No new run is needed to settle it, and the authors almost certainly have not prepared for it.
2. **Q095.** From the report's own numbers, a W+Wᵀ model is worse than a dense model with the parameters simply removed, and it costs twice the FLOPs. "Price on capacity" is then the generic price of fewer parameters, so Contribution 2 is reframed as "the Wᵀ path buys nothing or less than nothing".
3. **Q140.** The pre-registered 124M rule (closes / shrinks / does not shrink) could not detect a plateau at all, and a plateau is the default prediction of a Chinchilla-form loss. The headline "levels off" is therefore both unregistered and unsurprising, and the requested fit g∞ with an interval is the right analysis.
4. **Q137.** The report's own probe shows A2 improving at 2× LR while A0 gets worse, and the text reads this as "A0 getting worse". The arm-at-its-best comparison moves the cost by about a point, there was no A2 LR check at 124M, and the plateau headline is exactly what a mis-set rate would produce.
5. **Q113.** The ViT "domain" test runs in the under-trained, capacity-bound regime where the report's own training-length results already predict a large W+Wᵀ cost. The study cannot separate domain from regime, so the verdict is circular. It is also one seed, with the fired follow-up trigger not acted on.
6. **Q073.** The flagship 124M run answers only the question the project demoted in September (A2 vs same-shape A0). There is no iso-storage dense or looped arm at 124M, so the fixed-storage conclusion at the largest scale is carried over from 25–50M pilots at about 16 tokens/param.
7. **Q015.** A 24% int4 RTN loss at 124M is implausibly large. The only matched-resource cell W+Wᵀ wins depends on it, and the test is cheap: GPT-2 with the same quantizer, plus a zero-point or clipping fix.
8. **Q083.** Batch is 43× larger at the same peak LR, and the first 124M point is 3,794 steps, 18% of them warmup. Batch size is a first-order variable that was never varied, and the report's own Figure 5-6b points at it, so the 30% early cost may be a recipe artifact.
9. **Q103.** The report's stated reason for dropping the 1/√(2L) residual scaling is mathematically false: a branch scalar does it without touching the queries. The baseline recipe was therefore changed for every pair on a wrong justification, and this interacts with the depth ladder (see Q114).
10. **Q042.** The headline "does not pay / at least 12%" is built on the most aggressive arm. L10-A2attn ties L8-A0 at iso-storage (+0.16%, mixed signs), so the honest scoped conclusion is "full sharing does not pay; attention-only roughly breaks even".
11. **Q118.** One seed at 124M, with a borrowed ε from a different schedule, batch and size, when a second seed of the short points (T ≤ 64, about 8B tokens) was cheap. That makes "why not?" hard to answer. (Q118's "no power" wording should read "not discriminating"; see section 3.)
12. **Q079.** In Table 5-11 W+Wᵀ beats the same-storage unshared model on p-hop (H-C supported, 100% vs 37% at p = 2), while the Discussion's summary sentence implies it loses everywhere. This is a factual misstatement in the conclusions.
13. **Q102.** The advisor is a co-author of the paper under test (confirmed in references.bib), and the report does not disclose it. For a methods juror that is a conflict-of-interest disclosure failure, and the hedging in 5.3 and 5.8 reads differently once it is known. The fix is easy, but being asked unprepared would hurt.
14. **Q130.** The plateau may be a cooldown artifact: a 20% cooldown to 0.1× peak, while A2 gained more from annealing in the rehearsal (1.7 points). The branch bases exist, so "not done" has no compute excuse.
15. **Q088.** "Tokens per parameter" counts embeddings, which are 67% of L4 but 32% of 124M. Figure 5-6a, the figure the plateau is read from, changes alignment on a non-embedding basis, and panel (b) is then needed as a post-hoc rescue.

Just outside the top 15: Q018/Q053 (the symmetric-Jacobian constraint is a missed mechanism, not an evidential flaw), Q127 (depth-only reinvestment of saved storage), Q004/Q047 (implementation fidelity to HaLViT's code), Q109/Q092 (no low-rank or 2:4 baseline), Q119 (the data-reuse contradiction; real, but easy to fix).

## 2. Duplicates

- **Data-reuse contradiction between Section 5.8 and Ch 6:** Q001, Q032, Q119, Q143 (also my weak spot 2).
- **Plateau "levels off near 15%" is post-hoc / unsupported:** Q027, Q067, Q089, Q108, Q140; overlapping with Q068 (extrapolation asymmetry) and Q118 (one seed).
- **Borrowed noise band and one seed at 124M:** Q061, Q072, Q118; Q008 for the quantization bands.
- **Size trend contradicted by 124M / H-S scope:** Q016, Q043, Q111, Q144; Q125 (effective-parameter reading) is related but distinct.
- **Optimizer-step alignment and recipe as an explanation of the 124M cost:** Q044, Q083, Q027.
- **W+Wᵀ worse than simply removing parameters; dense price per % storage:** Q029, Q045, Q066, Q095; related: Q075, Q125 (N_eff units).
- **Price-on-capacity extrapolation / the 8.4% figure / partial sharing:** Q084, Q132, Q134.
- **Learning rate not tuned for A2:** Q065, Q110, Q133, Q137; Q101 (optimisation vs expressivity) and Q108 overlap.
- **Int4 RTN quantizer weak, so the P2 "win" is suspect:** Q010, Q015, Q098, Q120; Q104 (asymmetric hedging) and Q002 (QAT baseline) are adjacent.
- **Quantization group axis on the shared matrix:** Q062, Q071, Q115; Q025 (tail statistics) is adjacent.
- **ViT under-trained, domain confounded with regime:** Q035, Q058, Q087, Q113; Q028 (one seed, trigger not run) overlaps.
- **Reproduce HaLViT itself / its regime:** Q080, Q091; Q039 and Q064 (HaLViT's controlled cost and units) are a pair.
- **HaLViT implementation fidelity and attention pairing / head split:** Q004, Q047, Q082; pairing alternatives: Q009, Q024, Q051.
- **Symmetric-Jacobian (gradient-field) FFN constraint:** Q018, Q022, Q053; Q123 and Q141 are adjacent (column-space argument, weight spectra).
- **Mechanism inside the weights not measured:** Q005, Q021, Q141.
- **No iso-storage baseline at 124M:** Q038, Q073.
- **Composability claim from one seed, super-additive:** Q012, Q069, Q090, Q097.
- **"Ten times the tokens" factor:** Q033, Q074.
- **"30 of 30" zero-shot tally:** Q056, Q142.
- **Pre-registration deviations / forking paths:** Q023, Q049.
- **Tokens-per-parameter counts embeddings:** Q088, Q094.
- **Residual scaling dropped:** Q011, Q103, Q114.
- **Who is the user / storage-only saving:** Q017, Q070, Q145; deployment kernels: Q031, Q076, Q077.
- **End-to-end file size including embeddings:** Q041, Q063.
- **Author contributions / TODO split:** Q116, Q131.
- **What would you do differently:** Q006, Q059.
- **Missing structural baselines (low-rank, sparsity):** Q092, Q109.

## 3. Wrong or unfair

- **Q118:** "the borrowed ε makes the threshold almost impossible to miss, so the rule had no power". That has it backwards: a lenient threshold gives high power to declare "shrinks". The real problem is that the rule could not tell the interesting outcomes apart (shrink-then-plateau vs steady shrink). The point stands; the wording is wrong.
- **Q030:** "about 94B token-steps per arm, not the 79.6B quoted" is not a correction. 79.6B is the tokens seen by the final model; the extra ~15B are cooldown-branch compute. Both numbers are right for different quantities. A fair request is to state both.
- **Q123:** it is fair to ask whether the authors examined the column-space argument, but the argument is HaLViT's, and the project's stated aim was to test it empirically. Faulting the students for the argument's weakness is partly unfair. The fair version is "why did you repeat it uncritically as motivation?"
- **Q140:** the N_eff ≈ 74M "illustration" uses Hoffmann et al.'s constants, fitted on another corpus and tokenizer, against a 124M FineWeb model. The question labels it an illustration, but in the room it could be heard as a measured result. The suggested per-arm fit is the fair part.
- **Q125:** the efficiency ratios come from one seed and a reconstructed L4-A0 value, and they use local depth-doubling slopes as the yardstick. The direction is plausible, but the 0.89 → 0.74 figures should not be presented as findings until recomputed from three-seed means.
- **Q061:** not wrong, but it overstates the answer it offers. "15 points is ~60× ε" repeats the SE-vs-SD error (ε is a three-seed SE, not single-run noise), and "30/30 zero-shot" is not independent evidence (see Q056/Q142).
- **Q013:** legitimate as a course-rule question but outside the report's content. It cannot be judged from the report and should not count toward its grade.
