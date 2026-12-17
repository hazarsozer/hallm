# Rank of pooled questions: Dr. S. (scaling and training recipes)

I skipped my own questions: Q019, Q020, Q033, Q073, Q081, Q083, Q087, Q094, Q095, Q098, Q099, Q111, Q114, Q118,
Q119, Q130, Q137, Q140.

## 1. Top 15 (questions from other jurors)

1. **Q125.** It recasts the one positive scaling claim (H-S) in effective-parameter units, where the shared
   parameter's worth falls with size (about 0.89 to 0.74). If that holds, "the cost shrinks with scale" is a power-law
   artefact. It needs no new runs, so "no time" is not an answer.
2. **Q015.** The only matched-resource cell that W+Wᵀ wins rests on a 24% RTN-int4 loss that is implausibly large for
   g128 at 124M. If the quantizer is weak, a headline sentence of the Summary falls. Checking it costs minutes.
3. **Q018.** The tied FFN is a gradient field with a symmetric Jacobian. The report measured this (rotation share
   exactly 0) and never said it is forced by the algebra. That is a missed mechanism in a mechanism thesis, and it
   undercuts the column-space framing the project is built on.
4. **Q072.** The 124M noise band uses a three-seed SE where a single-seed SD is needed. That is a construction error
   in a pre-registered rule, and it also affects the 124M quantization bands. The verdict survives, but the error
   shows that the protocol the report sells as its strength has a hole.
5. **Q093.** Three seeds agreeing to 0.1 points (9.1/9.2/9.1) is statistically implausible given the run-to-run noise
   the report itself gives. If this is a reuse or reporting bug, the p-hop claim and trust in the pipeline both
   suffer.
6. **Q103.** The stated reason for dropping 1/√(2L) from both arms is mathematically false: a branch scalar decouples
   the residual write from the queries. So the baseline was handicapped on a wrong argument, and the effect grows with
   depth, which is the ladder's size axis.
7. **Q039.** The report never states what kind of comparison HaLViT's "small cost" is. If it is cross-architecture and
   iso-accuracy, the matching language number is the 2–4% iso-storage gap, not 12–15%, and the project's framing
   ("why does it work there and not here?") changes.
8. **Q084.** "A 2% budget buys 8.4% storage" is a line through the origin, extrapolated below the smallest measured
   point (16.7%). Partial sharing could be near-free and reverse the practical conclusion, and it was never run.
9. **Q042.** L10-A2attn ties the unshared L8 at iso-storage, and Exp 4 recommends A2attn. Yet the 124M run and the
   conclusions ("at least 12% at every size") use only full sharing. "It does not pay" is overstated for the variant
   the authors themselves recommend.
10. **Q115.** RTN groups run along the stored axis, which is the wrong axis for the Wᵀ role. The "sharing is more
    fragile" verdict (61% vs 24%) is therefore confounded. The fix is an evaluation-only run.
11. **Q139.** This is a course gate, not a technical point. Ch 1 and Ch 3 call the project "research only … not a
    product", which hands the jury the argument against the design-focus requirement. It could cost grade regardless
    of the results.
12. **Q044.** The optimizer-step alignment (Fig 5-6b), on which the future-work plan rests, ignores the measured
    1.7-point WSD offset. With the offset applied the curves do not "meet".
13. **Q068.** The size line is called "not sound" to extrapolate, yet the three-point, one-seed tail slope is
    extrapolated to "would not reach 2% in any trainable budget". That is an asymmetric standard, and it runs in the
    direction of the conclusion.
14. **Q080.** HaLViT's own regime was never run, despite having its code and the compute. The explanation of the gap
    stays untested, and the advisor co-authored HaLViT (Q102), so the question will come.
15. **Q127.** The fixed-storage verdict only ever spends the saved storage on depth. A2 reinvested in width was never
    tried, so the claim is really "W+Wᵀ plus depth loses", in the regime where looping is strongest by construction.

Not ranked despite being asked often: the data-reuse contradiction between Ch 5.8 and Ch 6 (Q001/Q032/Q143). It is
embarrassing, but one rewritten sentence fixes it.

## 2. Duplicates

- **Ch 5.8 and Ch 6 contradict each other on data reuse:** Q001, Q032, Q119, Q143.
- **No iso-storage baseline at 124M / W+Wᵀ dominated:** Q038, Q073, Q138.
- **"Levels off near 15%" is post-hoc, one seed, recipe-dependent:** Q027, Q067, Q089, Q108, Q140 (Q068 is the
  extrapolation variant).
- **The 124M point contradicts H-S:** Q016, Q043, Q111, Q144. Q125 is related but uses a different normalisation.
- **The dense model's price equals W+Wᵀ's price (Wᵀ buys nothing); effective parameters:** Q029, Q045, Q066, Q075,
  Q095, Q125.
- **Tied FFN is a gradient field / symmetric Jacobian:** Q018, Q022, Q053.
- **No internal measurements of the trained weights:** Q005, Q021, Q141.
- **Attention pairing choice:** Q009, Q024, Q051.
- **Faithfulness to HaLViT's code, head split and block:** Q004, Q047, Q082, Q105.
- **HaLViT never reproduced or run in its own regime:** Q080, Q091 (Q102 is the advisor angle).
- **HaLViT's cost not in comparable units:** Q039, Q064.
- **ViT study under-trained and one seed:** Q028, Q035, Q058, Q087, Q113.
- **Weak RTN int4 makes the one win suspect:** Q010, Q015, Q098, Q104, Q120 (Q002 asks for QAT, the stronger form).
- **Quantization group axis and tails behind A2's fragility:** Q025, Q062, Q071, Q115.
- **LR and recipe tuned for the unshared arm; optimisation vs expressivity:** Q019, Q065, Q101, Q110, Q133, Q137.
- **Residual scaling and LayerScale:** Q011, Q103, Q114.
- **"Ten times the tokens":** Q033, Q074.
- **The 30/30 benchmark tally:** Q056, Q142.
- **Borrowed noise bands at 124M:** Q008, Q072, Q118.
- **Pseudo-replication / seed reuse in the ladder fit:** Q099, Q135.
- **Lenient reading rule, multiplicity:** Q007, Q129.
- **p-hop H-L verdict is marginal:** Q052, Q057.
- **Composability and additivity:** Q012, Q069, Q090, Q097.
- **The 8.4% extrapolation; partial sharing untested:** Q084, Q132, Q134.
- **Tokens per parameter counts embeddings:** Q088, Q094.
- **No user; deployment relevance:** Q017, Q070, Q096, Q145.
- **Serving reality (kernels, bandwidth, transposes):** Q031, Q076, Q077 (Q124 is the tensor-parallel variant).
- **Whole-file size:** Q041, Q063.
- **Contribution split / TODO:** Q116, Q131.
- **"What would you do differently":** Q006, Q059.
- **Missing low-rank / sparsity baselines:** Q092, Q109.
- **Deviations from pre-registration:** Q023, Q049 (Q046 is the project-level stopping variant).

## 3. Wrong or unfair

- **Q030.** "About 94B token-steps per arm, not the 79.6B quoted" mixes two numbers. 79.6B is what the final model
  saw, which is the right count for tokens per parameter. About 94B is the total processed including the discarded
  cooldown branches (79.6B + 0.2 × (2 + 4 + 8 + 19.9 + 39.8)B ≈ 94B). Asking for the compute number is fair; calling
  79.6B wrong is not.
- **Q016.** It uses "the ladder predicts about 11.8% at 85M". The ladder was fitted at a fixed 614M tokens (8–16
  tokens per parameter), so it predicts nothing for a 124M model at 160–640 tokens per parameter. The size-trend
  contradiction is real (see Q111/Q125), but this number is not the way to show it.
- **Q135.** "The same three data orders over and over" overstates the problem: the seeds fix the order generator, but
  the studies use different corpora (WikiText-103, FineWeb-Edu builds, ImageNet, generated p-hop). Within one corpus
  the point stands.
- **Q061.** Not wrong, but a softball. The report already answers it (a 15-point gap against a 0.24 band, 30 of 30
  same-sign cells), so it should not take defence time.
