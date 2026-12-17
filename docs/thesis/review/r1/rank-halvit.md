# Ranking of the pooled questions: Dr. V. (HaLViT angle)

I left out my own questions: Q011, Q022, Q024, Q027, Q029, Q032, Q035, Q037, Q039, Q042, Q047, Q055, Q069, Q080, Q104,
Q105, Q110 and Q127. A question ranks high when the report has no answer to it, not merely when its topic matters.

## 1. Top 15

1. **Q123**: The report rests on the column-space argument, and Q123 shows the argument has the logic backwards: Wᵀ
   discards exactly the part of F(Wx) that leaves col(W). The report repeats the argument without checking it, so the
   motivation in Ch 1 and Ch 2 collapses unless the authors can restate it correctly in the room.
2. **Q093**: In the p-hop re-run, three seeds agree to within 0.1 points while the same comparison spread over 16
   points at 20k steps. That looks like a bug: the same run or test stream may have been reused. If the authors can't
   show the per-seed data, every p-hop claim is in doubt, along with the pipeline's credibility.
3. **Q073**: The flagship 124M run only compares A2 with A0, which is the 2% question the project dropped in September.
   The main question, iso-storage and looping, has no evidence at the largest scale, and the report never says so.
4. **Q015** (the cluster Q010/Q098/Q120): W+Wᵀ's only win depends on RTN int4 costing a 124M model 24%. That number is
   implausibly large, and no reference check was run on GPT-2 with the same quantizer. If the quantizer is weak, the
   one positive cell in the Summary is an artefact. The check costs minutes.
5. **Q115** (with Q062/Q071): Quantization groups run along the reduction axis for W but along the output axis for Wᵀ.
   This confound sits under the headline "sharing is far more fragile" (61% against 24%). The report never mentions it,
   and the test takes minutes.
6. **Q103**: The report says A2 "cannot" take residual scaling, but a fixed branch multiplier would do it. The reason
   given for moving the baseline off the GPT-2 recipe is stated too strongly, and the baseline is changed in every
   pair. Together with Q114, it questions whether H-S measures A0 getting worse at depth.
7. **Q028**: The vision study's own follow-up trigger fired and the runs were never launched. A one-seed result then
   carries the causal sentence "HaLViT's gain is attributable to its recipe". This is a protocol deviation that decides
   a headline, and it undercuts the pre-registration story.
8. **Q140**: A plateau in the gap is what a Chinchilla-form loss predicts for any model with fewer effective
   parameters. So "levels off near 15%" is no discovery, and the rough N_eff of about 74M is below A2's stored
   81.9M. A defence that sells the plateau as a finding is exposed by this.
9. **Q016** (with Q043/Q111): The 124M model is the only out-of-sample test of the size trend, and it lands far above
   the ladder line. The Summary still says "predictable" and "falling with size". This is a direct mismatch between
   the headline and the largest data point.
10. **Q125**: In effective-parameter units, a shared parameter may get less efficient with scale (ρ ≈ 0.89 → 0.74).
    That would reverse the one "SUPPORTED" scaling claim using numbers the report already has. If the authors cannot
    answer it, H-S becomes an artefact of measuring in perplexity percent.
11. **Q139**: Ch 1 and Ch 3 call the project "a research investigation, not a deployed product", which hands the jury
    a reason to fail the course's first gate (design focus). This could change the grade whatever the science, and the
    fix is reframing, which the authors may not have prepared.
12. **Q072**: The 124M rule's noise band takes the SE of a three-seed mean and uses it as single-seed noise, so it is
    about 2.5× too narrow. The same band is reused for 124M quantization, where the P2 flip and the 160-tpp fragility
    cell sit near it. This is a concrete error in a pre-registered rule.
13. **Q101**: The design can't tell whether the cost comes from the function class or from the optimizer. Q101 names
    cheap discriminating tests: gradient cosine between the two roles, distilling A0 into the A2 class, and a soft-tie
    path. Without them, "does not pay" may just mean "does not pay under GPT-3 SP hyperparameters".
14. **Q013**: If the course strictly prohibits generative tools and the authors cannot give a straight, compliant
    answer, nothing else matters. It ranks here because the stakes are high, not because it bears on the science.
15. **Q023** (with Q049): Pre-registration is the report's main methodological claim. Q023 shows a pattern of gates and
    rules amended after outcomes were seen, and it asks whether the timestamps can be verified. There is no amendment
    table, so the claim "every study was pre-registered" is open to attack as stated.

Ranked just below: Q026 (unexplained 8.4% offset between test and validation perplexity), Q109/Q092 (no low-rank or
2:4 baseline at 50%), Q130 (plateau as a cooldown artefact), Q129 (the reading rule's false-positive rate), Q102
(conflict of interest), Q079 (on p-hop, W+Wᵀ does beat same-storage A0).

## 2. Duplicates

- **Data-reuse contradiction between Ch 5 and Ch 6**: Q001, Q032, Q119, Q143
- **Checking against HaLViT's code and regime, reproducing HaLViT**: Q004, Q047, Q080, Q091
- **Attention pairing and head split**: Q009, Q024, Q047, Q051, Q082
- **The tied FFN is a gradient field (symmetric Jacobian)**: Q018, Q022, Q053; related: Q123, Q144
- **Dense-halving price vs W+Wᵀ price, effective parameters**: Q029, Q045, Q066, Q095; related: Q075, Q125, Q064
- **ViT study is under-trained, so domain is confounded with training length**: Q035, Q058, Q087, Q113; partly Q028
- **A2's learning rate and recipe not tuned**: Q065, Q108, Q110, Q133, Q137; partly Q101
- **"Levels off near 15%" is post hoc**: Q027, Q067, Q068, Q089, Q108, Q140
- **124M contradicts the size trend H-S**: Q016, Q043, Q111, Q144
- **RTN int4 is a weak or straw quantizer**: Q010, Q015, Q098, Q120; related: Q002 (QAT), Q104 (asymmetric hedging)
- **Quantization group axis for Wᵀ, causes of fragility**: Q062, Q071, Q115; related: Q025
- **Partial sharing and the 8.4% extrapolation**: Q042, Q084, Q132, Q134; related: Q040
- **Composability from one seed, super-additivity**: Q012, Q069, Q090, Q097
- **No iso-storage baseline at 124M**: Q038, Q073; related: Q138
- **Residual scaling and baseline handicap**: Q011, Q103, Q114; related: Q019
- **"30 of 30" zero-shot tally**: Q056, Q142
- **"Ten times the tokens"**: Q033, Q074
- **Narrow p-hop H-L verdict**: Q052, Q057
- **Embeddings counted in tokens per parameter**: Q088, Q094
- **Single seed and noise band at 124M**: Q061, Q072, Q118; related: Q008
- **Pre-registration deviations**: Q023, Q049; related: Q028
- **Seed independence and statistics**: Q007, Q099, Q126, Q129, Q135
- **HaLViT's cost in comparable units**: Q039, Q064
- **No look inside the weights (mechanism)**: Q005, Q021, Q141
- **Who is the user, deployment value**: Q017, Q070, Q096, Q145
- **Serving memory, bandwidth and kernels**: Q031, Q076, Q077; related: Q124
- **Whole-file size reduction**: Q041, Q063
- **Low-rank and sparse baselines**: Q092, Q109
- **What would you do differently**: Q006, Q059
- **Contribution split, TODO**: Q116, Q131
- **Conflict of interest (advisor co-authored HaLViT)**: Q102, and weak spot 11 in my review

## 3. Wrong or unfair

- **Q101** (and the init part of **Q019**): "both start from N(0, 0.02²), so their forward scales differ by a factor
  of 2." That is equally true of A0, whose W1 and W2 have the same init and the same fan-ins. The init mismatch is not
  specific to the tie. The questions about summed gradients and single decay still stand.
- **Q103**: Calling the report's reason "mathematically false" is too strong. The report says the *weight* scaling
  cannot be applied to W_qᵀ without scaling the queries, which is literally true. A branch multiplier is a different
  mechanism, and under Adam its training dynamics differ from init scaling. The useful point (an alternative existed,
  so why change A0) is fair. The charge of falsehood is not.
- **Q093**: The claim that the 0.1-point spread is "implausible" is overstated if all three seeds are scored on the
  same 2,000-problem stream. Paired item-level noise is then smaller than the ~1 point assumed. Asking for the per-seed
  numbers is fair; implying a bug before seeing them is not.
- **Q107**: "Incompatible with every model people deploy" overstates it. Under GQA the FFN tie and the Q/O tie still
  apply; only the K/V tie fails dimensionally. The type-check point is correct.
- **Q016**: The point is fair, but the comparison is not like-for-like. The ladder's 11.8% prediction comes from cosine
  runs at 8–16 tokens per parameter with a 12k batch, and the 124M figure is WSD at 640 with a 524k batch. The report
  already flags these differences. The question should ask the authors to stop calling the trend predictable, not
  treat the gap as a clean falsification.
- **Q030**: Not wrong, but it reads like a correction. 79.6B is the right number of tokens seen per measured model. The
  ~94B counts the cooldown branches as extra compute. Both numbers are valid, and the report should give both.
