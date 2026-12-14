# Rank, phase 2: compression juror (Prof. K.)

My own questions, which I skipped: Q002, Q004, Q009, Q015, Q041, Q043, Q045, Q052, Q053, Q075, Q077, Q097, Q100, Q108,
Q109, Q112, Q113, Q115.

## 1. Top 15 (questions from the other jurors)

1. **Q123.** HaLViT's column-space argument, the report's whole motivation, is mis-stated. Wᵀ throws away exactly
   the part of F(Wx) that "leaves the column space". The authors have never examined the argument, so a correct
   derivation in the room would leave them with no mechanistic premise.
2. **Q010.** The only matched-resource cell W+Wᵀ wins rests on a symmetric, zero-point-free RTN int4 that nobody
   ships. If a calibration-free fix (asymmetric quantization, small groups, HQQ) removes A0's 24% loss, a Summary
   sentence disappears. It takes minutes to check, so "not done" is hard to defend.
3. **Q125.** Measured in effective parameters per stored parameter, the one "SUPPORTED" scaling claim (H-S) may run
   the other way, from about 0.89 to 0.74. The data already exist, and the authors are unlikely to have prepared for
   this.
4. **Q073.** The flagship 124M run answers the question the project abandoned in September (A2 against A0). At the
   largest size there is no iso-storage dense model and no looped model. So "loses at fixed storage" at 124M is carried
   over from 25–50M pilots.
5. **Q140.** A constant gap that "levels off" is what a Chinchilla-form loss predicts for a model with fewer effective
   parameters. The headline "levels off near 15%" is a post-hoc reading of three single-seed points, and the
   pre-registered rule could not detect a plateau.
6. **Q137.** The report's own probe shows A2 improving at 2× the learning rate while A0 degrades. That optimum is
   never bracketed, and there is no learning-rate check at 124M, so the headline plateau may be a recipe effect.
7. **Q039.** HaLViT's "about one point at 2×" compares HaLViT-T² against PVTv2-B1, two different architectures, not a
   controlled ablation of the tie. If so, the framing of the whole project ("small in vision, 14% in language")
   compares quantities of different types. The like-for-like language number (iso-storage, 2–4%) is much smaller.
8. **Q022.** The FFN tie is confined to gradient (conservative) fields, so its Jacobian has no rotation part, and the
   report measured exactly this but filed it as descriptive. The question also names a zero-cost test: a fixed
   permutation between W and Wᵀ. It is the most interesting finding the report leaves unexploited.
9. **Q144.** The 124M point breaks the ladder fit (predicted about 11.8%, measured 15%, and WSD should have made it
   lower still). A depth-not-width reading fits better than "scale helps", and the Summary still leads with "falls
   with size".
10. **Q093.** The 80k p-hop rerun reports seed differences of 9.1, 9.2 and 9.1 points, against about 1 point of
    evaluation noise and 1.2 points of run-to-run noise. If this turns out to be a scoring or reuse bug, a headline
    claim (looping beats W+Wᵀ on reasoning) loses its support.
11. **Q023.** A failed gate led to a dataset change, a rule was replaced after an "inconclusive" reading, and a narrow
    verdict earned a rerun. Together these are a garden of forking paths, and they attack the report's main
    methodological selling point. An amendment table showing before/after timing is needed.
12. **Q042.** The partial variant, L10-A2attn, ties the unshared L8 at iso-storage (+0.16%, signs split across seeds),
    and Experiment 4 recommends A2attn. Yet the conclusion says "at least 12% at every size". The headline is built on
    the most aggressive arm.
13. **Q072.** The 124M rule takes ε, the standard error of a three-seed mean (0.24), and applies it to single-seed
    values. The right band is about 1.2 points, not 0.48. The same mix-up recurs in the 124M quantization bands. Most
    verdicts survive, but this is a provable error in the construction of the pre-registered rules.
14. **Q114.** Neither arm uses GPT-2's residual scaling, which degrades the A0 baseline to match what A2 can take, and
    the ladder's depth axis moves with it. A0 could take the scaling, and one L16 A0 run would show whether H-S
    partly reflects a handicapped baseline.
15. **Q139.** This one is outside my angle but could cost grade points. The report argues against its own design
    focus ("a research investigation, not a deployed product"). A design-space and decision-table framing is cheap to
    add.

## 2. Duplicates

- **Ch5/Ch6 contradiction on data reuse:** Q001, Q032, Q119, Q143
- **A weak int4 quantizer behind the 124M win:** Q010, Q015, Q098, Q120; Q104 (asymmetric hedging) overlaps
- **A2 int4 fragility (group axis or weight tails):** Q062, Q071, Q115; Q025 is the tail-statistics variant
- **ViT study run in the under-trained regime:** Q035, Q058, Q087, Q113; Q028 (one seed, triggered follow-up seeds not run)
- **HaLViT reproduction and implementation fidelity:** Q004, Q047, Q080, Q082, Q091, Q105
- **What HaLViT's "small cost" really is:** Q039, Q064; Q055 (the HaLViT\* ablation) is related
- **Attention pairing choice:** Q009, Q024, Q051; Q047 and Q082 on the head split; Q005 (logit/gain coupling) related
- **Gradient-field FFN and missing internal analysis:** Q018, Q022, Q053; Q021, Q141 (spectra and weight analysis)
- **"Price on capacity" equals the dense price (N_eff):** Q029, Q045, Q066, Q095, Q075, Q125; Q054 (translate the bar)
- **Size trend contradicted at 124M:** Q016, Q043, Q111, Q144
- **The 124M plateau is unproven:** Q027, Q067, Q089, Q108, Q140, Q068; Q130 (cooldown), Q083 (batch), Q044 (WSD offset), Q118 (borrowed ε)
- **Learning rate untuned for A2:** Q065, Q110, Q133, Q137; Q101 (optimisation versus expressivity)
- **Residual scaling and the baseline recipe:** Q011, Q103, Q114
- **Composability claim:** Q012, Q069, Q090, Q097
- **The "2% buys 8.4%" extrapolation:** Q084, Q132, Q134
- **Statistics of the p-hop verdict:** Q052, Q057; Q093 (the suspicious spread) separate; Q079 (W+Wᵀ wins H-C on p-hop)
- **Tokens-per-parameter definition:** Q088, Q094
- **Zero-shot tallies:** Q056, Q142 (30/30); Q033, Q074 ("ten times")
- **End-to-end file size and embeddings:** Q041, Q063
- **Serving reality (bandwidth, kernels, tensor parallelism, user):** Q017, Q031, Q070, Q076, Q077, Q096, Q124
- **Training-time upside:** Q060, Q100
- **Iso-storage beyond depth:** Q038, Q073, Q127
- **Missing structural baselines:** Q092, Q109; Q002 (QAT)
- **Missing related work:** Q112, Q128
- **Pre-registration deviations:** Q023, Q049, Q028
- **Leniency of the reading rules:** Q007, Q129, Q135, Q126, Q072
- **Lessons learned and ordering:** Q003, Q006, Q059
- **Contribution split:** Q116, Q131

## 3. Wrong or unfair

- **Q103.** Calling the report's reason "mathematically false" is overstated. The report says A2 cannot scale the
  *weight* W_q without scaling the queries, which is true. A branch multiplier is a different intervention: it matches
  weight scaling at initialisation, but not under AdamW, where it changes the effective step size. The alternative is
  fair; the label is not. Q114 makes the useful version of the point.
- **Q093.** "Implausible, looks like a bug" is an accusation where a check is warranted. The difference is paired on
  the same 2,000 problems, so its evaluation noise is below the unpaired ~1.5 points. Three values within 0.1 is
  unlikely, but not impossible. Ask for the per-seed numbers; don't presume a bug.
- **Q140.** The "N_eff ≈ 74M, below A2's stored 81.9M" figure uses Hoffmann et al.'s constants, fitted on another
  corpus and tokenizer. The question flags it as an illustration, but the number should not be quoted to the
  authors as evidence. The plateau-is-expected argument stands without it.
- **Q066.** Its L4-A0 value (29.05) does not match the seed-1337 numbers (≈29.15). The slip is minor and does not
  change the argument.
- **Q013.** It cannot be judged from the report: it concerns compliance with course rules, not the report's content.
  It is not unfair, but it is out of scope for a review of the report.
- **Checked and correct, though they may look wrong:**
  - Q030's ~94B tokens per arm: the main run to 0.8 × 79.6B plus the six 20% cooldown branches is about 94B
    tokens of compute.
  - Q016's 11.8% ladder prediction at 85M.
  - Q088/Q094's ~49 tokens per non-embedding parameter at L4.
