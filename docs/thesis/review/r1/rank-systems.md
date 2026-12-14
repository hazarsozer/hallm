# Rank r1: systems and inference juror (Eng. M.)

My own questions, which I skipped: Q010, Q026, Q030, Q031, Q038, Q060, Q062, Q063, Q070, Q076, Q092, Q096, Q107,
Q124, Q136, Q138.

I ranked by how much damage a weak answer would do: to the grade, to a headline claim, or to the jury's trust in the
numbers. A question the report already answers ranks low, even when it is important.

## 1. Top 15

1. **Q139**: The course gates on "design-focused", and the report itself calls the work "research only … no deployment work" and "not a deployed product". If this gate fails, every other strength matters less, and the authors have argued against themselves in writing.
2. **Q015**: The only cell W+Wᵀ wins rests on a home-made int4 quantizer that was never checked against a reference. The int4 loss (24% at 124M) is several times what RTN g128 usually costs, so the result may be an artefact of the quantizer.
3. **Q095**: Halving the dense model costs about the same as W+Wᵀ (0.24%/% against 0.24–0.29%/%), and the shallow model pays half the FLOPs. So the Wᵀ path buys zero or negative capacity. That rewrites Contribution 2 from "a price on capacity" to "the transposed reuse is worth nothing", and the report never states it.
4. **Q073**: The flagship 124M run answers the question the project dropped in September. There is no iso-storage dense or looped arm at 124M, so the fixed-storage verdict at the largest scale is carried over from 25–50M models.
5. **Q140**: The "levels off near 15%" headline is not pre-registered, and it is what a Chinchilla-form loss predicts by default for a smaller model. The rough N_eff (≈74M) is below A2's own stored size. That makes the plateau the expected outcome rather than a finding, and it reads as post-hoc.
6. **Q093**: A spread of 9.1/9.2/9.1 points across three seeds is statistically implausible given 2,000 test items and 1.2-point rerun noise. If the authors cannot show per-seed raw accuracies, the jury will suspect an evaluation bug, and doubt spreads to the other numbers.
7. **Q016**: The Summary says "falling only slowly with size", but the largest model has the highest cost (15.06% against about 11.8% predicted by the ladder). The one out-of-sample test of H-S failed, and the explanation offered (Fig 5-6b) is post-hoc.
8. **Q137**: A2 improves at 2× LR while A0 gets worse, and the text spins this as "A0 getting worse". No A2 LR check was done at 124M, although the stored branch bases made one cheap. The 15% headline therefore depends on an untuned recipe for the treatment arm.
9. **Q018**: The tied FFN is a gradient field with a symmetric Jacobian, which is a clean structural reason for the cost. The report measured it (rotation share exactly 0) but filed it as "descriptive". A theory-minded examiner will conclude that the authors missed their own mechanism.
10. **Q123**: The column-space argument, the project's whole motivation, is stated incorrectly: Wᵀ discards exactly the part of F(Wx) that leaves col(W). An examiner who writes this on the board can take apart chapters 1–2 in one minute.
11. **Q113**: The ViT "domain" test runs in the under-trained regime where the authors' own hypothesis predicts W+Wᵀ loses. It cannot separate domain from training length, yet it backs Contribution 3 and the attribution to HaLViT's recipe.
12. **Q080**: The HaLViT code was in hand, but the claim being tested was never reproduced, and the attribution "HaLViT's gain is due to recipe" is never tested at HaLViT's own regime. The advisor is a HaLViT co-author (see Q102), so this will be asked.
13. **Q042**: L10-A2attn ties the unshared model at iso-storage (+0.16%, mixed signs). The headline "it does not pay / at least 12% at every size" is therefore true only of full sharing, which was the arm chosen for 124M.
14. **Q103**: The reason given for dropping 1/√(2L) for both arms is mathematically false: a scalar on the branch output works for A2. So every baseline was weakened on a wrong premise, and the depth ladder confounds it with the variable under test (Q114).
15. **Q001**: Chapter 6 asserts the data-reuse mechanism that Section 5.8 refutes. It is trivial to fix, but if it survives into the submitted version it is the first contradiction every juror finds, and it sits in the report's only causal explanation.

Just outside the top 15: Q072 (the SE/SD mix-up in the borrowed noise band; the verdicts survive) and Q084/Q134 (the
8.4% figure is an extrapolation below the smallest measured point).

## 2. Duplicates

- **Ch 5.8 vs Ch 6 data-reuse contradiction:** Q001, Q032, Q143, Q119
- **Weak int4 RTN baseline / the one W+Wᵀ win:** Q010, Q015, Q098, Q120, Q104 (asymmetric hedging), Q002 (QAT variant)
- **Group axis / A2 int4 fragility:** Q062, Q071, Q115, Q025 (tail statistics)
- **No iso-storage arm at 124M:** Q038, Q073
- **W+Wᵀ worse than a plain smaller dense model / effective parameters:** Q029, Q045, Q066, Q095, Q125, Q075
- **Symmetric Jacobian / gradient-field FFN:** Q018, Q022, Q053; related: Q141, Q021 (no look inside the weights)
- **Attention pairing choice and head split, fidelity to HaLViT:** Q009, Q024, Q051, Q047, Q082
- **H-S contradicted by 124M / depth vs width:** Q016, Q043, Q111, Q144
- **The plateau is post-hoc / its robustness:** Q027, Q067, Q089, Q140, Q068; recipe variants: Q108 (LR), Q130 (cooldown), Q083 (batch)
- **LR not tuned for A2:** Q065, Q101, Q110, Q133, Q137, Q108
- **ViT study under-trained / one seed:** Q035, Q058, Q087, Q113, Q028
- **HaLViT never reproduced / HaLViT's cost in comparable units / its architecture:** Q004, Q080, Q091, Q039, Q064, Q105
- **"Ten times the training tokens":** Q033, Q074
- **"30 of 30" counts one seed pair:** Q056, Q142
- **Tokens per parameter counts embeddings:** Q088, Q094
- **8.4% storage for 2% is an extrapolation:** Q084, Q132, Q134
- **Composability from one seed / additivity residual:** Q012, Q069, Q097, Q090
- **p-hop H-L verdict is narrow:** Q052, Q057
- **Borrowed or one-seed noise bands at 124M:** Q072, Q118, Q008, Q061
- **Who is the user / edge motivation / impact:** Q017, Q070, Q145
- **Decode bandwidth / kernel layout at inference:** Q031, Q077, Q076
- **Embeddings and end-to-end file size:** Q041, Q063
- **Low-rank and sparse baselines:** Q092, Q109
- **Contribution split TODO:** Q116, Q131
- **What would you do differently / quantization should have come first:** Q006, Q059, Q003; related: Q046 (sunk cost)
- **Residual scaling dropped for both arms:** Q011, Q103, Q114
- **Pre-registration deviations / forking paths:** Q023, Q049
- **Lenient reading rules / multiplicity:** Q007, Q129
- **Training-time upside of sharing (optimizer state):** Q100, Q060 (partly)

## 3. Wrong or unfair

- **Q098:** "GPT-2 124M (trained on 300B+ tokens)" is wrong. 300B is GPT-3 Small. GPT-2 was trained on WebText (about 40 GB, roughly 9B tokens, epoch count unpublished). The proposed check is still useful, but the premise that GPT-2 is a heavily over-trained reference does not hold.
- **Q077:** It states as fact that W does not stay in cache between its two uses "at 124M sizes, on most edge SoCs", and that A2 therefore moves as many bytes as A0. One per-layer FFN W is 4.7 MB in bf16 and 2.4 MB in int8, and its two uses are back to back, so on many SoCs it may well stay in the last-level cache. This is unmeasured either way: fair as a question, unfair as a premise.
- **Q079:** Partly unfair. The Ch 5.8 sentence attaches "in language, on p-hop reasoning and … in vision" to looping's clause, not to "W+Wᵀ loses to the unshared model", and Ch 6 item 2 is worded correctly. The substance holds, though: on p-hop, W+Wᵀ does beat the same-storage unshared model (H-C supported), and the report undersells this.
- **Q073:** It says a dense iso-storage model costs "about 2/3 of A2's non-embedding FLOPs". On non-embedding FLOPs it is about 1/2 (6 layers against 12 at d = 768). 2/3 holds only if the LM head is counted. This is a minor slip; the point stands.
- **Q013:** Not a question about the report's content. It is legitimate for the course, but no reviewer can judge it from the report, so it should not be ranked against content questions.
- **Q093:** Fair, but its wording ("looks like a bug") goes further than the evidence. Three seeds that agree closely can happen by chance; the right request is per-seed raw accuracies, which the question does also ask for.
