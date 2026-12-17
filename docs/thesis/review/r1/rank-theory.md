# Ranking of the pooled questions (Prof. T., theory)

I skipped my own questions, which I recognise as Q001, Q005, Q012, Q014, Q018, Q021, Q025, Q036, Q051, Q064, Q082,
Q084, Q088, Q101, Q103, Q123, Q125 and Q144.

The ranking uses one criterion: how much a weak answer would damage the report or the defence. A question that exposes a
gap the report cannot close from its own pages ranks above an important question the authors can answer by pointing to
a paragraph.

## 1. Top 15

| # | Id | Why it is damaging |
|---|---|---|
| 1 | Q093 | Three seeds differing by 0.1 points, where evaluation noise alone is about 1–1.5 points, looks like a reused test stream or a reporting error. If the authors cannot show per-seed item-level data, the credibility of every number takes the hit, not only p-hop. |
| 2 | Q140 | A plateau in the gap is exactly what a Chinchilla-form $L(N,D)$ predicts for a model with fewer effective parameters, so the post-hoc headline "levels off near 15%" is the default expectation, not a finding. The illustrative $N_{\mathrm{eff}} \approx 74$M is below A2's own stored total. |
| 3 | Q095 | From the report's own tables, removing half the dense depth costs about the same per % as W+Wᵀ at half the compute, so the Wᵀ reuse adds zero or negative effective capacity. This refutes HaLViT's core claim in this setting and recasts Contribution 2 as "the generic price of fewer parameters". |
| 4 | Q016 | The one out-of-sample test of the ladder slope (124M) fails by several points in the wrong direction, yet the Summary still says "predictable" and "falling slowly with size". The only rescue is the non-pre-registered optimizer-steps view. |
| 5 | Q137 | The existing LR probe says A2 prefers a higher rate. The text reads it the other way, and there is no A2 LR check at 124M, so the headline plateau may be a recipe artefact. |
| 6 | Q035 | The ViT study sits in the under-trained regime where the report's own training-length results say W+Wᵀ is expensive. Both hypotheses predict the same vision loss, so "the domain does not explain it" is not tested. |
| 7 | Q072 | The 124M rule and the 124M quantization bands use the SE of a three-seed mean as the noise of a single seed. That is a real error in the pre-registered rules the report sells as its main strength, and the int4 "no difference shown" cells may change. |
| 8 | Q073 | The flagship 124M run answers the question the project abandoned in September (A2 against A0). The fixed-storage question, now the main one, has no baseline at the largest scale. |
| 9 | Q115 | Group-of-128 RTN runs along the reduction axis for one role of the shared matrix and along the output axis for the other. The "sharing is more fragile" verdict (61% against 24%) is confounded with that, and the test is an evaluation-only run of a few minutes that was not done. |
| 10 | Q010 | The only cell W+Wᵀ wins depends on symmetric g128 RTN, a quantizer nobody ships. It is headlined in the Summary and the Conclusions, and a minutes-long asymmetric-RTN or HQQ check could remove it. |
| 11 | Q083 | Fig 5-6b itself says the cost tracks optimizer steps, yet batch size, which sets the step count, changed 43-fold between studies and was never varied. That leaves both the 30% early cost and the plateau without an identified cause. |
| 12 | Q079 | At equal storage on p-hop, W+Wᵀ beats the unshared model (100% against 37% at $p=2$). So the Discussion's summary sentence is factually wrong about the report's own Table 5-11. |
| 13 | Q128 | Tying a map to its transpose is classical (tied autoencoders, RBMs, Press & Wolf embedding tying), and none of it is cited. A gap in the novelty and related-work claim that the authors cannot fix on the spot. |
| 14 | Q042 | A2attn at L10 is near parity at (slightly more than) equal storage, and Exp 4 recommends A2attn, yet 124M used full sharing and the conclusions generalise "at least 12%" to the mechanism. The headline is built on the worst variant. |
| 15 | Q105 | If HaLViT-T²'s block has unshared spatial mixing (depthwise convolution, spatial-reduction attention) between W and Wᵀ, the plain GPT FFN is not the object HaLViT validated, and the transfer question is partly mis-posed. The report never describes HaLViT's block. |

Just outside the top 15: Q067 (the pre-registered verdict "shrinks" against the headline "levels off"), Q126/Q135 (what
seed pairing actually pairs), Q102 (the advisor co-authored HaLViT; this one is answerable but must be prepared), and
Q090 (the H-M2 residual is systematically positive).

## 2. Duplicates

Mine are marked with *.

- **Ch 5 and Ch 6 contradict each other on the data-reuse mechanism:** Q001*, Q032, Q119, Q143.
- **124M contradicts the size slope H-S:** Q016, Q043, Q111, Q144* (the depth reading), Q125* (the effective-parameter reading).
- **The 124M plateau is post-hoc, recipe-dependent or an extrapolation:** Q027, Q067, Q068, Q089, Q108, Q140, Q130 (cooldown variant).
- **The dense-halving price and effective parameters ("the Wᵀ reuse buys nothing"):** Q029, Q045, Q066, Q095, Q075, Q125*.
- **"Price on capacity" rests on three points, and the 8.4% figure is an extrapolation:** Q084*, Q132, Q134.
- **Capacity measured in parameters, not functional dimension:** Q014* (no other duplicate).
- **The recipe and LR are not tuned for A2:** Q110, Q137, Q133, Q065; partly Q101*.
- **Expressivity against optimisation:** Q101*, Q019 (μP and role-specific scales).
- **The ViT study is in the under-trained regime, on one seed:** Q035, Q058, Q087, Q113, Q028; Q023 (the gate-driven redesign).
- **Fidelity to HaLViT's implementation and setting:** Q004, Q047, Q082*, Q080, Q091, Q105.
- **HaLViT's own cost, its units and the 2% bar:** Q039, Q064*, Q054; Q055 (the HaLViT\* ablation ordering).
- **Choice of attention pairing:** Q009, Q024, Q051*.
- **The tied FFN is a gradient field, and the trained weights were never inspected:** Q018*, Q022, Q053, Q141, Q021*.
- **The quantizer is too weak (RTN int4, no QAT):** Q010, Q015, Q098, Q104, Q120, Q002.
- **Group axis or weight tails behind A2's int4 fragility:** Q062, Q071, Q115, Q025*.
- **Composability is answered on one seed and is super-additive:** Q012*, Q069, Q097, Q090.
- **No iso-storage or width baseline at 124M:** Q038, Q073, Q127.
- **Noise bands borrowed across studies:** Q072, Q118, Q008.
- **The p-hop H-L verdict is narrow:** Q052, Q057.
- **Multiplicity and the false-positive rate of the reading rules:** Q007, Q129.
- **Seed pairing, independence and pseudo-replication:** Q126, Q135, Q099.
- **"30 of 30" counts correlated cells:** Q056, Q142.
- **"Ten times the tokens":** Q033, Q074.
- **Tokens per parameter counts the embeddings:** Q088*, Q094.
- **Residual scaling and the baseline recipe:** Q011, Q103*, Q114.
- **Who the user is, and deployment value:** Q017, Q070, Q100, Q145.
- **Serving reality (bandwidth, engines, wall clock):** Q031, Q060, Q076, Q077.
- **End-to-end file size with embeddings:** Q041, Q063.
- **Missing low-rank and sparsity baselines:** Q092, Q109.
- **Modern components (GQA, SwiGLU):** Q020, Q107.
- **"What would you do differently?":** Q006, Q059; Q003 (the quantization check came late).
- **Individual contributions:** Q116, Q131.

## 3. Wrong or unfair

- **Q107:** "structurally incompatible with every deployed model" overstates it. Under GQA only the K/V transpose pairing
  fails to type-check; the Q/O tie and the FFN tie still work, and K could be paired differently.
- **Q124:** tensor-parallel sharding of a 124M research model is outside the declared scope ("research only, no
  deployment"). The question itself concedes that the FFN and Q/O ties align with Megatron's split.
- **Q076:** the same scope objection. The report already restricts its claim to stored weights. The question is fair only
  as a footnote ("a production engine may materialise Wᵀ").
- **Q042:** says `L10-A2attn` ties L8 "at equal storage", but it stores 4% *more*, which the report states, and it does not
  beat L8 in every seed. The point about scoping the headline still stands.
- **Q046:** "answered in a month, then re-asked in every way" is unfair. The 2% bar was a charter criterion, not the research
  question, and the later studies ask different documented questions: fixed storage, domain, training length.
- **Q126 (partly):** the report does not claim identical initialisation across arms of different shapes, only that the seed
  fixes each arm's initialisation and the shared data order. The substantive question, how strong the between-arm
  correlation is, remains fair.
