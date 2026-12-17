# Jury review r1: theory of neural networks (Prof. T.)

Reviewer angle: the linear algebra of the tie, what it constrains, and whether the report's explanations are
theories or fits. Based on the report chapters 00 to 06 and figures f2 to f9 only.

Notation used below: FFN up-projection $W \in \mathbb{R}^{h\times d}$ with rows $w_i$, $D(z)=\mathrm{diag}(\mathrm{GELU}'(Wz))$,
heads $j$ with row block $J$ of size $d_h$.

---

## 1. Questions

Ordered by severity, highest first.

### Q1. The column-space argument, stated correctly, points the other way. What does it actually prove?
- **Aloud:** "$W^\top$ has kernel $\mathrm{col}(W)^\perp$. So $W^\top F(Wx) = W^\top \Pi_{\mathrm{col}(W)} F(Wx)$: the part of
  $F(Wx)$ that 'leaves the column space' is exactly the part $W^\top$ throws away. How does leaving the column space
  make $W^\top F(Wx)$ 'a transformation of its own'? And what does the argument say about how much expressivity is lost?"
- **Why it hurts:** The report's whole motivation (Ch 1 "The Research Question", Ch 2 "Intra-Layer Weight Sharing") rests
  on this argument, and it is repeated without examination. At most it shows that the map is not linear. It says
  nothing about how close the tied map is to an untied one. An unshared $W_2$ can read the components outside
  $\mathrm{col}(W_1)$, and that is precisely what the tie forbids.
- **Where:** Ch 1 §The Research Question; Ch 2 §Intra-Layer Weight Sharing (first paragraph); Table 2-1 "Justification" column;
  Ch 2 §Research Gap item 1 ("for a GELU FFN the argument transfers directly").
- **Satisfying answer:** A correct statement of the argument and a statement of its limit (it rules out the trivial map
  $W^\top W$, nothing more), then the real characterisation of the tied class (Q2). A derivation, not an experiment.
- **Severity: 5**

### Q2. Your tied FFN can only represent gradient fields. Why is that not in the report?
- **Aloud:** "$W^\top\mathrm{GELU}(Wz) = \sum_i w_i\,\mathrm{GELU}(w_i^\top z) = \nabla_z \sum_i G(w_i^\top z)$ with $G' = \mathrm{GELU}$.
  The Jacobian $W^\top D(z) W$ is symmetric, so it has a real spectrum and no rotation part. With ReLU it would be PSD
  and the FFN would be a monotone operator; with GELU it is PSD except where pre-activations fall below about $-0.75$.
  Every neuron reads and writes along the same direction $w_i$. In the key-value-memory reading of FFNs (Geva et al.
  2021), the tie turns a hetero-associative memory (key $\to$ different value) into an auto-associative one (key $\to$
  itself). Isn't that the mechanism, rather than a 'price on capacity'?"
- **Why it hurts:** Experiment 7 measured exactly this: the rotation share is "exactly 0 for W+Wᵀ FFNs" (Table 5-10, row 4).
  But the report treats it as a descriptive number and never says it is forced by the algebra. The report states no
  structural constraint of the arm anywhere. It also never discusses the next-token mapping "feature A → feature B",
  which a tied neuron cannot do in one step.
- **Where:** Ch 4 §W+Wᵀ Intra-Layer Sharing (eq. for $\mathrm{FFN}_{\mathrm{A2}}$); Ch 5 Exp 7, Table 5-10; Ch 5 Discussion.
- **Satisfying answer:** The derivation (three lines), and one measurement on existing checkpoints: the fraction of
  negative eigenvalues of $W^\top D W$ on real tokens for A2. Also measure the best gradient-field approximation error of
  trained A0 FFNs (the distance from A0's FFN Jacobian to the symmetric matrices, which their rotation share ≈ 0.45–0.48
  already suggests is large).
- **Severity: 5**

### Q3. Per stored parameter, your own numbers say W+Wᵀ gets *less* efficient with scale. Does "the cost shrinks with scale" survive that normalisation?
- **Aloud:** "Express each shared model as the unshared model it is worth. At seed 1337 (Tables 5-1, 5-2, 5-8), doubling the
  unshared model from L4 to L8 lowers log-perplexity by 0.112, and from L8 to L16 by 0.083. `L8-A2` is 1.8% worse than `L4-A0`
  at equal storage, so it is worth about $2^{-0.018/0.112}\approx 0.89$ of its stored parameters. `L16-A2` is 3.6% worse than
  `L8-A0`, so it is worth about $2^{-0.036/0.083}\approx 0.74$. The tax $g$ falls with size because the unshared model's
  own marginal return on parameters falls (a power law). Did you check that the efficiency of a shared parameter, $\rho$,
  is not falling?"
- **Why it hurts:** H-S ("SUPPORTED", Fig 5-1) is the one positive scaling claim, and it is stated in units ($g$) that
  shrink for any fixed-fraction handicap under a power-law loss. My estimate is rough: one seed, interpolation in
  $\log N$, and an L4-A0 value I reconstructed from Table 5-8's ratios (≈ 29.15). But it suggests the opposite reading.
- **Where:** Ch 5 Exp 3, Table 5-3, Fig 5-1; Exp 6, Table 5-8; Contribution 1; Summary.
- **Satisfying answer:** The effective-parameter ratio $\rho = N_{\mathrm{eff}}/N_{\mathrm{stored}}$ computed from the existing
  three-seed ladder plus the iso-storage pairs, with intervals, and a statement of whether H-S holds in $\rho$ as well
  as in $g$. This needs no new runs.
- **Severity: 5**

### Q4. "A price on capacity": is this a theory or a ratio of three points?
- **Aloud:** "The model is $g = c\cdot s$ through the origin, with $s$ the fraction of storage removed. You have three values
  of $s$ per rung. At L8, $c$ rises from 0.237 to 0.288. At L4 it is 0.248–0.336, and that range appears nowhere in the
  Summary or the Contributions. The additivity residual is positive in every seed. What would falsify the price model?
  And why should it pass through the origin, which your '2% buys 8.4%' calculation assumes?"
- **Why it hurts:** "2% buys 8.4%" (Contribution 2, Ch 6 item 1) extrapolates to a regime you never measured, small $s$.
  Partial sharing is the obvious test: tie only $k$ of $L$ layers (the middle ones, as in Sandwich/Subformer), or a
  fraction of the FFN neurons. The price could well be convex and near-free at small $s$, and that would reverse the
  practical conclusion.
- **Where:** Ch 5 Exp 4 "What the decomposition suggests", Tables 5-4/5-5, Fig 5-2; Contribution 2; Ch 6 item 1; Summary.
- **Satisfying answer:** Either call it an observation and give the full range, or fit $g(s)$ with a stated functional form
  and residuals, plus one partial-sharing run at $s\approx 8\%$ (for example, tie attention in half the layers).
- **Severity: 4**

### Q5. Parameter count is not capacity. With gauge redundancy removed, your attention-versus-FFN ranking flips.
- **Aloud:** "Unshared attention has a $GL(d_h)$ gauge per head in both $W_Q^\top W_K$ and $W_O W_V$, so its functional
  dimension is about $4d^2 - 2d\,d_h = 3.75d^2$ at $d_h = 64$, not $4d^2$. The tied attention has (generically) no continuous
  gauge left: $2d^2$. Tying therefore removes about $1.75d^2$ of about $11.75d^2$ effective dimensions per block: 14.9%, not
  16.7%. On that count the L8 rates are attention 0.267, FFN 0.259, both 0.295, and at L4 they are 0.377, 0.242 and 0.314.
  Your recommended configuration (A2attn, 'cheapest per % saved') rests on a measure that is not invariant to
  reparametrisation. Why parameters rather than function-space dimension?"
- **Why it hurts:** The gauge count also gives a ready a priori reason why the attention tie is cheaper per stored
  parameter. That would have answered the "inverted expectation" of H-M1 better than the column-space story.
- **Where:** Ch 5 Exp 4, Table 5-4 "Cost per % saved", the recommendation of A2attn; Table 4-1.
- **Satisfying answer:** An argument for the chosen capacity measure, or a recomputation under a gauge-corrected one
  (the rank of the parametrisation Jacobian, which can be computed numerically at small $d$) with the ranking stated
  for both.
- **Severity: 4**

### Q6. The column-space argument does not apply to either attention tie. What justified them?
- **Aloud:** "$K = W_{kv}z$ and $V = W_{kv}^\top z$ are applied in parallel to the same input: there is no nonlinearity between
  them. The output $W_q^\top\hat y$ acts on $\hat y$, a convex combination of values, which lies in the image of the value
  map. That subspace is determined by $W_{kv}$, not by $W_q$. So 'the softmax is an indirect nonlinearity' (Ch 2) does not
  connect the argument to either pair. Why tie K with V and Q with O, rather than Q with K (which gives symmetric
  bilinear score forms, a well-studied constraint) or K with O?"
- **Why it hurts:** The interim expectation H-M1 was derived from this argument. The report calls its failure an
  "inversion" (Ch 5 Exp 4), but the argument never made a prediction about attention in the first place.
- **Where:** Ch 2 §Intra-Layer Weight Sharing (attention paragraph); Ch 2 §Research Gap item 1; Ch 5 Exp 4 verdicts.
- **Satisfying answer:** An honest statement that the attention pairing is a dimension-matching choice inherited from
  HaLViT, together with what it constrains: the logit/gain coupling of Q7 and the read/write subspace coupling (head
  $j$'s output lies in the row space of $W_{q,J}$, the same space its query reads).
- **Severity: 4**

### Q7. Your tied attention cannot make a head sharp and quiet. Did you look?
- **Aloud:** "Scale $W_q$ by $a$ and $W_{kv}$ by $b$. The logits scale by $ab$, and the head's write to the residual stream
  also scales by $ab$, because $O=W_q^\top$ and $V=W_{kv}^\top$. Softmax temperature and output gain are one product per
  layer, broken only by the LayerNorm gain, which enters the logits quadratically and the output linearly, and is shared
  across heads. The FFN has the analogue: its update scales as $\|W\|^2$, so a small update forces GELU into its linear
  regime, where $W^\top\mathrm{GELU}(Wz)\approx \tfrac12 W^\top W z$, a PSD linear map. Did you measure attention entropy
  against head output norm, or pre-activation statistics, in A2 against A0?"
- **Why it hurts:** This is a concrete, checkable mechanism that the 124M checkpoints could test today. The report
  measured no internal quantity of the trained models except one Jacobian ratio.
- **Where:** Ch 4 A2 equations; Ch 5 Exp 6 capability probes; Ch 5 Discussion.
- **Satisfying answer:** Per-head (entropy, $\|$head output$\|$) scatter plots for A0 and A2 at 124M, and pre-activation
  histograms of the FFN.
- **Severity: 3**

### Q8. Is the −1.28 points per doubling a size effect or a depth effect? Theory says depth.
- **Aloud:** "The symmetric-Jacobian constraint is per layer and does not weaken with width: a mean-field tied FFN,
  $\int w\,F(w^\top z)\,d\mu(w)$, is still a gradient field. But a composition of layers with symmetric Jacobians is not
  symmetric, because a product of symmetric matrices is not symmetric. So depth can buy back the rotation that each
  tied layer lacks. Your ladder doubles depth at fixed width. Then your widest, 12-layer model (124M) has the *highest*
  cost, 15%, where the ladder fit predicts about 11.8% at 85M non-embedding parameters, and WSD should lower it by a
  further 1.7 points. Doesn't that fit 'depth helps, width doesn't' better than 'scale helps'?"
- **Why it hurts:** It reinterprets the only scaling result, and the 124M point contradicts the fit the report advertises.
  The report notes the confound (Ch 5 Exp 3 caveats) but offers no reason why it should matter.
- **Where:** Ch 5 Exp 3, Fig 5-1; Exp 14, Table 5-17; "The Three Studies Together"; Ch 5 Threats "Sizes and shapes".
- **Satisfying answer:** One width-axis pair at fixed depth (for example L8 at $d$ = 768), or at least an argument for why
  width should matter, stated before the reader is shown the 124M number.
- **Severity: 4**

### Q9. Did you test any mechanistic explanation beyond one Jacobian ratio, and is that ratio discriminative?
- **Aloud:** "Your only internal measurement, the rotation share, puts trained unshared LMs at 0.45–0.48 and trained ViTs at
  0.44–0.45, against 0.50 for a random matrix. Trained networks are indistinguishable from noise on this measure. Why
  should a measure that does not separate trained from random weights decide anything? And where are the singular-value
  spectra and effective ranks of the shared $W$ against $W_1$, $W_2$, $W_Q$, $W_K$; the symmetric fraction of the per-head
  $W_Q^\top W_K$; the alignment between the two roles' gradients?"
- **Why it hurts:** The report's explanations (price on capacity, data reuse, optimizer steps) are all fits to perplexity.
  No hypothesis about *why* the tie costs what it costs was tested inside the model, and all checkpoints are public, so
  "not done" has no compute excuse.
- **Where:** Ch 5 Exp 7 Table 5-10 row 4; Exp 9 Table 5-14 rows 3 and 6; Withdrawn claim 2.
- **Satisfying answer:** Spectra and effective rank (for example the entropy-based effective rank) of the stored matrices
  at 124M for both arms; the rotation share of a random-initialised network and of trained A0 at several depths, as a
  calibration.
- **Severity: 4**

### Q10. Expressivity or optimisation? You cannot tell from your design.
- **Aloud:** "The shared gradient is $\nabla_W = G_{\mathrm{up}} + G_{\mathrm{down}}^\top$, and the two roles have fan-ins $d$
  and $h=4d$. Both start from $\mathcal N(0,0.02^2)$, so their forward scales differ by a factor of 2 at initialisation.
  AdamW's second moment mixes the two roles' gradient scales, and weight decay acts once on a tensor that plays two
  roles. A full learning-rate probe was run at L8 only. How do you know the 15% plateau is the function class and not
  the optimiser?"
- **Why it hurts:** "Transfers mechanically, costs X" is only a statement about the function class if the optimiser finds
  the best member of the class.
- **Where:** Ch 4 Base Model (init), Common Recipe; Ch 5 Exp 5 (lr probes); Threats "One recipe"; Ch 6 Future Work.
- **Satisfying answer:** A cosine-similarity trace between $G_{\mathrm{up}}$ and $G_{\mathrm{down}}^\top$ over training, or a
  distillation of A0 into the A2 class (does A2 reach A0's function when given A0 as teacher?), or a soft-tie path
  $\lambda\|W_2 - W_1^\top\|^2$ that interpolates between the arms.
- **Severity: 3–4**

### Q11. What is HaLViT's *controlled* cost of the tie, and in what units do you compare it with yours?
- **Aloud:** "The headline in Ch 2 is HaLViT-T² at 11.1M against PVTv2-B1 at 14.0M. That is a 21% difference between
  different architectures, not a same-architecture ablation of the tie. The ResNet50 pair (−48% for one point of top-1)
  is a convolutional net. And how do you equate '1 point of top-1' with '14% perplexity'? Your own ViT, at about 40% top-1,
  lost 8 points."
- **Why it hurts:** The project is framed as "why does it work in HaLViT and not here", but the size of the "it works" has
  never been put in units comparable with this project's. The effective-parameter ratio $\rho$ from Q3 is a
  domain-independent unit.
- **Where:** Ch 1 §Motivation ("halving the per-layer weights at little cost"); Ch 2 §Intra-Layer (HaLViT numbers); Ch 5 §Is It the Domain?; the TODO in Ch 5 Discussion.
- **Satisfying answer:** HaLViT's own same-architecture ablation numbers (if any), quoted from the paper, and both domains'
  costs expressed as $\rho$ against each domain's own unshared depth curve (Exp 9 has V4/V8 A0, which is enough for a
  first estimate).
- **Severity: 4**

### Q12. The Conclusions and the Discussion disagree on the data-reuse mechanism. Which one is your answer?
- **Aloud:** "Ch 6: 'Our reading … is the data-reuse hypothesis: W+Wᵀ is cheap when the unshared model cannot use its
  capacity.' Ch 5 Discussion: 'the mechanism it proposed, an unshared model unable to use its capacity on repeated data,
  is not what we observe.' One sentence asserts the mechanism; the other refutes it."
- **Why it hurts:** It is the report's only causal explanation of the HaLViT gap, and the two chapters contradict each
  other. The examiner will ask for the version they defend.
- **Where:** Ch 6 §Answer (paragraph after item 4) against Ch 5 §Relation to HaLViT.
- **Satisfying answer:** One consistent statement: the direction is supported, the proposed mechanism is refuted, and
  what replaces it (for example "the shared arm is slower to fit", which Q10 would test).
- **Severity: 4**

### Q13. Your stated reason for dropping $1/\sqrt{2L}$ is wrong. Why handicap the baseline?
- **Aloud:** "You say A2 'cannot' take GPT-2's residual scaling because $W_q^\top$ is tied to the queries. But a fixed
  scalar $1/\sqrt{2L}$ on the branch output, $x + c\cdot W_q^\top\hat y$, scales the residual write without touching
  the queries, and at initialisation it is equivalent to the weight scaling. Why was A0 moved away from the GPT-2 recipe
  instead?"
- **Why it hurts:** It changes the baseline's recipe for every pair, and the justification is mathematically false. The
  scaling also interacts with Q7 (gain coupling), so it may matter more for A2 than for A0.
- **Where:** Ch 4 §The Base Model; Ch 5 Exp 3 caveats.
- **Satisfying answer:** Correct the statement; if possible, one L8 pair with a branch multiplier in both arms.
- **Severity: 3**

### Q14. "Tokens per parameter" counts embeddings, whose share ranges from 67% to 32% across your studies. Is Fig 5-6a comparable?
- **Aloud:** "L4 has 38.58M total parameters and 12.59M non-embedding: embeddings are 67% of it. At 124M they are 32%. Kaplan-style
  scaling counts non-embedding parameters. Your '16 tokens per parameter' at L4 is about 49 per non-embedding parameter,
  and at 124M about 23. And why count the shared arm's tokens per parameter against A0's parameters at all?"
- **Why it hurts:** Fig 5-6a is the figure on which the "plateau at 124M" is read against the small models. With the x-axis
  re-based, the three curves move relative to one another, and the report itself then needs panel (b) as a rescue.
- **Where:** Ch 2 §Compute-Optimal Training; Ch 5 "The Three Studies Together", last paragraph; Fig 5-6.
- **Satisfying answer:** Panel (a) redrawn on non-embedding parameters, and a sentence on which convention the
  pre-registered rule used and why.
- **Severity: 3**

### Q15. Why should RTN hurt the shared model more? You have a testable explanation and did not test it.
- **Aloud:** "To first order, the int4 error in A2's FFN is $\Delta W^\top\mathrm{GELU}(Wz) + W^\top D\,\Delta W z$: one
  correlated error, entering twice. And RTN's error scales with $\max|w|$ per group. A matrix serving fan-ins $d$ and
  $4d$ may have heavier tails. Did you compare per-group kurtosis or max/RMS ratios of A2 against A0, and does the int4
  fragility track training length because the tails grow?"
- **Why it hurts:** The only matched-resource cell that W+Wᵀ wins (P2 at 124M) depends on A0's int4 fragility. A tail
  statistic, computable on the stored checkpoints in minutes, would say whether that win comes from the quantizer or from
  the weights.
- **Where:** Ch 5 Exp 13 caveats ("one untested reason"); §Quantization at 124M; Table 5-23.
- **Satisfying answer:** Per-matrix tail statistics for both arms across the six 124M lengths.
- **Severity: 3**

### Q16. "Roughly additive, no destructive interaction": your numbers say super-additive.
- **Aloud:** "In Table 5-1 the log-perplexity costs are A1 0.313, A2 0.130, and their sum 0.443; A3 costs 0.508. That is
  about 6.7% perplexity beyond additivity, from one seed. The H-M2 residual is positive in every seed too. Two independent
  places show super-additivity. Isn't the honest reading 'mildly destructive'?"
- **Why it hurts:** It answers a pre-stated sub-question (composability, Ch 2 §Research Gap item 3) on one seed, with an
  adjective the numbers don't support.
- **Where:** Ch 5 Exp 1 verdict; Exp 4 H-M2.
- **Satisfying answer:** Report the excess with its sign, and either call it inconclusive or state the super-additivity.
- **Severity: 3**

### Q17. The transposed loop's S/A argument linearises at the wrong point, and its notation contradicts Ch 4.
- **Aloud:** "The Jacobian of $\mathrm{FFN}^\top(z) = W_1^\top\mathrm{GELU}(W_2^\top z)$ is $W_1^\top D(W_2^\top z) W_2^\top$. That
  is the transpose of the forward Jacobian only where $D(W_2^\top z) = D(W_1 z)$, roughly at $z \approx 0$. Attention's
  'transpose' is not an adjoint at all. So the predictions about S and A were built on a linearisation at initialisation,
  and they failed. Also, Exp 7 says `t` 'uses $W+W^\top$ on the second pass', while Ch 4 defines `t` and `n` as ±1 multipliers
  on the residual update. Which is it?"
- **Why it hurts:** It is a precision question on the one place the report attempted a mechanistic theory.
- **Where:** Ch 4 §The Transposed Loop; Ch 5 Exp 7 setup and Table 5-10.
- **Satisfying answer:** Write the composition $(I \pm J^\top)(I + J) \approx I + J \pm J^\top$ explicitly, state the
  linearisation point, and use the Ch 4 notation throughout.
- **Severity: 2**

### Q18. The K/V tie mixes heads. Is that HaLViT's convention, and did you consider the alternative?
- **Aloud:** "A per-head K/V transpose is impossible dimensionally ($d_h\times d$ transposes to $d\times d_h$). So your values
  for head $j$ read columns $J$ of $W_{kv}$, which overlap every head's key rows. Is this how HaLViT's code splits heads?
  What would a per-head-aligned variant look like, and would it matter?"
- **Why it hurts:** Ch 4 describes the convention precisely (credit), but the report never shows that it matches the
  reference implementation it claims to transfer. Conventions that look harmless can matter here.
- **Where:** Ch 4 §W+Wᵀ Intra-Layer Sharing, paragraph on head split; Acknowledgements (HaLViT code).
- **Satisfying answer:** A sentence confirming the match with HaLViT's code (or the difference), and the argument for why
  the cross-head tie is or is not a constraint beyond the full-matrix one.
- **Severity: 2**

---

## 2. Weak spots in the report

1. **The column-space argument is presented as sound (Ch 1, Ch 2, Table 2-1).** As stated, it implies nothing about
   expressivity, and it never mentions $\ker W^\top$. *Fix:* restate it as $W^\top F(Wx) = W^\top\Pi_{\mathrm{col}W}F(Wx)$,
   then add a short subsection "What the tie constrains" in Ch 2 or Ch 4: the gradient-field FFN (symmetric Jacobian,
   read direction = write direction), the attention logit/gain coupling, and the head-output subspace = query-read
   subspace.
2. **The name "W+Wᵀ" literally denotes the symmetric matrix sum**, and Exp 7 uses "$W + W^\top$" in exactly that sense
   ("`t` uses W+Wᵀ on the second pass"), contradicting Ch 4's ±1 definition. *Fix:* call the arm "transpose tying" or
   write $(W, W^\top)$; define `t` and `n` once, through the residual composition.
3. **The count of withdrawn claims is inconsistent.** Ch 1 and Ch 4 say two; Ch 5 lists six; Ch 6 says six. *Fix:* one
   number everywhere.
4. **Ch 6 asserts the data-reuse mechanism that the Ch 5 Discussion rejects** (Q12). *Fix:* rewrite the Ch 6 paragraph to
   match the Discussion.
5. **The "0.24–0.29" range is quoted selectively** (Summary, Contribution 2, Ch 6) and omits L4's 0.307 and 0.336. "Price
   on capacity" is stated as a finding without a model. *Fix:* give both rungs' ranges and call it an empirical ratio. Drop
   or caveat "2% buys 8.4%" as an extrapolation to an unmeasured $s$.
6. **Composability is overclaimed** in Exp 1 ("roughly additive … not destructive") on one seed, against a computed +6.7%
   excess (Q16). *Fix:* report the excess.
7. **The reason for dropping $1/\sqrt{2L}$ is mathematically false** (Q13). *Fix:* correct the sentence in Ch 4 and in
   Exp 3's caveats.
8. **Equation-level sloppiness in Ch 2.** The FFN equation carries $b_1, b_2$ although the models have no biases. The
   structural comparison says stacking "reduces the $2L$ affected matrices … to one", which is not the block arithmetic
   ($6L \to 3$). "Halving the per-layer weights" is attached to a cross-architecture 11.1M-vs-14.0M comparison. *Fix:*
   drop the biases or say HaLViT's form has them; state the factor as $2L$ on all block matrices; separate HaLViT's
   same-architecture evidence (ResNet50) from its cross-architecture headline.
9. **Drafting leftovers.** There are two TODOs (Ch 4 Experimental Protocol, Ch 5 Discussion). Ch 5 says "experiment
   numbers (1 to 15)", but Experiment 16 is cited in Ch 3 and Ch 4, and the zero-shot and 124M-quantization sections are
   unnumbered in Ch 5. *Fix:* number every experiment in Ch 5 headings and remove the TODOs.
10. **Fig 5-6a uses tokens per total parameter**, with embedding shares of 67%, 34% and 32% (Q14). *Fix:* re-base it on
    non-embedding parameters, or add that axis.
11. **No internal measurement of trained models apart from the rotation share**, and that measure is uncalibrated: trained
    networks score ≈ random. *Fix:* an appendix with spectra and effective rank of the stored matrices, plus a calibration
    of the rotation share on random and trained-at-init weights, from the public checkpoints.

---

## 3. What I found convincing

- The controlled-pair design (same seed, data order and step budget; tied tensor counted once; gradient summed across
  roles, with both properties tested) makes the perplexity deltas trustworthy as measurements.
- Separating iso-storage from matched storage-and-compute (Table 4-1, Exp 6) is the right framing, and looping beats
  transpose tying with every seed's sign, in three settings.
- The 124M training-length study is well executed: a WSD rehearsal before the run, an offset stated, a pre-registered
  rule, and an honest "levels off" reading next to the formal "shrinks" verdict.
- The matched-byte quantization accounting (scales included, shared tensor quantized once) is careful, and the one cell
  W+Wᵀ wins is reported without spin.
- The scored predictions and the withdrawn claims are reported unusually honestly for an undergraduate report.

## 4. Verdict

As an empirical study this is strong undergraduate work. The comparisons are controlled, the rules were fixed in advance,
and the negative answer is reported precisely: transpose tying transfers to small causal LMs but is beaten at equal
storage by looping and by 8-bit quantization. As a piece of theory it is thin, and in one place wrong. The column-space
argument it inherits from HaLViT is repeated without noticing that $W^\top$ discards exactly the component the argument
relies on. The report never states what the tie constrains, even though the constraint is clean: the tied FFN is a
gradient field with a symmetric Jacobian, which their own Exp 7 measured as an exact zero. The attention ties have no
justification from the argument at all, and they couple softmax temperature to output gain. "A price on capacity" is a
ratio of three points per rung, measured in stored parameters, a unit that is not invariant to the attention gauge.
Normalised by the unshared model's own return on parameters, their scaling result may even reverse. None of this
changes the practical conclusion. It does mean the report explains *what* happens without explaining *why*, and the
cheapest fixes need no new training: a correct statement of the argument, the gradient-field characterisation, an
effective-parameter normalisation, and spectra on the public checkpoints. I would pass it with a good grade if the
authors handle Q1–Q3 competently at the defence. I would mark it down noticeably if they defend the column-space
argument as stated.
