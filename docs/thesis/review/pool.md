# Pooled jury questions (anonymised, shuffled)

## Q001
The Conclusions and the Discussion disagree on the data-reuse mechanism. Which one is your answer?
- **Aloud:** "Ch 6: 'Our reading … is the data-reuse hypothesis: W+Wᵀ is cheap when the unshared model cannot use its
  capacity.' Ch 5 Discussion: 'the mechanism it proposed, an unshared model unable to use its capacity on repeated data,
  is not what we observe.' One sentence asserts the mechanism; the other refutes it."
- **Why it hurts:** It is the report's only causal explanation of the HaLViT gap, and the two chapters contradict each
  other. The examiner will ask for the version they defend.
- **Where:** Ch 6 §Answer (paragraph after item 4) against Ch 5 §Relation to HaLViT.
- **Satisfying answer:** One consistent statement: the direction is supported, the proposed mechanism is refuted, and
  what replaces it (for example "the shared arm is slower to fit", which Q10 would test).

## Q002
Why compare a training-time constraint (W+Wᵀ) with post-training quantization only? What about quantization-aware training, or a ternary/low-bit model trained from scratch?
- **Why it hurts.** W+Wᵀ is trained in. The fair matched-memory competitor is a model trained under its memory constraint: QAT int4, or BitNet-style ternary at small scale. Comparing it only with RTN-PTQ is the most favourable baseline you could have chosen for W+Wᵀ. Even so, W+Wᵀ wins one cell. A jury will ask whether it would win any cell against QAT.
- **Where.** Ch2 "Post-Training Weight Quantization"; Ch5 §5.6; Ch6 point 4.
- **What would satisfy me.** At minimum a paragraph that names the stronger baselines (QAT, GPTQ/AWQ, BitNet b1.58) and says which direction each would move P2. Better: a short QAT int4 fine-tune of the 124M A0 branch at 640 from its stored base.

## Q003
"If you had run the advisor's quantization check in the first week — int8 on an unshared model, no
retraining — wouldn't it have answered 'is W+Wᵀ a good way to shrink a model?' immediately?"**
- Why it hurts: P1 (unshared int8 vs shared bf16) wins by 10–23% in every cell at both sizes; it is the cheapest
  experiment in the report and the most decisive for a user, and it came last, at the advisor's request.
- Where: 3.5 "Advisor-requested quantization check"; Tables 5-21 and 5-23.
- Satisfying answer: admit it was a gap in the plan (Design I put quantization out of scope) and say what you
  would order differently; or argue why the mechanism question was still worth answering on its own.
-

## Q004
Did you verify your W+Wᵀ implementation against HaLViT's own code and setting?
- **Why it hurts.** Your ViTs reach 31–41% top-1 against HaLViT's 78.8%. You never show that your code reproduces any HaLViT number. If there is an implementation difference (initialisation, normalisation placement, a scale between the two uses, biases, HaLViT's hierarchical PVT-style backbone), "it transfers but does not pay" reads differently.
- **Where.** Ch5 §5.3 (the domain section); Ch6 Acknowledgements (HaLViT code received); Ch5 "Relation to HaLViT".
- **What would satisfy me.** A short equivalence test (as you did for the lm-eval adapter): your block against HaLViT's block on identical weights and inputs. Or a list of the differences between the two implementations.

## Q005
Your tied attention cannot make a head sharp and quiet. Did you look?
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

## Q006
"If you started again tomorrow with the same compute, what would you do differently?"**
- Why it hurts: it is the classic closing question, and the honest answer (quantization and a smaller-model
  baseline first; HaLViT's vision number reproduced before the domain study; a second 124M seed instead of more
  pilot arms) concedes planning weaknesses the students should own rather than have pointed out.
- Where: whole report; 3.5.
- Satisfying answer: three concrete, prioritised changes, each tied to a weakness above.
-

## Q007
"Across about 15 experiments and dozens of verdict cells with lenient per-cell rules and no multiplicity control, how many 'supported' cells would you expect by chance?"**
- Why it hurts: the report's strength is that the large effects are consistent. But the marginal verdicts (p-hop H-L at 20k, the int8 fragility cells at +0.03%, the H-M2 band, the ViT gate) are exactly the ones a reader cannot calibrate.
- Where: Chapter 5 overall.
- Satisfying answer: one table listing each verdict with its t (or exact p) and n, separating the large, robust effects from the marginal ones. No new runs needed.
-

## Q008
"At 124M you borrow the L16 int4 SE (7.60) and the P2 SE (0.34) from models trained to 32 tokens per parameter, where A0 loses 8% at int4. At 640, A0 loses 24% and A2 61%. Why would the seed variance carry over?"**
- Why it hurts: Table 5-22 shows the variance of int4 degradation growing strongly with training (the SE goes 0.44 → 2.57 → 7.60), and at 4× the 7.60 is driven by one 48% seed. The fragility verdict at 160 ("no difference shown") misses by 0.3 points (F = 14.87 against 2 SE = 15.2; computed). The P2 sign flip, the only cell W+Wᵀ wins, rests on one seed and a borrowed band from another regime. Also, was this extension pre-registered on the same day it ran, after the 124M perplexities and the L16 quantization trend were known? What did it predict?
- Where: "Quantization at 124M", Table 5-23; Section 3.5; Section 4.4 (RTN).
- Satisfying answer: the pre-registered predictions for P2 at 124M, and a statement that the 160 fragility cell is undecided rather than "no difference". The cheap check is to quantize the existing 124M branch checkpoints with a second group size or orientation (see Q18) to probe robustness.
-

## Q009
Why HaLViT's attention pairing (K with V, Q with O)? The natural analogue of the FFN up/down pair is V with O.
- **Why it hurts.** In the FFN you tie an up-projection to its own down-projection. In attention, the value/output (OV) circuit is the up/down pair. Q/K is the bilinear score pair, where tying gives symmetric attention, a known and studied variant. Your pairing ties K to V across heads (you note that heads do not line up) and Q to O per head. The "attention is cheaper than FFN" inversion may be specific to this pairing.
- **Where.** Ch4 "W+Wᵀ Intra-Layer Sharing (A2)" (head alignment paragraph); Ch5 Exp 4.
- **What would satisfy me.** A justification: fidelity to HaLViT is a valid answer if stated as the reason. Better, one L8 run each of the pairings O = Vᵀ and K = Q. Also a head-aligned K/V tying.

## Q010
"Your one win for W+Wᵀ (P2 at 124M, +7.93%) rests on symmetric, zero-point-free, g128 RTN int4 with 15 levels. Why should I believe any real int4 format would lose 24% on A0?"
- **Why it hurts:** Nobody ships plain symmetric RTN g128 int4. llama.cpp Q4_0 uses g32 at 4.5 bits per weight,
  Q4_K adds per-block minimums, GPTQ/AWQ g128 carry zero-points (about 4.25 bpw), and HQQ needs no calibration data
  and still beats RTN. A 24% int4 loss on a 124M model trained 640 tokens/param is large. It could be a quirk of the
  quantizer (no zero-point, max-abs scaling with no clipping search, fp16 scale) rather than a property of the
  model. The Summary and Conclusions still headline the cell.
- **Where:** Ch. 4.4 RTN quantization; Table 5-23; Summary last sentence; Ch. 6 item 4.
- **Satisfying answer:** A new, cheap measurement. All checkpoints exist, it needs no calibration, and it costs
  minutes per checkpoint: asymmetric g32/g64 RTN, or HQQ, on A0 at 640, plus a check of their own quantizer against
  a reference implementation on GPT-2. Failing that, drop the cell from the Summary or state its quantizer dependence
  there.

## Q011
"You dropped biases, dropout, and GPT-2's 1/√(2L) residual scaling for both arms, the last because A2 cannot
scale its output projection without scaling its queries. Why not give each sublayer one learned scalar, LayerScale
style, as DeiT III and CaiT do, which solves that at a cost of a few parameters?"**
- Why it hurts: the baseline is then not the GPT-2 recipe the report names, and the depth ladder moves residual
  initialisation with the variable under test (as the report admits). The scale coupling is a constraint created by
  the pairing, not by W+Wᵀ itself; a per-sublayer gain, or per-channel gains between W and Wᵀ, would decouple the up
  and down scales that W+Wᵀ forces to be equal. HaLViT's FFN formula in Chapter 2 also has unshared biases b1, b2
  that your A2 removes.
- Where: 4.1 base model; 5.1 Experiment 3 caveats; 2.2 FFN equation.
- Satisfying answer: a stated reason why "no small unshared parts" is the faithful reading of HaLViT, or one L8 run
  with per-sublayer gains and biases.
-

## Q012
"Roughly additive, no destructive interaction": your numbers say super-additive.
- **Aloud:** "In Table 5-1 the log-perplexity costs are A1 0.313, A2 0.130, and their sum 0.443; A3 costs 0.508. That is
  about 6.7% perplexity beyond additivity, from one seed. The H-M2 residual is positive in every seed too. Two independent
  places show super-additivity. Isn't the honest reading 'mildly destructive'?"
- **Why it hurts:** It answers a pre-stated sub-question (composability, Ch 2 §Research Gap item 3) on one seed, with an
  adjective the numbers don't support.
- **Where:** Ch 5 Exp 1 verdict; Exp 4 H-M2.
- **Satisfying answer:** Report the excess with its sign, and either call it inconclusive or state the super-additivity.

## Q013
"Did you use generative AI to write this report?"** 
- Why: guideline §2 says use of generative tools such as ChatGPT is "STRICTLY prohibited" (grammar tools are allowed).
  Any juror who asks expects a straight answer, and each author must be able to explain every paragraph and number.
- What satisfies: check with the advisor what the course expects for this project (disclosure, scope of permitted
  tool use), make sure the submitted text complies, and be ready to defend every claim without notes.

## Q014
Parameter count is not capacity. With gauge redundancy removed, your attention-versus-FFN ranking flips.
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

## Q015
Your int4 RTN baseline loses 24% at 124M. Is that the method or your quantizer?
- **Why it hurts.** Weight-only int4, group 128, on a 124M GPT-2-class model usually costs a few percent, not 24%. The one matched-resource cell W+Wᵀ wins (P2 at ≥160 tokens/param) rests on that number. If your quantizer is weak (fp16 absmax scales, symmetric with no zero-point, no clipping search), the "W+Wᵀ wins" headline is an artefact of the baseline.
- **Where.** Ch5 "Quantization at 124M", Table 5-23; Summary; Contribution 5; Ch6 point 4.
- **What would satisfy me.** Run the same quantizer on GPT-2 124M (you already have it in the harness) and compare with a published RTN-g128 number. Also add two cheap calibration-free fixes: asymmetric quantization with a zero-point, and an MSE clipping search per group. If P2 still flips, the claim stands. If it does not, withdraw the win.

## Q016
"Your one out-of-sample test of the size trend failed. Why do you still call the cost 'predictable'?"**
- Why it hurts: the ladder slope predicts about 11.8% at 85M non-embedding parameters (computed). The 124M pair measured 15.06% at its best and 30.42% at 16 tokens per parameter. Exp 12 at 32 tokens per parameter gives 12.16%; 124M at 32 gives 22.60%. The cost rose with size across studies. The report explains this after the fact with an optimizer-step realignment (Figure 5-6b) that it labels non-pre-registered. "Falls only slowly with size" in the Summary is therefore not what the largest model shows.
- Where: Summary; Contribution 1; Experiment 3 vs Experiment 14; Figure 5-6.
- Satisfying answer: drop "predictable", or limit it to within-ladder interpolation, and say plainly that the 124M result does not fit the ladder trend.
-

## Q017
"Who is the user? Sharing saves only stored weights: same compute, same KV cache, and at 124M the saving is
85 MB. Name one real setting where storage is the binding constraint and compute is not, and where retraining from
scratch is acceptable."**
- Why it hurts: the motivation (Ch1 §1.1) lists edge hardware and consumer GPUs, but those are compute- and
  memory-bandwidth-bound; Table 5-7 itself shows the weights are 4–46% of inference memory. Quantization needs no
  retraining at all. Without a user, the negative result has no addressee.
- Where: 01-introduction "Motivation and Problem Scope"; Table 5-7; Exp 13.
- Satisfying answer: a concrete scenario (download size, on-device flash, many fine-tuned copies) with numbers, or
  an honest "this is a mechanism question, not a product question" stated up front.
-

## Q018
Your tied FFN can only represent gradient fields. Why is that not in the report?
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

## Q019
Tying W and Wᵀ forces one matrix to serve as an up-projection (fan-in d) and a down-projection (fan-in 4d). Under μP these want different init scales and LR multipliers. Did you think about the parameterisation, and how does the mismatch change with width?
- **Why it hurts.** With standard parameterisation and N(0, 0.02²) for everything, the mismatch is hidden at one
  width but changes with d. Your ladder scales depth at fixed d = 512, so it is blind to any width-dependent
  parameterisation penalty. The 124M model changes width to 768 *and* shows a larger cost. In attention, Wᵀ_q as the
  output projection and Wᵀ_kv as values (mixing heads) raise the same question. Part of "the cost" may be an
  optimisation/parameterisation cost, not a capacity cost. That is the difference between "the mechanism does not
  pay" and "the mechanism does not pay under SP with GPT-3 hyperparameters".
- **Where.** Ch 4.1 (init, no 1/√(2L) scaling), Ch 3 C5, Ch 5.1 Exp 3 caveats ("a width axis was planned and not
  run").
- **Satisfying answer.** An argument with a citation (Yang et al., Tensor Programs V / μTransfer). Better: one width
  sweep at fixed depth (d = 256/512/768, L4) at the pilot recipe, or a per-role scalar (learned or fixed √(d/4d))
  on the Wᵀ path, which costs one parameter per layer.

## Q020
Why GPT-2/GPT-3-Small hyperparameters in 2026 rather than a modern small-model recipe? Would SwiGLU, where W+Wᵀ must tie three matrices, change the answer?
- **Why it hurts.** SmolLM2 and Pythia-class recipes (RoPE, SwiGLU, higher LR, no learned positions) are the
  practical baseline that the "regime in which small models are trained in practice" sentence invokes. Gated FFNs
  are where most parameters live in current models, and W+Wᵀ has no obvious form there.
- **Where.** Ch 3 C5; Ch 6 Limits and Future Work.
- **Satisfying answer.** An argument for why the GPT-2 recipe is the conservative choice (HaLViT compatibility) and a
  sketch of the SwiGLU form.

## Q021
Did you test any mechanistic explanation beyond one Jacobian ratio, and is that ratio discriminative?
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

## Q022
"Your own Table 5-10 says the rotation share of a W+Wᵀ FFN is exactly zero: Wᵀ GELU(Wz) has a symmetric
Jacobian, it is the gradient of a scalar function. Isn't that a hole in the column-space argument you set out to
test, and why didn't you try the zero-parameter fix, Wᵀ P GELU(Wz) with a fixed permutation P?"**
- Why it hurts: this is the most interesting mechanistic finding in the report and it is buried as "descriptive".
  "F(Wx) leaves the column space" is true but does not make WᵀF(W·) a general second transformation; it is confined
  to conservative fields. A fixed permutation (or sign pattern with mixing) between W and Wᵀ breaks the symmetry at
  zero stored cost. The transposed-loop variants do not test this; they change the loop, not the FFN.
- Where: 5.2 Experiment 7, Table 5-10 prediction 4; 1.2 and 2.2 (column-space argument).
- Satisfying answer: either an experiment (one L8 seed of the permuted FFN) or a clear statement that the
  column-space argument does not imply full expressiveness, and what HaLViT's argument does and does not claim.
-

## Q023
"After the first ViT pass failed its gate, you changed the dataset until the gate passed. How is that different from a forking path?"**
- Why it hurts: when a validity gate fails and the experiment is redesigned until the gate passes, the gate is a filter, not a check. The same pattern appears elsewhere: the depth-ladder rule was replaced after it read "inconclusive"; the 124M rung was redesigned after the data-reuse result; the p-hop re-run happened because the verdict was narrow. Would a narrow *failure* also have earned a re-run? Each change may be defensible, but together they are the "garden of forking paths" that pre-registration exists to prevent. The report presents "every study was pre-registered" without this qualification.
- Where: Section 1.3; Section 3.5; Experiment 3 (rule replacement); Experiment 9; Experiment 10.
- Satisfying answer: a table of every amendment, stating whether it was made before or after outcome data were seen and which way it moved the verdict. Also: are the pre-registration timestamps independently verifiable? Git author dates can be set by hand. Were the documents pushed to a remote before the runs?
-

## Q024
"Did you consider the other pairing, V with O and Q with K? With V = W z and O = Wᵀ, the OV circuit is WᵀW,
positive semi-definite, which is exactly what a copying head wants. Your pairing couples the OV circuit to the QK
circuit instead."**
- Why it hurts: in your pairing QK = W_qᵀW_kv and OV = W_qᵀW_kvᵀ share both factors, so what a head attends to and
  what it writes are entangled; in language, induction and copy heads are central, and your copy-gain probe shows "no
  signal" rather than a positive result. A cheap alternative pairing could plausibly change the attention cost, which
  is already the cheapest per % (0.237 at L8).
- Where: 4.1 A2; Table 5-4; 5.2 capability probes.
- Satisfying answer: an argument why KV/QO is the only pairing consistent with HaLViT, or a one-seed L8 run of the
  VO/QK pairing.
-

## Q025
Why should RTN hurt the shared model more? You have a testable explanation and did not test it.
- **Aloud:** "To first order, the int4 error in A2's FFN is $\Delta W^\top\mathrm{GELU}(Wz) + W^\top D\,\Delta W z$: one
  correlated error, entering twice. And RTN's error scales with $\max|w|$ per group. A matrix serving fan-ins $d$ and
  $4d$ may have heavier tails. Did you compare per-group kurtosis or max/RMS ratios of A2 against A0, and does the int4
  fragility track training length because the tails grow?"
- **Why it hurts:** The only matched-resource cell that W+Wᵀ wins (P2 at 124M) depends on A0's int4 fragility. A tail
  statistic, computable on the stored checkpoints in minutes, would say whether that win comes from the quantizer or from
  the weights.
- **Where:** Ch 5 Exp 13 caveats ("one untested reason"); §Quantization at 124M; Table 5-23.
- **Satisfying answer:** Per-matrix tail statistics for both arms across the six 124M lengths.

## Q026
"Your FineWeb-Edu test split sits 8.4% above validation, cause unknown, and every 124M number uses that split. How do you know your evaluation pipeline has no bug?"
- **Why it hurts:** An unexplained offset in the evaluation pipeline that is as large as the measured effects is a
  red flag to an engineer, even if it cancels within a pair. Possible causes include document-boundary handling at
  window edges, the EOT separator, or one shard differing in domain or length. A2 and A0 might also be affected
  differently on long documents.
- **Where:** Ch. 5.1 Exp. 8; Threats to Validity "Corpora and splits".
- **Satisfying answer:** A cheap measurement: per-split token-length and domain statistics, perplexity on a
  re-drawn split from another shard, and whether g is the same on both.

## Q027
"Your 124M cost is 15% at a plateau, but at L4 and L16 it is 12% and still falling, and Figure 5-6b shows the
124M curve detaching after 50k steps. With one seed and a recipe that changed batch 43-fold, how do you know the
plateau is the mechanism and not the 124M recipe?"**
- Why it hurts: the headline "levels off near 15%" rests on three one-seed points with a borrowed noise band, and the
  report itself says the plateau "is the result that needs explaining". The conclusion still sells it as a property
  of W+Wᵀ.
- Where: 5.4 Experiment 14 verdict, Figure 5-6b, Ch. 6 point 3.
- Satisfying answer: reword to "in this recipe"; ideally a second seed or a small-batch branch.
-

## Q028
"The ViT study is one seed. Its pre-registered follow-up trigger fired, and the six runs were not launched. On that basis you conclude 'the language negatives generalise'. Isn't that a protocol deviation that decides a headline?"**
- Why it hurts: the decision rule reads the failure of predictions 2 and 3 as "the domain does not matter". That is absence of a difference treated as equivalence, with n = 1 and no estimate of ViT seed variance. Two more problems: top-1 points and perplexity percent cannot be compared in magnitude, so no domain × sharing interaction is tested, only the direction; and the gate passes by 1.23 points, with seed noise unknown. "HaLViT's gain is attributable to its recipe, scale or augmentation" is a causal attribution that the design cannot support.
- Where: Experiment 9; Table 5-13; Contribution 3; Discussion 5.8.
- Satisfying answer: run the fired seeds, or downgrade the claim to "under our recipe, one seed, the ordering is the same in vision", and remove the attribution sentence.
-

## Q029
"Your 'price on capacity' is 0.24–0.29% perplexity per 1% storage. What is the same price for simply deleting
layers? From your own numbers, L4-A0 is about 12% worse than L8-A0, i.e. about 0.24 per %, with half the compute.
Doesn't that say the second use of W buys nothing, and why isn't that comparison in the report?"**
- Why it hurts: if full W+Wᵀ at L8 (+14.4%, 0.288 per %) is no better, at twice the compute, than an unshared model
  with half the layers, the method's core claim (two distinct transformations from one matrix) carries zero value in
  your setting. The report states the iso-storage loss (+2.16%) but never frames it as this baseline price, which is
  both the strongest argument against the method and the one a defender must see stated carefully.
- Where: 5.1 Experiment 4 "What the decomposition suggests", Figure 5-2; Table 5-8; Figure 5-4.
- Satisfying answer: the baseline price for depth and width removal, computed from existing runs, placed in Table 5-4
  or Figure 5-2.
-

## Q030
"What did the whole project cost in A100-hours, and what did the 124M pair cost? I see CPU-hours, estimates, and an account balance 'lagging by six hours'."
- **Why it hurts:** For a pipeline that is meant to be reproducible, the cost of reproducing it is the first number
  a reader needs. The report gives an estimate (64 node-hours) and not the actual. By my arithmetic the actual was
  about 70 h on 4 A100s ≈ 280 A100-hours, and about 94B token-steps per arm, not the 79.6B quoted.
- **Where:** Ch. 3.3 NFR-6; Ch. 4.3 Compute; Ch. 6 "What the Project Delivered".
- **Satisfying answer:** Existing numbers: one table of A100-hours (and local GPU-hours) per study, with actual
  values next to the estimates.

## Q031
"Decode at batch 1 is memory-bandwidth bound. Does A2 read each stored W once per token or twice? You never measured tokens per second."
- **Why it hurts:** This is the only way W+Wᵀ could beat "same FLOPs, same KV" at serving time: if both uses hit the
  same bytes while they are still in cache, the weight traffic halves. In the FFN, W and Wᵀ are used back to back.
  One 3072×768 bf16 matrix is 4.7 MB, which fits in an A100's 40 MB L2, so the second read could be close to free.
  In attention, W_q is used at the start and again at the end of the sublayer, so its second read may come from
  DRAM. The report claims nothing either way, so the one plausible systems upside of the method is left untested.
- **Where:** Ch. 3.1 (ITU-T F.748.11 is cited for metrics, and there are "no requirements on latency"); Ch. 5.1
  memory accounting; Ch. 6 (no latency anywhere).
- **Satisfying answer:** A small new measurement: batch-1 and batch-8 decode tokens/s and DRAM bytes read
  (Nsight Compute `dram__bytes_read`) for A0 and A2 at 124M. Do it once on the 4070 SUPER and once on a CPU with
  llama.cpp-style memory, where a 124M model is bandwidth-bound and not launch-bound. Or an honest statement that
  at 124M a GPU decode step is launch-bound, so bandwidth savings cannot show there.

## Q032
"Section 5.8 says the data-reuse mechanism 'is not what we observe'. Chapter 6 says the data-reuse hypothesis
is 'our reading of why HaLViT succeeds'. Which is it?"**
- Why it hurts: the two chapters contradict each other on the project's explanation of HaLViT. An examiner will
  ask the authors to state their position in one sentence.
- Where: 5.8 "Relation to HaLViT"; Ch. 6 "Answer to the Research Question", last paragraph.
- Satisfying answer: one consistent position: training length narrows the gap; the reuse mechanism is unsupported;
  HaLViT's regime untested.
-

## Q033
"The shared model needs about ten times the training tokens". Ten from what, and with what uncertainty?
- **Why it hurts.** By log-interpolation of test perplexity, A2 at 640 tpp equals A0 at about 89 tpp, a factor of
  about 7. The "×10" comes from matching single-seed benchmark points to the nearest measured A0 length (64). It is a
  memorable claim for the poster, so it will be asked.
- **Where.** Ch 1 contribution 6; Ch 5.5 reading; Ch 6 point 3.
- **Satisfying answer.** State the interpolated factor from perplexity (about 7×) with the benchmark factor as
  consistent, and drop "every benchmark" unless it holds by interpolation too.

---

## Q034
"Your answer is negative. Did the project fail?"** 
- Why: jurors grade design outcomes; a negative result is fine only if framed as a decision the design process
  produced.
- Where: Summary and Ch6 say "it transfers, but it does not pay". Good, but Ch1 "Contributions" opens with "The
  interim report listed expected results. This section states what was found instead", which reads as an apology.
- What satisfies: lead with the decision value: "We can tell a practitioner, with measured margins, which of four
  compression routes to take at a given storage budget, and that W+Wᵀ is not one of them below 124M." Put the
  decision table from Q1 on the poster.

## Q035
"Your ViTs reach 39–41% top-1 after 10 epochs at 112 px with crop and flip only. You show yourselves that
W+Wᵀ's cost is largest when models are under-trained. Isn't your vision study simply the language under-training
regime again, so that it cannot separate domain from training length?"**
- Why it hurts: the decision rule of Experiment 9 concludes "the language negatives generalise", but the vision arms
  sit in exactly the regime (few passes, far from convergence, no regularisation) where Experiments 11, 12 and 14 show
  the cost is high. The study confounds domain with training length in the same direction, so a reproduction of the
  loss is what both hypotheses predict. DeiT-Ti reaches ~72% on the same data; HaLViT-T² 78.8%.
- Where: 5.3, Table 5-12, Table 5-14 prediction 2, Figure 5-4 (right panel); Table 4-2 ViT row.
- Satisfying answer: an argument for why the 10-epoch regime is diagnostic of HaLViT's 600-epoch claim, or a ViT
  budget sweep (e.g. 10/40/100 epochs) showing whether the vision cost falls the way the language cost does. Without
  it, the verdict should be reworded to "under a short, unregularised recipe".
-

## Q036
The transposed loop's S/A argument linearises at the wrong point, and its notation contradicts Ch 4.
- **Aloud:** "The Jacobian of $\mathrm{FFN}^\top(z) = W_1^\top\mathrm{GELU}(W_2^\top z)$ is $W_1^\top D(W_2^\top z) W_2^\top$. That
  is the transpose of the forward Jacobian only where $D(W_2^\top z) = D(W_1 z)$, roughly at $z \approx 0$. Attention's
  'transpose' is not an adjoint at all. So the predictions about S and A were built on a linearisation at initialisation,
  and they failed. Also, Exp 7 says `t` 'uses $W+W^\top$ on the second pass', while Ch 4 defines `t` and `n` as ±1 multipliers
  on the residual update. Which is it?"
- **Why it hurts:** It is a precision question on the one place the report attempted a mechanistic theory.
- **Where:** Ch 4 §The Transposed Loop; Ch 5 Exp 7 setup and Table 5-10.
- **Satisfying answer:** Write the composition $(I \pm J^\top)(I + J) \approx I + J \pm J^\top$ explicitly, state the
  linearisation point, and use the Ch 4 notation throughout.

## Q037
"Your one W+Wᵀ setting with no measurable cost was the 101-pass ImageNet-100 run, and you discarded it because
the depth gate failed. Isn't 'all eight-layer arms within 0.4 points while the unshared models overfit' precisely
the data-reuse hypothesis at work, and why did you not build a language study where the unshared model overfits?"**
- Why it hurts: in language you never reach the regime in which HaLViT lives. At 20 passes on WikiText-103 with
  dropout 0, A0 still improves; the hypothesis, as stated in 5.4, is about the unshared model being unable to use
  its capacity, which you never produced. The "many-pass regimes" item is left to future work, yet it is the test of
  the project's own explanation.
- Where: 5.3 first pass; 5.4 Experiment 11; 5.8; Ch. 6 future work.
- Satisfying answer: an L8 pair on a 10–20M-token subset of WikiText-103 trained until A0 overfits, or a citation
  to data-constrained scaling work and an argument for why 20 passes suffices.
-

## Q038
"At 124M, where is the unshared model with the same stored bytes as A2? That is the model a deployer would actually pick."
- **Why it hurts:** The deployment alternative to an 81.9M-total A2 is an unshared model of about 82M total
  parameters. It is also cheaper to run: fewer FLOPs, and a smaller KV cache if it is shallower. The 124M study
  compares only the same shape (A0 against A2), so at the largest and most relevant scale the "W+Wᵀ loses at fixed
  storage" claim rests on 25–50M pilot results at about 16 tokens/param, carried over to 640 tokens/param.
- **Where:** Ch. 5.2 Exp. 6 (iso-storage only at L4/L8/L16); Exp. 14; Summary and Conclusions generalise it.
- **Satisfying answer:** An argument from existing numbers: A2 at 640 ≈ A0 at 64, and A0 int8 has A2-bf16's
  bytes. Better: one iso-storage unshared run at 124M-scale (for example d = 544 or 6 layers) at one training length.

## Q039
"Where does 'about one point of top-1 at 2× compression' for HaLViT come from? Is that a controlled
shared-versus-unshared twin in the HaLViT paper, or a comparison of HaLViT-T² with PVTv2-B1, a different
architecture?"**
- Why it hurts: the whole project is framed as explaining a small HaLViT cost against a large language cost. If the
  HaLViT number is a cross-architecture iso-accuracy comparison, the right language analogue is the iso-storage
  comparison, where your gap is 2–4%, not 12–15%. The report compares its same-shape cost to HaLViT's iso-storage
  claim in several places (5.3 opening: "HaLViT reports a small cost … our language models pay 12–15%").
- Where: 2.2 HaLViT paragraph; 5.3 opening; 5.8; Ch. 1 Summary.
- Satisfying answer: the exact HaLViT table and comparison type, and the language number of the same type next to it.
-

## Q040
"The Experiment 5 gate compares A2attn with an unshared L7 that stores 5% more weights. How much of the 2.41% does that explain?"**
- Why it hurts: 20.98M against 22.03M stored. At your own 0.237% per 1% storage, 5% storage is about 1.2% perplexity, half the gap. The comparator is also one seed against a three-seed mean, with no noise estimate. L10-A2attn (4% *more* storage) lands at +0.16 with mixed signs, which is consistent with A2attn being close to iso-storage parity.
- Where: Experiment 5; Table 5-8 (L9/L10-A2attn rows).
- Satisfying answer: a storage-adjusted reading, or an interpolation between L9 and L10, stated as such.
-

## Q041
Embeddings are 39M of the 124M parameters, and both arms keep them at full precision. What is the end-to-end size reduction a user actually gets?
- **Why it hurts.** "Halving the layer weights" sounds like 2×. For the full 124M model it is 124.3M → 81.9M (−34%), and all matched-memory tables count only linear weights. A compression reader wants whole-file bytes. Embedding quantization or factorisation (ALBERT-style, which you cite) would hit the largest single tensor and apply to both arms.
- **Where.** Summary; Table 4-1; Table 4-4; Ch5 §5.6.
- **What would satisfy me.** One column of total checkpoint bytes per arm and precision. Say that embedding compression is orthogonal and untested.

## Q042
"Your best W+Wᵀ variant, attention-only sharing at L10, ties the unshared L8 at equal storage (+0.16%, sign
split across seeds), and Experiment 4 recommends A2attn. Why did the 124M pair use full sharing, and why does the
conclusion say 'at least 12% at every size'?"**
- Why it hurts: the headline is built on the most aggressive variant. The partial variant is within the 2% bar at
  iso-storage, which changes "it does not pay" to "full sharing does not pay; attention-only roughly breaks even".
  The conclusion's "at least 12%" sentence is only true of full A2.
- Where: Table 5-8 (`L10-A2attn`); 5.1 Experiment 4 verdict; Ch. 6 first paragraph; Summary.
- Satisfying answer: scope the headline to full A2 and give the partial-sharing result its own line in the
  conclusions; argue why full A2 was the right arm at 124M.
-

## Q043
At 124M the cost is about 28% near Chinchilla-optimal, against about 12–13% at L16. Doesn't that contradict H-S ("cost shrinks with scale")?
- **Why it hurts.** Your headline scaling slope (−1.28 points per doubling) comes from a depth-only ladder at fixed width, under cosine. The 124M point, with a different width, batch and schedule, sits far above the line at comparable tokens per parameter. You explain this by optimizer steps (Figure 5-6b), but that view is post hoc and not pre-registered. A reader can't tell whether size helps, hurts or does nothing.
- **Where.** Ch5 Exp 3, Figure 5-1; Exp 14; "The Three Studies Together", Figure 5-6; Summary ("falling only slowly with size").
- **What would satisfy me.** Say explicitly that the 124M result is not on the H-S line and that H-S is scoped to depth at width 512. Remove "falling with size" from the Summary unless it is qualified.

## Q044
"The optimizer-steps alignment ignores your own WSD offset. Does it survive it?"**
- Why it hurts: you measured WSD lowering the cost by 1.7 points against cosine. The 124M pair is WSD and the small studies are cosine, so on a common cosine footing the 124M plateau would sit near 16.8%, not "meet" the ladder near 15%. The offset itself is one seed with roughly 0.6 points of noise, measured at L4 and 16 tokens per parameter, and then applied at every T. Batch size, context, size and schedule also differ between the studies. The future-work programme builds on this coincidence.
- Where: "The Three Studies Together"; Figure 5-6b; Chapter 6, Future Work first bullet.
- Satisfying answer: add the offset to Figure 5-6b, or call the alignment a hypothesis generator only. The proper test is the smaller-batch 124M pair the report already proposes.
-

## Q045
Halving depth costs a dense L8 about 12% (Figure 5-4, ceiling bar −10.71% read backwards). W+Wᵀ costs 14.4% for the same halving and doubles the compute. So is the extra compute on tied weights worth less than nothing?
- **Why it hurts.** By your own numbers, simply throwing away half the layers (L4-A0) beats keeping all eight layers with tied transposes (L8-A2 is +2.16% vs L4-A0). That is a stronger and stranger finding than "it costs 14%". It says the W+Wᵀ constraint actively hurts. The report frames the cost as "a price on capacity" but never benchmarks that price against the dense scaling slope. The 0.24–0.29%/% is about the same as the dense price, so the transposed use buys no capacity back.
- **Where.** Ch5 Exp 4 "price on capacity", Exp 6, Figure 5-2 vs Figure 5-4; Ch6 point 1.
- **What would satisfy me.** An argument, using numbers you already have. Put the dense price per % (from L4/L8/L16 A0) on Figure 5-2 as a reference line. Then state plainly whether W+Wᵀ's extra compute has positive, zero or negative value.

## Q046
"In August you already knew no arm came near 2%. You then spent four more months and two national cluster
allocations (about 25k CPU-hours) confirming it. Was there a pre-registered stopping point for the project itself,
or is this sunk cost?"**
- Why it hurts: pre-registration is claimed at study level, but the decision to continue is not. A sceptic sees a
  question that was answered in a month and then re-asked in every possible way.
- Where: 3.5 "Early start and the first answer", "Reframe to fixed storage"; NFR-6.
- Satisfying answer: each continuation tested a named explanation that could have reversed the verdict
  (domain, training length, quantization as the real competitor), with what result would have changed the answer,
  written before the run. Say this explicitly as the logic of the programme.
-

## Q047
"How exactly does your attention pairing match HaLViT's? You tie keys to values (K = W_kv z, V = W_kvᵀ z) and
queries to the output projection, with values tied across heads. Did you check this against the HaLViT code, head
split included?"**
- Why it hurts: faithfulness of the implementation is the first thing a HaLViT author will ask. The report states the
  head alignment (keys use row block j, values use column block j, so each head's values read every head's key
  directions) as a consequence of "the split happens after the projections", not as HaLViT's choice. If HaLViT
  splits differently, or pairs differently, the attention result is about your variant, not HaLViT's.
- Where: 4.1 "W+Wᵀ Intra-Layer Sharing (A2)"; FR-1 in Ch. 3.
- Satisfying answer: a sentence citing the HaLViT code or paper equation for the pairing and head split, plus a unit
  test or equivalence check against their module.
-

## Q048
"Show me the 124M result in one sentence and one plot."** 
- Why: this is the headline run; at a poster you have 30 seconds.
- Where: Ch5 "Experiment 14" plus "The Three Studies Together" is ~1,000 words, two tables and two figures.
- What satisfies: "Training 40× longer halved the cost (30%→15%) but it levelled off; the shared model needs ~10× the
  tokens to match benchmark scores." Figure 5-6a is the plot; put the 2% bar visibly on it (it is there) and label the
  plateau.

## Q049
"Your own schedule rehearsal failed its pre-registered rule, and you kept WSD anyway. Doesn't that weaken the
claim that pre-registration governs your decisions?"**
- Why it hurts: the report presents pre-registration as its main methodological strength; a jury will probe where
  it was overridden (the WSD rehearsal, the replaced ladder rule, the un-launched ViT follow-up seeds whose trigger
  fired).
- Where: 4.3 "The WSD-versus-cosine offset"; Exp 3 replaced rule; 5.3 Caveats "trigger fired … not launched".
- Satisfying answer: list every deviation in one place with the reason and its effect on the verdicts, and show
  that none of them changes a headline.
-

## Q050
"How do you know the pipeline meets its requirements?"** 
- Why: the guideline asks for Evaluation Criteria in Ch3 and Results and Evaluation in Ch5; jurors expect each
  FR/NFR to be checked, not only hypotheses.
- Where: Table 3-3 lists only research criteria. FR-1..9 and NFR-1..8 have no verification column; the evidence exists
  but is scattered (cross-hardware 0.91% in NFR-1, CPU bit-identity tests in Ch4 "Infrastructure", the two quota
  incidents in NFR-5).
- What satisfies: a **requirements verification table** at the start of Ch5 (or end of Ch3): requirement → acceptance
  criterion → how verified (test name, measurement) → result (met / met after fix / not met). E.g. NFR-1 "≤1%
  cross-hardware" → 0.91% met; NFR-2 exact resume → CPU bit-identical test + four-job chain met; NFR-5 quota → two
  incidents, met after fix.

## Q051
The column-space argument does not apply to either attention tie. What justified them?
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

## Q052
The p-hop H-L verdict at 20k steps passed by 0.9 points over 2 SE with one seed at −1.2. Isn't the reasoning claim weaker than the abstract suggests?
- **Why it hurts.** "Looping beats W+Wᵀ … on synthetic reasoning" appears in the Summary and Contribution 3 with no qualifier. It rests on one informative level of one task, plus a rerun at 80k steps. The rerun is convincing, but it covers the depth-2 arms only.
- **Where.** Ch5 Exp 10; Summary; Contribution 3.
- **What would satisfy me.** Lead with the 80k result (9.1 points in every seed), and say "one task, one informative difficulty" in the Summary.

## Q053
Your shared FFN, Wᵀ·GELU(Wz), is the gradient of a scalar potential. Its Jacobian Wᵀ·diag(GELU′)·W is symmetric. Isn't that the mechanistic explanation you were looking for?
- **Why it hurts.** You measured "rotation share exactly 0 for W+Wᵀ FFNs" and then said the S/A argument "does not explain" the loss, because the transposed-loop predictions failed. But a hard restriction to conservative vector fields (no rotational component) is a clean, testable reason for a capacity loss. HaLViT's column-space argument ignores it. The examiners will ask whether you saw this.
- **Where.** Ch1 "The Research Question" (column-space argument); Ch2 HaLViT section; Ch5 Exp 7, Table 5-10 prediction 4.
- **What would satisfy me.** A paragraph that separates "the transposed loop failed for unknown reasons" from "the W+Wᵀ FFN is constrained to symmetric Jacobians". Possibly a cheap test: W+Wᵀ plus a small learned skew term, or Wᵀ·D·GELU(Wz) with a learned diagonal D.

## Q054
"Where does the 2% viability bar come from? HaLViT itself pays about one top-1 point. Is 2% perplexity a
lot or a little to a user?"**
- Why it hurts: the bar drives the headline "does not pay", yet it is never justified, and the report never
  translates a perplexity percentage into something a non-specialist can feel. The best translation ("needs ten
  times the training to match") appears only in the zero-shot section.
- Where: C2 in 3.1; Table 3-3; Summary.
- Satisfying answer: the origin of the bar (charter, chosen by whom, why), and one sentence converting 14%
  perplexity into "equivalent to an unshared model trained N times less / N times smaller".
-

## Q055
"HaLViT's own ablation says cross-layer stacking (HaLViT\*) drops top-1 to 67.6% and that the intra-layer
mechanism is the source of its efficiency. Your vision study says looping beats W+Wᵀ by 10 points. How do you
reconcile your result with the paper you are testing?"**
- Why it hurts: Chapter 2 quotes the HaLViT\* ablation as evidence that intra-layer sharing is what works in vision;
  Chapter 5 reports the opposite ordering in vision and never returns to the contradiction. Either the HaLViT\* arm
  is a different object (all-layer sharing combined with W+Wᵀ, closer to your A3 than to A1u4) or your recipe
  reverses the ordering; the report says neither.
- Where: 2.2 (HaLViT paragraph); 5.3 Table 5-13; 5.8.
- Satisfying answer: a paragraph mapping HaLViT\* onto your arms (k = 1 vs k = L/2, combined with W+Wᵀ or not) and
  stating which of your results is directly comparable to it.
-

## Q056
"The zero-shot section says '30 of 30 cells'. How many independent comparisons is that really?"**
- Why it hurts: there is one pair of training runs, the six lengths are branches of the same main run, and the five benchmarks are correlated. Effectively that is one seed-pair observed 30 times. The study was pre-registered as descriptive with no rule, yet the text reads as a test ("beyond 2 SE"). The item-level SEs describe resampling of test items for these two checkpoints. They say nothing about whether sharing causes the gap, and seed variance is the missing term.
- Where: Zero-Shot section, Tables 5-19 and 5-20, Contribution 6.
- Satisfying answer: say "one seed pair, item-level uncertainty only" wherever the 30/30 figure appears. Use the paired item-level SE (same items for both arms; McNemar-type) instead of "the larger per-model SE". As the text stands, "2 SE" uses a per-model SE, not the SE of the difference.
-

## Q057
"The p-hop H-L verdict passes with |mean| 11.1 against 2 SE = 10.2. What is the p-value?"**
- Why it hurts: per-seed differences −1.2, −17.6, −14.6 give t = −2.21, p = 0.16 (computed). One seed shows essentially no difference. A conventional test calls this inconclusive, yet Contribution 3 and Chapter 6 state "looping beats W+Wᵀ … on synthetic reasoning" with no qualifier.
- Where: Experiment 10, Table 5-11; Contribution 3; Conclusions item 2.
- Satisfying answer: say that the 20k verdict is suggestive only and that the claim rests on the 80k re-run. Then answer Q3.
-

## Q058
"Your ViTs reach 31–41% top-1 on ImageNet. HaLViT reaches 78.8%. How can a 40%-accuracy vision model tell you
that 'the domain does not explain the difference'?"**
- Why it hurts: the domain conclusion rests on one seed in a regime far from HaLViT's (112 px, 10 passes vs 600
  epochs, minimal augmentation). The obvious reading is that you showed your recipe is bad for W+Wᵀ, in both
  domains, not that domain is irrelevant.
- Where: 5.3, Table 5-12, Contribution 3, 5.8 "Relation to HaLViT".
- Satisfying answer: narrow the claim explicitly to "under an under-trained recipe the domain does not change the
  ordering"; state what experiment (HaLViT's own recipe, or reproducing one HaLViT number) would be needed, and why
  it was not done.
-

## Q059
"What would you do differently?"** 
- Where: no lessons-learned section. Ch6 "Future Work" is about new experiments, not process.
- What satisfies: a short Ch6 subsection: e.g. use the test split from day one (the validation/test mislabel); build
  the p-hop generator with a shortcut check before the pilot (withdrawn claim 5); a quota test for the shard store
  before the cluster run; ask the quantization baseline question in Design I rather than in December.

## Q060
"Did the shared arm train at the same wall-clock speed? '409k tokens per second per arm' — is that the same number for A0 and A2?"
- **Why it hurts:** "Compute is unchanged" is an analytic FLOP claim. In practice the transposed use, the summed
  gradient of one parameter used in two roles, and `torch.compile`'s handling of a tied parameter can change step
  time. A2 also halves the AdamW state (about 0.5 GB less at 124M), a training-memory upside the report never
  claims. Either way the authors should know.
- **Where:** Ch. 4.3 ("about 409k tokens per second per arm"); Ch. 4.1; Table 4-1 Fwd GFLOPs.
- **Satisfying answer:** An existing number: per-arm tokens/s and peak memory from the training logs, plus
  MFU.

## Q061
"One seed at 124M: how do you know it is not noise?"** 
- Where: Ch5 Experiment 14, noise band borrowed from L16 (ε = 0.24).
- What satisfies: say the gap (15 points) is ~60× the borrowed ε, and that 30/30 zero-shot comparisons have the same
  sign. Already in the text; make it a one-liner in the verdict.

## Q062
"The shared model degrades 61% at int4. Did you check whether that is the group axis? A group of 128 along W's last dimension runs along the reduction axis for one role and along the output axis for the other."
- **Why it hurts:** For y = Wx the groups (along d) line up with the dot product. For Wᵀu the same groups run along
  the output dimension, so a single per-group scale is shared by different output channels and the reduction axis
  has no group structure. This is also why a real int4 GEMM kernel cannot serve both roles from one packed tensor
  (see Q1). "Rounding error enters twice" (Ch. 5.6) is offered as an untested reason, but the group axis is a more
  specific and directly testable one.
- **Where:** Ch. 4.4 ("groups of 128 consecutive weights along each tensor's stored last dimension"); Table 5-22;
  Table 5-23; Exp. 13 caveat.
- **Satisfying answer:** A new, minutes-long measurement: quantize A2 with groups along the other axis, or
  per-role. Also report the weight kurtosis or max/RMS ratio of A0 and A2 at 640.

## Q063
"Your headline is '50% of the non-embedding weights'. What is the actual file-size reduction of the checkpoint you published, and of a GGUF of it?"
- **Why it hurts:** At 124M the embeddings are 32% of A0, so the bf16 checkpoint shrinks by about 34%. In the
  quantized comparison the bf16 embeddings make up about 64% of the file at the P2 point. Real formats quantize the
  embeddings too (llama.cpp typically keeps the output tensor at Q6_K). "Matched memory" on linear weights only is a
  narrower claim than the reader takes from it.
- **Where:** Summary; Table 4-1; Table 4-4 ("non-embedding linear weights"); Ch. 5.6.
- **Satisfying answer:** Existing numbers plus `ls -l` on the published files. Add one row per arm with the total
  bytes at bf16, at a Q8_0-style format and at a Q4-style format.

## Q064
What is HaLViT's *controlled* cost of the tie, and in what units do you compare it with yours?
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

## Q065
"Every model was trained with a recipe tuned for the unshared model. The shared matrix receives the sum of
two gradients, starts at the same init scale, and is used in two roles. How do you know the 14% is the mechanism
and not a mis-tuned recipe?"**
- Why it hurts: the only check is a one-seed learning-rate probe at L8 (Exp 5). Your own Fig 5-6b says the 124M
  cost depends on optimizer steps, i.e. on recipe; the Future Work item on the plateau concedes the same.
- Where: 4.3 Common Recipe; Exp 5; 5.4 "The Three Studies Together"; Threats "One recipe".
- Satisfying answer: show the LR probe in a figure for A2 (not only A0/A2attn), argue why Adam normalises the
  summed gradient, and state clearly that the negative result is "under GPT-3-small hyperparameters".
-

## Q066
"From your own tables, halving an unshared model's depth costs about 11.5% perplexity, and W+Wᵀ costs 14.4%
for the same halving of storage, while still paying full compute. So isn't your result simply 'W+Wᵀ is a worse
way to build a smaller model than building a smaller model'? Why isn't that the first sentence of the summary?"**
- Why it hurts: it reduces fifteen experiments to one plain comparison that the report never states in words. The
  "price on capacity" framing (0.24–0.29% per 1% of storage) sounds like a discovery, but if a plain smaller model
  has about the same rate, the price is just the general cost of fewer parameters, not something about W+Wᵀ.
- Where: Table 5-1 / 5-8 (L4-A0 ≈ 29.05 from L8-A2 29.68 at +2.16%; L8-A0 26.06), Contribution 2, 5.1 Exp 4
  "What the decomposition suggests".
- Satisfying answer: a table of "cost per % of storage removed" for a plain smaller unshared model (depth and width
  halved) next to A2attn/A2ffn/A2, and a sentence saying whether W+Wᵀ is better or worse than that line.
-

## Q067
"Your pre-registered 124M verdict is 'shrinks'. Your abstract, contributions and conclusions headline 'levels off near 15%'. Which one is the finding?"**
- Why it hurts: "levels off" comes from a post-hoc slope over the last three points (−0.47 per doubling). Those are single-seed points with about 0.4 points of noise each, and they are branches of one main run, so they are correlated, not independent. From these data a floor near 15% cannot be told apart from a slow decay toward zero. The headline wording goes beyond the registered verdict, and Chapter 6 bolds the post-hoc reading.
- Where: Summary; Contribution 4; Experiment 14 verdict; Conclusions item 3.
- Satisfying answer: label the plateau as an exploratory reading in every place it appears. Or fit both a floor model and a power-law decay to the six points and show that the data cannot separate them.
-

## Q068
"In Experiment 3 you call extrapolating the size line to 2% 'not sound'. In Experiment 14 you extrapolate a three-point slope to 'would not reach 2% in any trainable budget'. Why is one extrapolation unsound and the other usable?"**
- Why it hurts: it is the same move run in the direction that favours your conclusion. A slope of −0.47 per doubling fitted to three correlated points has an unknown CI, and its sign is not even shown to be different from zero.
- Where: Experiment 3 caveats; Experiment 14 verdict.
- Satisfying answer: drop the "any trainable budget" sentence, or give it an uncertainty that is honest about one seed and three points.
-

## Q069
"A1 and A3, the only arms that test composability of the two axes, ran one seed at one size, and composability
was only tested at k = 1. What about W+Wᵀ inside a looped model with k = L/2?"**
- Why it hurts: the report claims to answer the composability sub-question ("the two axes do not interact
  destructively") from one seed of A3 at L8. Looping plus W+Wᵀ is the natural combination given your own fixed-storage
  result, and it is the one where W+Wᵀ could add value instead of competing.
- Where: 5.1 Experiment 1 verdict; 2.3 sub-question 3; Table 2-2 "both axes studied? yes".
- Satisfying answer: soften the composability claim to one seed, one size; or a three-seed L8 A1u4+A2 run.
-

## Q070
"Your motivation lists edge hardware and downloads. Name one device or product where going from 170 MB to 85 MB of weights for a 124M model changes a deployment decision."
- **Why it hurts:** At 124M, weight bytes are trivial on every target, and the KV cache overtakes the weights at
  modest batch and context (Table 5-7). The intro's motivation (storing, downloading, edge) and the declared scope
  ("research only … no deployment work") pull against each other, and the jury will ask which one the grade
  should follow.
- **Where:** Ch. 1.1 first paragraph vs "no deployment work"; Ch. 3 opening ("no requirements on … latency").
- **Satisfying answer:** An argument: restate the practical claim as "a mechanism study whose cost rate
  (0.24–0.29% per % of storage) is what would carry to larger models", and drop the edge framing.

## Q071
"Could A2's int4 fragility be an artefact of how you group the shared matrix rather than of sharing itself?"**
- Why it hurts: groups of 128 run along each tensor's stored last dimension. For the shared W, the transposed role sees those groups across its input dimension, a different geometry from any unshared matrix. That is an uncontrolled confound in the fragility comparison (Q2), and the report's own suggested mechanism (rounding error entering twice) is not separated from it.
- Where: Section 4.4 RTN; Experiment 13 caveats.
- Satisfying answer: an int4 run with the groups taken along the other axis for A2, or per-role error measurements. Evaluation-only and cheap.
-

## Q072
"You borrow ε = 0.24, the standard error of a three-seed *mean*, and apply it to *single-seed* 124M values. Why is that the right noise band?"**
- Why it hurts: a single seed's noise is the per-seed SD, about 0.24·√3 ≈ 0.42 points (computed). The rule compares two single values, g(640) − g(16), so the band should be about 2·√2·0.42 ≈ 1.2 points, not 2ε = 0.48. On top of that, a variance estimated from three seeds has a 95% CI for σ of roughly [0.5×, 6.3×] (computed). The verdict survives because the drop is 15 points, but the rule's construction is wrong, and the same error recurs in the 124M quantization bands.
- Where: Table 3-3 (124M row); Section 4.5; Experiment 14; "Quantization at 124M".
- Satisfying answer: admit the SE/SD mix-up and restate the bands. Also say why the borrowed SE came from the 4× budget (0.24) and not the larger 2× value (0.37), and whether the L16 numbers were already known when the 124M rule was written.
-

## Q073
Your flagship 124M run tests the question you abandoned in September. Where is the iso-storage baseline at 124M?
- **Why it hurts.** In Section 3.5 the project moved from "A2 vs A0, 2% bar" to "at fixed stored weights, does sharing
  beat the unshared model of that size, and does it beat looping?" The 124M pair compares A2 only with A0, which
  stores twice as much. So the most expensive and most-cited result answers the secondary question. At 124M we do
  not know whether W+Wᵀ beats a dense ~82M-total model (e.g. width 768, about 6 layers), or a looped 12-layer model
  storing 6 blocks. At equal *training FLOPs* the dense iso-storage model is also cheaper per token (about 2/3 of
  A2's non-embedding FLOPs), so it would see about 1.5× more tokens for the same compute. Under the inference-aware
  framing the report cites itself (Sardana et al.), W+Wᵀ may be dominated on every axis.
- **Where.** Ch 3.5 (124M redesign), Ch 5.4 Exp 14, Ch 6 point 3; Table 5-17.
- **Satisfying answer.** An argument for why the fixed-storage question did not need re-testing at 124M (e.g. the
  pilot's +2.16%/+3.87% iso-storage losses widen with size, so the sign is safe), plus at minimum one dense
  iso-storage 124M-shape run at 2–8B tokens. That is cheap next to the 79.6B-token pair: about 1/10 of one arm's
  budget.

## Q074
"'Needs about ten times the training tokens' — isn't ten an upper bound?"**
- Why it hurts: A2 at 640 scores slightly *above* A0 at 64 on all five benchmarks (for example HellaSwag 33.08 vs 32.47). The crossover therefore lies between 64 and 160, a factor of 4 to 10, as your perplexity reading also says. The Summary and Contribution 6 state the upper end as the estimate.
- Where: Summary; Contribution 6; Zero-shot reading, second bullet.
- Satisfying answer: "between four and ten times; one seed".
-

## Q075
Why measure cost as relative perplexity rather than an effective parameter count?
- **Why it hurts.** For a compression audience the natural unit is: "the A2 model with 42.5M stored weights performs like a dense model with N_eff parameters". You have a dense ladder and a dense token curve, so you could fit it. Relative perplexity is not comparable across corpora with very different base perplexity (WikiText ~26, FineWeb ~45), yet Table 5-18 and Figure 5-6 compare it across them.
- **Where.** Ch3 Evaluation Criteria (definition of g); Table 5-18; Figure 5-6.
- **What would satisfy me.** Report the loss difference in nats next to g, plus N_eff or "effective compression ratio" from the dense A0 points. You already compute the token-equivalent (10×) for zero-shot, so do the same for parameters.

## Q076
"When I load your A2 model into vLLM, TensorRT-LLM or llama.cpp, does it actually use half the GPU memory, or does the engine materialise Wᵀ?"
- **Why it hurts:** Production engines fuse Q/K/V into one GEMM and pre-pack each weight into a layout that
  their kernels need (Marlin, ExLlama, llama.cpp blocks are all laid out along the reduction dimension). V = W_kvᵀz
  next to K = W_kv z cannot go into a fused QKV GEMM without a second, transposed copy. If the engine keeps that
  copy, the saving shrinks to disk and download size, and quantization or plain zstd already handles those better.
- **Where:** Ch. 4.1 ("A2 still performs all six matrix products"); Ch. 5.1 memory accounting ("stored, downloaded
  and loaded weight size"); Summary ("store half the non-embedding weights").
- **Satisfying answer:** An argument that names the kernel path: cuBLAS `transa` flags for unquantized
  bf16, and what happens under fused-QKV and pre-packed int4 kernels. Better: peak `torch.cuda.memory_allocated`
  for both arms in a real inference loop, with and without `torch.compile`.

## Q077
At decode time W+Wᵀ reads the same W twice per layer. What real memory-bandwidth or latency saving does it give on an edge device?
- **Why it hurts.** Small-batch decode is bandwidth-bound. Unless W stays in cache between its two uses (it does not, at 124M sizes, on most edge SoCs), W+Wᵀ moves as many bytes per token as A0, while int8/int4 halve or quarter them. Packed int4 kernels (Marlin-, GGML-style) also fix a layout per orientation. Supporting Wᵀ would need a second packed copy or a slower kernel, which could cancel the storage saving. So "8-bit wins" understates the gap for deployment.
- **Where.** Ch5 "Memory Accounting", Table 5-7; Summary; Ch2 Quantization.
- **What would satisfy me.** An argument: deployment is out of scope, but bytes moved per token should be stated per arm next to bytes stored. A one-line llama.cpp/PyTorch latency measurement would be a bonus.

## Q078
"You changed the plan several times. Was that managed?"** 
- Where: Ch3 "Project Management and Changes from the Plan" is good; Table 3-2 maps interim FRs to status.
- What satisfies: a simple timeline figure (Aug–Dec 2026: four-arm → reframe → ViT → handover → UHeM → 124M → quant)
  would answer it at a glance and doubles as a poster strip.

## Q079
"You claim W+Wᵀ loses to the unshared model at equal storage 'in language, on p-hop reasoning and in
vision'. But in Table 5-11 the W+Wᵀ model scores 100% at p = 2 where the unshared model with the same storage scores
37%. Isn't p-hop a case where W+Wᵀ wins?"**
- Why it hurts: H-C was "supported for every same-storage shared arm", W+Wᵀ included. The discussion's summary
  sentence is therefore wrong for p-hop, and it is the one positive W+Wᵀ result the students undersell.
- Where: Table 5-11, Exp 10 verdicts; 5.8 "What the Results Say Together" first paragraph; Ch6 point 2.
- Satisfying answer: correct the sentence; say that on a depth-bound task any way of buying depth at fixed storage
  helps, and looping simply buys more of it.
-

## Q080
"You thank the HaLViT authors for their code, and you had A100 hours. Why did you never run HaLViT's own code
with sharing switched on and off under its own recipe, the one experiment that could tell whether your data-reuse
explanation is right?"**
- Why it hurts: the report's central explanation of the gap with HaLViT (recipe, training length or data reuse, not
  domain) is never tested at the one point that matters, HaLViT's own regime. The report says so itself ("which we did
  not reproduce", 5.8) and leaves a TODO where HaLViT's 300- against 600-epoch numbers should go. The 124M pair
  (about 64 node-hours) shows the compute existed; a DeiT-Ti-sized shared/unshared twin at 100–300 epochs is of that
  order.
- Where: 5.3 verdict ("HaLViT's reported gain is attributable to its recipe, scale or augmentation"); 5.8; Ch. 6
  "Our reading of why HaLViT succeeds"; acknowledgements.
- Satisfying answer: a twin run (even one seed, 100 epochs, DeiT recipe) or, at minimum, HaLViT's own reported
  shared-vs-unshared numbers quoted from the paper with table numbers, and an explicit statement that the explanation
  is untested.
-

## Q081
If capacity is the price, what about knowledge capacity? Does a W+Wᵀ model store fewer facts per stored parameter, or is the loss elsewhere?
- **Why it hurts.** Allen-Zhu & Li's knowledge-capacity scaling (about 2 bits per parameter) gives a direct test of
  your "price on capacity" claim: a synthetic biography/fact dataset at fixed storage would show whether W+Wᵀ stores
  facts at the dense rate. Your per-frequency loss probe (rare tokens) points the same way but is not reported for
  A2 at 124M.
- **Where.** Ch 5.1 Exp 4 interpretation; Ch 5.2 capability probes.
- **Satisfying answer.** An argument or citation, or the rare-token loss split for the 124M pair (evaluation-only,
  cheap).

## Q082
The K/V tie mixes heads. Is that HaLViT's convention, and did you consider the alternative?
- **Aloud:** "A per-head K/V transpose is impossible dimensionally ($d_h\times d$ transposes to $d\times d_h$). So your values
  for head $j$ read columns $J$ of $W_{kv}$, which overlap every head's key rows. Is this how HaLViT's code splits heads?
  What would a per-head-aligned variant look like, and would it matter?"
- **Why it hurts:** Ch 4 describes the convention precisely (credit), but the report never shows that it matches the
  reference implementation it claims to transfer. Conventions that look harmless can matter here.
- **Where:** Ch 4 §W+Wᵀ Intra-Layer Sharing, paragraph on head split; Acknowledgements (HaLViT code).
- **Satisfying answer:** A sentence confirming the match with HaLViT's code (or the difference), and the argument for why
  the cross-head tie is or is not a constraint beyond the full-matrix one.

---

## Q083
The 124M run uses a 43× larger batch with the *same* peak LR as the pilot. Its first point is 3,794 steps, 700 of them warmup. Isn't the 30% cost at 16 tpp a recipe artifact, and did you ever control batch size?
- **Why it hurts.** At T=16 the schedule is 18% warmup, about 62% stable and 20% cooldown, over 3.8k steps at a
  524k-token batch, which is likely far above the critical batch size early in training (McCandlish et al.). Your own
  Fig 5-6b says that cost tracks optimizer steps better than tokens. If that is true, batch size is a first-order
  variable for W+Wᵀ that was never varied. The pilot runs the GPT-3 LR (tuned for 0.5M-token batches) at a
  12k-token batch, a very different noise regime, and the summed gradient of the shared tensor has its own noise
  scale.
- **Where.** Table 4-2 (tokens per step), Ch 5.4 "The Three Studies Together", Fig 5-6b, Ch 6 Future Work bullet 1.
- **Satisfying answer.** A measured gradient-noise scale for both arms from stored checkpoints (cheap), or the
  future-work experiment itself: a 124M pair at a smaller batch to ~8B tokens. At minimum, drop the 16- and 32-tpp
  points from any claim about the size of the cost.

## Q084
"A price on capacity": is this a theory or a ratio of three points?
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

## Q085
"Where can I see the code and models?"** 
- Where: repo and Hub names appear in Ch6 and Ch4 but with no URLs; principle 9 requires code to be submitted
  electronically.
- What satisfies: a short "Deliverables" box (repo URL, Hub URLs, HTML page URL, video URL) in Ch1 or an appendix,
  and confirm what is uploaded to Ninova.

## Q086
"What are your design constraints? Those look like project logistics."** 
- Why: "multiple design constraints" (principle 2) is usually read in the MÜDEK/ABET sense: economic,
  environmental, ethical/legal, sustainability, plus technical.
- Where: C1–C8 (03-requirements.md) are hardware, a quality bar, method, scale, scope, data, timeline, cluster limits.
  There is no economic figure (compute cost), no energy figure, no legal/ethical item beyond the ImageNet licence
  note.
- What satisfies: classify C1–C8 in a small table by type and add: **economic** (CPU-hours/node-hours used vs.
  granted, NFR-6 already has the numbers; add an approximate TL/USD equivalent at a cloud A100 rate), **environmental**
  (kWh estimate: GPU-hours × TDP; one line), **legal/ethical** (licences, no personal data, model release terms).

## Q087
Your domain test trained ViTs for 10 epochs to 39% top-1. HaLViT trains 600 epochs to 79%. Doesn't your own training-length result predict that W+Wᵀ fails in an under-trained ViT?
- **Why it hurts.** The report concludes that "the domain does not explain it". But both domains were tested in the
  regime where, by Exps 11–14, capacity binds. So the ViT result cannot separate "domain" from "training length".
  A 12.6M ViT at 100+ epochs is a few GPU-days at most, small next to the 124M run.
- **Where.** Ch 5.3 Exp 9 second pass and verdict; Ch 5.8; Ch 6.
- **Satisfying answer.** Scope the verdict to "at about 10 epochs", or a long-trained V4-A0/V8-A2/V8-A1u4 triple.

## Q088
"Tokens per parameter" counts embeddings, whose share ranges from 67% to 32% across your studies. Is Fig 5-6a comparable?
- **Aloud:** "L4 has 38.58M total parameters and 12.59M non-embedding: embeddings are 67% of it. At 124M they are 32%. Kaplan-style
  scaling counts non-embedding parameters. Your '16 tokens per parameter' at L4 is about 49 per non-embedding parameter,
  and at 124M about 23. And why count the shared arm's tokens per parameter against A0's parameters at all?"
- **Why it hurts:** Fig 5-6a is the figure on which the "plateau at 124M" is read against the small models. With the x-axis
  re-based, the three curves move relative to one another, and the report itself then needs panel (b) as a rescue.
- **Where:** Ch 2 §Compute-Optimal Training; Ch 5 "The Three Studies Together", last paragraph; Fig 5-6.
- **Satisfying answer:** Panel (a) redrawn on non-embedding parameters, and a sentence on which convention the
  pre-registered rule used and why.

## Q089
"The 124M cost starts at 30%, twice the small models, and you explain it away by optimizer steps in a
descriptive, non-pre-registered plot. Then the 'levels off near 15%' headline rests on three points, one seed, and
a recipe you suspect. Why should I believe there is a plateau at all?"**
- Why it hurts: the pre-registered verdict is "shrinks"; "levels off" is a post-hoc reading of the last three
  points (slope −0.47/doubling) with a borrowed noise band. It is used in the summary and conclusions as if it
  were the verdict.
- Where: Exp 14 verdict; Fig 5-6; Summary; Contribution 4; Ch6 point 3.
- Satisfying answer: label "levels off" as descriptive everywhere it appears, give the uncertainty on the
  last-three-point slope, and keep "shrinks" as the result.
-

## Q090
"H-M2 ('the costs add') is 'supported' while the additivity residual is positive in all three seeds. By your own sign rule, isn't that evidence of an interaction?"**
- Why it hurts: the residuals +1.04, +1.51 and +2.42 give a mean of 1.66, SE 0.41, t = 4.1 (computed). The residual is systematically non-zero. The ±2-point band is an equivalence claim checked by asking whether the point estimate falls inside it. A proper equivalence test (TOST) needs the 90% CI inside ±2, and its upper limit is about 2.84 (computed). The same logic gives "A3 roughly additive … no destructive interaction" from one seed with no rule at all.
- Where: Experiment 4 verdicts; Experiment 1 verdict (composability).
- Satisfying answer: reword H-M2 as "approximately additive, with a consistent super-additive residual of about 1.7 points", and withdraw the one-seed composability answer.
-

## Q091
"Why didn't you reproduce HaLViT's own vision result first?"** 
- Why: your advisor co-authored HaLViT; a juror will ask why the starting claim was never reproduced as a baseline
  for the pipeline.
- Where: Ch5 "Relation to HaLViT" (05-results.md l.776–778): "HaLViT's own regime ... is a different point, which we
  did not reproduce", followed by a TODO. Ch5 l.421 "This is not a claim that HaLViT is wrong under its own recipe".
- What satisfies: one paragraph on why (600-epoch ImageNet recipe cost vs. allocation; your ViT study instead held
  recipe fixed to isolate the domain), plus the quoted HaLViT numbers from the paper. Close the TODO.

## Q092
"Why didn't you include a low-rank baseline? Rank-d/2 factorisation of the same matrices halves storage *and* FLOPs."
- **Why it hurts:** From a systems view the obvious same-storage competitor is SVD or a trained low-rank
  factorisation, which also cuts compute and therefore latency. W+Wᵀ saves no compute. The report places W+Wᵀ next
  to tensor decomposition (Ch. 2.1) but tests only looping and quantization.
- **Where:** Ch. 2.1 Tensor Decomposition; Ch. 5.6 (only quantization as "the standard alternative").
- **Satisfying answer:** An argument for leaving it out (scope, time), or an L8 low-rank arm at matched storage from
  the existing harness (about 2 GPU-hours).

---

## Q093
"In the 80k p-hop re-run, looping beats W+Wᵀ by 9.1, 9.2 and 9.1 points. How is a spread of 0.1 points possible?"**
- Why it hurts: with 2,000 test problems, evaluation sampling alone puts roughly 1 point of noise on each paired accuracy difference. Training non-determinism adds more: the report gives 1.2 points between duplicated runs. Three seeds agreeing to 0.1 points is implausible, and at 20k steps the same comparison spread over 16 points. This looks like a bug: the same test stream or checkpoint reused, or a reporting error.
- Where: Experiment 10, paragraph after the verdicts.
- Satisfying answer: per-seed accuracies for all three arms, item-level disagreement counts, and confirmation that the three seeds are distinct runs scored on the stated held-out stream.
-

## Q094
Your tokens-per-parameter counts embeddings. At L4, two thirds of the "parameters" are the embedding table. Are the three studies on Fig 5-6a really aligned?
- **Why it hurts.** L4: 26.0M of 38.6M total parameters are embeddings, while at 124M it is 39.4M of 124.3M.
  Counting total parameters (Chinchilla) against non-embedding (Kaplan) is exactly the known source of the
  Kaplan/Chinchilla discrepancy at small scale (Pearce & Song 2024; Porian et al. 2024). With non-embedding counts,
  L4 1× is about 49 tpp, not 16, and the L4 and 124M curves move apart on the x-axis. Also, the shared model's own
  tpp is 1.52× (124M) to 2× (non-embedding) higher than the label says. That is fair for matched compute but not for
  "tokens per parameter" as a concept.
- **Where.** Ch 2 compute-optimal section; Fig 5-6a and the definition paragraph after Table 5-18; f6 caption text.
- **Satisfying answer.** Add a non-embedding-tpp version of Fig 5-6a (or a second axis), and state why total-tpp is
  the chosen alignment.

## Q095
Your "price on capacity" of 0.24–0.29% per 1% storage removed is just the dense model's own price. Doesn't that mean the second use of W (the Wᵀ path) buys nothing?
- **Why it hurts.** From your own Fig 5-4/Exp 6 numbers: halving the dense model L8→L4 costs about 12.0% perplexity
  (0.24%/%), and L16→L8 about 8.6% (0.17%/%). Halving it with W+Wᵀ costs 14.4% and 12.8%, at *twice the FLOPs* of
  the half-size dense model. So W+Wᵀ halving is worse than not having the parameters at all. Contribution 2 presents
  the rate as a property of the mechanism. A scaling person reads it as "N_eff ≤ N_stored": the transposed reuse
  contributes zero or negative effective capacity. That is a sharper and more quotable result than the current
  framing, and it changes the story told about HaLViT's argument.
- **Where.** Ch 1 contribution 2; Ch 5.1 Exp 4 "What the decomposition suggests"; Table 5-8; Ch 6 point 1.
- **Satisfying answer.** An existing-number argument: put the dense-halving price next to the W+Wᵀ price in Table
  5-4, or express every arm as N_eff interpolated on the dense depth ladder.

## Q096
"Your iso-storage arms (looped and W+Wᵀ) double the depth, so they double latency and roughly double the KV cache. Is '−3.2% perplexity for 2× latency' a win anyone would deploy?"
- **Why it hurts:** "Looping beats W+Wᵀ at fixed storage" is presented as the positive takeaway (Contribution 3,
  Ch. 6 item 2). From a serving view both arms pay 2× FLOPs, and the unshared model with the extra storage is 8–11%
  better at the same compute. Storage is rarely the binding constraint at these sizes.
- **Where:** Table 5-8; Figure 5-4; Ch. 5.2 "What the claim covers" (KV is handled, latency is not).
- **Satisfying answer:** An argument from existing numbers: state the latency cost next to every fixed-storage
  claim, and say in which regime (storage-bound, compute-free) the result applies.

## Q097
Your composability claim rests on one seed of A1 and A3 and an "approximately additive in log-perplexity" statement with no number. Is the sub-question really answered?
- **Why it hurts.** Ch2 names composability as one of three research-gap questions, and Ch1/Ch2 say the project "addresses all three". The evidence is a single seed with no additivity residual shown and no noise band.
- **Where.** Ch5 Exp 1 Verdict; Ch2 "The Research Gap" item 3.
- **What would satisfy me.** Show the numbers (log ppl of A1, A2, A3 against A0, and the residual) and call it suggestive at one seed. Better still, two more seeds of A1 and A3 at L8 (about 2 h each locally).

## Q098
The only comparison W+Wᵀ wins rests on round-to-nearest int4 costing your long-trained unshared 124M model 24%. Is that a property of over-training, or of your recipe? What does GPT-2 124M lose under the same quantizer?
- **Why it hurts.** 24% from g128 RTN int4 at 124M is large. Kumar et al.'s precision-aware scaling predicts growth
  with tpp, but the size depends on outliers, which your recipe choices could create: no residual scaling, LR ending
  at 0.1× peak, weight decay only on 2-D tensors. If GPT-2 124M (trained on 300B+ tokens) loses much less under
  your quantizer, the flip is a recipe artifact.
- **Where.** Ch 5.6 "Quantization at 124M", Table 5-23; Summary; Ch 6 point 4.
- **Satisfying answer.** An existing-pipeline number: RTN int4 of GPT-2 124M on your test windows, and the
  per-matrix max/RMS ratio of A0 at T=16 vs T=640.

## Q099
Your scaling slope has a 95% CI from nine seed pairs at three x-values. Isn't that pseudo-replication? And why fit a linear-in-log model to a quantity that is bounded below by zero, then report an 18B-parameter crossing?
- **Why it hurts.** Seeds at one rung share the rung's systematic error (aspect ratio, depth init). The effective
  sample for the slope is three rung means, with one residual degree of freedom, so the CI [−1.78, −0.79] is
  optimistic. A linear-in-log₂N cost must eventually go negative, so the 18B and 9,900-tpp crossing points are
  artefacts of the functional form. You call them unsound, yet they appear in the report.
- **Where.** Ch 5.1 Exp 3 verdict and caveats, Fig 5-1, Exp 14 verdict ("about 9,900 tokens per parameter").
- **Satisfying answer.** A CI from the three rung means (or a mixed model with a rung effect). Either remove the
  crossing points or show them next to a bounded fit (power law towards an asymptote).

## Q100
Is there any setting where W+Wᵀ is the right tool: training memory, communication, fine-tuning?
- **Why it hurts.** You show that W+Wᵀ loses at inference storage, but it has advantages quantization lacks. AdamW state and gradients for non-embedding weights are halved during training. Federated or distributed updates send half the bytes. A2 checkpoints are smaller to fine-tune. The report evaluates only the one axis where PTQ is strongest. A defence answer of "we didn't think about it" would be weak.
- **Where.** Ch1 Motivation (training and fine-tuning in constrained settings is named as a motivation); Ch5 Memory Accounting; Ch6.
- **What would satisfy me.** A paragraph with the training-memory numbers from Table 4-1: optimizer state per arm in bytes. Then state whether any constrained-training scenario changes the verdict.

## Q101
Expressivity or optimisation? You cannot tell from your design.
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

## Q102
"Your advisor is a co-author of HaLViT. The report never says so. How did you keep the evaluation independent,
and why does the verdict on vision read 'this is not a claim that HaLViT is wrong'?"**
- Why it hurts: a same-faculty jury knows the author list. Silence looks like avoidance, and the careful hedging in
  5.3 and 5.8 ("attributable to its recipe, scale or augmentation") can read as softening for the supervisor.
- Where: references.bib `koyun2024halvit` (Koyun, Töreyin); 5.3 Verdict; Acknowledgements.
- Satisfying answer: a one-line disclosure in Ch1, and pointing to pre-registration as the independence safeguard
  (rules fixed before runs), plus a plain statement of what the result does and does not imply for HaLViT.
-

## Q103
Your stated reason for dropping $1/\sqrt{2L}$ is wrong. Why handicap the baseline?
- **Aloud:** "You say A2 'cannot' take GPT-2's residual scaling because $W_q^\top$ is tied to the queries. But a fixed
  scalar $1/\sqrt{2L}$ on the branch output, $x + c\cdot W_q^\top\hat y$, scales the residual write without touching
  the queries, and at initialisation it is equivalent to the weight scaling. Why was A0 moved away from the GPT-2 recipe
  instead?"
- **Why it hurts:** It changes the baseline's recipe for every pair, and the justification is mathematically false. The
  scaling also interacts with Q7 (gain coupling), so it may matter more for A2 than for A0.
- **Where:** Ch 4 §The Base Model; Ch 5 Exp 3 caveats.
- **Satisfying answer:** Correct the statement; if possible, one L8 pair with a branch multiplier in both arms.

## Q104
"You treat the one W+Wᵀ win, int8-shared over RTN-int4-unshared at 124M, with 'a better int4 quantizer may take
it back', but you do not hedge the losses with 'a learning-rate sweep for A2 may take them back'. Isn't that an
asymmetric standard of doubt?"**
- Why it hurts: the report is careful elsewhere; here the hedging only runs one way. GPTQ would also help the shared
  model's int4 loss (61%), and the report suggests its own cause for A2's fragility (rounding error entering through
  both roles) without testing it.
- Where: 5.6 "Quantization at 124M", Reading; Ch. 6 point 4; Summary last sentences.
- Satisfying answer: symmetric caveats, or one GPTQ run on the 640 pair.
-

## Q105
"Does HaLViT-T²'s block contain unshared components between W and Wᵀ, as PVT-style blocks do (convolutional
patch embedding, depthwise convolution inside the FFN, spatial-reduction attention)? If so, your plain GPT FFN is
not the object HaLViT validated."**
- Why it hurts: HaLViT's headline model is benchmarked against PVTv2-B1, a hierarchical architecture. If its FFN has
  an unshared spatial mixing step between the two uses of W, the 'nonlinearity between W and Wᵀ' is much richer in
  HaLViT than in your models, and that alone could explain the difference. The report never describes HaLViT's
  architecture beyond its equations.
- Where: 2.2; 4.1 vision models ("only the two ends differ"); 5.3.
- Satisfying answer: a short description of HaLViT-T²'s block from the paper, and which parts your ViT omits.
-

## Q106
"Which courses from the curriculum did you use?"** 
- Why: principle 2 ("must incorporate the skills and knowledge acquired in previous courses").
- Where: nowhere in the report.
- What satisfies: three or four lines in Ch1 or Ch3 mapping skills to courses (deep learning / NLP for the models,
  statistics for paired seeds, SE and regression CIs, big data / HPC for the cluster pipeline, software engineering
  for tests and requirements). Use the actual YZV course codes.

## Q107
"Modern decoders use grouped-query attention. With GQA, W_kv is d_kv × d, so V = W_kvᵀ z doesn't even type-check. Isn't your attention scheme structurally incompatible with every model people deploy today?"
- **Why it hurts:** The report lists GQA as "untested" (C5, Ch. 6 future work). It is worse than untested: K = W z
  needs W ∈ R^{d_kv×d}, and then Wᵀz needs z ∈ R^{d_kv}. Under GQA the K/V projections are also already small, so
  little is left to save. For SwiGLU (three FFN matrices), tying up and down projections saves one third of the FFN,
  not half.
- **Where:** Ch. 2.3 sub-question 1, C5, Ch. 6 "Modern decoder components".
- **Satisfying answer:** An argument: say which of the four ties survive under GQA and SwiGLU, and the resulting
  storage saving for, for example, a Llama-3-8B shape (likely well under 50%).

## Q108
The 124M plateau rests on three points, one seed, a learning rate tuned for A0, and a borrowed noise band. Why should I believe "levels off near 15%" rather than "A2's learning rate is wrong at 124M"?
- **Why it hurts.** A2 has a third fewer parameters, tied gradients from two roles, and no residual scaling. Its optimal peak LR may differ. Under WSD the constant-LR phase decides the plateau. The rehearsal already showed the schedule moving the cost by 1.7 points. ε = 0.24 comes from a different size, schedule and corpus build.
- **Where.** Ch5 Exp 14 Verdict; Contribution 4; Ch6 point 3 and Future Work.
- **What would satisfy me.** One extra cooldown branch for A2 from the stored 320 base at 2× and ½× the LR. It costs a few GPU-hours and uses your branch-base design for exactly this. Otherwise soften "levels off" to "slows to 0.47 points per doubling, one seed, one LR".

## Q109
Where are the other structural compression baselines at exactly 50%: low-rank factorisation and 2:4 sparsity?
- **Why it hurts.** You position W+Wᵀ among five compression families, then compare it only with looping and RTN. Low-rank W = UV trained from scratch at the same stored count is the obvious architecture-level competitor. 2:4 semi-structured sparsity removes exactly 50% and has hardware support, which W+Wᵀ lacks. Without these, "W+Wᵀ is not a good way to shrink" is shown against the depth axis only.
- **Where.** Ch2 §2.1 (families) and Table 2-2; Ch1 Contributions ("not a better use … than the unshared model, looping or quantization"); Ch6.
- **What would satisfy me.** One L8 run of a rank-r factorised A0 at 12.59M stored. SparseGPT 2:4 on the stored L16 A0 checkpoints is post-hoc and needs no training. Or an explicit scoping sentence: "we did not compare with low-rank or sparse models".

## Q110
"At twice the learning rate your shared arm improved (29.68 to 29.43) while the unshared arm got worse. Isn't
that evidence that A2's optimum lies above the GPT-3 rate, and that the 124M pair, trained at a constant 6e-4 for
80B tokens with no sweep, under-serves the shared arm?"**
- Why it hurts: the report reads the probe as "the smaller tax comes mostly from A0 getting worse". The same numbers
  say A2 prefers a higher rate. The shared tensor sums gradients of two roles and is decayed once instead of twice,
  so its effective step size and regularisation differ from A0's. The 124M plateau (Figure 5-5: A2's main run
  flattens at constant LR) is exactly where a mis-set rate would show.
- Where: 5.2 Experiment 5; 5.4 Experiment 14 caveats; 5.8 "One recipe"; Ch. 6 future work.
- Satisfying answer: the full probe table with both arms, an honest rewording, and ideally a cooldown branch of A2
  at another peak or decay setting from the stored branch bases (the report says they exist).
-

## Q111
Your size-scaling claim (H-S, −1.28 points per doubling) is contradicted by your largest model. How do you square the summary's "falling only slowly with size" with 124M?
- **Why it hurts.** The ladder holds tokens fixed, so bigger rungs are *less* trained (16 → 12 → 8 tpp). By your own
  Exps 11/12, that should *raise* their cost, yet the cost falls. That part is fine. But at 124M the cost is 30.4%
  at 16 tpp and 18.2% at 64 tpp, far above the ladder's 12–15% at similar tpp. In your step-aligned view (Fig 5-6b)
  it is 15.99% against L16's 15.13% at ~40–50k steps, so it is not lower either. On no alignment does the 124M point
  continue the ladder's downward trend. Yet the Summary and Contribution 1 still lead with "falling with size".
- **Where.** Summary line 2 of the results paragraph; Ch 1 contribution 1; Ch 5.1 Exp 3; Fig 5-1 vs Fig 5-6.
- **Satisfying answer.** Either scope H-S explicitly ("within a depth-only ladder at width 512, one token budget")
  and say that the 124M point does not confirm it, or explain which recipe change (batch, width, context, schedule)
  breaks the comparison, ideally with a 124M-shape run at the ladder's batch.

## Q112
How do you relate to MobileLLM, which reported at the same 125M scale that block-wise weight sharing improves accuracy at fixed storage?
- **Why it hurts.** MobileLLM (Liu et al., ICML 2024) studied exactly sub-billion decoders and immediate block-wise repetition, which is your looping finding. Takase & Kiyono (2021) compared cross-layer sharing patterns in transformers. Neither is cited. A compression reviewer will see a gap in related work at exactly your scale.
- **Where.** Ch2 "Looped Transformers" and Table 2-2; Ch5 Exp 6.
- **What would satisfy me.** Citations and one sentence each. Then position your looping result as a controlled replication, not a discovery, which is what the report already says looping is.

## Q113
Your ViT study runs exactly in the under-trained, capacity-bound regime where your own hypothesis says W+Wᵀ should lose. How can it rule out the domain?
- **Why it hurts.** At 10 passes, 112 px and weak augmentation, every arm is capacity-bound (no arm overfits, best checkpoint at the last step). The data-reuse hypothesis predicts a big W+Wᵀ cost there. So the ViT study confirms the hypothesis's prediction. It does not separate domain from regime. The verdict "the language negatives generalise; HaLViT's gain is attributable to recipe" is circular at this setting. It is also one seed, with the follow-up-seed trigger fired but not run.
- **Where.** Ch5 §5.3 Verdict; Ch1 Contribution 3 ("the language domain does not explain the difference"); Ch5 "Relation to HaLViT".
- **What would satisfy me.** Scope the sentence: "under an under-trained recipe, vision behaves like language". Ideally add one long-schedule ViT pair, or the six follow-up runs the pre-registration asked for.

## Q114
Your size axis is depth, and neither arm uses GPT-2's 1/√(2L) residual scaling. How do you know the cost falls because A2 gets better with depth, and not because A0 is increasingly mis-initialised at L16?
- **Why it hurts.** The ladder moves d/L from 128 to 32 together with N. Without residual scaling, the residual
  stream variance grows with L for A0. If A0's L16 is handicapped, the relative cost shrinks for the wrong reason.
  The decision not to scale was made *because A2 cannot take it* (the Wᵀ_q coupling), so the baseline was degraded
  to match the treatment. That is a fairness question in its own right.
- **Where.** Ch 4.1 base model; Ch 5.1 Exp 3 caveats; Threats to validity "Sizes and shapes".
- **Satisfying answer.** One A0 L16 run with 1/√(2L) on W_O and W_2 (A0 can take it). If it improves materially,
  report the cost against the better baseline.

## Q115
In A2 the shared matrix is grouped along its stored last dimension. For the Wᵀ role, the groups then run along the output dimension. Did you check that this asymmetry doesn't cause the "fragility"?
- **Why it hurts.** A0 gets the standard grouping (along the input) for every matrix. A2 gets it for one role only. In the Wᵀ role each group of 128 mixes weights feeding 128 different output channels. So the "sharing is more fragile" verdict (61% against 24%) may come from the grouping axis, not from sharing.
- **Where.** Ch4 "RTN Quantization"; Ch5 Exp 13 Q2 and Table 5-22; 124M fragility verdicts; Figure 5-8b.
- **What would satisfy me.** Two ablations: quantize A2 with groups along the other axis, and with per-role-optimal 2-D tiles (e.g. 128×1 blocks valid for both orientations, or square 16×8 blocks). Also quantize only the FFN or only the attention matrices of A2. The report already says "which matrices make A2 fragile is not tested". That test costs minutes.

## Q116
"What was each member's contribution?"** 
- Why: individual grading in a two-person project; the jury asks each member separately.
- Where: last paragraph of Ch3 still ends with `[TODO: Alper to confirm or correct this split.]`
  (03-requirements.md l.245). The handover paragraph ("Hazar moved his focus to another project", l.216) invites the
  question "so who did the second half?".
- What satisfies: a contribution table (rows: harness, W+Wᵀ module, pilot studies, L4 replication, p-hop track,
  data-reuse, L16 grid, 124M pipeline + run, zero-shot, quantization, report chapters, poster/video; columns: lead,
  support). Rephrase the handover neutrally ("From 2026-09-27 Alper led planning and the advisor thread; Hazar led
  the 124M pipeline"). Both members should rehearse explaining the other's part at a high level.

## Q117
"Why are experiment numbers out of order?"** 
- Where: Ch5 order is 1, 2, 3, 4, 8, 5, 6, 7, 10, 9, 11, 12, 14, (zero-shot, unnumbered), 13, (124M quant). Text says
  "1 to 15" (05-results.md l.3) and Ch6 "15 experiments", but Ch3/Ch4 cite "Experiment 16". Table 4-2 says
  "Experiment numbers follow RESULTS.md" (an internal file the jury cannot see).
- What satisfies: number experiments E1…E16 in reading order in the report; give the results-log mapping in an
  appendix table.

---

## Q118
One seed at 124M, with a noise band borrowed from a cosine, 12k-batch, 50M-parameter study. Why is that ε valid at 3,794 steps, and why not a second seed of the short points, which are cheap?
- **Why it hurts.** Seed variance depends on steps, batch and schedule. The T=16–64 points cost only 2–8B tokens per
  arm, a small fraction of the run, so a second seed was affordable. The borrowed ε = 0.24 also makes the
  pre-registered "shrinks" threshold (29.94) almost impossible to miss, so the rule had no real power.
- **Where.** Table 3-3 (124M row), Ch 4.5 seeds, Ch 5.4 Exp 14 caveats.
- **Satisfying answer.** An argument for why ε transfers, or a second-seed pair to T=64 (about 8B tokens per arm).

## Q119
Your data-reuse hypothesis ignores the literature on data-constrained scaling. And your conclusions restate a mechanism your discussion says was not observed.
- **Why it hurts.** Muennighoff et al. (2023) give the quantitative form of "repeated data has diminishing value" and
  could have predicted Exp 11 (20.6 epochs on WikiText-103). Section 5.8 says the proposed mechanism ("the unshared
  model cannot use its capacity on repeated data") is *not* what you observe: A0 keeps improving and Exp 12 shows
  the same fall with no repetition. Yet Ch 6 opens its explanation with "Our reading of why HaLViT succeeds … is the
  data-reuse hypothesis". The evidence supports a training-length (or step-count) account, not reuse.
- **Where.** Ch 5.4 intro; Ch 5.8 "Relation to HaLViT"; Ch 6 paragraph after point 4; Future Work "Many-pass
  regimes".
- **Satisfying answer.** Rephrase Ch 6 to the training-length reading, and cite and use data-constrained scaling for
  the many-pass future-work item.

## Q120
"The 124M int4 result is the only comparison W+Wᵀ wins, and it relies on a naive quantizer (RTN) that you
yourselves expect GPTQ or AWQ to fix. Why run the weakest quantizer, and should that cell appear in the summary at
all?"**
- Why it hurts: it is a win against a straw baseline. Calibration-based int4 is standard practice and available
  off the shelf; one GPTQ run on two checkpoints would settle it.
- Where: Table 5-23; Summary last paragraph; Contribution 5; Ch6 point 4.
- Satisfying answer: either the GPTQ/AWQ number, or framing the cell as "RTN-specific, likely to reverse" in the
  summary as well.
-

## Q121
"Which engineering standards apply, and how did you actually use them?"** 
- Why: the guideline makes "Design Constraints and Relevant Engineering Standards" a named subsection; jurors probe
  standards that look name-dropped.
- Where: 03-requirements.md "Relevant Engineering Standards" and 02-background.md "Engineering Standards" (duplicated).
  ITU-T F.748.11 is a *processor benchmark* recommendation; you only borrow its vocabulary (params, bytes, FLOPs).
  ISO/IEC 22989 is used "for terminology". The third item is a checklist, not a standard.
- What satisfies: for each standard, one line of *what clause/concept, applied where, verified how*. Add standards
  that actually shape the work: **ISO/IEC/IEEE 29148** (requirements engineering: your FR/NFR wording and
  traceability), **ISO/IEC 25059:2023** (quality model for AI systems; maps directly onto NFR-1..8),
  **ISO/IEC 23053:2022** (framework for ML-based AI systems: your pipeline stages), **IEEE 754** (fp32/fp16 formats
  behind the byte accounting; note bf16 is a non-IEEE format), and the dataset licences (FineWeb-Edu ODC-By, WikiText
  CC BY-SA, ImageNet terms) as legal constraints. Delete the Ch2 standards section; keep one in Ch3.

## Q122
"Draw the system for us. Where is the architecture?"** 
- Why: a design report without a system diagram is hard to grade as design; at a poster session it is the first
  thing a juror points at.
- Where: Chapters 1–4 contain **zero figures**. All eight figures are result plots in Ch5. The figure set starts at
  `f2-…` (no `f1`). The W+Wᵀ mechanism (Ch2 "Intra-Layer Weight Sharing", Ch4 "W+Wᵀ Intra-Layer Sharing (A2)") is
  explained only in prose and equations.
- What satisfies: three figures. (i) Mechanism: one block with W used as W and Wᵀ in FFN and in attention (keys→values,
  query→output), next to an unshared block. (ii) The arms: A0, A1, A2, A2attn/A2ffn, A3, A1u*k* as stacks of
  coloured blocks showing what is stored versus reused. (iii) Pipeline: config generator → training harness → result
  file + manifest → report generator; local GPUs and UHeM; streaming shard store, prefetcher, Hub sync. These three
  also become the poster's left column.

## Q123
The column-space argument, stated correctly, points the other way. What does it actually prove?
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

## Q124
"Under tensor parallelism, K for head j uses the rows of W_kv's block j, and V for head j uses its columns. How do you shard that?"
- **Why it hurts:** The FFN tie happens to align with Megatron's column-then-row split (the rows of W serve both
  roles), and so does the Q/O tie. The K/V tie mixes every row block into each head's values, so it needs either
  replication or an all-gather per layer. The model might not even be servable with standard TP. Students rarely
  prepare for this one.
- **Where:** Ch. 4.1 W+Wᵀ, the paragraph on per-head alignment ("values and keys are tied across heads").
- **Satisfying answer:** An argument: say so, and note that this makes A2attn costlier to serve than A2ffn
  at scale. That would refine the "recommended configuration is A2attn" of Exp. 4.

## Q125
Per stored parameter, your own numbers say W+Wᵀ gets *less* efficient with scale. Does "the cost shrinks with scale" survive that normalisation?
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

## Q126
"Does pairing by seed actually pair anything? What is the between-arm correlation?"**
- Why it hurts: A0 and A2 have different parameter tensors, so a shared seed gives different initialisations; only the data order is genuinely shared. Same-seed reruns disagree by up to 0.91% in perplexity, which is about the same size as the seed SE of the cost. If the A0–A2 correlation across seeds is near zero, the paired SE is just the unpaired SE, and the seed is not a reproducible unit.
- Where: Section 4.5 ("the cost is a paired measurement"); NFR-1.
- Satisfying answer: report the paired and unpaired SEs side by side for Exp 3, 11 and 12, and compare the run-to-run non-determinism with the seed-to-seed spread.
-

## Q127
"HaLViT spends its saved parameters on a different architecture at matched accuracy. Your iso-storage arms
spend them only on depth. Why not on width, A2 at d ≈ 724 against A0 at 512?"**
- Why it hurts: depth reinvestment doubles the KV cache and is precisely where looping is strongest; width
  reinvestment is the natural HaLViT-style use of the savings and is untested for A2 (Experiment 5 re-shapes only A0).
  The fixed-storage verdict "W+Wᵀ loses" is thus "W+Wᵀ-plus-depth loses".
- Where: 4.1 parameter accounting; 5.2 Experiments 5 and 6; Table 5-8.
- Satisfying answer: one iso-storage width run per rung, or an argument from the width probe of Experiment 5.
-

## Q128
"Tying a matrix to its transpose is old: tied-weight autoencoders, RBMs, and in language models the tied
input/output embedding that your own models use. None of this is cited. On what basis is the research gap
'no published work had tested this'?"**
- Why it hurts: novelty is judged against prior work, and the closest neighbours (Press & Wolf embedding tying,
  tied autoencoders) are absent from a 60-entry bibliography. The hedge "when the project started" also invites
  "and now?".
- Where: 2.3 The Research Gap; 2.2 Intra-Layer Weight Sharing; references.bib.
- Satisfying answer: cite and distinguish them in two sentences; state the date of the last literature search and
  what it found.
-

## Q129
"Your reading rule is 'same sign in every seed and |mean| > 2 SE' with n = 3. What is its false-positive rate?"**
- Why it hurts: with 2 degrees of freedom, |t| > 2 corresponds to a two-sided p ≈ 0.18 (computed); the 95% critical value is 4.30, not 2. "Same sign in all three seeds" alone has a 1-in-8 one-sided chance under the null, and the H-C rule (Table 3-3) uses nothing else. The rule is reported as a guard against noise, but it is a lenient one, and nowhere does the report say how lenient.
- Where: Table 3-3; Section 4.5 "Reading rules"; every verdict in Chapter 5.
- Satisfying answer: the rule's nominal error rate, stated in the report, plus a re-reading of the borderline verdicts with t(2) intervals. Most verdicts survive because the effects are large. The report should say that, not let "2 SE" imply 95%.
-

## Q130
You have every branch base stored. Why not test whether the plateau is a cooldown artifact: longer cooldown, decay to zero instead of 0.1× peak?
- **Why it hurts.** The cooldown is 20% with 1−√ to 6×10⁻⁵, while Hägele et al. find gains from cooling to (near)
  zero and from longer cooldowns at long horizons. A2 benefited more from annealing than A0 in your rehearsal (1.7
  points of cost). The main-run curves (Fig 5-5) show both arms sitting on a constant-LR noise floor for 60B tokens,
  and the gap after cooldown is what you measure. If A2's floor is higher because its shared tensor effectively sees
  a larger update per role, a stronger anneal could shrink the gap. That would be a schedule effect, not capacity.
- **Where.** Ch 4.3 "The 124M Recipe and the WSD Branch Design", Table 4-3, Fig 5-5.
- **Satisfying answer.** One extra cooldown of both arms from the T=640 (or T=160) branch base at 40% length to LR 0,
  at a few percent of the run's cost.

## Q131
"What exactly did each of you build, and what came from the advisor's group? The report thanks Ahmet Nuri
Yılmaz 'for the HaLViT code', and the contribution split is still a TODO."**
- Why it hurts: the jury grades the students. Two students, one of whom "moved his focus to another project" in
  September, and an unresolved author-split TODO in the submitted draft, will draw this question at the poster.
- Where: 03-requirements last paragraph (TODO); 3.5 "Handover"; Acknowledgements.
- Satisfying answer: a short table: component (sharing module, harness, 124M streaming trainer, lm-eval adapter,
  quantizer, ViT pipeline, p-hop generator), who built it, what was reused (HaLViT code, nanoGPT-style base?).
-

## Q132
"At what fraction of storage removed does W+Wᵀ cost 2%? You say 8.4%, but your smallest measured point is
16.7%. Did you try sharing a few layers or a few matrices only?"**
- Why it hurts: the "8.4%" is a linear extrapolation of a rate you yourselves say rises with the amount removed,
  so at small fractions the cost could be lower. The viability bar might be reachable and was never tested.
- Where: Contribution 2; Exp 4 "What the decomposition suggests"; Ch6 point 1.
- Satisfying answer: either a partial-sharing run (e.g. A2attn in half the layers) or labelling 8.4% as an
  extrapolation wherever it appears.
-

## Q133
"Why is the comparison fair? Did you tune the learning rate for the shared model?"** 
- Where: Threats to Validity "One recipe" (05-results.md l.788): no full sweep for A2.
- What satisfies: state the L8 learning-rate probe result in numbers and why a full sweep was out of budget (link to
  NFR-6). Put it in "What would you do differently" too.

## Q134
"'A price on capacity, 0.24–0.29% per 1% removed' is a three-point pattern at one rung. At L4 the pattern is not even monotone. Why is it in the Summary?"**
- Why it hurts: at L4 the per-percent costs are 0.336 (attention), 0.248 (FFN) and 0.307 (both); attention-only is the most expensive per unit. The "8.4% storage for a 2% budget" figure divides 2 by 0.237, assuming a line through the origin below 16.7%, where nothing was measured. The L4 single-sublayer arms are n = 2 and ran on different hardware. Your own cross-hardware tolerance (up to 0.91% in perplexity) is comparable to the 2.6-point effect at that rung.
- Where: Summary; Contribution 2; Experiment 4; Figure 5-2; Section 4.5 TODO.
- Satisfying answer: present the rate as an L8 observation with the L4 counter-pattern beside it, and present 8.4% as a back-of-envelope figure. Ideally, run one arm removing about 8% storage (for example W+Wᵀ in a few layers only) to test the extrapolation directly.
-

## Q135
"Your seeds share their data order across studies. Are your 'three seeds' independent replications, and is the depth-ladder regression's SE right?"**
- Why it hurts: the seed fixes the data-order generator, so seed 1338 sees the same order at L4, L8 and L16. Table 5-3 shows a seed effect: 1338 has the largest cost at every rung. The same holds in Table 5-8 (1338 largest in both W+Wᵀ iso-storage gaps). The OLS slope treats nine points as independent, with only three x-levels, so neither linearity nor independence can be checked. Across the whole report, "in every seed" means the same three data orders over and over.
- Where: Experiment 3, Figure 5-1; Section 4.3 (common recipe); Tables 5-3 and 5-8.
- Satisfying answer: refit with a seed random effect, or fit the slope within each seed, and report both. Say explicitly that seed replication is three draws reused, not independent across studies.
-

## Q136
"You judge a deployment trade-off on perplexity alone. Did you run the zero-shot benchmarks on the quantized models?"
- **Why it hurts:** A 61% perplexity increase and the P2 flip are read only on FineWeb-Edu test perplexity at
  context 1024. Quantization damage is known to be uneven across tasks, and the report itself argues (Ch. 2, Ch.
  5.5) that perplexity hides which abilities are lost. The adapter and checkpoints exist.
- **Where:** Ch. 5.6 vs Ch. 5.5; Ch. 3.4 (primary metric).
- **Satisfying answer:** A new, cheap measurement: lm-eval on the four P2 checkpoints at 640 (A0 int4, A2
  int8). Or an argument for why perplexity is sufficient here.

## Q137
Your own LR probe shows A2 *improves* at 2× the learning rate while A0 degrades. Why is A2's optimum not bracketed, and why was there no LR check at all at 124M?
- **Why it hurts.** Exp 5: A2 goes 29.68 → 29.43 at 2× LR, while A0 is best at 1×. The text says the smaller tax at
  2× "comes mostly from A0 getting worse". That is spin: the fair comparison is each arm at its own best LR, which
  moves the L8 cost from 13.9% to at most 12.9%, and A2's optimum may lie beyond 2×. The WSD rehearsal also shows A2
  is more schedule-sensitive (−4.4% vs −2.9%). Every number at 124M was taken at a recipe tuned for the unshared
  GPT-3 Small, with no A2 probe. A 1-point LR effect does not rescue the 2% bar, but it does move the "plateau at
  15%", which is the headline.
- **Where.** Ch 5.2 Exp 5; Ch 4.3 common recipe ("not swept for any arm"); Threats to validity "One recipe".
- **Satisfying answer.** Report both arms at their best probed LR. A short 124M LR probe for A2 (e.g. 2× peak) from
  the T=16 or T=32 branch base, or a fresh 2–4B-token run, before the defence.

## Q138
"Isn't W+Wᵀ simply dominated on every axis a practitioner pays for? A2 at 640 tokens/param scores like A0 at 64, and A0 at 64 in int8 has the same bytes, the same FLOPs per token, the same KV, and one tenth of the training compute."
- **Why it hurts:** This argument closes the practical question with numbers the report already has, and the
  report never makes it. Instead it spreads the verdict over six partial comparisons. An examiner who makes this
  argument in the room and hears no prepared answer will conclude that the authors did not think in cost terms.
- **Where:** Table 5-19 (A0 at 64 row), Table 5-23, Ch. 5.8 Discussion, Ch. 6.
- **Satisfying answer:** An argument: a short Pareto statement over (weight bytes, inference FLOPs, KV,
  training FLOPs, quality) built from existing numbers, ideally as one table or figure.

## Q139
"What did you design? This reads like a research study."** 
- Why it matters: principle 2 requires the project to be *design-focused*, with multiple design constraints, realistic
  and complex. It is the first gate for every YZV 4902 project.
- Where it bites: Ch3 opens with "The project is a research investigation, not a deployed product" (03-requirements.md
  l.3), and Ch1 says "The scope is research only ... with no deployment work" (01-introduction.md l.25). The report
  states the case against itself before the jury does.
- What satisfies: name two designed artefacts and present each as one. (a) **A design-space exploration of compressed
  decoder architectures under a storage budget**: the design variables (sharing axis, sublayer, loop count, bit
  width), the constraint (stored bytes, compute, a 2% quality bar) and the result, a design recommendation ("for a
  storage budget B, use int8 or looping, not W+Wᵀ; W+Wᵀ+int8 only beats RTN int4 on long-trained models"). Turn that
  into a one-page decision table or flowchart in Ch6. (b) **The experimental system**: a configurable model family,
  a matched training harness, and a cluster pipeline that met hard constraints (48 h jobs, 25 GB quota, exact resume,
  add-only artefact store). Replace the "not a deployed product" sentence with "The designed system is an experimental
  platform plus a design recommendation; its users are practitioners choosing a compression scheme."

## Q140
"Levels off near 15%" is your headline, but it was not pre-registered. Isn't a plateau exactly what a Chinchilla-form L(N, D) predicts for a model with fewer effective parameters?
- **Why it hurts.** With L = E + A/N^α + B/D^β, the data term shrinks for both arms as D grows, and the gap converges
  to a constant A·(N_eff^−α − N^−α). So "the gap stops moving while both arms improve at the same relative rate" is
  the default expectation, not a surprise. The early fall is the data term (A2 is less data-efficient early). The
  pre-registered rule (closes / shrinks / does not shrink) could not detect a plateau. "Levels off" and "−0.47 per
  doubling" were read after the data, from three points of one seed. A rough illustration, using Hoffmann et al.'s
  published A = 406.4 and α = 0.34 (other data and tokenizer, so illustration only): your 0.140-nat gap at 640 tpp
  corresponds to N_eff ≈ 74M. That is *below* A2's 81.9M stored total.
- **Where.** Ch 5.4 Exp 14 verdict ("The cost levels off near 15%"), Table 5-17, Fig 5-5/5-6a, Summary, Ch 6 point 3.
- **Satisfying answer.** Fit L(D) = E_arm + B_arm·D^−β per arm on the six WSD points, or g(T) = g∞ + c·T^−γ, and
  report g∞ (or N_eff/N) with an interval. Label the plateau claim as post-hoc in the text.

## Q141
"From a signal-processing view, Wᵀ F(Wx) is an analysis–nonlinearity–synthesis pair, the structure of a
tied autoencoder or of frame-based shrinkage. Did you look at what the learned W becomes — its singular values,
how close WᵀW is to a scaled identity — rather than only at perplexity?"**
- Why it hurts: the report's only look inside the weights is the "rotation share", whose predictions failed. A
  mechanism thesis with a negative result should be able to say *why* the tie hurts, and the matrices are on disk.
- Where: 2.2 (column-space argument), Exp 7 Table 5-10, 5.3 prediction 3.
- Satisfying answer: either a spectrum/orthogonality comparison of A0's W1, W2 vs A2's W (cheap, evaluation-only),
  or an honest "we did not analyse the learned weights; the mechanism of the cost is open".
-

## Q142
"You count '30 of 30' benchmark cells in favour of the unshared model. The six training lengths are branches
of one run, one seed. How many independent pieces of evidence is that, really?"**
- Why it hurts: the 30 cells are strongly correlated (same two models, adjacent checkpoints); the standard errors
  cover test items, not training randomness. Presented as a tally it overstates the evidence.
- Where: Contribution 6; 5.5 Reading, first bullet.
- Satisfying answer: drop the tally or say "one pair, five benchmarks, consistent across training length"; note
  that a second seed is the evidence that is missing.
-

## Q143
"Your discussion says the data-reuse mechanism 'is not what we observe'. Your conclusion then says 'our reading
of why HaLViT succeeds … is the data-reuse hypothesis'. Which one do you stand behind?"**
- Why it hurts: it is a direct contradiction between 5.8 and 6.1, in the one paragraph where the report explains
  *why*. A jury member who reads both will ask it.
- Where: 05-results 5.8 "Relation to HaLViT and the Data-Reuse Hypothesis" vs 06-conclusions "Answer…", last
  paragraph.
- Satisfying answer: one consistent sentence: training length narrows the gap; the "unused capacity" mechanism is
  not supported; reuse and length are not separated.
-

## Q144
Is the −1.28 points per doubling a size effect or a depth effect? Theory says depth.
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

## Q145
"Who benefits? What is the impact beyond your lab?"** 
- Why: principle 3 (multidisciplinary or significant impact in various fields).
- Where: the motivation paragraph (Ch1 §1.1) names "edge hardware" once; then "no deployment work".
- What satisfies: one paragraph: storage-limited deployment (on-device assistants, low-bandwidth model distribution),
  energy, and the methodological contribution (pre-registered ML experiments on national HPC). Quote the memory
  numbers from Table 5-7 in MB for a phone-class device.

