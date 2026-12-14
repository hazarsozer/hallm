# Jury review r1: scaling and training recipes (Dr. S.)

Reviewer angle: LLM pretraining and scaling laws (compute-optimal and over-training, LR schedules and WSD, batch size
and critical batch size, μP and hyperparameter transfer, small-model pretraining). Read from the report alone
(chapters 00–06, references, figures f2–f9).

Shorthand: *cost* g = relative perplexity gap of A2 over A0 (the report's definition); *tpp* = training tokens per
parameter; *N_eff* = the parameter count of an unshared model that would reach the shared model's loss.

---

## 1. Questions

### Q1. Your flagship 124M run tests the question you abandoned in September. Where is the iso-storage baseline at 124M?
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
- **Severity: 5.**

### Q2. "Levels off near 15%" is your headline, but it was not pre-registered. Isn't a plateau exactly what a Chinchilla-form L(N, D) predicts for a model with fewer effective parameters?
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
- **Severity: 4.**

### Q3. Your "price on capacity" of 0.24–0.29% per 1% storage removed is just the dense model's own price. Doesn't that mean the second use of W (the Wᵀ path) buys nothing?
- **Why it hurts.** From your own Fig 5-4/Exp 6 numbers: halving the dense model L8→L4 costs about 12.0% perplexity
  (0.24%/%), and L16→L8 about 8.6% (0.17%/%). Halving it with W+Wᵀ costs 14.4% and 12.8%, at *twice the FLOPs* of
  the half-size dense model. So W+Wᵀ halving is worse than not having the parameters at all. Contribution 2 presents
  the rate as a property of the mechanism. A scaling person reads it as "N_eff ≤ N_stored": the transposed reuse
  contributes zero or negative effective capacity. That is a sharper and more quotable result than the current
  framing, and it changes the story told about HaLViT's argument.
- **Where.** Ch 1 contribution 2; Ch 5.1 Exp 4 "What the decomposition suggests"; Table 5-8; Ch 6 point 1.
- **Satisfying answer.** An existing-number argument: put the dense-halving price next to the W+Wᵀ price in Table
  5-4, or express every arm as N_eff interpolated on the dense depth ladder.
- **Severity: 4.**

### Q4. Your size-scaling claim (H-S, −1.28 points per doubling) is contradicted by your largest model. How do you square the summary's "falling only slowly with size" with 124M?
- **Why it hurts.** The ladder holds tokens fixed, so bigger rungs are *less* trained (16 → 12 → 8 tpp). By your own
  Exps 11/12, that should *raise* their cost, yet the cost falls. That part is fine. But at 124M the cost is 30.4%
  at 16 tpp and 18.2% at 64 tpp, far above the ladder's 12–15% at similar tpp. In your step-aligned view (Fig 5-6b)
  it is 15.99% against L16's 15.13% at ~40–50k steps, so it is not lower either. On no alignment does the 124M point
  continue the ladder's downward trend. Yet the Summary and Contribution 1 still lead with "falling with size".
- **Where.** Summary line 2 of the results paragraph; Ch 1 contribution 1; Ch 5.1 Exp 3; Fig 5-1 vs Fig 5-6.
- **Satisfying answer.** Either scope H-S explicitly ("within a depth-only ladder at width 512, one token budget")
  and say that the 124M point does not confirm it, or explain which recipe change (batch, width, context, schedule)
  breaks the comparison, ideally with a 124M-shape run at the ladder's batch.
- **Severity: 4.**

### Q5. Your own LR probe shows A2 *improves* at 2× the learning rate while A0 degrades. Why is A2's optimum not bracketed, and why was there no LR check at all at 124M?
- **Why it hurts.** Exp 5: A2 goes 29.68 → 29.43 at 2× LR, while A0 is best at 1×. The text says the smaller tax at
  2× "comes mostly from A0 getting worse". That is spin: the fair comparison is each arm at its own best LR, which
  moves the L8 cost from 13.9% to at most 12.9%, and A2's optimum may lie beyond 2×. The WSD rehearsal also shows A2
  is more schedule-sensitive (−4.4% vs −2.9%). Every number at 124M was taken at a recipe tuned for the unshared
  GPT-3 Small, with no A2 probe. A 1-point LR effect does not rescue the 2% bar, but it does move the "plateau at
  15%", which is the headline.
- **Where.** Ch 5.2 Exp 5; Ch 4.3 common recipe ("not swept for any arm"); Threats to validity "One recipe".
- **Satisfying answer.** Report both arms at their best probed LR. A short 124M LR probe for A2 (e.g. 2× peak) from
  the T=16 or T=32 branch base, or a fresh 2–4B-token run, before the defence.
- **Severity: 4.**

### Q6. Tying W and Wᵀ forces one matrix to serve as an up-projection (fan-in d) and a down-projection (fan-in 4d). Under μP these want different init scales and LR multipliers. Did you think about the parameterisation, and how does the mismatch change with width?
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
- **Severity: 3.**

### Q7. The 124M run uses a 43× larger batch with the *same* peak LR as the pilot. Its first point is 3,794 steps, 700 of them warmup. Isn't the 30% cost at 16 tpp a recipe artifact, and did you ever control batch size?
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
- **Severity: 4.**

### Q8. You have every branch base stored. Why not test whether the plateau is a cooldown artifact: longer cooldown, decay to zero instead of 0.1× peak?
- **Why it hurts.** The cooldown is 20% with 1−√ to 6×10⁻⁵, while Hägele et al. find gains from cooling to (near)
  zero and from longer cooldowns at long horizons. A2 benefited more from annealing than A0 in your rehearsal (1.7
  points of cost). The main-run curves (Fig 5-5) show both arms sitting on a constant-LR noise floor for 60B tokens,
  and the gap after cooldown is what you measure. If A2's floor is higher because its shared tensor effectively sees
  a larger update per role, a stronger anneal could shrink the gap. That would be a schedule effect, not capacity.
- **Where.** Ch 4.3 "The 124M Recipe and the WSD Branch Design", Table 4-3, Fig 5-5.
- **Satisfying answer.** One extra cooldown of both arms from the T=640 (or T=160) branch base at 40% length to LR 0,
  at a few percent of the run's cost.
- **Severity: 3.**

### Q9. Your tokens-per-parameter counts embeddings. At L4, two thirds of the "parameters" are the embedding table. Are the three studies on Fig 5-6a really aligned?
- **Why it hurts.** L4: 26.0M of 38.6M total parameters are embeddings, while at 124M it is 39.4M of 124.3M.
  Counting total parameters (Chinchilla) against non-embedding (Kaplan) is exactly the known source of the
  Kaplan/Chinchilla discrepancy at small scale (Pearce & Song 2024; Porian et al. 2024). With non-embedding counts,
  L4 1× is about 49 tpp, not 16, and the L4 and 124M curves move apart on the x-axis. Also, the shared model's own
  tpp is 1.52× (124M) to 2× (non-embedding) higher than the label says. That is fair for matched compute but not for
  "tokens per parameter" as a concept.
- **Where.** Ch 2 compute-optimal section; Fig 5-6a and the definition paragraph after Table 5-18; f6 caption text.
- **Satisfying answer.** Add a non-embedding-tpp version of Fig 5-6a (or a second axis), and state why total-tpp is
  the chosen alignment.
- **Severity: 3.**

### Q10. Your scaling slope has a 95% CI from nine seed pairs at three x-values. Isn't that pseudo-replication? And why fit a linear-in-log model to a quantity that is bounded below by zero, then report an 18B-parameter crossing?
- **Why it hurts.** Seeds at one rung share the rung's systematic error (aspect ratio, depth init). The effective
  sample for the slope is three rung means, with one residual degree of freedom, so the CI [−1.78, −0.79] is
  optimistic. A linear-in-log₂N cost must eventually go negative, so the 18B and 9,900-tpp crossing points are
  artefacts of the functional form. You call them unsound, yet they appear in the report.
- **Where.** Ch 5.1 Exp 3 verdict and caveats, Fig 5-1, Exp 14 verdict ("about 9,900 tokens per parameter").
- **Satisfying answer.** A CI from the three rung means (or a mixed model with a rung effect). Either remove the
  crossing points or show them next to a bounded fit (power law towards an asymptote).
- **Severity: 3.**

### Q11. Your size axis is depth, and neither arm uses GPT-2's 1/√(2L) residual scaling. How do you know the cost falls because A2 gets better with depth, and not because A0 is increasingly mis-initialised at L16?
- **Why it hurts.** The ladder moves d/L from 128 to 32 together with N. Without residual scaling, the residual
  stream variance grows with L for A0. If A0's L16 is handicapped, the relative cost shrinks for the wrong reason.
  The decision not to scale was made *because A2 cannot take it* (the Wᵀ_q coupling), so the baseline was degraded
  to match the treatment. That is a fairness question in its own right.
- **Where.** Ch 4.1 base model; Ch 5.1 Exp 3 caveats; Threats to validity "Sizes and shapes".
- **Satisfying answer.** One A0 L16 run with 1/√(2L) on W_O and W_2 (A0 can take it). If it improves materially,
  report the cost against the better baseline.
- **Severity: 3.**

### Q12. One seed at 124M, with a noise band borrowed from a cosine, 12k-batch, 50M-parameter study. Why is that ε valid at 3,794 steps, and why not a second seed of the short points, which are cheap?
- **Why it hurts.** Seed variance depends on steps, batch and schedule. The T=16–64 points cost only 2–8B tokens per
  arm, a small fraction of the run, so a second seed was affordable. The borrowed ε = 0.24 also makes the
  pre-registered "shrinks" threshold (29.94) almost impossible to miss, so the rule had no real power.
- **Where.** Table 3-3 (124M row), Ch 4.5 seeds, Ch 5.4 Exp 14 caveats.
- **Satisfying answer.** An argument for why ε transfers, or a second-seed pair to T=64 (about 8B tokens per arm).
- **Severity: 3.**

### Q13. Your data-reuse hypothesis ignores the literature on data-constrained scaling. And your conclusions restate a mechanism your discussion says was not observed.
- **Why it hurts.** Muennighoff et al. (2023) give the quantitative form of "repeated data has diminishing value" and
  could have predicted Exp 11 (20.6 epochs on WikiText-103). Section 5.8 says the proposed mechanism ("the unshared
  model cannot use its capacity on repeated data") is *not* what you observe: A0 keeps improving and Exp 12 shows
  the same fall with no repetition. Yet Ch 6 opens its explanation with "Our reading of why HaLViT succeeds … is the
  data-reuse hypothesis". The evidence supports a training-length (or step-count) account, not reuse.
- **Where.** Ch 5.4 intro; Ch 5.8 "Relation to HaLViT"; Ch 6 paragraph after point 4; Future Work "Many-pass
  regimes".
- **Satisfying answer.** Rephrase Ch 6 to the training-length reading, and cite and use data-constrained scaling for
  the many-pass future-work item.
- **Severity: 3.**

### Q14. Your domain test trained ViTs for 10 epochs to 39% top-1. HaLViT trains 600 epochs to 79%. Doesn't your own training-length result predict that W+Wᵀ fails in an under-trained ViT?
- **Why it hurts.** The report concludes that "the domain does not explain it". But both domains were tested in the
  regime where, by Exps 11–14, capacity binds. So the ViT result cannot separate "domain" from "training length".
  A 12.6M ViT at 100+ epochs is a few GPU-days at most, small next to the 124M run.
- **Where.** Ch 5.3 Exp 9 second pass and verdict; Ch 5.8; Ch 6.
- **Satisfying answer.** Scope the verdict to "at about 10 epochs", or a long-trained V4-A0/V8-A2/V8-A1u4 triple.
- **Severity: 3.**

### Q15. The only comparison W+Wᵀ wins rests on round-to-nearest int4 costing your long-trained unshared 124M model 24%. Is that a property of over-training, or of your recipe? What does GPT-2 124M lose under the same quantizer?
- **Why it hurts.** 24% from g128 RTN int4 at 124M is large. Kumar et al.'s precision-aware scaling predicts growth
  with tpp, but the size depends on outliers, which your recipe choices could create: no residual scaling, LR ending
  at 0.1× peak, weight decay only on 2-D tensors. If GPT-2 124M (trained on 300B+ tokens) loses much less under
  your quantizer, the flip is a recipe artifact.
- **Where.** Ch 5.6 "Quantization at 124M", Table 5-23; Summary; Ch 6 point 4.
- **Satisfying answer.** An existing-pipeline number: RTN int4 of GPT-2 124M on your test windows, and the
  per-matrix max/RMS ratio of A0 at T=16 vs T=640.
- **Severity: 3.**

### Q16. If capacity is the price, what about knowledge capacity? Does a W+Wᵀ model store fewer facts per stored parameter, or is the loss elsewhere?
- **Why it hurts.** Allen-Zhu & Li's knowledge-capacity scaling (about 2 bits per parameter) gives a direct test of
  your "price on capacity" claim: a synthetic biography/fact dataset at fixed storage would show whether W+Wᵀ stores
  facts at the dense rate. Your per-frequency loss probe (rare tokens) points the same way but is not reported for
  A2 at 124M.
- **Where.** Ch 5.1 Exp 4 interpretation; Ch 5.2 capability probes.
- **Satisfying answer.** An argument or citation, or the rare-token loss split for the 124M pair (evaluation-only,
  cheap).
- **Severity: 2.**

### Q17. Why GPT-2/GPT-3-Small hyperparameters in 2026 rather than a modern small-model recipe? Would SwiGLU, where W+Wᵀ must tie three matrices, change the answer?
- **Why it hurts.** SmolLM2 and Pythia-class recipes (RoPE, SwiGLU, higher LR, no learned positions) are the
  practical baseline that the "regime in which small models are trained in practice" sentence invokes. Gated FFNs
  are where most parameters live in current models, and W+Wᵀ has no obvious form there.
- **Where.** Ch 3 C5; Ch 6 Limits and Future Work.
- **Satisfying answer.** An argument for why the GPT-2 recipe is the conservative choice (HaLViT compatibility) and a
  sketch of the SwiGLU form.
- **Severity: 2.**

### Q18. "The shared model needs about ten times the training tokens". Ten from what, and with what uncertainty?
- **Why it hurts.** By log-interpolation of test perplexity, A2 at 640 tpp equals A0 at about 89 tpp, a factor of
  about 7. The "×10" comes from matching single-seed benchmark points to the nearest measured A0 length (64). It is a
  memorable claim for the poster, so it will be asked.
- **Where.** Ch 1 contribution 6; Ch 5.5 reading; Ch 6 point 3.
- **Satisfying answer.** State the interpolated factor from perplexity (about 7×) with the benchmark factor as
  consistent, and drop "every benchmark" unless it holds by interpolation too.
- **Severity: 2.**

---

## 2. Weak spots in the report

1. **Inconsistent count of withdrawn claims.** Ch 1 says "Two claims … were later withdrawn", Section 5.7 lists six,
   and Ch 6 says "six retracted claims". *Fix:* state one number everywhere and separate claim withdrawals from
   corrections (val/test label, pass count).
2. **Unresolved TODOs in the text.** End of Ch 3 (author split), Ch 4 protocol (L4 decomposition hardware), and Ch 5.8
   (HaLViT 300 vs 600 epochs). *Fix:* resolve or delete before submission. A jury reads TODOs as unfinished work.
3. **Experiment numbering.** The text says experiments 1–15, but sections run 1, 2, 3, 4, 8, 5, 6, 7, 10, 9, 11, 12,
   14, 13. "Experiment 16" (124M quantization) appears in Ch 3/4 but not as a heading in Ch 5, and Exp 15 is never
   named. *Fix:* renumber in reading order with a mapping table to the results log, or number every Ch 5 heading.
4. **The Summary and Contributions overstate generality.** "0.24–0.29% per 1%" is the L8 range only (L4 spans
   0.248–0.336, and Ch 5 itself says "the rate is rung-specific"). "Falling only slowly with size" ignores the 124M
   point (Q4). *Fix:* quote both rungs' ranges and scope the size claim to the width-512 depth ladder.
5. **The LR-probe paragraph in Exp 5 is framed against the shared arm.** It says the smaller tax at 2× "comes mostly
   from A0 getting worse", but A2 improved. *Fix:* report each arm at its best probed LR and say A2's optimum was
   not bracketed.
6. **Post-hoc headline presented like a verdict.** "The cost levels off near 15%" is in bold next to the
   pre-registered verdict "shrinks". *Fix:* mark it explicitly as a post-hoc reading. Give a fitted asymptote with
   uncertainty, or say that one seed and three points cannot separate a plateau from slow decay.
7. **Extrapolations that the report itself calls unsound.** The 18B-parameter and 9,900-tpp crossing points.
   *Fix:* move them to a footnote ("required by the rule") or drop them. They will be quoted out of context on the
   poster.
8. **The tpp axis in Fig 5-6a is embedding-dominated at small scale** (Q9). *Fix:* add a non-embedding variant. Also
   state in the caption that 5-6b mixes five changed variables (size, context, batch, LR regime, schedule), as the
   text already does.
9. **Ch 6 restates the data-reuse mechanism that Ch 5.8 says was not observed** (Q13). *Fix:* make Ch 6 say
   "training length", and keep reuse as an untested alternative.
10. **Reading rules without a minimum effect size.** Exp 13 calls sharing "more fragile" at int8 for F = +0.025
    points. *Fix:* add a practical-significance floor, or say these are statistically detectable but negligible
    (the text half does this; the verdict table should too).
11. **Related work is thin exactly where this jury looks.** Missing: critical batch size (McCandlish et al. 2018),
    μP/μTransfer (Yang et al. 2022), data-constrained scaling (Muennighoff et al. 2023), MobileLLM (Liu et al. 2024:
    block-wise weight sharing in deep-thin 125M/350M models, direct prior work on looping at your exact scale), Pythia
    (Biderman et al. 2023) for checkpointed training-length studies, and the Kaplan/Chinchilla parameter-counting
    papers (Pearce & Song 2024; Porian et al. 2024). *Fix:* add to Ch 2 and use MobileLLM in the looping discussion.
12. **The compute reporting for the 124M run is an estimate plus a lagging account balance.** *Fix:* give measured
    GPU-hours per arm (wall clock × 2 GPUs from the job chain timestamps) and the FLOPs (about 6·N·D per arm). Cut
    the account-balance sentence.

---

## 3. What I found convincing

- The paired design (same initialisation stream and data order within a pair) and the consistent direction across
  WikiText-103, FineWeb-Edu, ViTs and p-hop make the *sign* of every main result very hard to doubt.
- Pre-registration done properly: failed predictions are scored, bad rules are replaced in writing, and withdrawn
  claims are kept visible.
- Running the WSD-vs-cosine rehearsal *before* the 124M run, finding that it failed its rule, and carrying the 1.7-point
  offset into every cross-study comparison is exactly right.
- The 124M infrastructure (exact resume, branchable WSD, checkpoint reproduction before every evaluation-only study,
  adapter validated against lm-eval's backend) is well above undergraduate standard. It also makes the cheap follow-ups
  above (cooldown, LR, rare-token probes) possible from stored branch bases.

## 4. Verdict

This is a careful, honest and unusually well-engineered negative result. I believe its sign: W+Wᵀ does not beat the
unshared model, looping or 8-bit quantization at the scales tested. My reservations are about magnitude and framing,
not direction. The flagship 124M run measures A2 against A0 rather than against an iso-storage model, which is the
question the project itself chose in September. The "levels off near 15%" headline is post-hoc and one-seed, and it
is what a standard L(N, D) fit predicts anyway. Every 124M number sits on an unshared-tuned GPT-3 Small recipe, while
the report's own evidence (A2 better at 2× LR, A2 more sensitive to annealing, cost tracking optimizer steps) says
that the shared arm's recipe is not neutral. The most useful reframing is in effective parameters: by the authors' own
numbers, halving with W+Wᵀ costs at least as much as halving the dense model, so the Wᵀ reuse buys nothing. That is a
crisper and more defensible contribution than "a price on capacity". If the authors can answer Q1–Q5 with existing
numbers, and run even one cheap check (an iso-storage 124M-shape run at a few billion tokens, or an A2 LR or cooldown
branch from a stored base), I would grade this at the top of the range for a Design II project. If not, it is still
a strong pass, with the scaling claims (H-S and the plateau) scoped down.
