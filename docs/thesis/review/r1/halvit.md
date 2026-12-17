# Jury review r1: Dr. V. (ViT researcher, close to the HaLViT authors)

Read from the report alone: chapters 00–06, references.bib, figures f2–f9. Section numbers below follow the
chapter order (5.1 transfer, 5.2 fixed storage, 5.3 domain, 5.4 training length, 5.5 zero-shot, 5.6 quantization,
5.7 withdrawn claims, 5.8 discussion).

## 1. Questions

**Q1. "You thank the HaLViT authors for their code, and you had A100 hours. Why did you never run HaLViT's own code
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
- Severity: 5

**Q2. "Your ViTs reach 39–41% top-1 after 10 epochs at 112 px with crop and flip only. You show yourselves that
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
- Severity: 5

**Q3. "HaLViT's own ablation says cross-layer stacking (HaLViT\*) drops top-1 to 67.6% and that the intra-layer
mechanism is the source of its efficiency. Your vision study says looping beats W+Wᵀ by 10 points. How do you
reconcile your result with the paper you are testing?"**
- Why it hurts: Chapter 2 quotes the HaLViT\* ablation as evidence that intra-layer sharing is what works in vision;
  Chapter 5 reports the opposite ordering in vision and never returns to the contradiction. Either the HaLViT\* arm
  is a different object (all-layer sharing combined with W+Wᵀ, closer to your A3 than to A1u4) or your recipe
  reverses the ordering; the report says neither.
- Where: 2.2 (HaLViT paragraph); 5.3 Table 5-13; 5.8.
- Satisfying answer: a paragraph mapping HaLViT\* onto your arms (k = 1 vs k = L/2, combined with W+Wᵀ or not) and
  stating which of your results is directly comparable to it.
- Severity: 4

**Q4. "How exactly does your attention pairing match HaLViT's? You tie keys to values (K = W_kv z, V = W_kvᵀ z) and
queries to the output projection, with values tied across heads. Did you check this against the HaLViT code, head
split included?"**
- Why it hurts: faithfulness of the implementation is the first thing a HaLViT author will ask. The report states the
  head alignment (keys use row block j, values use column block j, so each head's values read every head's key
  directions) as a consequence of "the split happens after the projections", not as HaLViT's choice. If HaLViT
  splits differently, or pairs differently, the attention result is about your variant, not HaLViT's.
- Where: 4.1 "W+Wᵀ Intra-Layer Sharing (A2)"; FR-1 in Ch. 3.
- Satisfying answer: a sentence citing the HaLViT code or paper equation for the pairing and head split, plus a unit
  test or equivalence check against their module.
- Severity: 4

**Q5. "Did you consider the other pairing, V with O and Q with K? With V = W z and O = Wᵀ, the OV circuit is WᵀW,
positive semi-definite, which is exactly what a copying head wants. Your pairing couples the OV circuit to the QK
circuit instead."**
- Why it hurts: in your pairing QK = W_qᵀW_kv and OV = W_qᵀW_kvᵀ share both factors, so what a head attends to and
  what it writes are entangled; in language, induction and copy heads are central, and your copy-gain probe shows "no
  signal" rather than a positive result. A cheap alternative pairing could plausibly change the attention cost, which
  is already the cheapest per % (0.237 at L8).
- Where: 4.1 A2; Table 5-4; 5.2 capability probes.
- Satisfying answer: an argument why KV/QO is the only pairing consistent with HaLViT, or a one-seed L8 run of the
  VO/QK pairing.
- Severity: 3

**Q6. "Your own Table 5-10 says the rotation share of a W+Wᵀ FFN is exactly zero: Wᵀ GELU(Wz) has a symmetric
Jacobian, it is the gradient of a scalar function. Isn't that a hole in the column-space argument you set out to
test, and why didn't you try the zero-parameter fix, Wᵀ P GELU(Wz) with a fixed permutation P?"**
- Why it hurts: this is the most interesting mechanistic finding in the report and it is buried as "descriptive".
  "F(Wx) leaves the column space" is true but does not make WᵀF(W·) a general second transformation; it is confined
  to conservative fields. A fixed permutation (or sign pattern with mixing) between W and Wᵀ breaks the symmetry at
  zero stored cost. The transposed-loop variants do not test this; they change the loop, not the FFN.
- Where: 5.2 Experiment 7, Table 5-10 prediction 4; 1.2 and 2.2 (column-space argument).
- Satisfying answer: either an experiment (one L8 seed of the permuted FFN) or a clear statement that the
  column-space argument does not imply full expressiveness, and what HaLViT's argument does and does not claim.
- Severity: 4

**Q7. "Your 'price on capacity' is 0.24–0.29% perplexity per 1% storage. What is the same price for simply deleting
layers? From your own numbers, L4-A0 is about 12% worse than L8-A0, i.e. about 0.24 per %, with half the compute.
Doesn't that say the second use of W buys nothing, and why isn't that comparison in the report?"**
- Why it hurts: if full W+Wᵀ at L8 (+14.4%, 0.288 per %) is no better, at twice the compute, than an unshared model
  with half the layers, the method's core claim (two distinct transformations from one matrix) carries zero value in
  your setting. The report states the iso-storage loss (+2.16%) but never frames it as this baseline price, which is
  both the strongest argument against the method and the one a defender must see stated carefully.
- Where: 5.1 Experiment 4 "What the decomposition suggests", Figure 5-2; Table 5-8; Figure 5-4.
- Satisfying answer: the baseline price for depth and width removal, computed from existing runs, placed in Table 5-4
  or Figure 5-2.
- Severity: 4

**Q8. "At twice the learning rate your shared arm improved (29.68 to 29.43) while the unshared arm got worse. Isn't
that evidence that A2's optimum lies above the GPT-3 rate, and that the 124M pair, trained at a constant 6e-4 for
80B tokens with no sweep, under-serves the shared arm?"**
- Why it hurts: the report reads the probe as "the smaller tax comes mostly from A0 getting worse". The same numbers
  say A2 prefers a higher rate. The shared tensor sums gradients of two roles and is decayed once instead of twice,
  so its effective step size and regularisation differ from A0's. The 124M plateau (Figure 5-5: A2's main run
  flattens at constant LR) is exactly where a mis-set rate would show.
- Where: 5.2 Experiment 5; 5.4 Experiment 14 caveats; 5.8 "One recipe"; Ch. 6 future work.
- Satisfying answer: the full probe table with both arms, an honest rewording, and ideally a cooldown branch of A2
  at another peak or decay setting from the stored branch bases (the report says they exist).
- Severity: 4

**Q9. "You dropped biases, dropout, and GPT-2's 1/√(2L) residual scaling for both arms, the last because A2 cannot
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
- Severity: 3

**Q10. "Your best W+Wᵀ variant, attention-only sharing at L10, ties the unshared L8 at equal storage (+0.16%, sign
split across seeds), and Experiment 4 recommends A2attn. Why did the 124M pair use full sharing, and why does the
conclusion say 'at least 12% at every size'?"**
- Why it hurts: the headline is built on the most aggressive variant. The partial variant is within the 2% bar at
  iso-storage, which changes "it does not pay" to "full sharing does not pay; attention-only roughly breaks even".
  The conclusion's "at least 12%" sentence is only true of full A2.
- Where: Table 5-8 (`L10-A2attn`); 5.1 Experiment 4 verdict; Ch. 6 first paragraph; Summary.
- Satisfying answer: scope the headline to full A2 and give the partial-sharing result its own line in the
  conclusions; argue why full A2 was the right arm at 124M.
- Severity: 4

**Q11. "HaLViT spends its saved parameters on a different architecture at matched accuracy. Your iso-storage arms
spend them only on depth. Why not on width, A2 at d ≈ 724 against A0 at 512?"**
- Why it hurts: depth reinvestment doubles the KV cache and is precisely where looping is strongest; width
  reinvestment is the natural HaLViT-style use of the savings and is untested for A2 (Experiment 5 re-shapes only A0).
  The fixed-storage verdict "W+Wᵀ loses" is thus "W+Wᵀ-plus-depth loses".
- Where: 4.1 parameter accounting; 5.2 Experiments 5 and 6; Table 5-8.
- Satisfying answer: one iso-storage width run per rung, or an argument from the width probe of Experiment 5.
- Severity: 3

**Q12. "Where does 'about one point of top-1 at 2× compression' for HaLViT come from? Is that a controlled
shared-versus-unshared twin in the HaLViT paper, or a comparison of HaLViT-T² with PVTv2-B1, a different
architecture?"**
- Why it hurts: the whole project is framed as explaining a small HaLViT cost against a large language cost. If the
  HaLViT number is a cross-architecture iso-accuracy comparison, the right language analogue is the iso-storage
  comparison, where your gap is 2–4%, not 12–15%. The report compares its same-shape cost to HaLViT's iso-storage
  claim in several places (5.3 opening: "HaLViT reports a small cost … our language models pay 12–15%").
- Where: 2.2 HaLViT paragraph; 5.3 opening; 5.8; Ch. 1 Summary.
- Satisfying answer: the exact HaLViT table and comparison type, and the language number of the same type next to it.
- Severity: 4

**Q13. "Does HaLViT-T²'s block contain unshared components between W and Wᵀ, as PVT-style blocks do (convolutional
patch embedding, depthwise convolution inside the FFN, spatial-reduction attention)? If so, your plain GPT FFN is
not the object HaLViT validated."**
- Why it hurts: HaLViT's headline model is benchmarked against PVTv2-B1, a hierarchical architecture. If its FFN has
  an unshared spatial mixing step between the two uses of W, the 'nonlinearity between W and Wᵀ' is much richer in
  HaLViT than in your models, and that alone could explain the difference. The report never describes HaLViT's
  architecture beyond its equations.
- Where: 2.2; 4.1 vision models ("only the two ends differ"); 5.3.
- Satisfying answer: a short description of HaLViT-T²'s block from the paper, and which parts your ViT omits.
- Severity: 4

**Q14. "Your one W+Wᵀ setting with no measurable cost was the 101-pass ImageNet-100 run, and you discarded it because
the depth gate failed. Isn't 'all eight-layer arms within 0.4 points while the unshared models overfit' precisely
the data-reuse hypothesis at work, and why did you not build a language study where the unshared model overfits?"**
- Why it hurts: in language you never reach the regime in which HaLViT lives. At 20 passes on WikiText-103 with
  dropout 0, A0 still improves; the hypothesis, as stated in 5.4, is about the unshared model being unable to use
  its capacity, which you never produced. The "many-pass regimes" item is left to future work, yet it is the test of
  the project's own explanation.
- Where: 5.3 first pass; 5.4 Experiment 11; 5.8; Ch. 6 future work.
- Satisfying answer: an L8 pair on a 10–20M-token subset of WikiText-103 trained until A0 overfits, or a citation
  to data-constrained scaling work and an argument for why 20 passes suffices.
- Severity: 4

**Q15. "Section 5.8 says the data-reuse mechanism 'is not what we observe'. Chapter 6 says the data-reuse hypothesis
is 'our reading of why HaLViT succeeds'. Which is it?"**
- Why it hurts: the two chapters contradict each other on the project's explanation of HaLViT. An examiner will
  ask the authors to state their position in one sentence.
- Where: 5.8 "Relation to HaLViT"; Ch. 6 "Answer to the Research Question", last paragraph.
- Satisfying answer: one consistent position: training length narrows the gap; the reuse mechanism is unsupported;
  HaLViT's regime untested.
- Severity: 3

**Q16. "You treat the one W+Wᵀ win, int8-shared over RTN-int4-unshared at 124M, with 'a better int4 quantizer may take
it back', but you do not hedge the losses with 'a learning-rate sweep for A2 may take them back'. Isn't that an
asymmetric standard of doubt?"**
- Why it hurts: the report is careful elsewhere; here the hedging only runs one way. GPTQ would also help the shared
  model's int4 loss (61%), and the report suggests its own cause for A2's fragility (rounding error entering through
  both roles) without testing it.
- Where: 5.6 "Quantization at 124M", Reading; Ch. 6 point 4; Summary last sentences.
- Satisfying answer: symmetric caveats, or one GPTQ run on the 640 pair.
- Severity: 2

**Q17. "A1 and A3, the only arms that test composability of the two axes, ran one seed at one size, and composability
was only tested at k = 1. What about W+Wᵀ inside a looped model with k = L/2?"**
- Why it hurts: the report claims to answer the composability sub-question ("the two axes do not interact
  destructively") from one seed of A3 at L8. Looping plus W+Wᵀ is the natural combination given your own fixed-storage
  result, and it is the one where W+Wᵀ could add value instead of competing.
- Where: 5.1 Experiment 1 verdict; 2.3 sub-question 3; Table 2-2 "both axes studied? yes".
- Satisfying answer: soften the composability claim to one seed, one size; or a three-seed L8 A1u4+A2 run.
- Severity: 2

**Q18. "Your 124M cost is 15% at a plateau, but at L4 and L16 it is 12% and still falling, and Figure 5-6b shows the
124M curve detaching after 50k steps. With one seed and a recipe that changed batch 43-fold, how do you know the
plateau is the mechanism and not the 124M recipe?"**
- Why it hurts: the headline "levels off near 15%" rests on three one-seed points with a borrowed noise band, and the
  report itself says the plateau "is the result that needs explaining". The conclusion still sells it as a property
  of W+Wᵀ.
- Where: 5.4 Experiment 14 verdict, Figure 5-6b, Ch. 6 point 3.
- Satisfying answer: reword to "in this recipe"; ideally a second seed or a small-batch branch.
- Severity: 3

## 2. Weak spots in the report

1. **Contradictory explanation of HaLViT.** 5.8 rejects the data-reuse mechanism; Ch. 6 adopts it as "our reading".
   Fix: rewrite Ch. 6's last paragraph of "Answer to the Research Question" to match 5.8 (training length narrows
   the gap; reuse mechanism not observed; HaLViT's regime untested).
2. **HaLViT is quoted but not read in detail.** No description of HaLViT-T²'s architecture, its attention pairing,
   head split, init or recipe (augmentation, epochs, distillation), and the 300/600-epoch numbers are a TODO. Fix: a
   half-page in 2.2 with a table "HaLViT vs this project": architecture, pairing, biases, normalisation, init,
   epochs, augmentation, resolution, comparison type of the headline result.
3. **Vision verdict over-reaches.** "HaLViT's reported gain is attributable to its recipe, scale or augmentation" is
   stated as a verdict of a one-seed, 10-epoch, 112-px study. Fix: scope to "under a short, unregularised recipe, the
   domain alone does not rescue W+Wᵀ", and list the training-length confound explicitly in the caveats.
4. **Conclusion's "at least 12% at every size" ignores the partial variant.** `L10-A2attn` is +0.16% at iso-storage
   and A2attn is the pre-registered recommended configuration. Fix: separate full and partial sharing in the Summary
   and Ch. 6.
5. **The strongest anti-HaLViT number is missing.** The price of simply removing layers (~0.24 per %, from Table 5-8 /
   Figure 5-4) is never set next to W+Wᵀ's 0.24–0.29. Fix: add it to Figure 5-2 or Table 5-4 as a reference row, with
   the compute difference stated.
6. **The rotation-share result is undersold.** A W+Wᵀ FFN is a gradient field (symmetric Jacobian); this is a precise,
   checkable limit of the column-space argument. Fix: one paragraph in 5.8 stating it and its implication for the
   argument in 1.2/2.2.
7. **Learning-rate probe is read one-sidedly.** Fix: give both arms at three rates in a table and say A2 improved at
   2× while A0 did not.
8. **Inconsistent bookkeeping.** Intro says two claims were withdrawn; 5.7 and Ch. 6 say six. Chapters 3 and 4 call the
   124M quantization "Experiment 16"; Chapter 5 says experiments run 1–15 and leaves it unnumbered, and no Experiment 15
   is labelled. Experiments appear in the order 1, 2, 3, 4, 8, 5, 6, 7, 10, 9, 11, 12, 14, 13. Three TODOs remain (Ch. 3
   work split, Ch. 4 L4 hardware, 5.8 HaLViT epochs). Fix: renumber or add a mapping table; resolve the TODOs.
9. **Validation vs test in the headline.** The Summary's "about 14%" and most of 5.1–5.2 are validation perplexities,
   while Ch. 6 says "at least 12% in test perplexity at every size". Fix: state which split each headline uses.
10. **"Composability answered" from one seed.** 2.3 / Table 2-2 say both axes were studied; the evidence is A3 at one
    seed, one size, k = 1. Fix: scope the claim.
11. **Conflict of interest not stated.** The advisor co-authored HaLViT; an external reader will want the report to
    state that design choices (pairing, recipe) were not tuned to favour or disfavour the method. Fix: one sentence in
    Ch. 1 or 3.

## 3. What I found convincing

- The language-side controls are excellent: paired seeds, identical data order, pre-registered rules, scored failed
  predictions and withdrawn claims. I trust the 14% number for this implementation.
- The iso-storage and matched-compute design (Table 5-8) is the right test of HaLViT's actual selling point, and the
  looping result is clean across three seeds and two sizes.
- The 124M zero-shot sweep (30 of 30 cells) shows the perplexity gap is real capability, not a metric artefact.
- The training-length studies honestly show the cost falling, which helps the method's case, and the report does not
  hide it.

## 4. Verdict

This is a careful, unusually honest piece of undergraduate work, and on the language side I have no reason to doubt
the measurements: for this implementation of W+Wᵀ, in GPT-2-style decoders trained under a GPT-3 recipe, full sharing
costs 12–15% and loses to looping at fixed storage. My objection is to how far the report generalises from that. The
implementation choices that matter most to HaLViT (attention pairing and head split, unshared biases and gains, the
FFN's surrounding architecture) are not checked against the original. The only vision evidence is a one-seed,
10-epoch ViT in the regime where the authors themselves show the cost is highest. The one test that could explain
HaLViT's result, a shared/unshared twin under HaLViT's own recipe, was never run, even though the authors had the
code and the compute. The partial variant that nearly breaks even is left out of the headline. I would pass it with
a good grade if the claims are scoped to "full W+Wᵀ, this recipe, language models up to 124M". I would mark it down
if the authors keep the sentence that HaLViT's gain is "attributable to its recipe" without having run that recipe.
