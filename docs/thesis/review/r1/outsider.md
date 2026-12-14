# Jury review r1: the outsider (Prof. A., data engineering / signal processing)

Reviewer stance: same faculty, not an LLM specialist. I read the whole draft (00-summary to 06-conclusions,
references.bib, the eight figures). The numbers below are from the draft as it stands; section numbers follow the
chapter order (5.1 transfer, 5.2 fixed storage, 5.3 domain, 5.4 training length, 5.5 zero-shot, 5.6 quantization,
5.7 withdrawn claims, 5.8 discussion).

## 1. Questions

**Q1. "From your own tables, halving an unshared model's depth costs about 11.5% perplexity, and W+Wᵀ costs 14.4%
for the same halving of storage, while still paying full compute. So isn't your result simply 'W+Wᵀ is a worse
way to build a smaller model than building a smaller model'? Why isn't that the first sentence of the summary?"**
- Why it hurts: it reduces fifteen experiments to one plain comparison that the report never states in words. The
  "price on capacity" framing (0.24–0.29% per 1% of storage) sounds like a discovery, but if a plain smaller model
  has about the same rate, the price is just the general cost of fewer parameters, not something about W+Wᵀ.
- Where: Table 5-1 / 5-8 (L4-A0 ≈ 29.05 from L8-A2 29.68 at +2.16%; L8-A0 26.06), Contribution 2, 5.1 Exp 4
  "What the decomposition suggests".
- Satisfying answer: a table of "cost per % of storage removed" for a plain smaller unshared model (depth and width
  halved) next to A2attn/A2ffn/A2, and a sentence saying whether W+Wᵀ is better or worse than that line.
- Severity: 5

**Q2. "Who is the user? Sharing saves only stored weights: same compute, same KV cache, and at 124M the saving is
85 MB. Name one real setting where storage is the binding constraint and compute is not, and where retraining from
scratch is acceptable."**
- Why it hurts: the motivation (Ch1 §1.1) lists edge hardware and consumer GPUs, but those are compute- and
  memory-bandwidth-bound; Table 5-7 itself shows the weights are 4–46% of inference memory. Quantization needs no
  retraining at all. Without a user, the negative result has no addressee.
- Where: 01-introduction "Motivation and Problem Scope"; Table 5-7; Exp 13.
- Satisfying answer: a concrete scenario (download size, on-device flash, many fine-tuned copies) with numbers, or
  an honest "this is a mechanism question, not a product question" stated up front.
- Severity: 4

**Q3. "Your advisor is a co-author of HaLViT. The report never says so. How did you keep the evaluation independent,
and why does the verdict on vision read 'this is not a claim that HaLViT is wrong'?"**
- Why it hurts: a same-faculty jury knows the author list. Silence looks like avoidance, and the careful hedging in
  5.3 and 5.8 ("attributable to its recipe, scale or augmentation") can read as softening for the supervisor.
- Where: references.bib `koyun2024halvit` (Koyun, Töreyin); 5.3 Verdict; Acknowledgements.
- Satisfying answer: a one-line disclosure in Ch1, and pointing to pre-registration as the independence safeguard
  (rules fixed before runs), plus a plain statement of what the result does and does not imply for HaLViT.
- Severity: 4

**Q4. "What exactly did each of you build, and what came from the advisor's group? The report thanks Ahmet Nuri
Yılmaz 'for the HaLViT code', and the contribution split is still a TODO."**
- Why it hurts: the jury grades the students. Two students, one of whom "moved his focus to another project" in
  September, and an unresolved author-split TODO in the submitted draft, will draw this question at the poster.
- Where: 03-requirements last paragraph (TODO); 3.5 "Handover"; Acknowledgements.
- Satisfying answer: a short table: component (sharing module, harness, 124M streaming trainer, lm-eval adapter,
  quantizer, ViT pipeline, p-hop generator), who built it, what was reused (HaLViT code, nanoGPT-style base?).
- Severity: 5

**Q5. "In August you already knew no arm came near 2%. You then spent four more months and two national cluster
allocations (about 25k CPU-hours) confirming it. Was there a pre-registered stopping point for the project itself,
or is this sunk cost?"**
- Why it hurts: pre-registration is claimed at study level, but the decision to continue is not. A sceptic sees a
  question that was answered in a month and then re-asked in every possible way.
- Where: 3.5 "Early start and the first answer", "Reframe to fixed storage"; NFR-6.
- Satisfying answer: each continuation tested a named explanation that could have reversed the verdict
  (domain, training length, quantization as the real competitor), with what result would have changed the answer,
  written before the run. Say this explicitly as the logic of the programme.
- Severity: 4

**Q6. "If you had run the advisor's quantization check in the first week — int8 on an unshared model, no
retraining — wouldn't it have answered 'is W+Wᵀ a good way to shrink a model?' immediately?"**
- Why it hurts: P1 (unshared int8 vs shared bf16) wins by 10–23% in every cell at both sizes; it is the cheapest
  experiment in the report and the most decisive for a user, and it came last, at the advisor's request.
- Where: 3.5 "Advisor-requested quantization check"; Tables 5-21 and 5-23.
- Satisfying answer: admit it was a gap in the plan (Design I put quantization out of scope) and say what you
  would order differently; or argue why the mechanism question was still worth answering on its own.
- Severity: 3

**Q7. "Your ViTs reach 31–41% top-1 on ImageNet. HaLViT reaches 78.8%. How can a 40%-accuracy vision model tell you
that 'the domain does not explain the difference'?"**
- Why it hurts: the domain conclusion rests on one seed in a regime far from HaLViT's (112 px, 10 passes vs 600
  epochs, minimal augmentation). The obvious reading is that you showed your recipe is bad for W+Wᵀ, in both
  domains, not that domain is irrelevant.
- Where: 5.3, Table 5-12, Contribution 3, 5.8 "Relation to HaLViT".
- Satisfying answer: narrow the claim explicitly to "under an under-trained recipe the domain does not change the
  ordering"; state what experiment (HaLViT's own recipe, or reproducing one HaLViT number) would be needed, and why
  it was not done.
- Severity: 5

**Q8. "Every model was trained with a recipe tuned for the unshared model. The shared matrix receives the sum of
two gradients, starts at the same init scale, and is used in two roles. How do you know the 14% is the mechanism
and not a mis-tuned recipe?"**
- Why it hurts: the only check is a one-seed learning-rate probe at L8 (Exp 5). Your own Fig 5-6b says the 124M
  cost depends on optimizer steps, i.e. on recipe; the Future Work item on the plateau concedes the same.
- Where: 4.3 Common Recipe; Exp 5; 5.4 "The Three Studies Together"; Threats "One recipe".
- Satisfying answer: show the LR probe in a figure for A2 (not only A0/A2attn), argue why Adam normalises the
  summed gradient, and state clearly that the negative result is "under GPT-3-small hyperparameters".
- Severity: 4

**Q9. "The 124M cost starts at 30%, twice the small models, and you explain it away by optimizer steps in a
descriptive, non-pre-registered plot. Then the 'levels off near 15%' headline rests on three points, one seed, and
a recipe you suspect. Why should I believe there is a plateau at all?"**
- Why it hurts: the pre-registered verdict is "shrinks"; "levels off" is a post-hoc reading of the last three
  points (slope −0.47/doubling) with a borrowed noise band. It is used in the summary and conclusions as if it
  were the verdict.
- Where: Exp 14 verdict; Fig 5-6; Summary; Contribution 4; Ch6 point 3.
- Satisfying answer: label "levels off" as descriptive everywhere it appears, give the uncertainty on the
  last-three-point slope, and keep "shrinks" as the result.
- Severity: 4

**Q10. "Your discussion says the data-reuse mechanism 'is not what we observe'. Your conclusion then says 'our reading
of why HaLViT succeeds … is the data-reuse hypothesis'. Which one do you stand behind?"**
- Why it hurts: it is a direct contradiction between 5.8 and 6.1, in the one paragraph where the report explains
  *why*. A jury member who reads both will ask it.
- Where: 05-results 5.8 "Relation to HaLViT and the Data-Reuse Hypothesis" vs 06-conclusions "Answer…", last
  paragraph.
- Satisfying answer: one consistent sentence: training length narrows the gap; the "unused capacity" mechanism is
  not supported; reuse and length are not separated.
- Severity: 4

**Q11. "You claim W+Wᵀ loses to the unshared model at equal storage 'in language, on p-hop reasoning and in
vision'. But in Table 5-11 the W+Wᵀ model scores 100% at p = 2 where the unshared model with the same storage scores
37%. Isn't p-hop a case where W+Wᵀ wins?"**
- Why it hurts: H-C was "supported for every same-storage shared arm", W+Wᵀ included. The discussion's summary
  sentence is therefore wrong for p-hop, and it is the one positive W+Wᵀ result the students undersell.
- Where: Table 5-11, Exp 10 verdicts; 5.8 "What the Results Say Together" first paragraph; Ch6 point 2.
- Satisfying answer: correct the sentence; say that on a depth-bound task any way of buying depth at fixed storage
  helps, and looping simply buys more of it.
- Severity: 3

**Q12. "From a signal-processing view, Wᵀ F(Wx) is an analysis–nonlinearity–synthesis pair, the structure of a
tied autoencoder or of frame-based shrinkage. Did you look at what the learned W becomes — its singular values,
how close WᵀW is to a scaled identity — rather than only at perplexity?"**
- Why it hurts: the report's only look inside the weights is the "rotation share", whose predictions failed. A
  mechanism thesis with a negative result should be able to say *why* the tie hurts, and the matrices are on disk.
- Where: 2.2 (column-space argument), Exp 7 Table 5-10, 5.3 prediction 3.
- Satisfying answer: either a spectrum/orthogonality comparison of A0's W1, W2 vs A2's W (cheap, evaluation-only),
  or an honest "we did not analyse the learned weights; the mechanism of the cost is open".
- Severity: 3

**Q13. "Tying a matrix to its transpose is old: tied-weight autoencoders, RBMs, and in language models the tied
input/output embedding that your own models use. None of this is cited. On what basis is the research gap
'no published work had tested this'?"**
- Why it hurts: novelty is judged against prior work, and the closest neighbours (Press & Wolf embedding tying,
  tied autoencoders) are absent from a 60-entry bibliography. The hedge "when the project started" also invites
  "and now?".
- Where: 2.3 The Research Gap; 2.2 Intra-Layer Weight Sharing; references.bib.
- Satisfying answer: cite and distinguish them in two sentences; state the date of the last literature search and
  what it found.
- Severity: 3

**Q14. "At what fraction of storage removed does W+Wᵀ cost 2%? You say 8.4%, but your smallest measured point is
16.7%. Did you try sharing a few layers or a few matrices only?"**
- Why it hurts: the "8.4%" is a linear extrapolation of a rate you yourselves say rises with the amount removed,
  so at small fractions the cost could be lower. The viability bar might be reachable and was never tested.
- Where: Contribution 2; Exp 4 "What the decomposition suggests"; Ch6 point 1.
- Satisfying answer: either a partial-sharing run (e.g. A2attn in half the layers) or labelling 8.4% as an
  extrapolation wherever it appears.
- Severity: 3

**Q15. "Where does the 2% viability bar come from? HaLViT itself pays about one top-1 point. Is 2% perplexity a
lot or a little to a user?"**
- Why it hurts: the bar drives the headline "does not pay", yet it is never justified, and the report never
  translates a perplexity percentage into something a non-specialist can feel. The best translation ("needs ten
  times the training to match") appears only in the zero-shot section.
- Where: C2 in 3.1; Table 3-3; Summary.
- Satisfying answer: the origin of the bar (charter, chosen by whom, why), and one sentence converting 14%
  perplexity into "equivalent to an unshared model trained N times less / N times smaller".
- Severity: 3

**Q16. "You count '30 of 30' benchmark cells in favour of the unshared model. The six training lengths are branches
of one run, one seed. How many independent pieces of evidence is that, really?"**
- Why it hurts: the 30 cells are strongly correlated (same two models, adjacent checkpoints); the standard errors
  cover test items, not training randomness. Presented as a tally it overstates the evidence.
- Where: Contribution 6; 5.5 Reading, first bullet.
- Satisfying answer: drop the tally or say "one pair, five benchmarks, consistent across training length"; note
  that a second seed is the evidence that is missing.
- Severity: 2

**Q17. "The 124M int4 result is the only comparison W+Wᵀ wins, and it relies on a naive quantizer (RTN) that you
yourselves expect GPTQ or AWQ to fix. Why run the weakest quantizer, and should that cell appear in the summary at
all?"**
- Why it hurts: it is a win against a straw baseline. Calibration-based int4 is standard practice and available
  off the shelf; one GPTQ run on two checkpoints would settle it.
- Where: Table 5-23; Summary last paragraph; Contribution 5; Ch6 point 4.
- Satisfying answer: either the GPTQ/AWQ number, or framing the cell as "RTN-specific, likely to reverse" in the
  summary as well.
- Severity: 3

**Q18. "Your own schedule rehearsal failed its pre-registered rule, and you kept WSD anyway. Doesn't that weaken the
claim that pre-registration governs your decisions?"**
- Why it hurts: the report presents pre-registration as its main methodological strength; a jury will probe where
  it was overridden (the WSD rehearsal, the replaced ladder rule, the un-launched ViT follow-up seeds whose trigger
  fired).
- Where: 4.3 "The WSD-versus-cosine offset"; Exp 3 replaced rule; 5.3 Caveats "trigger fired … not launched".
- Satisfying answer: list every deviation in one place with the reason and its effect on the verdicts, and show
  that none of them changes a headline.
- Severity: 3

**Q19. "If you started again tomorrow with the same compute, what would you do differently?"**
- Why it hurts: it is the classic closing question, and the honest answer (quantization and a smaller-model
  baseline first; HaLViT's vision number reproduced before the domain study; a second 124M seed instead of more
  pilot arms) concedes planning weaknesses the students should own rather than have pointed out.
- Where: whole report; 3.5.
- Satisfying answer: three concrete, prioritised changes, each tied to a weakness above.
- Severity: 2

## 2. Weak spots in the report

1. **Internal contradictions.** (a) Data-reuse hypothesis: 5.8 says its mechanism is not observed; 6.1 calls it
   "our reading". (b) Withdrawn claims: Introduction and Ch4 say *two*; Section 5.7 lists *six*; Ch6 says six.
   (c) Experiment count: Ch5 says "1 to 15" and Ch6 "15 experiments", but Experiment 15 never appears by name and
   Ch3/Ch4 cite "Experiment 16" for the 124M quantization, which in Ch5 has no number. (d) Transposed loop: Ch4
   defines it as transposed weights with a residual multiplier +1 / −1 / α; Ch5 Exp 7 says `t` "uses W + Wᵀ" and
   `n` "uses W − Wᵀ". These cannot both be right.
2. **Unresolved TODOs in a final draft.** Contribution split (end of Ch3), L4 hardware reading (Ch4 protocol),
   HaLViT 300 vs 600-epoch numbers (5.8). The first one is a grading question.
3. **Overstated summary sentence on p-hop.** "At equal stored weights it loses to the unshared model … on p-hop
   reasoning" (5.8) contradicts Table 5-11, where W+Wᵀ beats the same-storage unshared model at every level.
4. **Experiment 4 "recommends A2attn"** as the best configuration, and Experiment 5 immediately shows it fails its
   gate. The recommendation should be withdrawn or reworded ("cheapest per % saved, still not viable").
5. **Missing obvious baseline in words.** The report has the numbers to say "a model with half the layers costs
   about 11.5%; W+Wᵀ costs 14.4%" but never says it. For a non-specialist this is the clearest single result.
6. **Missing prior work.** No tied-weight autoencoders/RBMs, no input–output embedding tying (Press & Wolf),
   no frame-theory view; no low-rank factorisation at matched storage as a comparator, although Ch2 calls it
   "mathematically adjacent". No date for the last literature search behind "no published work".
7. **Advisor co-authorship of HaLViT undisclosed.** One sentence in Ch1 would remove a credibility question.
8. **Figures.** Fig 5-4 mixes units and sign conventions across panels (left: % perplexity, lower is better;
   right: top-1 points, higher is better), so the same colour means "good" up in one panel and down in the other;
   I had to read the axis labels three times. Fig 5-7 top row has no x tick labels. Fig 5-5 is in "nats per token"
   with no explanation. The 124M quantization flip, a summary-level result, has no figure (Fig 5-8 is L16 only).
9. **Order of Chapter 5.** Experiments appear as 1, 2, 3, 4, 8, 5, 6, 7, 10, 9, 11, 12, 14, (zero-shot), 13,
   (124M quantization). Numbering by results log is defensible, but a reader cannot navigate it; renumber in
   reading order and put the log number in brackets.
10. **Padding in Ch2/Ch3.** ITU-T F.748.11 is a standard for DNN accelerators; citing it to justify reporting
    parameter counts and bytes looks like a box-ticking exercise. Keep it short or explain why it applies.
11. **Precision of the "levels off" claim.** Summary, Contribution 4 and Ch6 present a descriptive post-hoc reading
    as if it were the verdict; the pre-registered verdict was "shrinks".

### Where I, as a non-specialist, got lost

- **Perplexity** is used from the first paragraph of the Summary but only defined in Ch4 ("exp of mean next-token
  cross-entropy"). I also never learned whether 14% is big. Helped by: a one-clause definition in the Summary and a
  "what 14% means" sentence (e.g. the ten-times-training equivalence).
- **"Non-embedding parameters"** (Summary, Ch1): undefined until Table 4-1. One clause would do.
- **"Tokens per parameter"** (Summary): defined only in Ch2 §2.6. Add "training tokens divided by model size".
- **"Tax" vs "cost"**: two words for the same g; Ch5 switches between them. Pick one.
- **Arm codes** A0, A1, A2, A3, A2attn, A1u4, A1u4t, L4/L8/L16, V8, `L16-A2-s1337-fw1x`, "shape s30" (Exp 1, never
  defined). I needed a legend; a one-page glossary table of arm codes before Ch5 would solve it.
- **"Iso-storage", "matched", "ceiling"** pairs: defined in passing in Ch4 Table 4-1 text; I lost track by Exp 6.
- **"Rotation share" / "antisymmetric fraction of an FFN Jacobian" / S and A parts** (Exp 7, Exp 9 prediction 3):
  I could not tell what is measured or why 0.5 is "random". Needs two sentences or should move to an appendix.
- **WSD, cooldown branches, 1−√ shape** (Ch2 §2.7, Ch4): readable, but Fig 5-5 needed a sentence saying "the dots
  are the six models we evaluate".
- **acc_norm, lm-eval, `TemplateLM`, `hf` backend** (Ch4 Zero-shot): implementation detail a jury does not need;
  move adapter-equivalence to an appendix.
- **p-hop**: "hop-free strategies reach about 32%" and "dense supervision of the hop target at every position" —
  I did not understand what a hop-free strategy is or why final-answer supervision failed.
- **Quantization notation** P1, P2, m, F, "deg", g128: four symbols in one paragraph (Exp 13). A small diagram
  "same bytes: A0 at 8 bit ↔ A2 at 16 bit" would carry it.
- **Borrowed standard errors** for single-seed studies: why a noise band from a different size and schedule is a
  valid yardstick for 124M was not explained.
- **"Depth gate"** in the ViT study: understood only on the second read that it is a sanity check, not a result.

## 3. What I found convincing

- The controlled pairing (same seed, data order, shape; only the sharing flag differs) and three-seed paired
  differences at pilot scale: the core 14% cost and its slow fall with size are solid.
- The honesty: failed predictions are scored, six claims are retracted with reasons, validation/test mislabelling
  is disclosed. This is better practice than most theses I read.
- The fixed-storage design (iso-storage vs matched compute) is the right way to compare sharing schemes, and the
  looping-vs-W+Wᵀ ordering replicates across language, vision and the synthetic task.
- The engineering of the 124M run (streaming under a 25 GB quota, exact resume, add-only checkpoints) is real,
  student-owned infrastructure work, and the disk-incident write-up is a useful lesson.
- Public code, result files and checkpoints make the negative result reusable.

## 4. Verdict

This is a careful, honest, well-engineered negative result, and a negative result of this quality is an outcome,
not a failed project: the students asked a clear question, tested the obvious rescues (scale, domain, training
length, a competing technique) and report what failed. My reservations are about framing rather than data. The
report never says the simplest true thing (W+Wᵀ is a worse way to get a smaller model than a smaller model, at full
compute), never names a user for whom stored weights alone matter, leans on a vision study run far below HaLViT's
regime to dismiss the domain, and does not disclose that the method under test is the advisor's. Several
inconsistencies (data-reuse reading, withdrawn-claim count, transposed-loop definition, the p-hop overstatement,
open TODOs) must be fixed before submission. If at the poster the students can state each person's contribution
concretely, explain in one sentence what a 14% perplexity cost means, and defend why the programme continued after
August, I would grade it well above average for Design II; if they cannot, the polish of the experiments will not
carry the "so what".
