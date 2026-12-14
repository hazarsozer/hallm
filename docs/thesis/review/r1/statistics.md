# Jury review r1: statistics and research design (Prof. D.)

Read: chapters 00–06 and figures f2–f9. Judged from the report alone. Numbers I computed myself are marked (computed).

## 1. Questions

**Q1. "Your reading rule is 'same sign in every seed and |mean| > 2 SE' with n = 3. What is its false-positive rate?"**
- Why it hurts: with 2 degrees of freedom, |t| > 2 corresponds to a two-sided p ≈ 0.18 (computed); the 95% critical value is 4.30, not 2. "Same sign in all three seeds" alone has a 1-in-8 one-sided chance under the null, and the H-C rule (Table 3-3) uses nothing else. The rule is reported as a guard against noise, but it is a lenient one, and nowhere does the report say how lenient.
- Where: Table 3-3; Section 4.5 "Reading rules"; every verdict in Chapter 5.
- Satisfying answer: the rule's nominal error rate, stated in the report, plus a re-reading of the borderline verdicts with t(2) intervals. Most verdicts survive because the effects are large. The report should say that, not let "2 SE" imply 95%.
- Severity: 4.

**Q2. "The p-hop H-L verdict passes with |mean| 11.1 against 2 SE = 10.2. What is the p-value?"**
- Why it hurts: per-seed differences −1.2, −17.6, −14.6 give t = −2.21, p = 0.16 (computed). One seed shows essentially no difference. A conventional test calls this inconclusive, yet Contribution 3 and Chapter 6 state "looping beats W+Wᵀ … on synthetic reasoning" with no qualifier.
- Where: Experiment 10, Table 5-11; Contribution 3; Conclusions item 2.
- Satisfying answer: say that the 20k verdict is suggestive only and that the claim rests on the 80k re-run. Then answer Q3.
- Severity: 4.

**Q3. "In the 80k p-hop re-run, looping beats W+Wᵀ by 9.1, 9.2 and 9.1 points. How is a spread of 0.1 points possible?"**
- Why it hurts: with 2,000 test problems, evaluation sampling alone puts roughly 1 point of noise on each paired accuracy difference. Training non-determinism adds more: the report gives 1.2 points between duplicated runs. Three seeds agreeing to 0.1 points is implausible, and at 20k steps the same comparison spread over 16 points. This looks like a bug: the same test stream or checkpoint reused, or a reporting error.
- Where: Experiment 10, paragraph after the verdicts.
- Satisfying answer: per-seed accuracies for all three arms, item-level disagreement counts, and confirmation that the three seeds are distinct runs scored on the stated held-out stream.
- Severity: 4 (5 if it turns out to be an error).

**Q4. "You borrow ε = 0.24, the standard error of a three-seed *mean*, and apply it to *single-seed* 124M values. Why is that the right noise band?"**
- Why it hurts: a single seed's noise is the per-seed SD, about 0.24·√3 ≈ 0.42 points (computed). The rule compares two single values, g(640) − g(16), so the band should be about 2·√2·0.42 ≈ 1.2 points, not 2ε = 0.48. On top of that, a variance estimated from three seeds has a 95% CI for σ of roughly [0.5×, 6.3×] (computed). The verdict survives because the drop is 15 points, but the rule's construction is wrong, and the same error recurs in the 124M quantization bands.
- Where: Table 3-3 (124M row); Section 4.5; Experiment 14; "Quantization at 124M".
- Satisfying answer: admit the SE/SD mix-up and restate the bands. Also say why the borrowed SE came from the 4× budget (0.24) and not the larger 2× value (0.37), and whether the L16 numbers were already known when the 124M rule was written.
- Severity: 3.

**Q5. "Your pre-registered 124M verdict is 'shrinks'. Your abstract, contributions and conclusions headline 'levels off near 15%'. Which one is the finding?"**
- Why it hurts: "levels off" comes from a post-hoc slope over the last three points (−0.47 per doubling). Those are single-seed points with about 0.4 points of noise each, and they are branches of one main run, so they are correlated, not independent. From these data a floor near 15% cannot be told apart from a slow decay toward zero. The headline wording goes beyond the registered verdict, and Chapter 6 bolds the post-hoc reading.
- Where: Summary; Contribution 4; Experiment 14 verdict; Conclusions item 3.
- Satisfying answer: label the plateau as an exploratory reading in every place it appears. Or fit both a floor model and a power-law decay to the six points and show that the data cannot separate them.
- Severity: 4.

**Q6. "In Experiment 3 you call extrapolating the size line to 2% 'not sound'. In Experiment 14 you extrapolate a three-point slope to 'would not reach 2% in any trainable budget'. Why is one extrapolation unsound and the other usable?"**
- Why it hurts: it is the same move run in the direction that favours your conclusion. A slope of −0.47 per doubling fitted to three correlated points has an unknown CI, and its sign is not even shown to be different from zero.
- Where: Experiment 3 caveats; Experiment 14 verdict.
- Satisfying answer: drop the "any trainable budget" sentence, or give it an uncertainty that is honest about one seed and three points.
- Severity: 3.

**Q7. "Your one out-of-sample test of the size trend failed. Why do you still call the cost 'predictable'?"**
- Why it hurts: the ladder slope predicts about 11.8% at 85M non-embedding parameters (computed). The 124M pair measured 15.06% at its best and 30.42% at 16 tokens per parameter. Exp 12 at 32 tokens per parameter gives 12.16%; 124M at 32 gives 22.60%. The cost rose with size across studies. The report explains this after the fact with an optimizer-step realignment (Figure 5-6b) that it labels non-pre-registered. "Falls only slowly with size" in the Summary is therefore not what the largest model shows.
- Where: Summary; Contribution 1; Experiment 3 vs Experiment 14; Figure 5-6.
- Satisfying answer: drop "predictable", or limit it to within-ladder interpolation, and say plainly that the 124M result does not fit the ladder trend.
- Severity: 4.

**Q8. "The optimizer-steps alignment ignores your own WSD offset. Does it survive it?"**
- Why it hurts: you measured WSD lowering the cost by 1.7 points against cosine. The 124M pair is WSD and the small studies are cosine, so on a common cosine footing the 124M plateau would sit near 16.8%, not "meet" the ladder near 15%. The offset itself is one seed with roughly 0.6 points of noise, measured at L4 and 16 tokens per parameter, and then applied at every T. Batch size, context, size and schedule also differ between the studies. The future-work programme builds on this coincidence.
- Where: "The Three Studies Together"; Figure 5-6b; Chapter 6, Future Work first bullet.
- Satisfying answer: add the offset to Figure 5-6b, or call the alignment a hypothesis generator only. The proper test is the smaller-batch 124M pair the report already proposes.
- Severity: 3.

**Q9. "H-M2 ('the costs add') is 'supported' while the additivity residual is positive in all three seeds. By your own sign rule, isn't that evidence of an interaction?"**
- Why it hurts: the residuals +1.04, +1.51 and +2.42 give a mean of 1.66, SE 0.41, t = 4.1 (computed). The residual is systematically non-zero. The ±2-point band is an equivalence claim checked by asking whether the point estimate falls inside it. A proper equivalence test (TOST) needs the 90% CI inside ±2, and its upper limit is about 2.84 (computed). The same logic gives "A3 roughly additive … no destructive interaction" from one seed with no rule at all.
- Where: Experiment 4 verdicts; Experiment 1 verdict (composability).
- Satisfying answer: reword H-M2 as "approximately additive, with a consistent super-additive residual of about 1.7 points", and withdraw the one-seed composability answer.
- Severity: 3.

**Q10. "'A price on capacity, 0.24–0.29% per 1% removed' is a three-point pattern at one rung. At L4 the pattern is not even monotone. Why is it in the Summary?"**
- Why it hurts: at L4 the per-percent costs are 0.336 (attention), 0.248 (FFN) and 0.307 (both); attention-only is the most expensive per unit. The "8.4% storage for a 2% budget" figure divides 2 by 0.237, assuming a line through the origin below 16.7%, where nothing was measured. The L4 single-sublayer arms are n = 2 and ran on different hardware. Your own cross-hardware tolerance (up to 0.91% in perplexity) is comparable to the 2.6-point effect at that rung.
- Where: Summary; Contribution 2; Experiment 4; Figure 5-2; Section 4.5 TODO.
- Satisfying answer: present the rate as an L8 observation with the L4 counter-pattern beside it, and present 8.4% as a back-of-envelope figure. Ideally, run one arm removing about 8% storage (for example W+Wᵀ in a few layers only) to test the extrapolation directly.
- Severity: 3.

**Q11. "Your seeds share their data order across studies. Are your 'three seeds' independent replications, and is the depth-ladder regression's SE right?"**
- Why it hurts: the seed fixes the data-order generator, so seed 1338 sees the same order at L4, L8 and L16. Table 5-3 shows a seed effect: 1338 has the largest cost at every rung. The same holds in Table 5-8 (1338 largest in both W+Wᵀ iso-storage gaps). The OLS slope treats nine points as independent, with only three x-levels, so neither linearity nor independence can be checked. Across the whole report, "in every seed" means the same three data orders over and over.
- Where: Experiment 3, Figure 5-1; Section 4.3 (common recipe); Tables 5-3 and 5-8.
- Satisfying answer: refit with a seed random effect, or fit the slope within each seed, and report both. Say explicitly that seed replication is three draws reused, not independent across studies.
- Severity: 3.

**Q12. "Does pairing by seed actually pair anything? What is the between-arm correlation?"**
- Why it hurts: A0 and A2 have different parameter tensors, so a shared seed gives different initialisations; only the data order is genuinely shared. Same-seed reruns disagree by up to 0.91% in perplexity, which is about the same size as the seed SE of the cost. If the A0–A2 correlation across seeds is near zero, the paired SE is just the unpaired SE, and the seed is not a reproducible unit.
- Where: Section 4.5 ("the cost is a paired measurement"); NFR-1.
- Satisfying answer: report the paired and unpaired SEs side by side for Exp 3, 11 and 12, and compare the run-to-run non-determinism with the seed-to-seed spread.
- Severity: 2.

**Q13. "The ViT study is one seed. Its pre-registered follow-up trigger fired, and the six runs were not launched. On that basis you conclude 'the language negatives generalise'. Isn't that a protocol deviation that decides a headline?"**
- Why it hurts: the decision rule reads the failure of predictions 2 and 3 as "the domain does not matter". That is absence of a difference treated as equivalence, with n = 1 and no estimate of ViT seed variance. Two more problems: top-1 points and perplexity percent cannot be compared in magnitude, so no domain × sharing interaction is tested, only the direction; and the gate passes by 1.23 points, with seed noise unknown. "HaLViT's gain is attributable to its recipe, scale or augmentation" is a causal attribution that the design cannot support.
- Where: Experiment 9; Table 5-13; Contribution 3; Discussion 5.8.
- Satisfying answer: run the fired seeds, or downgrade the claim to "under our recipe, one seed, the ordering is the same in vision", and remove the attribution sentence.
- Severity: 4.

**Q14. "After the first ViT pass failed its gate, you changed the dataset until the gate passed. How is that different from a forking path?"**
- Why it hurts: when a validity gate fails and the experiment is redesigned until the gate passes, the gate is a filter, not a check. The same pattern appears elsewhere: the depth-ladder rule was replaced after it read "inconclusive"; the 124M rung was redesigned after the data-reuse result; the p-hop re-run happened because the verdict was narrow. Would a narrow *failure* also have earned a re-run? Each change may be defensible, but together they are the "garden of forking paths" that pre-registration exists to prevent. The report presents "every study was pre-registered" without this qualification.
- Where: Section 1.3; Section 3.5; Experiment 3 (rule replacement); Experiment 9; Experiment 10.
- Satisfying answer: a table of every amendment, stating whether it was made before or after outcome data were seen and which way it moved the verdict. Also: are the pre-registration timestamps independently verifiable? Git author dates can be set by hand. Were the documents pushed to a remote before the runs?
- Severity: 4.

**Q15. "The zero-shot section says '30 of 30 cells'. How many independent comparisons is that really?"**
- Why it hurts: there is one pair of training runs, the six lengths are branches of the same main run, and the five benchmarks are correlated. Effectively that is one seed-pair observed 30 times. The study was pre-registered as descriptive with no rule, yet the text reads as a test ("beyond 2 SE"). The item-level SEs describe resampling of test items for these two checkpoints. They say nothing about whether sharing causes the gap, and seed variance is the missing term.
- Where: Zero-Shot section, Tables 5-19 and 5-20, Contribution 6.
- Satisfying answer: say "one seed pair, item-level uncertainty only" wherever the 30/30 figure appears. Use the paired item-level SE (same items for both arms; McNemar-type) instead of "the larger per-model SE". As the text stands, "2 SE" uses a per-model SE, not the SE of the difference.
- Severity: 3.

**Q16. "'Needs about ten times the training tokens' — isn't ten an upper bound?"**
- Why it hurts: A2 at 640 scores slightly *above* A0 at 64 on all five benchmarks (for example HellaSwag 33.08 vs 32.47). The crossover therefore lies between 64 and 160, a factor of 4 to 10, as your perplexity reading also says. The Summary and Contribution 6 state the upper end as the estimate.
- Where: Summary; Contribution 6; Zero-shot reading, second bullet.
- Satisfying answer: "between four and ten times; one seed".
- Severity: 2.

**Q17. "At 124M you borrow the L16 int4 SE (7.60) and the P2 SE (0.34) from models trained to 32 tokens per parameter, where A0 loses 8% at int4. At 640, A0 loses 24% and A2 61%. Why would the seed variance carry over?"**
- Why it hurts: Table 5-22 shows the variance of int4 degradation growing strongly with training (the SE goes 0.44 → 2.57 → 7.60), and at 4× the 7.60 is driven by one 48% seed. The fragility verdict at 160 ("no difference shown") misses by 0.3 points (F = 14.87 against 2 SE = 15.2; computed). The P2 sign flip, the only cell W+Wᵀ wins, rests on one seed and a borrowed band from another regime. Also, was this extension pre-registered on the same day it ran, after the 124M perplexities and the L16 quantization trend were known? What did it predict?
- Where: "Quantization at 124M", Table 5-23; Section 3.5; Section 4.4 (RTN).
- Satisfying answer: the pre-registered predictions for P2 at 124M, and a statement that the 160 fragility cell is undecided rather than "no difference". The cheap check is to quantize the existing 124M branch checkpoints with a second group size or orientation (see Q18) to probe robustness.
- Severity: 3.

**Q18. "Could A2's int4 fragility be an artefact of how you group the shared matrix rather than of sharing itself?"**
- Why it hurts: groups of 128 run along each tensor's stored last dimension. For the shared W, the transposed role sees those groups across its input dimension, a different geometry from any unshared matrix. That is an uncontrolled confound in the fragility comparison (Q2), and the report's own suggested mechanism (rounding error entering twice) is not separated from it.
- Where: Section 4.4 RTN; Experiment 13 caveats.
- Satisfying answer: an int4 run with the groups taken along the other axis for A2, or per-role error measurements. Evaluation-only and cheap.
- Severity: 2.

**Q19. "The Experiment 5 gate compares A2attn with an unshared L7 that stores 5% more weights. How much of the 2.41% does that explain?"**
- Why it hurts: 20.98M against 22.03M stored. At your own 0.237% per 1% storage, 5% storage is about 1.2% perplexity, half the gap. The comparator is also one seed against a three-seed mean, with no noise estimate. L10-A2attn (4% *more* storage) lands at +0.16 with mixed signs, which is consistent with A2attn being close to iso-storage parity.
- Where: Experiment 5; Table 5-8 (L9/L10-A2attn rows).
- Satisfying answer: a storage-adjusted reading, or an interpolation between L9 and L10, stated as such.
- Severity: 2.

**Q20. "Across about 15 experiments and dozens of verdict cells with lenient per-cell rules and no multiplicity control, how many 'supported' cells would you expect by chance?"**
- Why it hurts: the report's strength is that the large effects are consistent. But the marginal verdicts (p-hop H-L at 20k, the int8 fragility cells at +0.03%, the H-M2 band, the ViT gate) are exactly the ones a reader cannot calibrate.
- Where: Chapter 5 overall.
- Satisfying answer: one table listing each verdict with its t (or exact p) and n, separating the large, robust effects from the marginal ones. No new runs needed.
- Severity: 2.

## 2. Weak spots in the report

1. **SE everywhere, with no confidence intervals (Tables 5-3, 5-15, 5-16, 5-21, 5-22).** "14.42% ± 0.33" invites readers to read ±2 SE as 95%; with n = 3 the multiplier is 4.30. Fix: report t(2)-based 95% CIs, or state once, prominently, what ± SE with n = 3 means.
2. **Chapter 6 contradicts Section 5.8 on the data-reuse hypothesis.** Section 5.8 says the proposed mechanism "is not what we observe". Chapter 6 calls data reuse "our reading of why HaLViT succeeds". Section 5.8 also cites the failed-gate first ViT pass (one seed) as "the one setting with no measurable cost". Fix: one consistent statement in both places: direction supported, mechanism not, and the failed-gate run carries no evidential weight.
3. **Counts that disagree.** Chapter 1 says "two claims … withdrawn", Section 4.5 says "two withdrawn claims", Section 5.7 lists six, and Chapter 6 says six. Chapter 6 says "15 experiments", Chapter 5 says "1 to 15", while Sections 3.5 and 4.4 cite an "Experiment 16" that Chapter 5 never numbers. Fix: reconcile all of them.
4. **Unresolved TODOs in the text that touch inference:** the L4 decomposition hardware pairing (Section 4.5), the author split (Section 3.5), and the HaLViT 300/600-epoch numbers (Section 5.8). The first decides whether a hardware confound is inside the H-M1 L4 replication. Fix: resolve them, or delete them with a stated limitation.
5. **"At least 12% at every size and training length" (Chapter 6).** This mixes validation (Experiments 1–4) and test splits, and per-seed values at L16 4× may fall below 12 (mean 12.16, SE 0.24). Fix: "about 12% or more on the arm means".
6. **The Summary's "falling only slowly with size"** is contradicted by the 124M pair (Q7). Fix: say the ladder slope is within one width and one recipe, and that the 124M cost did not follow it.
7. **Pre-registration is asserted, not shown.** No design-document dates appear next to the run dates, there is no list of amendments, and the reader cannot see which verdicts came from original and which from replaced rules. Fix: an appendix table listing study, pre-registration date, first-run date, amendments (before or after data), and verdict.
8. **Figure 5-6b** plots a single-seed curve beside three-seed means without marking the difference in certainty, and it leaves out the 1.7-point schedule offset. Fix: show the borrowed ±2 SD band on the 124M points and add an offset-corrected marker.
9. **Figure 5-4 (right panel)** gives the ViT bars without error bars next to the LM panels, which have them. The identical styling suggests equal certainty. Fix: annotate "n = 1, seed variance unknown" on the panel itself.
10. **The p-hop validity gate saturates at 100%** ("passes, at the ceiling"), so it could not have failed in the way it was meant to detect. Fix: say so, and report that the gate was uninformative rather than passed.
11. **Table 5-20's caption** promises an SE of the difference "at most about 1.4×" the per-model SE, but the prose compares deficits with 2× the per-model SE. Fix: compute the paired item-level SE of the difference and use it throughout.

## 3. What I found convincing

- The paired, matched-shape design: only the sharing flags differ, data order is shared, configurations are generated by script, and both storage and compute are matched for the H-L comparisons. This is the right design.
- The large effects are robust to any reasonable rule: W+Wᵀ costs 12–15% with tight per-seed spread, looping beats W+Wᵀ at matched storage and compute by 5–6% with SE 0.07–0.32, and P1 quantization wins by 10–13% in every seed. My statistical objections do not touch these.
- The record of failures is rare in an undergraduate thesis: scored predictions including failed ones, withdrawn claims kept in view, the validation/test mislabel disclosed, the ViT pass-count error disclosed, and the WSD rehearsal failure acted on rather than hidden.
- Caveats are usually stated next to the result, not only in a threats section.

## 4. Verdict

This is a methodologically serious undergraduate project whose central negative result is well supported: within the tested range, W+Wᵀ sharing costs a lot of perplexity, and at the same storage, looping or 8-bit quantization do better. Those conclusions rest on large, consistent paired effects and would survive any sensible statistical rule. My concern is the gap between the rigour the report claims and the rigour of its rules. The "2 SE, same sign, n = 3" rule is far more lenient than readers will assume. The single-seed 124M rules borrow a standard error of a mean and use it as single-run noise. Several headline phrases ("levels off near 15%", "predictable", "price on capacity", "ten times the tokens", "the domain does not explain it") come from post-hoc readings, single seeds, or extrapolations of the kind the report itself calls unsound elsewhere. Several verdicts were reached after rules were replaced or gates re-run. I would grade the work well, but I want to see the authors separate, in the text, what passed a pre-registered test from what is exploratory. They should also answer Q3 (the 0.1-point seed spread) convincingly; if that turns out to be an error, it matters for the reasoning claim.
