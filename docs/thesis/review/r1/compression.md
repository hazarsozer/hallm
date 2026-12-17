# Jury review r1: model compression and quantization (Prof. K.)

Read: report chapters 00–06, references.bib, figures f2–f9. Judged from the report alone.

## 1. Questions

### Q1. Your int4 RTN baseline loses 24% at 124M. Is that the method or your quantizer?
- **Why it hurts.** Weight-only int4, group 128, on a 124M GPT-2-class model usually costs a few percent, not 24%. The one matched-resource cell W+Wᵀ wins (P2 at ≥160 tokens/param) rests on that number. If your quantizer is weak (fp16 absmax scales, symmetric with no zero-point, no clipping search), the "W+Wᵀ wins" headline is an artefact of the baseline.
- **Where.** Ch5 "Quantization at 124M", Table 5-23; Summary; Contribution 5; Ch6 point 4.
- **What would satisfy me.** Run the same quantizer on GPT-2 124M (you already have it in the harness) and compare with a published RTN-g128 number. Also add two cheap calibration-free fixes: asymmetric quantization with a zero-point, and an MSE clipping search per group. If P2 still flips, the claim stands. If it does not, withdraw the win.
- **Severity 5.**

### Q2. In A2 the shared matrix is grouped along its stored last dimension. For the Wᵀ role, the groups then run along the output dimension. Did you check that this asymmetry doesn't cause the "fragility"?
- **Why it hurts.** A0 gets the standard grouping (along the input) for every matrix. A2 gets it for one role only. In the Wᵀ role each group of 128 mixes weights feeding 128 different output channels. So the "sharing is more fragile" verdict (61% against 24%) may come from the grouping axis, not from sharing.
- **Where.** Ch4 "RTN Quantization"; Ch5 Exp 13 Q2 and Table 5-22; 124M fragility verdicts; Figure 5-8b.
- **What would satisfy me.** Two ablations: quantize A2 with groups along the other axis, and with per-role-optimal 2-D tiles (e.g. 128×1 blocks valid for both orientations, or square 16×8 blocks). Also quantize only the FFN or only the attention matrices of A2. The report already says "which matrices make A2 fragile is not tested". That test costs minutes.
- **Severity 4.**

### Q3. Why compare a training-time constraint (W+Wᵀ) with post-training quantization only? What about quantization-aware training, or a ternary/low-bit model trained from scratch?
- **Why it hurts.** W+Wᵀ is trained in. The fair matched-memory competitor is a model trained under its memory constraint: QAT int4, or BitNet-style ternary at small scale. Comparing it only with RTN-PTQ is the most favourable baseline you could have chosen for W+Wᵀ. Even so, W+Wᵀ wins one cell. A jury will ask whether it would win any cell against QAT.
- **Where.** Ch2 "Post-Training Weight Quantization"; Ch5 §5.6; Ch6 point 4.
- **What would satisfy me.** At minimum a paragraph that names the stronger baselines (QAT, GPTQ/AWQ, BitNet b1.58) and says which direction each would move P2. Better: a short QAT int4 fine-tune of the 124M A0 branch at 640 from its stored base.
- **Severity 4.**

### Q4. Where are the other structural compression baselines at exactly 50%: low-rank factorisation and 2:4 sparsity?
- **Why it hurts.** You position W+Wᵀ among five compression families, then compare it only with looping and RTN. Low-rank W = UV trained from scratch at the same stored count is the obvious architecture-level competitor. 2:4 semi-structured sparsity removes exactly 50% and has hardware support, which W+Wᵀ lacks. Without these, "W+Wᵀ is not a good way to shrink" is shown against the depth axis only.
- **Where.** Ch2 §2.1 (families) and Table 2-2; Ch1 Contributions ("not a better use … than the unshared model, looping or quantization"); Ch6.
- **What would satisfy me.** One L8 run of a rank-r factorised A0 at 12.59M stored. SparseGPT 2:4 on the stored L16 A0 checkpoints is post-hoc and needs no training. Or an explicit scoping sentence: "we did not compare with low-rank or sparse models".
- **Severity 4.**

### Q5. Halving depth costs a dense L8 about 12% (Figure 5-4, ceiling bar −10.71% read backwards). W+Wᵀ costs 14.4% for the same halving and doubles the compute. So is the extra compute on tied weights worth less than nothing?
- **Why it hurts.** By your own numbers, simply throwing away half the layers (L4-A0) beats keeping all eight layers with tied transposes (L8-A2 is +2.16% vs L4-A0). That is a stronger and stranger finding than "it costs 14%". It says the W+Wᵀ constraint actively hurts. The report frames the cost as "a price on capacity" but never benchmarks that price against the dense scaling slope. The 0.24–0.29%/% is about the same as the dense price, so the transposed use buys no capacity back.
- **Where.** Ch5 Exp 4 "price on capacity", Exp 6, Figure 5-2 vs Figure 5-4; Ch6 point 1.
- **What would satisfy me.** An argument, using numbers you already have. Put the dense price per % (from L4/L8/L16 A0) on Figure 5-2 as a reference line. Then state plainly whether W+Wᵀ's extra compute has positive, zero or negative value.
- **Severity 4.**

### Q6. Why HaLViT's attention pairing (K with V, Q with O)? The natural analogue of the FFN up/down pair is V with O.
- **Why it hurts.** In the FFN you tie an up-projection to its own down-projection. In attention, the value/output (OV) circuit is the up/down pair. Q/K is the bilinear score pair, where tying gives symmetric attention, a known and studied variant. Your pairing ties K to V across heads (you note that heads do not line up) and Q to O per head. The "attention is cheaper than FFN" inversion may be specific to this pairing.
- **Where.** Ch4 "W+Wᵀ Intra-Layer Sharing (A2)" (head alignment paragraph); Ch5 Exp 4.
- **What would satisfy me.** A justification: fidelity to HaLViT is a valid answer if stated as the reason. Better, one L8 run each of the pairings O = Vᵀ and K = Q. Also a head-aligned K/V tying.
- **Severity 3.**

### Q7. Your shared FFN, Wᵀ·GELU(Wz), is the gradient of a scalar potential. Its Jacobian Wᵀ·diag(GELU′)·W is symmetric. Isn't that the mechanistic explanation you were looking for?
- **Why it hurts.** You measured "rotation share exactly 0 for W+Wᵀ FFNs" and then said the S/A argument "does not explain" the loss, because the transposed-loop predictions failed. But a hard restriction to conservative vector fields (no rotational component) is a clean, testable reason for a capacity loss. HaLViT's column-space argument ignores it. The examiners will ask whether you saw this.
- **Where.** Ch1 "The Research Question" (column-space argument); Ch2 HaLViT section; Ch5 Exp 7, Table 5-10 prediction 4.
- **What would satisfy me.** A paragraph that separates "the transposed loop failed for unknown reasons" from "the W+Wᵀ FFN is constrained to symmetric Jacobians". Possibly a cheap test: W+Wᵀ plus a small learned skew term, or Wᵀ·D·GELU(Wz) with a learned diagonal D.
- **Severity 3.**

### Q8. Did you verify your W+Wᵀ implementation against HaLViT's own code and setting?
- **Why it hurts.** Your ViTs reach 31–41% top-1 against HaLViT's 78.8%. You never show that your code reproduces any HaLViT number. If there is an implementation difference (initialisation, normalisation placement, a scale between the two uses, biases, HaLViT's hierarchical PVT-style backbone), "it transfers but does not pay" reads differently.
- **Where.** Ch5 §5.3 (the domain section); Ch6 Acknowledgements (HaLViT code received); Ch5 "Relation to HaLViT".
- **What would satisfy me.** A short equivalence test (as you did for the lm-eval adapter): your block against HaLViT's block on identical weights and inputs. Or a list of the differences between the two implementations.
- **Severity 4.**

### Q9. Your ViT study runs exactly in the under-trained, capacity-bound regime where your own hypothesis says W+Wᵀ should lose. How can it rule out the domain?
- **Why it hurts.** At 10 passes, 112 px and weak augmentation, every arm is capacity-bound (no arm overfits, best checkpoint at the last step). The data-reuse hypothesis predicts a big W+Wᵀ cost there. So the ViT study confirms the hypothesis's prediction. It does not separate domain from regime. The verdict "the language negatives generalise; HaLViT's gain is attributable to recipe" is circular at this setting. It is also one seed, with the follow-up-seed trigger fired but not run.
- **Where.** Ch5 §5.3 Verdict; Ch1 Contribution 3 ("the language domain does not explain the difference"); Ch5 "Relation to HaLViT".
- **What would satisfy me.** Scope the sentence: "under an under-trained recipe, vision behaves like language". Ideally add one long-schedule ViT pair, or the six follow-up runs the pre-registration asked for.
- **Severity 4.**

### Q10. At 124M the cost is about 28% near Chinchilla-optimal, against about 12–13% at L16. Doesn't that contradict H-S ("cost shrinks with scale")?
- **Why it hurts.** Your headline scaling slope (−1.28 points per doubling) comes from a depth-only ladder at fixed width, under cosine. The 124M point, with a different width, batch and schedule, sits far above the line at comparable tokens per parameter. You explain this by optimizer steps (Figure 5-6b), but that view is post hoc and not pre-registered. A reader can't tell whether size helps, hurts or does nothing.
- **Where.** Ch5 Exp 3, Figure 5-1; Exp 14; "The Three Studies Together", Figure 5-6; Summary ("falling only slowly with size").
- **What would satisfy me.** Say explicitly that the 124M result is not on the H-S line and that H-S is scoped to depth at width 512. Remove "falling with size" from the Summary unless it is qualified.
- **Severity 3.**

### Q11. The 124M plateau rests on three points, one seed, a learning rate tuned for A0, and a borrowed noise band. Why should I believe "levels off near 15%" rather than "A2's learning rate is wrong at 124M"?
- **Why it hurts.** A2 has a third fewer parameters, tied gradients from two roles, and no residual scaling. Its optimal peak LR may differ. Under WSD the constant-LR phase decides the plateau. The rehearsal already showed the schedule moving the cost by 1.7 points. ε = 0.24 comes from a different size, schedule and corpus build.
- **Where.** Ch5 Exp 14 Verdict; Contribution 4; Ch6 point 3 and Future Work.
- **What would satisfy me.** One extra cooldown branch for A2 from the stored 320 base at 2× and ½× the LR. It costs a few GPU-hours and uses your branch-base design for exactly this. Otherwise soften "levels off" to "slows to 0.47 points per doubling, one seed, one LR".
- **Severity 4.**

### Q12. Why measure cost as relative perplexity rather than an effective parameter count?
- **Why it hurts.** For a compression audience the natural unit is: "the A2 model with 42.5M stored weights performs like a dense model with N_eff parameters". You have a dense ladder and a dense token curve, so you could fit it. Relative perplexity is not comparable across corpora with very different base perplexity (WikiText ~26, FineWeb ~45), yet Table 5-18 and Figure 5-6 compare it across them.
- **Where.** Ch3 Evaluation Criteria (definition of g); Table 5-18; Figure 5-6.
- **What would satisfy me.** Report the loss difference in nats next to g, plus N_eff or "effective compression ratio" from the dense A0 points. You already compute the token-equivalent (10×) for zero-shot, so do the same for parameters.
- **Severity 3.**

### Q13. Is there any setting where W+Wᵀ is the right tool: training memory, communication, fine-tuning?
- **Why it hurts.** You show that W+Wᵀ loses at inference storage, but it has advantages quantization lacks. AdamW state and gradients for non-embedding weights are halved during training. Federated or distributed updates send half the bytes. A2 checkpoints are smaller to fine-tune. The report evaluates only the one axis where PTQ is strongest. A defence answer of "we didn't think about it" would be weak.
- **Where.** Ch1 Motivation (training and fine-tuning in constrained settings is named as a motivation); Ch5 Memory Accounting; Ch6.
- **What would satisfy me.** A paragraph with the training-memory numbers from Table 4-1: optimizer state per arm in bytes. Then state whether any constrained-training scenario changes the verdict.
- **Severity 3.**

### Q14. At decode time W+Wᵀ reads the same W twice per layer. What real memory-bandwidth or latency saving does it give on an edge device?
- **Why it hurts.** Small-batch decode is bandwidth-bound. Unless W stays in cache between its two uses (it does not, at 124M sizes, on most edge SoCs), W+Wᵀ moves as many bytes per token as A0, while int8/int4 halve or quarter them. Packed int4 kernels (Marlin-, GGML-style) also fix a layout per orientation. Supporting Wᵀ would need a second packed copy or a slower kernel, which could cancel the storage saving. So "8-bit wins" understates the gap for deployment.
- **Where.** Ch5 "Memory Accounting", Table 5-7; Summary; Ch2 Quantization.
- **What would satisfy me.** An argument: deployment is out of scope, but bytes moved per token should be stated per arm next to bytes stored. A one-line llama.cpp/PyTorch latency measurement would be a bonus.
- **Severity 2.**

### Q15. Your composability claim rests on one seed of A1 and A3 and an "approximately additive in log-perplexity" statement with no number. Is the sub-question really answered?
- **Why it hurts.** Ch2 names composability as one of three research-gap questions, and Ch1/Ch2 say the project "addresses all three". The evidence is a single seed with no additivity residual shown and no noise band.
- **Where.** Ch5 Exp 1 Verdict; Ch2 "The Research Gap" item 3.
- **What would satisfy me.** Show the numbers (log ppl of A1, A2, A3 against A0, and the residual) and call it suggestive at one seed. Better still, two more seeds of A1 and A3 at L8 (about 2 h each locally).
- **Severity 2.**

### Q16. How do you relate to MobileLLM, which reported at the same 125M scale that block-wise weight sharing improves accuracy at fixed storage?
- **Why it hurts.** MobileLLM (Liu et al., ICML 2024) studied exactly sub-billion decoders and immediate block-wise repetition, which is your looping finding. Takase & Kiyono (2021) compared cross-layer sharing patterns in transformers. Neither is cited. A compression reviewer will see a gap in related work at exactly your scale.
- **Where.** Ch2 "Looped Transformers" and Table 2-2; Ch5 Exp 6.
- **What would satisfy me.** Citations and one sentence each. Then position your looping result as a controlled replication, not a discovery, which is what the report already says looping is.
- **Severity 2.**

### Q17. The p-hop H-L verdict at 20k steps passed by 0.9 points over 2 SE with one seed at −1.2. Isn't the reasoning claim weaker than the abstract suggests?
- **Why it hurts.** "Looping beats W+Wᵀ … on synthetic reasoning" appears in the Summary and Contribution 3 with no qualifier. It rests on one informative level of one task, plus a rerun at 80k steps. The rerun is convincing, but it covers the depth-2 arms only.
- **Where.** Ch5 Exp 10; Summary; Contribution 3.
- **What would satisfy me.** Lead with the 80k result (9.1 points in every seed), and say "one task, one informative difficulty" in the Summary.
- **Severity 2.**

### Q18. Embeddings are 39M of the 124M parameters, and both arms keep them at full precision. What is the end-to-end size reduction a user actually gets?
- **Why it hurts.** "Halving the layer weights" sounds like 2×. For the full 124M model it is 124.3M → 81.9M (−34%), and all matched-memory tables count only linear weights. A compression reader wants whole-file bytes. Embedding quantization or factorisation (ALBERT-style, which you cite) would hit the largest single tensor and apply to both arms.
- **Where.** Summary; Table 4-1; Table 4-4; Ch5 §5.6.
- **What would satisfy me.** One column of total checkpoint bytes per arm and precision. Say that embedding compression is orthogonal and untested.
- **Severity 2.**

## 2. Weak spots in the report

1. **Ch6 contradicts Ch5 on the data-reuse hypothesis.** Ch6 "Answer" says "Our reading of why HaLViT succeeds … is the data-reuse hypothesis" and that results "support the direction". Ch5 "Relation to HaLViT" says the mechanism the hypothesis proposed "is not what we observe": A0 never saturates, and the fall happens without repetition. *Fix:* make Ch6 say what Ch5 says: training length explains part of the gap; the data-reuse mechanism itself was not supported.

2. **The transposed loop is described two different ways.** Ch4 defines `t`/`n`/`a` as the residual update of the transposed pass multiplied by +1, −1 or α. Ch5 Exp 7 says "`t` uses W + Wᵀ on the second pass, `n` uses W − Wᵀ". Those are different models. *Fix:* use one definition, the one the code implements, in both chapters.

3. **The capacity-price range is quoted selectively.** The Summary, Contribution 2 and Ch6 say "0.24–0.29% per 1%". The L4 replication gives 0.248–0.336, and the per-sublayer ordering flips between L4 and L8. *Fix:* quote 0.24–0.34 over both rungs. Say the ordering is not stable across rungs, and that the pattern rests on two rungs, no L16.

4. **Experiment numbering is inconsistent.** Ch5 opens with "experiment numbers (1 to 15)" and Ch6 says "15 experiments". Ch3 and Ch4 refer to "Experiment 16" (124M quantization), which has no number in Ch5. There is also no Experiment 15 heading (the zero-shot section is presumably 15). *Fix:* number every Ch5 section heading and make the counts agree.

5. **Unresolved TODOs are in the text.** Ch3 (author split), Ch4 (L4 decomposition hardware), Ch5 (HaLViT 300 vs 600 epochs). *Fix:* resolve them or delete them before submission. A jury reads them as unfinished work.

6. **The quantization section has no absolute numbers.** Table 5-23 gives only relative cells, so the reader can't sanity-check the 24% and 61% int4 losses against known GPT-2 behaviour. Table 4-4's bold cells are not explained. *Fix:* add bf16/int8/int4 perplexities per arm and the GPT-2 124M reference under the same quantizer. Add a one-line caption key for the bold cells.

7. **The 124M int4 win is in the Summary without its conditionals.** "The one matched-resource comparison W+Wᵀ wins" appears without "RTN only, one seed, at ≥160 tokens/param". *Fix:* carry those three qualifiers into the Summary and Contribution 5, as Ch5 does.

8. **The ViT absolute accuracy is never set against HaLViT's.** Ch5 §5.3 reports 31–41% top-1 without saying it is about 40 points below the setting it is meant to explain. *Fix:* one sentence plus a row in Table 5-12 with HaLViT's reported numbers, marked "different recipe". Scope the "domain does not explain it" verdict to under-trained recipes (see Q9).

9. **Exp 5's gate verdict has no noise band.** "+2.41%" against a 2% gate compares a three-seed mean with a one-seed comparator, and no SE is given. *Fix:* state the seed SE (≈0.3 from the ladder) and say the gate is missed by about one SE, not decisively.

10. **Figure 5-6 overlays curves from different schedules.** WSD and cosine share one axis with only the legend to tell them apart, and the 1.7-point WSD offset is not drawn. *Fix:* draw the offset (shaded band or dashed shifted curve) or annotate it on the plot. Mark panel (b) "descriptive, not pre-registered" in the caption.

11. **Related work is missing the closest neighbours.** Missing: MobileLLM (block-wise sharing at 125M), Takase & Kiyono 2021 (sharing patterns), Press & Wolf 2017 (embedding tying, the origin of tying W and Wᵀ in LMs), tied-weight autoencoders (the classic Wᵀ decoder), QAT/BitNet, and low-rank pretraining. *Fix:* add a paragraph in Ch2 and one row in Table 2-2.

## 3. What I found convincing

- The paired, pre-registered design is exemplary for an undergraduate project. Same seed, same data order, a rule fixed in advance, and failed predictions scored openly. The withdrawn-claims section raises my trust in everything else.
- The iso-storage and matched-compute framing (Exp 6, Table 5-8) is the right comparison, consistent across seeds, and stated with its KV-cache caveat. Keep it central.
- The 124M WSD branch design is efficient, and so is the reproduction gate before every evaluation-only study (stored perplexity reproduced to the 4th digit). The lm-eval adapter equivalence check is the same. This is engineering I would accept at a workshop.
- The zero-shot "A2 at 640 ≈ A0 at 64" result turns a perplexity gap into a capability statement that non-specialists understand. Keep that sentence.

## 4. Verdict

This is a careful, honest and unusually well-controlled negative result. Its core claim survives my attack: W+Wᵀ costs about 12–15% perplexity in GPT-2-style decoders up to 124M, and at fixed storage it loses to the unshared model and to looping. The pre-registration and the withdrawn claims deserve credit. My concerns sit at the compression edge, where the report claims more than its baselines support. The quantization comparison uses only the weakest PTQ method, with a grouping that may itself cause A2's "fragility". The 124M int4 "win" may be an artefact of an unusually lossy RTN. Low-rank and sparse baselines at 50% are missing. The ViT study cannot rule out the domain, because it runs in the regime where the authors' own hypothesis predicts a loss. None of this overturns the main answer, but some of it would change the Summary's sentences. If the authors fix the text inconsistencies, run the GPT-2 RTN sanity check, run the grouping-axis ablation, and scope the ViT and plateau claims, I would grade this in the top band for a Design II project. If they defend the int4 win and the domain verdict as stated, I would mark them down on those points.
