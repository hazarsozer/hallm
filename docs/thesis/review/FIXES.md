# Report fixes from mock jury r1

Problems in the draft report (`docs/thesis/report/*.md`, figures in `docs/thesis/figures/`), deduplicated across the
eight personas, sorted by expected impact on the grade. Each item says where the problem is, what it is, and what
*kind* of fix it needs. It deliberately does not supply replacement text: the faculty guideline prohibits
generative-AI writing of the report, so the wording is yours. Line numbers are as of 2026-12-14.

Kinds: **correct** (a number or statement is wrong), **scope** (a claim says more than the evidence), **add-existing**
(a comparison or number that is already in the result files), **figure**, **restructure/cut**, **format**.
Effort: S (under an hour), M (a few hours), L (a day or more, or needs new runs).
Personas: cmp = compression, scl = scaling, sta = statistics, hal = halvit, thy = theory, sys = systems,
crs = course, out = outsider.

The cluster numbers point into QUESTION-BANK.md.

---

## A. Content fixes, by grade impact

### F01. Ch6 contradicts Ch5 on the data-reuse hypothesis
- **Where:** Ch6 "Answer to the Research Question", paragraph after item 4 (06-conclusions.md l.58–61) against Ch5
  "Relation to HaLViT and the Data-Reuse Hypothesis" (05-results.md l.768–773).
- **Problem:** Ch6 calls data reuse "our reading of why HaLViT succeeds"; Ch5 says the mechanism it proposed is not
  what was observed (A0 still improving at every longest budget; Exp 12 falls without repetition). The evidence
  supports Ch5's position. Every content reviewer lists it.
- **Fix kind:** scope (make Ch6 consistent with Ch5); optionally cite data-constrained scaling (Muennighoff et al. 2023)
  for the many-pass future-work item. **Effort S.** **Raised by:** thy, hal, scl, out, cmp, sta, sys. Cluster 22.

### F02. The ViT verdict goes past its own pre-registration
- **Where:** Ch5 §"Is It the Domain?" Verdict (05-results.md l.419–422), Caveats (l.438–439); Contribution 3
  (01-introduction.md l.105–108); Ch5 Discussion (l.768–769); Summary l.18.
- **Problem:** the pre-registration says no verdict is claimed from the one-seed pass and the fired trigger is the
  only path to one (`docs/superpowers/specs/2026-09-18-vit-pass-matched-design.md` l.159, l.287–288). The trigger
  fired; the six runs were not launched; the report states a verdict and attributes HaLViT's gain to "recipe, scale or
  augmentation". Separately, domain is confounded with training regime (10 passes, every arm best at its last step).
- **Fix kind:** either run the six seeds (EXPERIMENTS.md E5, ≈5.3 GPU-h) and keep a verdict, or scope it to a
  one-seed descriptive ordering under a short recipe and remove the causal attribution. Either way list the regime
  confound in the caveats. **Effort S (scope) / M (runs).** **Raised by:** cmp, sta, hal, out, scl. Cluster 13.

### F03. "Levels off near 15%" is presented as the result
- **Where:** Summary l.19–20; Contribution 4 (01-introduction.md l.111–117); Ch5 Exp 14 Verdict (05-results.md
  l.530–534, bold); Ch5 l.563–564; Ch6 item 3 (06-conclusions.md l.46–49, bold).
- **Problem:** the registered verdict is "shrinks"; "levels off" is a post-hoc reading of three single-seed, correlated
  points (slope −0.47, 95% CI about [−2.9, +2.0] with one df). "Would not reach 2% in any trainable budget" is the same
  kind of extrapolation Exp 3 calls unsound.
- **Fix kind:** scope (label exploratory wherever it appears; keep "shrinks" as the verdict); add-existing (a floor fit
  g∞ = 14.5 and the slow-decay alternative, both computable from Table 5-17, see cluster 5); drop or qualify the "any
  trainable budget" phrase. **Effort S–M.** **Raised by:** scl, sta, hal, out, cmp. Cluster 5.

### F04. The one W+Wᵀ win is headlined without its conditions
- **Where:** Summary l.21–23; Contribution 5 (01-introduction.md l.118–124); Ch6 item 4 (06-conclusions.md l.53–56);
  Ch5 "Quantization at 124M" (05-results.md l.688–720); Table 5-23.
- **Problem:** the P2 flip depends on plain symmetric RTN int4 (no zero-point, absmax fp16 scale, no clipping, g128),
  one seed, ≥160 tok/param, and perplexity only. The Summary drops these qualifiers. The hedge runs one way (Q104).
  The int4 grouping axis differs between A2's two roles (`src/hallm/quant.py` l.41 with `sharing.py` l.63–64), an
  uncontrolled confound in the fragility verdict. Table 5-23 has no absolute perplexities, so the 24%/61% losses
  cannot be sanity-checked.
- **Fix kind:** scope (carry the conditions into Summary and Contribution 5; name the group-axis confound next to the
  fragility verdict); add-existing (absolute bf16/int8/int4 perplexities per arm from `results/quant124m/*.json`);
  ideally run E1 before the jury. **Effort S (text) / M (with E1).** **Raised by:** cmp, sys, scl, out, hal, sta, thy.
  Clusters 4, 11.

### F05. Size trend overstated: "predictable", "falling only slowly with size"
- **Where:** Summary l.16 and l.25 ("predictable"); Contribution 1 (01-introduction.md l.90–95); Ch5 Exp 3 Verdict and
  Caveats (05-results.md l.87–101); Ch5 Discussion l.751–752.
- **Problem:** the ladder is depth-only at width 512, one token budget, cosine; the 124M point does not continue it on
  any alignment (22.60% vs 12.16% at 32 tok/param; 15.99% vs 15.13% at ~40–50k steps). The reported slope CI treats nine
  pseudo-replicated points as independent; on rung means it crosses zero ([−3.9, +1.3]); within-seed slopes keep the
  sign (CI [−2.01, −0.56]). The 18B crossing is in the body although called unsound.
- **Fix kind:** scope (H-S to the width-512 depth ladder, one recipe; say the 124M point does not follow it); correct
  (report an interval that respects the seed structure); restructure (move the 18B crossing to a footnote or drop).
  **Effort S.** **Raised by:** sta, cmp, scl, thy, sys. Cluster 6.

### F06. The dense-halving comparison and the effective-parameter view are missing
- **Where:** Ch5 Exp 4 "What the decomposition suggests" (05-results.md l.140–145), Table 5-4, Figure 5-2
  (`f3-cost-per-storage.png`); Contribution 2; Ch6 item 1.
- **Problem:** the report never sets W+Wᵀ's price (0.29 per % at L8, 0.26 at L16) against the dense model's own price
  for the same halving (L8→L4 +12.0%, 0.24 per %; L16→L8 +8.6%, 0.17 per %; `results/runs/L{4,8,16}-A0-*.json`).
  Expressed as effective parameters, a stored A2 parameter is worth 0.86–0.89 of an unshared one at 12.6M and 0.67–0.77
  at 25.2M (three seeds), falling with size while g falls. "A price on capacity" reads as a property of W+Wᵀ when it is
  at least the dense price.
- **Fix kind:** add-existing (a reference row or line for the dense price in Table 5-4 / Figure 5-2, with the compute
  difference; optionally ρ per rung); scope "price on capacity". **Effort S–M.** **Raised by:** cmp, hal, out, scl, thy.
  Clusters 7, 8.

### F07. The LR probe is read one-sidedly
- **Where:** Ch5 Exp 5 Result (05-results.md l.208–212); Threats "One recipe" (l.788–790); Ch4 l.195–198.
- **Problem:** A2 improved at 2× (29.68 → 29.43) and its optimum is not bracketed (½×: 31.59); A0 is best at 1×. The text
  says the smaller tax "comes mostly from A0 getting worse". At each arm's best probed LR the L8 cost is 12.9%.
- **Fix kind:** correct (state both arms at three rates, A2's unbracketed optimum, best-vs-best cost); scope the 124M
  plateau to the GPT-3 Small recipe. **Effort S.** **Raised by:** scl, hal, cmp, out, crs, thy. Cluster 3.

### F08. "0.24–0.29% per 1%" and "2% buys 8.4%" are quoted selectively
- **Where:** Summary l.16–17; Contribution 2 (01-introduction.md l.96–102); Ch5 l.140–145; Ch5 Discussion l.752–754;
  Ch6 item 1.
- **Problem:** the range is L8 only; L4 gives 0.248–0.336 and the sublayer ordering flips (Table 5-5). 8.4% divides 2 by
  0.237, a line through the origin below the smallest measured storage fraction (16.7%).
- **Fix kind:** correct (both rungs' ranges); scope (8.4% as an extrapolation). **Effort S.** **Raised by:** cmp, scl,
  thy, sta, hal. Cluster 15.

### F09. The column-space argument is repeated without its limit; the tie's constraint is never stated
- **Where:** Ch1 "The Research Question" (01-introduction.md l.32–34); Ch2 l.133–137, Table 2-1 "Justification",
  Research Gap item 1 (02-background.md l.184–185 "transfers directly"); Ch5 Exp 7 l.289–293; Ch5 Discussion.
- **Problem:** Wᵀ annihilates the component of F(Wx) outside col(W), so the argument shows only that the map is not WᵀW.
  The tied FFN is a gradient field with symmetric Jacobian WᵀDW; the measured rotation share of 0 is forced by algebra,
  and the report presents it as descriptive. The attention ties are not justified by the argument at all.
- **Fix kind:** add-existing (a derivation, no runs: what the tie constrains in FFN and attention); scope the
  motivation. Optional measurement E2. **Effort M.** **Raised by:** thy, hal, cmp, sta. Cluster 9.

### F10. "Up to 124M … better uses of the same storage" is not measured at 124M
- **Where:** Summary l.25–26; Ch1 l.131–133; Ch5 Discussion l.761–763.
- **Problem:** looping and iso-storage unshared models were measured only up to 50.35M non-embedding parameters; the 124M
  pair compares A2 only with A0.
- **Fix kind:** scope (say where each comparison was measured); add-existing (the Pareto argument from Table 5-19 and
  `results/quant124m/`: A0@64 int8 ≈ A2@640 bf16 in bytes, equal on benchmarks, 3.7% worse in perplexity, a tenth of the
  training tokens). **Effort S.** **Raised by:** scl, sys, hal. Cluster 1.

### F11. The reason given for dropping 1/√(2L) is too strong
- **Where:** Ch4 "The Base Model" (04-method.md l.22–23); Ch5 Exp 3 Caveats (05-results.md l.99–101).
- **Problem:** "cannot be scaled" is true of weight-init scaling, but a fixed branch multiplier scales the residual write
  without touching the queries. The omission also began as a deferral (`src/hallm/model/gpt.py` l.8–10). It moves the
  A0 baseline away from GPT-2 on a ladder whose variable is depth.
- **Fix kind:** correct (state the alternative and why it was not used); scope H-S and ρ accordingly. Optional E7.
  **Effort S.** **Raised by:** thy, scl, hal. Cluster 14.

### F12. Noise bands: SE of a three-seed mean used as a single-run band; "± SE" with n = 3
- **Where:** Table 3-3 (124M row and quantization row); Ch4 Experimental Protocol (04-method.md l.384–386, l.366–367);
  Ch5 Exp 14 setup (l.515–516); "Quantization at 124M" setup (l.693–694); Tables 5-3, 5-15, 5-16, 5-21, 5-22.
- **Problem:** ε = 0.24 is the SE of a three-seed mean; a single run's noise is the SD (≈0.42); comparing two single
  values needs ≈1.2 points. With n = 3, "± SE" invites a 95% reading that needs t(2) = 4.30; |t| > 2 at df 2 is p ≈ 0.18.
  No headline verdict changes (cluster 12), but the rule statement is wrong, and the 160 tok/param int4 fragility cell
  (14.87 vs 15.2) is "undecided" rather than "no difference".
- **Fix kind:** correct (state the band properly and say verdicts survive); scope the marginal verdicts. **Effort S.**
  **Raised by:** sta, scl, crs. Cluster 12.

### F13. Withdrawn-claim count disagrees across chapters
- **Where:** Ch1 l.135–136 ("Two claims"), Ch4 l.409 ("the two withdrawn claims") vs Ch5 §Withdrawn Claims (six items)
  and Ch6 l.40 ("six retracted claims").
- **Fix kind:** correct; separate claim withdrawals from corrections (val/test label, pass count). **Effort S.**
  **Raised by:** all except crs flagged it; crs gap 7.

### F14. Experiment numbering and order
- **Where:** Ch5 l.3 ("1 to 15"); Ch6 l.39 ("15 experiments"); Ch3 l.231 and Ch4 l.368 cite "Experiment 16"; zero-shot
  (Exp 15 in RESULTS.md) and 124M quantization (Exp 16) have no numbered heading in Ch5; reading order 1, 2, 3, 4, 8, 5,
  6, 7, 10, 9, 11, 12, 14, 13; Table 4-2 says numbers "follow RESULTS.md", which the jury cannot see.
- **Fix kind:** restructure (number every Ch5 study in reading order; mapping to the results log in an appendix).
  **Effort S–M.** **Raised by:** crs, cmp, scl, sta, hal, thy, sys, out.

### F15. Transposed-loop definition conflicts between chapters
- **Where:** Ch4 l.85–86 (residual update × +1 / −1 / α on transposed weights) vs Ch5 Exp 7 setup l.262–263 ("`t` uses
  W + Wᵀ", "`n` uses W − Wᵀ"). The code implements Ch4's version (`gpt.py` l.26–28, l.48–55).
- **Fix kind:** correct (one definition, the code's). **Effort S.** **Raised by:** cmp, thy, out.
  (Q036 also asks for the linearisation point of the S/A argument.)

### F16. p-hop overstatement and narrow H-L verdict
- **Where:** Ch5 Discussion l.754–756 ("at equal stored weights it loses to the unshared model … on p-hop reasoning");
  Contribution 3 (l.108–109); Ch5 Exp 10 verdicts (l.322–336).
- **Problem:** on p-hop W+Wᵀ beats the same-storage unshared model at every level (Table 5-11; H-C supported for every
  shared arm). The 20k H-L pass is narrow (t = −2.21, p ≈ 0.16); the 80k rerun carries the claim. The validity check
  saturated at 100% and could not fail as intended.
- **Fix kind:** correct (the Discussion sentence); scope (lead with the 80k result; call the check uninformative).
  **Effort S.** **Raised by:** out, sta, cmp. Cluster 23.

### F17. Composability claimed from one seed; super-additive residual called additive
- **Where:** Ch5 Exp 1 Verdict (05-results.md l.35–37); Exp 4 H-M2 verdict (l.136–137) and Caveats (l.149–150); Ch2
  Research Gap item 3 and "addresses all three" (02-background.md l.194–197); Table 2-2.
- **Problem:** A3 is one seed; its log-ppl excess over A1 + A2 is +0.065 nats (+6.7%). H-M2's residual is positive in all
  three seeds (mean 1.66, t ≈ 4.1).
- **Fix kind:** correct (report the excess and its sign); scope (one seed, one size, k = 1). **Effort S.**
  **Raised by:** thy, sta, hal, cmp. Cluster 28.

### F18. "Ten times the training" and "30 of 30"
- **Where:** Summary l.20–21; Contribution 6 (01-introduction.md l.125–129); Ch5 Zero-shot Reading (l.619–624); Ch6
  item 3 (l.48–49); Table 5-20 caption.
- **Problem:** perplexity interpolation gives ≈7× (A2@640 ≈ A0@89); benchmarks bound it at ≤10× (A2@640 is above
  A0@64 on all five), i.e. 4–10×. The 30 cells are one seed pair; "2 SE" uses the per-model SE, not the SE of the
  difference.
- **Fix kind:** correct (the factor and its range); scope (one seed pair, item-level uncertainty); add-existing
  (paired or √2-scaled SE). **Effort S.** **Raised by:** sta, out, scl, hal. Cluster 29.

### F19. HaLViT's own cost: source, comparison type and units
- **Where:** Ch2 l.150–156 ("about one point of top-1 at 2× compression"); Ch5 l.351 ("HaLViT reports a small cost …
  our language models pay 12–15%"); TODO at Ch5 l.777–778; Ch2 HaLViT FFN equation with b₁, b₂ (l.139–141) while our
  models have no biases; no description of HaLViT-T²'s block.
- **Problem:** the headline HaLViT number is cross-architecture (HaLViT-T² vs PVTv2-B1); the one-point figure matches the
  ResNet50 pair; it is compared with our same-shape cost rather than our iso-storage gap (+2.16% / +3.87%). The design
  docs' "−2.6 / −1.1 points" has no table reference.
- **Fix kind:** correct (from the HaLViT paper's tables, with comparison type); add-existing (a short difference list:
  architecture, biases, pairing and head split, recipe); map HaLViT\* onto A1/A3. State the attention pairing as
  HaLViT's choice (Q009). **Effort M.** **Raised by:** hal, thy, out, cmp. Clusters 16, 18, 30.

### F20. Advisor's co-authorship of HaLViT not disclosed in the text
- **Where:** Ch1 (no mention); Acknowledgements (06-conclusions.md l.96–100); only `references.bib` l.5 shows it.
- **Fix kind:** add (one disclosure, with the pre-registration as the independence safeguard). **Effort S.**
  **Raised by:** out, hal. Cluster 17.

### F21. Partial sharing left out of the headline; A2attn "recommended" then fails its gate
- **Where:** Ch6 l.35 ("at least 12% … at every size"); Exp 4 recommendation (05-results.md l.137–138); Exp 5 gate
  (l.205–214); Table 5-8 `L10-A2attn` row.
- **Problem:** "at least 12%" holds for full A2 only (A2attn 3.97% at L8); L10-A2attn is +0.16% with split signs while
  storing 4% more. The Exp 5 gate compares with an L7 that stores 5% more, one seed vs a three-seed mean, no band. Ch6's
  "at least 12% in test perplexity" also mixes splits (Exps 1–4 are validation).
- **Fix kind:** scope (separate full and partial sharing; reword the recommendation as cheapest-but-not-viable; state the
  split). **Effort S.** **Raised by:** hal, out, cmp, sta, thy. Cluster 15.

### F22. Tokens-per-parameter axis counts embeddings
- **Where:** Figure 5-6a (`f6-cost-vs-training-length.png`); definition paragraph Ch5 l.577–579.
- **Problem:** embeddings are 67% of L4's and 32% of 124M's parameters; L4 1× is ≈49 tokens per non-embedding parameter.
- **Fix kind:** figure (non-embedding variant or second axis) or justify the choice. **Effort M.** **Raised by:** thy,
  scl. Q088/Q094.

### F23. Figure 5-6b and the WSD offset
- **Where:** Figure 5-6b; Ch5 l.566–573; Ch6 Future Work first bullet.
- **Problem:** WSD and cosine curves share an axis without the 1.7-point offset drawn (on a cosine footing the 124M
  plateau would sit near 16.8%); a one-seed curve is styled like three-seed means; panel (b) is post-hoc.
- **Fix kind:** figure (draw the offset and the one-seed band; mark descriptive in the caption). **Effort M.**
  **Raised by:** sta, scl, cmp. Cluster 19.

### F24. No 124M quantization figure; Figure 5-4 mixes conventions
- **Where:** Figure 5-8 (`f9-quantization.png`, L16 only) though the 124M flip is in the Summary; Figure 5-4
  (`f4-fixed-storage.png`): left panel perplexity (lower better), right panel top-1 (higher better), no "n = 1" mark on
  the ViT panel; Figure 5-7 top row lacks x tick labels; Figure 5-5 in nats without explanation.
- **Fix kind:** figure (a 124M panel from `results/quant124m/`; annotate conventions and n). **Effort M.**
  **Raised by:** sys, out, sta.

### F25. Missing related work
- **Where:** Ch2 (02-background.md), Table 2-2; Research Gap (l.178–181).
- **Problem:** absent: MobileLLM (block-wise sharing at 125M), Takase & Kiyono 2021, Press & Wolf 2017 (embedding
  tying), tied-weight autoencoders, data-constrained scaling (Muennighoff et al.), μP, critical batch size (McCandlish
  et al.), QAT/BitNet, Kaplan/Chinchilla parameter counting (Pearce & Song; Porian et al.), low-rank pretraining; no date
  for the literature search behind "no published work". No scope sentence for the untested low-rank and 2:4 baselines.
- **Fix kind:** add (citations and positioning); scope (untested baselines). **Effort M.** **Raised by:** cmp, scl, out.
  Cluster 27.

### F26. Memory accounting is linear-weights-only and simulated
- **Where:** Table 4-1, Table 4-4, Ch5 "Memory Accounting" and §5.6; Summary ("store half the non-embedding weights").
- **Problem:** whole-model reduction at bf16 is 34% (124.34M → 81.87M); at the P2 point bf16 embeddings are ≈64% of the
  bytes. Quantization is simulated (dequantized, fp32 compute); no file was written.
- **Fix kind:** add-existing (total bytes per arm and precision; say "simulated"). **Effort S.** **Raised by:** sys,
  cmp. Q041/Q063.

### F27. Deployment motivation without deployment measurement; standard cited for unreported metrics
- **Where:** Ch1 l.5–9 (edge hardware, downloads) vs l.24–25 ("research only … no deployment work"); Ch3 l.68–72
  (ITU-T F.748.11, an accelerator benchmarking standard).
- **Fix kind:** scope (narrow the motivation to what is measured) or add a decode measurement (EXPERIMENTS E15).
  **Effort S.** **Raised by:** sys, out, cmp. Cluster 25.

### F28. Test/validation offset left open
- **Where:** Ch5 Exp 8 (l.170–172); Threats "Corpora and splits" (l.800–802).
- **Problem:** cause unknown; at 124M g also differs by 0.7–0.9 points between splits (outcome
  `docs/analysis/2026-11-23-124m-long-training-outcome.md` §1), so the split is not perfectly arm-neutral.
- **Fix kind:** add-existing (state the val/test g difference); optional split statistics (E12). **Effort S.**
  **Raised by:** sys. Cluster 26.

### F29. Compute reported as estimates and a lagging balance; throughput number
- **Where:** Ch4 "Compute" (04-method.md l.272–280); NFR-6 (03-requirements.md l.153–155); Ch4 l.250–251 ("about 409k
  tokens per second per arm").
- **Problem:** no actual A100-hours. From existing logs: 124M wall clock 70.2 h on one 4-GPU node (≤281 A100-h);
  94.3B tokens processed per arm (79.6B seen + 14.7B in cooldown branches) at a median 398.7k (A0) / 398.0k (A2) tok/s
  (Hub `metrics.jsonl`), ≈65.7 h per arm. 409k is the pre-run benchmark (spec 2026-11-19 l.33).
- **Fix kind:** correct (throughput); add-existing (one compute table with actuals; both token counts). **Effort S.**
  **Raised by:** sys, scl. Q030/Q060.

### F30. "Quantization was tested … at one size"
- **Where:** Threats "Alternatives" (05-results.md l.804).
- **Problem:** wrong: it was tested at L16 (Exp 13) and 124M.
- **Fix kind:** correct. **Effort S.** **Raised by:** found in synthesis.

### F31. Architecture limits understated
- **Where:** C5 (03-requirements.md l.47–50); Ch6 "Modern decoder components" (l.91–92).
- **Problem:** under GQA the K/V tie does not type-check (the Q/O and FFN ties still apply); with SwiGLU an up/down tie
  saves one third of the FFN, not half.
- **Fix kind:** scope. **Effort S.** **Raised by:** sys, scl. Q020/Q107.

### F32. Minor inconsistencies
- NFR-2 says checkpoints every 1000 steps (03-requirements.md l.142); the 124M trainer writes every 500
  (04-method.md l.429; `src/hallm/big/trainer.py` l.59). Scope NFR-2 per trainer.
- "The cost (in early experiments, the tax)" (05-results.md l.7): "tax" and "cost" alternate through Ch5; pick one.
- Exp 13 calls sharing "more fragile" at int8 for F = +0.025 points; add a practical-significance floor or say
  "detectable but negligible" in the verdict table itself (Table 5-22).
- Contribution 3 says "every pre-registered pair" for a one-seed ViT study; keep "one seed" in the same sentence.
- **Fix kind:** correct. **Effort S.** **Raised by:** crs, sta, scl, hal.

### F33. Pre-registration is asserted, not shown
- **Where:** Ch1 l.78–80; Ch4 Experimental Protocol (l.372–376).
- **Problem:** no table of study → prereg date → first run date → amendments (before/after data) → verdict. Deviations
  are scattered: ladder rule replaced after "inconclusive" (Ch5 l.90–92), WSD kept after a failed rehearsal (Ch4
  l.266–270), ViT trigger not run (F02), p-hop rerun after a narrow pass, 124M quantization pre-registered 82 minutes
  before its results (commits 8e93fc1, de192a7). The 124M-quant prereg commit is not on any remote branch.
- **Fix kind:** add-existing (one appendix table from the git log and specs). **Effort M.** **Raised by:** sta, out.
  Cluster 21.

---

## B. Format and course-rule items

Ordered by risk. Most come from the course reviewer (`r1/course.md` §2–3), who read `build/report.pdf` and
`build/report.docx`; the page-setup facts below are theirs and were not re-measured here.

### G1. Generative-AI rule
- **Where:** whole report; guideline §2 Remarks as quoted in `r1/course.md` (use of generative tools "STRICTLY
  prohibited"; grammar tools allowed).
- **Fact from the repository:** all 10 commits that touch `docs/thesis/report/` carry a "Co-Authored-By: Claude"
  trailer (`git log -- docs/thesis/report`); they are not pushed; the repository `hazarsozer/hallm` is public.
- **Fix kind:** a decision for the two of you with the advisor before submission: what the course allows here, and the
  submitted text written by you. If asked at the jury, answer truthfully. **Effort L** (rewriting is real work).
  **Raised by:** crs (Q013).

### G2. Design framing (principle 2)
- **Where:** Ch3 opening (03-requirements.md l.3–6, "a research investigation, not a deployed product"); Ch1 l.24–25.
- **Problems:** the report argues against its own design status; no requirements-verification table (FR/NFR →
  acceptance criterion → how verified → result; the evidence exists: NFR-1 0.91%, NFR-2 bit-identity tests and the
  four-job chain, NFR-3 hashes, NFR-5 two incidents fixed); constraints C1–C8 lack economic, environmental and
  legal/ethical types (numbers exist: CPU-hours and A100-hours, dataset licences); no design recommendation table.
- **Fix kind:** restructure. **Effort M–L.** **Raised by:** crs (Q139, Q050, Q086).

### G3. No figures before Ch5
- **Where:** Chapters 1–4 have no figures; the set starts at `f2-`.
- **Fix kind:** figure (mechanism: one block with W and Wᵀ in FFN and attention; the arms as block stacks; the 124M
  pipeline). Your own drawings. **Effort M.** **Raised by:** crs (Q122), out.

### G4. Page layout and preamble (guideline §1.2–1.3)
- US Letter instead of A4; margins not 2 cm top/bottom and 2.5 cm left/right (docx: 4.3 / 5.0 / 2.54 cm); body font
  LiberationSerif instead of Calibri 12 justified; no page numbers (top right; roman in preamble, arabic in body); no
  cover page, Table of Contents or Summary in the PDF; no List of Figures / Tables.
- **Fix kind:** format (take page setup from the faculty Word template). **Effort M.** **Raised by:** crs.

### G5. Leftover TODOs
- 03-requirements.md l.245 (contribution split), 04-method.md l.396–397 (which hardware the L4 decomposition was read
  against; this one touches a verdict), 05-results.md l.777–778 (HaLViT 300 vs 600 epochs).
- **Fix kind:** resolve or delete with a stated limitation. **Effort S** each. **Raised by:** all eight.

### G6. Contribution split
- **Where:** Ch3 l.242–245 (TODO); l.216 ("Hazar moved his focus to another project").
- **Fix kind:** add (a component × lead/support table agreed by both); neutral handover wording; say what came from the
  HaLViT authors' code. **Effort S.** **Raised by:** crs, out (Q116, Q131).

### G7. Length
- 73 body pages, 32 tables, 8 figures; the course reviewer targets 45–50. Their cut table (`r1/course.md` §3) moves
  supporting experiments (Exp 2, 5, 7, 8, ViT first pass), prediction scorecards (Tables 5-10, 5-14), per-seed tables and
  Table 4-2 to appendices, and merges the Ch5 Discussion into Ch6.
- **Fix kind:** restructure/cut. **Effort L.** **Raised by:** crs.

### G8. Table 4-2 unreadable in the PDF
- Eight narrow columns, words broken mid-token, rows split across pages (PDF pp. 29–30).
- **Fix kind:** format (appendix in landscape, or four columns). **Effort S.** **Raised by:** crs.

### G9. References and citations
- CSL lower-cases venue names; arXiv entries not in IEEE form; standards lost capitalisation; weak citations for
  knowledge distillation and tensor decomposition (no Hinton et al. 2015); PyTorch and main libraries not cited
  (principle 7).
- **Fix kind:** format + add. **Effort M.** **Raised by:** crs.

### G10. Engineering standards
- Stated twice (Ch2 "Engineering Standards" l.201; Ch3 l.66–81). ITU-T F.748.11 is an accelerator benchmarking standard
  used only for vocabulary; the third item is a checklist, not a standard. The reviewer suggests standards that shape the
  work (ISO/IEC/IEEE 29148 requirements, ISO/IEC 25059 AI quality model, ISO/IEC 23053, IEEE 754, dataset licences), each
  with what was applied where.
- **Fix kind:** restructure (one section, concrete use). **Effort S–M.** **Raised by:** crs, sys, out (Q121).

### G11. Deliverables and course mapping
- Repository and Hub names without URLs (Ch6 l.68); no mapping of skills to curriculum courses (principle 2); no impact
  paragraph (principle 3); no lessons-learned subsection.
- **Fix kind:** add. **Effort S.** **Raised by:** crs (Q085, Q106, Q145, Q059).

### G12. Readability for a non-specialist jury
- Terms used before definition: perplexity (Summary), non-embedding parameters, tokens per parameter, arm codes (A0–A3,
  A1u4, L4/L8/L16, V8, run IDs such as `L16-A2-s1337-fw1x`, "shape s30"), iso-storage/matched/ceiling, rotation share,
  P1/P2/m/F. Internal identifiers the jury cannot decode: `RESULTS.md`, `htdm01`/`htdmta`, `hallm.big`, "the decision
  log". The Contributions section opens with "The interim report listed expected results. This section states what was
  found instead", which the course reviewer reads as apologetic.
- **Fix kind:** format (glossary table before Ch5; plain names in the body; IDs in an appendix). **Effort M.**
  **Raised by:** out, crs.

## Added after E1 (2026-12-14 evening)
- **F-E1 (high).** Exp 16's "the one matched-resource comparison W+Wᵀ wins" is withdrawn by E1 (RESULTS Exp 17). Every
  place that states it must change: Summary, Contribution 5, Ch5 §5.6 (124M subsection), Ch6 "Answer" item 4.
