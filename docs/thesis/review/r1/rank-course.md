# Ranking (course TA view): pooled jury questions

Own questions skipped: Q013, Q034, Q048, Q050, Q059, Q061, Q078, Q085, Q086, Q091, Q106, Q116, Q117, Q121, Q122,
Q133, Q139, Q145.

Ranking lens: damage to the grade *if answered badly at the poster*, discounted when the report already holds the
answer. Questions that attack validity of the headline, research integrity or the pre-registration claim (the
report's main selling point) rank above purely technical extensions.

## 1. Top 15

| # | Id | Why it is damaging |
|---|---|---|
| 1 | Q137 | The report's own probe shows A2 *improving* at 2× LR while A0 degrades, and there is no LR check at 124M: a juror can argue the whole negative result is an untuned baseline, and the report has no number to refute it. |
| 2 | Q004 | No HaLViT number is ever reproduced with the team's code; if the implementation differs, "transfers but does not pay" is about a different mechanism. Hits validity of every chapter. |
| 3 | Q102 | The advisor co-authored the paper under test and this is not stated as such; an independence question at a department jury is an integrity question, and the answer must be ready and calm. |
| 4 | Q067 | The pre-registered 124M verdict is "shrinks", but Summary/Contributions headline the post-hoc "levels off near 15%"; this turns the report's main strength (pre-registration) into a liability. |
| 5 | Q001 | A verifiable written contradiction: Ch6 adopts the data-reuse mechanism that Ch5 Discussion says "is not what we observe". Easy to fix in text, indefensible if still printed. |
| 6 | Q028 | Verified in the text (05-results.md l.438): the ViT follow-up-seed trigger fired and the seeds were not run, yet a headline ("the domain does not explain it") rests on that one seed. A protocol deviation on a headline claim. |
| 7 | Q073 | The 124M flagship tests the A2-vs-A0 question the project abandoned in September, with no iso-storage baseline; in design terms the largest run does not evaluate the chosen design criterion. |
| 8 | Q016 | The one out-of-sample test of the size trend (124M) lands far above the ladder line, while the Summary still says the cost is "predictable" and "falling only slowly with size". |
| 9 | Q113 | The ViT study ran in the under-trained, capacity-bound regime where the team's own hypothesis predicts W+Wᵀ loses, so it cannot separate domain from regime; undercuts Contribution 3. |
| 10 | Q131 | Asks what came from the advisor's group (HaLViT code from Yılmaz) versus the students, with the split still a TODO; principle 7 treats uncited material as own work. |
| 11 | Q017 | "Who is the user?" With unchanged compute and KV cache and an 85 MB saving at 124M, the design has no named user; directly weakens the design framing the grade depends on. |
| 12 | Q104 | Asymmetric hedging: the single W+Wᵀ win is hedged ("a better quantizer may take it back"), the losses are not hedged for A2's untuned LR. Jurors read this as motivated reasoning. |
| 13 | Q026 | FineWeb-Edu test sits 8.4% above validation "for an unknown reason", and every 124M number uses that split; an unexplained offset of the effect's size looks like a possible pipeline bug. |
| 14 | Q093 | 9.1/9.2/9.1-point gaps across three seeds is implausibly tight given ~1 point of evaluation noise; if the team cannot explain it, it suggests duplicated runs or a bug. |
| 15 | Q112 | MobileLLM reported block-wise sharing gains at the same 125M scale and is not cited; it is the closest prior work to the report's positive finding (looping), so it reads as a related-work gap. |

Near misses: Q062/Q115 (int4 grouping-axis confound; real but affects a secondary result), Q054 (2% bar origin;
answerable from the charter), Q045 (halving depth beats W+Wᵀ; the report already concedes this at fixed storage),
Q023/Q049 (forking paths), Q007/Q129 (rule false-positive rate; technically right, less likely from a department jury).

## 2. Duplicates

- Data-reuse contradiction (Ch5 vs Ch6): Q001, Q032, Q143, Q119.
- HaLViT reproduction / implementation fidelity: Q004, Q080, Q091, Q105.
- Attention pairing convention (K–V, Q–O, heads): Q009, Q024, Q047, Q051, Q082.
- ViT study under-trained / cannot rule out domain: Q058, Q087, Q113, Q035, Q037, Q028.
- "Levels off near 15%" plateau is post-hoc / fragile: Q067, Q068, Q089, Q140, Q108, Q027, Q044, Q130.
- 124M single-seed noise band: Q061, Q072, Q118, Q008.
- Learning rate not tuned for A2: Q133, Q137, Q110, Q065, Q108.
- RTN int4 quantizer too weak / one win: Q010, Q015, Q098, Q120, Q104.
- Stronger quantization baselines (QAT, GPTQ, BitNet): Q002, Q120.
- int4 grouping axis for the shared matrix: Q062, Q071, Q115, Q025.
- Size trend contradicted at 124M: Q016, Q043, Q111, Q125.
- Depth vs size, residual scaling, ladder statistics: Q114, Q144, Q011, Q103, Q099, Q135.
- Halving depth vs W+Wᵀ ("second use buys nothing"): Q045, Q066, Q095, Q029.
- No iso-storage baseline at 124M: Q073, Q038.
- Real end-to-end size reduction (embeddings): Q041, Q063.
- Tokens-per-parameter counts embeddings: Q088, Q094.
- User, deployment and serving value: Q017, Q070, Q077, Q031, Q076, Q096, Q124, Q060, Q145, Q100.
- What would you do differently / project stopping point: Q006, Q059, Q003, Q046.
- Contribution split and attribution: Q116, Q131.
- Zero-shot "30 of 30" independence: Q056, Q142.
- "Ten times the tokens" estimate: Q033, Q074.
- p-hop reasoning verdict strength: Q052, Q057, Q079 (Q093 related).
- Reading-rule statistics: Q007, Q129, Q126.
- Gradient-field / symmetric-Jacobian mechanism: Q018, Q022, Q053, Q021, Q036, Q123, Q101.
- Composability / additivity: Q012, Q069, Q097, Q090.
- "Price on capacity" and the 8.4% extrapolation: Q084, Q134, Q132.
- Other 50% structural baselines (low-rank, 2:4): Q092, Q109.
- Pre-registration integrity (rules changed after results): Q023, Q049, Q028.
- Missing prior work: Q112, Q128, Q119.
- HaLViT's own cost, units and the 2% bar: Q039, Q064, Q054, Q055, Q127.
- Modern decoder components (GQA, SwiGLU, recipe): Q107, Q020.

## 3. Wrong or unfair

- Q102: "The report never says so" is overstated: reference [8] lists Töreyin as HaLViT co-author and the
  acknowledgements name him as supervisor. Fair to ask about independence; not fair to imply concealment.
- Q067: partly unfair: Ch6 item 3 does state the pre-registered verdict ("shrinks") next to the plateau reading; the
  fair version is about which one leads the Summary, not that the verdict is hidden.
- Q138: not damaging and partly a restatement of the report's own conclusion (quantization dominates at matched
  memory); it is a rhetorical question the authors can simply agree with.
- Q045 / Q066 / Q095: framed as a new finding, but the report states it (Exp 6: W+Wᵀ +2.16% against the unshared
  model with the same storage); fair as a framing point, not as a gap.
- Q007 / Q129: correct statistics, but holding a design-course project to multiplicity-controlled inference is above
  the course's bar; fair only as a scoping remark on how strongly verdicts are worded.
