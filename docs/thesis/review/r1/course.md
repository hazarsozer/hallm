# Course review (R1): YZV 4902E Design II final report draft

Reviewer role: course TA, grading against `00-senior-design-project-principles.pdf` (principles 1–11) and
`04-4902-Project_Report_Guidelines.pdf` (organisation §1.1, layout §1.2, paragraphs §1.3, figures §1.4, tables §1.5,
references §1.6, remarks §2). Sources read: `report/*.md`, `references.bib`, `figures/*.png`, `build/report.pdf`
(73 pages, body only) and `build/report.docx` (page setup and styles).

Page map of the current PDF: Ch1 Introduction pp. 1–5, Ch2 Background 6–15, Ch3 System Requirements 16–23,
Ch4 Method 24–37, Ch5 Results 38–65, Ch6 Conclusions 66–68, Ch7 References 69–73. Words: summary 384, intro 1,919,
background 3,791, requirements 3,196, method 5,574, results 9,171, conclusions 881.

---

## 1. Questions a department jury will ask

**Q1. "What did you design? This reads like a research study."** Severity 5.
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

**Q2. "Draw the system for us. Where is the architecture?"** Severity 5.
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

**Q3. "Which engineering standards apply, and how did you actually use them?"** Severity 4.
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

**Q4. "What was each member's contribution?"** Severity 5.
- Why: individual grading in a two-person project; the jury asks each member separately.
- Where: last paragraph of Ch3 still ends with `[TODO: Alper to confirm or correct this split.]`
  (03-requirements.md l.245). The handover paragraph ("Hazar moved his focus to another project", l.216) invites the
  question "so who did the second half?".
- What satisfies: a contribution table (rows: harness, W+Wᵀ module, pilot studies, L4 replication, p-hop track,
  data-reuse, L16 grid, 124M pipeline + run, zero-shot, quantization, report chapters, poster/video; columns: lead,
  support). Rephrase the handover neutrally ("From 2026-09-27 Alper led planning and the advisor thread; Hazar led
  the 124M pipeline"). Both members should rehearse explaining the other's part at a high level.

**Q5. "Your answer is negative. Did the project fail?"** Severity 4.
- Why: jurors grade design outcomes; a negative result is fine only if framed as a decision the design process
  produced.
- Where: Summary and Ch6 say "it transfers, but it does not pay". Good, but Ch1 "Contributions" opens with "The
  interim report listed expected results. This section states what was found instead", which reads as an apology.
- What satisfies: lead with the decision value: "We can tell a practitioner, with measured margins, which of four
  compression routes to take at a given storage budget, and that W+Wᵀ is not one of them below 124M." Put the
  decision table from Q1 on the poster.

**Q6. "Why didn't you reproduce HaLViT's own vision result first?"** Severity 4.
- Why: your advisor co-authored HaLViT; a juror will ask why the starting claim was never reproduced as a baseline
  for the pipeline.
- Where: Ch5 "Relation to HaLViT" (05-results.md l.776–778): "HaLViT's own regime ... is a different point, which we
  did not reproduce", followed by a TODO. Ch5 l.421 "This is not a claim that HaLViT is wrong under its own recipe".
- What satisfies: one paragraph on why (600-epoch ImageNet recipe cost vs. allocation; your ViT study instead held
  recipe fixed to isolate the domain), plus the quoted HaLViT numbers from the paper. Close the TODO.

**Q7. "What are your design constraints? Those look like project logistics."** Severity 4.
- Why: "multiple design constraints" (principle 2) is usually read in the MÜDEK/ABET sense: economic,
  environmental, ethical/legal, sustainability, plus technical.
- Where: C1–C8 (03-requirements.md) are hardware, a quality bar, method, scale, scope, data, timeline, cluster limits.
  There is no economic figure (compute cost), no energy figure, no legal/ethical item beyond the ImageNet licence
  note.
- What satisfies: classify C1–C8 in a small table by type and add: **economic** (CPU-hours/node-hours used vs.
  granted, NFR-6 already has the numbers; add an approximate TL/USD equivalent at a cloud A100 rate), **environmental**
  (kWh estimate: GPU-hours × TDP; one line), **legal/ethical** (licences, no personal data, model release terms).

**Q8. "How do you know the pipeline meets its requirements?"** Severity 4.
- Why: the guideline asks for Evaluation Criteria in Ch3 and Results and Evaluation in Ch5; jurors expect each
  FR/NFR to be checked, not only hypotheses.
- Where: Table 3-3 lists only research criteria. FR-1..9 and NFR-1..8 have no verification column; the evidence exists
  but is scattered (cross-hardware 0.91% in NFR-1, CPU bit-identity tests in Ch4 "Infrastructure", the two quota
  incidents in NFR-5).
- What satisfies: a **requirements verification table** at the start of Ch5 (or end of Ch3): requirement → acceptance
  criterion → how verified (test name, measurement) → result (met / met after fix / not met). E.g. NFR-1 "≤1%
  cross-hardware" → 0.91% met; NFR-2 exact resume → CPU bit-identical test + four-job chain met; NFR-5 quota → two
  incidents, met after fix.

**Q9. "Which courses from the curriculum did you use?"** Severity 3.
- Why: principle 2 ("must incorporate the skills and knowledge acquired in previous courses").
- Where: nowhere in the report.
- What satisfies: three or four lines in Ch1 or Ch3 mapping skills to courses (deep learning / NLP for the models,
  statistics for paired seeds, SE and regression CIs, big data / HPC for the cluster pipeline, software engineering
  for tests and requirements). Use the actual YZV course codes.

**Q10. "Who benefits? What is the impact beyond your lab?"** Severity 3.
- Why: principle 3 (multidisciplinary or significant impact in various fields).
- Where: the motivation paragraph (Ch1 §1.1) names "edge hardware" once; then "no deployment work".
- What satisfies: one paragraph: storage-limited deployment (on-device assistants, low-bandwidth model distribution),
  energy, and the methodological contribution (pre-registered ML experiments on national HPC). Quote the memory
  numbers from Table 5-7 in MB for a phone-class device.

**Q11. "Show me the 124M result in one sentence and one plot."** Severity 3.
- Why: this is the headline run; at a poster you have 30 seconds.
- Where: Ch5 "Experiment 14" plus "The Three Studies Together" is ~1,000 words, two tables and two figures.
- What satisfies: "Training 40× longer halved the cost (30%→15%) but it levelled off; the shared model needs ~10× the
  tokens to match benchmark scores." Figure 5-6a is the plot; put the 2% bar visibly on it (it is there) and label the
  plateau.

**Q12. "One seed at 124M: how do you know it is not noise?"** Severity 3.
- Where: Ch5 Experiment 14, noise band borrowed from L16 (ε = 0.24).
- What satisfies: say the gap (15 points) is ~60× the borrowed ε, and that 30/30 zero-shot comparisons have the same
  sign. Already in the text; make it a one-liner in the verdict.

**Q13. "Why is the comparison fair? Did you tune the learning rate for the shared model?"** Severity 3.
- Where: Threats to Validity "One recipe" (05-results.md l.788): no full sweep for A2.
- What satisfies: state the L8 learning-rate probe result in numbers and why a full sweep was out of budget (link to
  NFR-6). Put it in "What would you do differently" too.

**Q14. "What would you do differently?"** Severity 3.
- Where: no lessons-learned section. Ch6 "Future Work" is about new experiments, not process.
- What satisfies: a short Ch6 subsection: e.g. use the test split from day one (the validation/test mislabel); build
  the p-hop generator with a shortcut check before the pilot (withdrawn claim 5); a quota test for the shard store
  before the cluster run; ask the quantization baseline question in Design I rather than in December.

**Q15. "You changed the plan several times. Was that managed?"** Severity 2.
- Where: Ch3 "Project Management and Changes from the Plan" is good; Table 3-2 maps interim FRs to status.
- What satisfies: a simple timeline figure (Aug–Dec 2026: four-arm → reframe → ViT → handover → UHeM → 124M → quant)
  would answer it at a glance and doubles as a poster strip.

**Q16. "Did you use generative AI to write this report?"** Severity 5 (policy).
- Why: guideline §2 says use of generative tools such as ChatGPT is "STRICTLY prohibited" (grammar tools are allowed).
  Any juror who asks expects a straight answer, and each author must be able to explain every paragraph and number.
- What satisfies: check with the advisor what the course expects for this project (disclosure, scope of permitted
  tool use), make sure the submitted text complies, and be ready to defend every claim without notes.

**Q17. "Where can I see the code and models?"** Severity 2.
- Where: repo and Hub names appear in Ch6 and Ch4 but with no URLs; principle 9 requires code to be submitted
  electronically.
- What satisfies: a short "Deliverables" box (repo URL, Hub URLs, HTML page URL, video URL) in Ch1 or an appendix,
  and confirm what is uploaded to Ninova.

**Q18. "Why are experiment numbers out of order?"** Severity 2.
- Where: Ch5 order is 1, 2, 3, 4, 8, 5, 6, 7, 10, 9, 11, 12, 14, (zero-shot, unnumbered), 13, (124M quant). Text says
  "1 to 15" (05-results.md l.3) and Ch6 "15 experiments", but Ch3/Ch4 cite "Experiment 16". Table 4-2 says
  "Experiment numbers follow RESULTS.md" (an internal file the jury cannot see).
- What satisfies: number experiments E1…E16 in reading order in the report; give the results-log mapping in an
  appendix table.

---

## 2. Rubric and format gaps

1. **Page size is US Letter, not A4** (§1.2). `report.docx` has `pgSz 12240×15840` twips; every PDF page is 612×792
   pt. Fix: set A4 (11906×16838) in the reference docx.
2. **Margins are not 2 cm top/bottom, 2.5 cm left/right** (§1.2). docx: top 2434 tw (4.3 cm), bottom 2854 tw
   (5.0 cm), left/right 1440 tw (2.54 cm). Fix: take margins from the faculty Word template rather than the
   converter's reference.docx; if the template's blue header band and ITÜ footer require more room, keep the
   template's own values.
3. **Body font is not Calibri 12 pt** (§1.3). The PDF body is LiberationSerif (a Times New Roman stand-in); headings
   Arial/LiberationSans. Fix: set the Normal style to Calibri 12 justified in the reference docx and render on a
   machine with Calibri (or Carlito, metric-compatible) installed; check `pdffonts` afterwards.
4. **No page numbers** (§1.2: top right; roman in preamble, arabic in body). None appear in the rendered header. Fix:
   add a PAGE field top right in each section; restart at 1 for Ch1.
5. **Preamble missing**: cover page, Table of Contents and Summary are not in the PDF (page 1 is "1 INTRODUCTION";
   Summary exists only in 00-summary.md). Fix: cover per template (title, both names and student numbers, advisor
   Prof. Dr. Behçet Uğur Töreyin, course YZV 4902E, date), ToC, Summary on roman-numbered pages. Add List of Figures
   and List of Tables (§1.4/§1.5 suggest them; with 8 figures and 32 tables they help).
6. **Leftover TODOs**: 03-requirements.md l.245 (contribution split), 04-method.md l.396 (L4 decomposition hardware),
   05-results.md l.777 (HaLViT epochs). Fix before any jury copy.
7. **Internal inconsistencies**: Ch1 l.135 says "Two claims ... were later withdrawn" and Ch4 l.409 "the two withdrawn
   claims", while Ch5 "Withdrawn Claims" lists **six** and Ch6 says six. Ch5 says experiments "1 to 15", Ch3/Ch4 cite
   Experiment 16. Ch5 uses "tax" 9 times as a synonym of "cost" ("The cost (in early experiments, the tax)"); pick
   "cost" everywhere. Fix: one pass with grep.
8. **Internal identifiers the jury cannot decode**: `RESULTS.md` (04-method.md l.207), run IDs `L16-A2-s1337-fw1x`,
   `L8-A0-s1337-fw`, `V8-A2`, allocation codes `htdm01`/`htdmta`, module name `hallm.big`, variant codes `t`/`n`/`a`,
   "the decision log", "design document of 2026-11-19". Fix: replace with plain names in the body (e.g. "the L16
   W+Wᵀ run on the cluster"), keep IDs in an appendix "Run index", and cite design documents as repository files
   with URLs.
9. **Table 4-2 is unreadable in the PDF** (pp. 29–30): eight narrow columns, words broken mid-token
   ("decomposit ion", "WikiText-1 03"), rows split across pages. Fix: move it to an appendix in landscape, or cut
   to four columns (Study, Data, Steps/tokens, Seeds) and put hardware in Table 3-1, which already has it.
10. **Figure placement and density** (§1.4): no figures before Ch5, and Ch5 has 23 tables vs. 8 figures. Several
    tables are prediction scorecards (5-10, 5-14) or per-seed listings (5-3) that belong in an appendix. Fix: see
    Q2 for three design figures; convert 5-15/5-16/5-18 into Figure 5-6 (it already plots them) and keep one
    summary table.
11. **References are not clean IEEE** (§1.6): venue names are lower-cased by the CSL style ("International
    conference on learning representations", "Proceedings of the IEEE conference on computer vision..."); arXiv
    items lack the IEEE form "arXiv:1710.09282" and use "Available:" without "[Online]"; [55] and [60] read
    "in Proceedings of the 37th ..., in Proceedings of machine learning research, vol. 119. 2020"; [13] lacks
    "Tech. Rep."; standards [34][35] lost title capitalisation ("information technology – artificial intelligence");
    most conference entries lack pages. Fix: use the official `ieee.csl` with title-case containers (or `protect`
    venue names in braces in references.bib) and spot-check ten entries against the IEEE Reference Guide.
12. **Weak citations for whole technique families**: knowledge distillation is supported by a speech-KD paper [24]
    and a federated-edge KD survey [25]; tensor decomposition by a 2025 CNN paper [27]. A juror who knows the field
    will notice the missing canonical works (Hinton et al. 2015 "Distilling the Knowledge in a Neural Network";
    DistilBERT; a standard low-rank/tensor reference). Fix: swap in canonical sources. Coverage itself is good: all
    60 bib entries are cited and no citation is missing from the bib.
13. **Software used is not cited**: PyTorch, tiktoken, Hugging Face Hub, FlashAttention is cited but PyTorch is not.
    Principle 7: uncited material counts as your own. Fix: cite PyTorch and the main libraries once in Ch4.
14. **Engineering standards stated twice** (Ch2 "Engineering Standards" and Ch3 "Relevant Engineering Standards").
    Fix: keep only Ch3, extended per Q3.
15. **Course policy on generative AI** (§2 Remarks). See Q16; resolve with the advisor before submission.

---

## 3. Cuts: from 73 to about 45–50 body pages

Target body: Intro 4, Background 5, Requirements 8, Method 8, Results 17, Conclusions 3–4 (+ references 5). Everything
moved stays in appendices (appendices do not count against readability, and the guideline allows custom sections).
Fixing margins (gap 1–2) alone recovers roughly 10–15% of length; the savings below are counted before that.

| Section (current pages) | Action | Saves |
|---|---|---|
| Ch2 "Model Compression: Five Families" (pruning 264 w, quantization 120, KD 82, tensor 175) | One paragraph per family, 2–3 sentences each; keep only the citations a juror needs | ~1.5 pp |
| Ch2 "Compute-Optimal Training", "WSD Schedules", "Post-Training Weight Quantization", "Zero-Shot Evaluation" (~1,150 w) | Compress to a single "Background for the later experiments" subsection of ~1 page; details go into Ch4 where used | ~2.5 pp |
| Ch2 "Engineering Standards" | Delete (duplicate of Ch3) | ~0.3 pp |
| Ch2 "Weight Sharing in Depth" (cross-layer 322, looped 153, intra-layer 371, structural comparison 232) | Keep; replace part of the prose with the mechanism figure (Q2) | ~0.5 pp |
| Ch3 "Project Management and Changes from the Plan" (~700 w) | Keep the bullet list as a timeline figure + 5 lines; risk register to 3 lines | ~1 pp |
| Ch4 "Recipes per Study" + Table 4-2 (575 w) | Appendix A (landscape table) | ~2 pp |
| Ch4 "The 124M Recipe and the WSD Branch Design" (455 w) + Table 4-3 | Keep a half-page; rehearsal table to Appendix A | ~1 pp |
| Ch4 "Infrastructure for the 124M Run" (589 w, incl. disk-quota incidents) | Half page in body (it is real design work: keep the pipeline figure); full text to Appendix B | ~1 pp |
| Ch4 "Experimental Protocol" (552 w) | Keep pre-registration and seeds paragraphs; move determinism cross-checks and run-record details to Appendix B | ~0.8 pp |
| Ch4 "Parameter and Byte Accounting" (514 w) + Table 4-1 | Keep Table 4-1, cut derivation prose to half | ~0.5 pp |
| Ch5 Exp 2 "Free Depth", Exp 5 "Iso-Storage Gate and Recipe Probes", Exp 8 "FineWeb-Edu Bridge" | Appendix C ("Supporting experiments"), one sentence each in the body | ~3 pp |
| Ch5 Exp 7 "Transposed Loop" (419 w, Tables 5-9, 5-10) | Appendix C; one sentence in fixed-storage section | ~1.5 pp |
| Ch5 Exp 9 "First Pass: The Depth Gate Fails" | Appendix C; keep one line in the domain section | ~0.7 pp |
| Ch5 scored-prediction tables 5-10, 5-14 and per-seed Table 5-3 | Appendix D ("Pre-registered predictions, scored") | ~1.5 pp |
| Ch5 Tables 5-15, 5-16, 5-18 | Keep 5-18 only; 5-15/5-16 to Appendix C (Figure 5-6 shows them) | ~1 pp |
| Ch5 "Zero-Shot Benchmarks at 124M" (639 w, two tables) | Keep Table 5-19 + Figure 5-7; Table 5-20 to appendix | ~0.8 pp |
| Ch5 Exp 13 quantization (639 w, Tables 5-21, 5-22) + 124M quantization (386 w) | Merge into one section with Figure 5-8 and Table 5-23; L16 tables to appendix | ~1.5 pp |
| Ch5 "Withdrawn Claims" (308 w) | Keep as a 6-row table (claim / date / why withdrawn), half a page | ~0.3 pp |
| Ch5 "Discussion" (~750 w) | Merge "What the Results Say Together" into Ch6 "Answer"; keep Threats to Validity | ~0.7 pp |
| **Total** | | **~21 pp** |

Then add back ~2–3 pages: the three design figures (Q2), requirements verification table (Q8), contribution table
(Q4), constraint-type table (Q7), lessons learned (Q14), decision table (Q1). Net body ≈ 50 pages before the
margin fix, ≈ 45 after.

Readability rule for each Ch5 section after the cut: question (1 line), setup (2–3 lines, pointer to Ch4), one
table or figure, verdict in bold (1 line), caveats (1–2 lines). The current Question/Setup/Verdict/Caveats pattern is
already right; the problem is the number of sections and the per-seed detail.

---

## 4. What is strong

- The method is unusually disciplined for an undergraduate project: paired controls, three seeds where it matters,
  pre-registered reading rules scored including failures, and six retractions reported openly.
- Results and Evaluation is honest and well scoped ("up to 124M", "one seed", "one quantizer"); the Summary and Ch6
  give a clear, quantified answer.
- Real engineering under constraints: a 79.6B-token run on a national cluster with a 25 GB quota, exact resume across
  a four-job chain, add-only artefact storage, and a test suite that checks it.
- Citation coverage is clean (60/60 entries cited, none missing), figures and tables are numbered by chapter,
  captioned in the right places and all referenced in the text.
- Requirements chapter already has numbered C/FR/NFR items and a traceability table to the interim plan.

**Verdict.** As it stands this is a strong research report sitting in a design-course shell: the content would earn
high marks for rigour, but a department jury will first test it against the design rubric, and there it is exposed.
It argues against its own design status in Ch1 and Ch3, has no architecture or mechanism figure, lists standards that
are only used for vocabulary, has no verification of its own FR/NFRs and no member contribution statement, and it
does not yet meet the layout rules (Letter paper, wrong margins and font, no page numbers, no preamble). At 73 pages
with 32 tables it is too long for a jury to read before a poster session. As it stands I would expect a **BB–BA**
band (a strict jury focused on "is it design?" could pull it to CB). With the design reframing (Q1, Q2, Q8), the
format fixes (gaps 1–6) and the cuts above, it is an **AA** candidate; the underlying work supports that.
