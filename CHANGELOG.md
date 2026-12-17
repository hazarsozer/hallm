# Changelog

What happened, newest first, one entry per study or milestone. Results live in RESULTS.md, reasons in
docs/DECISIONS.md. This file is the timeline that connects them.

## 2026-12-14 → 12-17 — 124M write-up, benchmarks, persona review, follow-up experiments (Hazar)
- **124M pair (run 2026-11-20 → 11-23, written up 12-14): Experiment 14** — W+Wᵀ cost 30.4 → 15.1% from 16 to 640
  tokens/param, pre-registered verdict "shrinks", levels off near 15%. Code `hallm.big` (streaming shards, exact resume).
- **Experiment 15:** zero-shot HellaSwag, PIQA, ARC-E, LAMBADA, BLiMP via lm-eval-harness (adapter checked identical to
  lm-eval's own backend in fp32); W+Wᵀ trails on all 30 cells.
- **Experiments 16–17:** Alper's RTN check extended to 124M; the one "sharing wins" cell (int8 shared vs int4 unshared)
  withdrawn under better int4 rounding (asymmetric, g64, g32).
- **Persona review** (8 simulated jurors, 145 questions, anonymous cross-ranking): `docs/thesis/review/`
  (QUESTION-BANK, FIXES, EXPERIMENTS). Its top questions drove Experiments 18–23.
- **Experiments 18–23:** FFN Jacobian symmetry (E2), A2 lr bracketed at L8 (E4), ViT follow-up seeds (the fired 09-18
  trigger), a same-storage dense 6-layer 124M baseline on UHeM to 320 tokens/param (W+Wᵀ ends 2.1% better), inference
  memory/speed (E15), GPT-2 residual scaling at L16 (E7). Each pre-registered; outcomes in `docs/analysis/`.
- Fixes: shard writer writes per batch (per-document writes stalled the UHeM run; bytes identical); NCCL timeout 3 h;
  `residual_scale_init` config flag (default off, default init bit-identical).

## 2026-12-03 — RTN quantization run: fewer bits wins, sharing more fragile (Alper)
- 72 evaluations (18 checkpoints × fp32/bf16/int8/int4) on the local RTX 3070 Ti, 2 h 54 min; the fp32
  gate passes in all 18. At matched memory the unshared model at fewer bits beats W+Wᵀ in every cell
  (4×: −10.8% at ~51 MB, −3.7% at ~26 MB). At int4 W+Wᵀ loses far more (4×: 33.6% vs 8.1%); at int8
  both are near lossless. RESULTS.md Experiment 13, `docs/analysis/2026-12-03-rtn-quant-outcome.md`.
- A first launch ran on the CPU (`uv run` had re-synced the CPU-only torch wheel) and was stopped with no
  result written; the CUDA wheel was reinstalled and the run restarted with `uv run --no-sync`.

## 2026-12-02 — RTN quantization of the L16 FineWeb models pre-registered (Alper)
- Prof. Töreyin asked for a quantization check after sharing the survey *Mixed-Precision Quantization
  for Language Models*. Post-training RTN (int8, int4, groups of 128) on the 18 existing L16 FineWeb-Edu
  checkpoints, no training: at matched memory, is W+Wᵀ or fewer bits better, and is the shared model more
  fragile to quantization? Spec `docs/superpowers/specs/2026-12-02-rtn-quantization-design.md`.

## 2026-11-20 — L16 FineWeb-Edu budget grid run: shrinks (Alper)
- 18 runs on UHeM (jobs 566271, 566503, 566504), 0 failed, ~5,570 CPU-h (estimate ~6,100) plus a
  ~53 CPU-h benchmark (566232). W+Wᵀ's cost at L16 falls from 15.13% (0.24 passes) to 13.06% to 12.16%
  (0.95 passes), in every seed; Δ = −2.97 ± 0.35 points. The pre-registered rule reads **shrinks**. Both
  arms are still improving at 4×. RESULTS.md Experiment 12, `docs/analysis/2026-11-20-l16-fineweb-outcome.md`.
- Hardware note within 1% (−0.14% vs the local `L16-A2-s1337-fw`). The rest of the UHeM allocation
  (grant 4029252026) is kept as a reserve, in case Hazar's 124M run (on his own allocation) needs continuing.

## 2026-11-19 — Töreyin meeting; L16 FineWeb-Edu budget grid pre-registered (Hazar, Alper)
- Follow-up to the data-reuse test: does W+Wᵀ's cost still shrink with longer training when the data is
  not repeated? The L16 A0/A2 pair on FineWeb-Edu at 1×, 2× and 4× steps (≤ 1 pass), three seeds, on
  UHeM. Spec `docs/superpowers/specs/2026-11-19-l16-fineweb-budget-design.md`, task #20.

## 2026-11-07 — Data-reuse test run: supported (Alper)
- 18 runs on UHeM (jobs 556620, 556643, 556644), 0 failed, ~2,880 CPU-h. W+Wᵀ's cost at L4 falls from
  15.44% (5 passes) to 13.39% (10) to 12.35% (20), in every seed; Δ = −3.09 ± 0.49 points. The
  pre-registered rule reads **supported**. A0 is still improving at 20 passes. RESULTS.md Experiment 11,
  `docs/analysis/2026-11-07-data-reuse-outcome.md`.
- Hardware check passes (UHeM vs local 1× twins within 1%). The local seed-1339 twins ran on the 3070 Ti,
  not the 4070 SUPER as the spec said.

## 2026-11-07 — UHeM access; data-reuse test (HANDOVER D5) pre-registered (Alper)
- Alper's own UHeM allocation (Slurm account `htdm01`) set up and benchmarked: four L4/L8 ladder
  runs on one 4×A100 node at 14.7–15.1 (L4) and 11.3 (L8) steps/s each.
- Pre-registered `docs/superpowers/specs/2026-11-07-data-reuse-design.md`: the L4 A0/A2 pair at
  1×, 2× and 4× the step budget (~5, 10, 20 passes over WikiText-103), three seeds, all on UHeM.
  18 configs from `gen_ladder_configs.py --reuse`.

## 2026-10-13 — Track 2: p=4 rerun at 80k steps (Alper)
- The grid's one informative H-L level had passed narrowly. Depth-2 arms rerun at 4× the steps,
  rule fixed in the spec first: looping beats W+Wᵀ by 9.1 points in every seed (72.4% vs 63.2%;
  unshared 2-layer 67.7%). RESULTS.md Experiment 10.
- Windows path fix for the ladder-config tests (#14); docs brought in line with Track 2 (#15).

## 2026-10-12 — Track 2: first pilot voided, task replaced, p-hop grid run (Alper, PR #13 merged)
- **Withdrawn:** the 2026-09-18 p-hop pilot and its validity check. Its generator put the answer at
  position 1 in 61% of p=4 problems; a diagnostic `A0@L1` run just copied that token. Found before
  any grid run.
- New task `PHopTask` (alphabet 4, length 64, answer position uniform), with tests that hop-free
  strategies stay near chance. Training supervises hop_p at every position; final-answer supervision
  alone did not train p=1.
- Second pilot with unshared arms only; grid, levels and reading rules written into the spec and
  pushed before the grid ran.
- Grid: p ∈ {2, 4, 8} × 6 arms × 3 seeds. Validity check passes (at the ceiling); H-C supported for
  every same-storage shared arm; looping beats W+Wᵀ at p=4, narrowly. RESULTS.md Experiment 10.

## 2026-09-27 — Handover to Alper; documentation pass
- Alper takes over the project (HANDOVER.md).
- New docs: HANDOVER.md, CHANGELOG.md, docs/PROJECT.md (the brief), docs/DECISIONS.md,
  docs/RUNBOOK.md. README and RESULTS.md brought up to date with the pilot, the transposed loop, the
  FineWeb-Edu bridge and the ViT study. COLLABORATOR.md reflects the new roles.
- **Correction:** the ViT re-run is ~1.94× the LMs' data reuse, not matched. The LM ladder is 5.15
  passes, not 10.31; one spec used context 1024 instead of 512. Banners on the affected spec,
  plan and outcome.
- **Withdrawal banner** added to the 2026-09-17 outcome doc, whose symmetry claim was withdrawn on
  2026-09-18 without the doc itself saying so.
- Open hypothesis recorded (HANDOVER D5): W+Wᵀ's cost depends on data reuse, which could reconcile
  HaLViT's result with ours.
- `tests/test_prepare_imagenet1k.py` skips cleanly without pillow instead of failing collection.
- Branches `controlled-vit` and `vit-pass-matched` merged into `main`; ViT checkpoints and the
  FineWeb-Edu bins added to HF.

## 2026-09-18 — Track 2 built and calibrated (Alper, T-006, PR #13)
> The pilot numbers in this entry were **withdrawn on 2026-10-12** (position shortcut in the task).
- Three synthetic tasks (p-hop induction, addition, variable-binding chains), each checked against an
  independent reference solver (two generator bugs found and fixed), and a masked-loss harness
  separate from the LM training loop.
- p-hop sizing pilot: p=4, d=128 (shallow 54.8%, deep 87.7%). Validity check passes: looped `A1u1@L4`
  85.0% vs unshared deep 87.7% (gap 2.7 pp ≤ 5). At p=3 it fails (gap 25.6 pp).
- PR open, not yet reviewed or merged.

## 2026-09-18 — ViT re-run on ImageNet-1k: depth gate passes, LM negatives generalize
- Diagnosis of the failed first pass: data reuse (101 passes over ImageNet-100), not augmentation.
  Tested first with a 5,000-step probe on ImageNet-100 (+1.38 points for depth).
- ImageNet-1k at 128px, 50k steps, 9.99 passes: depth gate **passes** (+1.23 points). No arm overfits.
- Arms (1 seed): `V4-A0` 39.27 · `V8-A0` 40.50 · `V8-A2` **31.33** · `V8-A1u4` **41.38** · `V8-A1u4t` 37.87.
  Every pre-registered pair matches language's direction; looping also beats the unshared ceiling (+0.87).
- Predictions 2, 3, 4 fail → by the spec's rule, the LM negatives generalize to vision.
- **Withdrawn:** the 2026-09-17 symmetry claim (no vision-vs-language gap once the recipe is fixed).
- New code: 1000-class shapes, stratified eval subsample, parallel ImageNet-1k prepare, per-corpus
  vision report with pass counts and an overfitting flag.

## 2026-09-17 — Controlled ViT study, first pass: depth gate fails
- Five arms as ViTs on ImageNet-100 (stored at 128px, trained on 112px crops), our LM recipe,
  minimal augmentation.
- `V8-A0` 46.96% < `V4-A0` 48.14%: the pre-registered depth gate **fails**, so no sharing claim.
  All four 8-layer arms within 0.4 points of each other.
- Reported the FFN symmetry gap as a controlled result (withdrawn the next day).
- `main` pushed through `cf37216`: 45 atomic commits. 15 new checkpoints synced to HF (50 runs total).

## 2026-09-16 — Transposed loop answered: it lost
- `L8-A1u4t/n/a` (second pass reuses each block with Wᵀ: added, subtracted, learned α):
  +3.39%, +4.50%, +3.22% vs the plain loop. None beats it; all beat plain W+Wᵀ.
- Predictions 2 and 3 fail → the symmetric/antisymmetric argument does not explain the ordering.
- FFN symmetry re-run over loop checkpoints: sharing does not move the rotation share.
- **FineWeb-Edu bridge pair** (`L8-A0-fw` val 45.56 / test 49.55, `L16-A2-fw` 46.45 / 50.56): the
  W+Wᵀ penalty halves on FineWeb-Edu (+1.94% vs +3.64% on WikiText). 8.8% val/test gap, unexplained.
- Controlled ViT study designed.

## 2026-09-15 — Pilot drained; transposed loop designed and built
- Pilot (8 runs + seeds, 0 failed): looping satisfies H-C at both sizes (`L8-A1u4` −3.21% vs `L4-A0`,
  `L16-A1u8` −2.47% vs `L8-A0`, 3/3 seeds) and beats W+Wᵀ at matched storage and compute (−5.25%,
  −6.10%). `L9-A2attn` +1.81%, `L10-A2attn` +0.05% then +0.71% at seed 1338: A2attn does not beat
  `L8-A0` at iso-storage.
- Track 1 probes: no signal for full A2; `L10-A2attn` later shows one on BLiMP (2 seeds); looping wins at L16 on LAMBADA,
  BLiMP, late and rare loss.
- FFN rotation share measured: LMs 0.45–0.48, DeiT-small 0.40.
- Looping ruled out as the headline (prior work). Transposed loop specified, literature-checked
  (novel as specified, ~70%), built and merged.

## 2026-09-14 — Program reframed around fixed storage
- New question: does compute bought through sharing pay at fixed stored weights? Pilot → 10-05
  gate → 124M on FineWeb-Edu. Track 2 (synthetic reasoning) assigned to Alper (T-006, #12).
- `A1u<k>` looped arms (`n_unique_blocks`), A2attn L9/L10 shapes.
- Corrections: every earlier "test PPL" was validation (`val_ppl` + real `test_ppl`); "W+Wᵀ beats
  ALBERT" withdrawn. Copy-gain probe replaced floor-level induction/recall probes.
- FineWeb-Edu pipeline (2.6B train tokens, held-out shard 013).
- Alper's T-004 (#11) and T-005 (#10) merged.
- Reports per rung (no pooling); `probes.md` for suffixed run IDs.
- Training moved from the PopOS box to a new Omarchy desktop (same 4070 SUPER).

## 2026-09-01 → 09-07 — T-001, T-002, T-004, T-005 (Alper)
- T-001: L4 decomposition. The attention tax falls with depth (5.6% → 4.0%), FFN stays ~8.3–8.8%;
  at L4, A2ffn is cheapest per % saved.
- T-002: LR ±2× at L8. A0 is best at the standard LR; the smaller tax at 2× is mostly A0 getting worse.
- T-004 (unshared P4 frontier) and T-005 (A2attn at 2× LR) run 09-06/07, merged 09-14.

## 2026-08-31 — Iso-storage gate
- A2attn@L8 (3-seed 27.041) vs unshared L7 (26.406): +2.41%, misses ≤2%.

## 2026-08-19 → 08-21 — Scaling ladder and mechanism decomposition
- Depth ladder L4/L8/L16 at d=512, 3 seeds each: tax 15.35% / 14.42% / 12.78%. **H-S supported**
  (−1.28 pp per doubling, CI [−1.78, −0.79]).
- L8 decomposition (3 seeds): A2attn +3.97%, A2ffn +8.80%, A2 +14.42%. The attention path is the
  *cheapest*, inverting the roadmap's prediction; taxes are roughly additive.
- Infrastructure: exact resume, frozen manifests, a run queue, capability evals, per-run result
  files, generated reports, `tasks.py` for collaborator tasks, HF org `hallm-thesis`.
- Alper runs the L4 seed-1339 pair on his 3070 Ti (#1, PR #3); L8/L16 seed 1339 run on the 4070.

## 2026-08-18 — First controlled results
- Four arms at d=512/L8, WikiText-103, 614M tokens: A0 26.06 · A1 35.63 · A2 29.68 · A3 43.30.
- Iso-parameter 2×2: A2-iso (L16, W+Wᵀ) 27.01 vs A0 26.06 vs A0-deep 23.98. Sharing doesn't buy free
  capacity at iso-storage.
- Repo assembled and pushed.

## 2026-06-12 — Thesis direction locked
- Advisor picks Option 2 (W+Wᵀ → language models), research only.

## 2026-04 → 06 — Design I
- Literature wiki (`wiki/`), the two thesis options, the interim report (`docs/interim-report.pdf`).
