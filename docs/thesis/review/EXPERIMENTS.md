# Experiments that would settle top jury questions

Only experiments that (a) settle a question in QUESTION-BANK.md's top clusters and (b) fit the local RTX 4070 SUPER
(12 GB) in a few hours, using stored checkpoints or short trainings. Nothing here has been run. UHeM-scale items are
listed at the end, one line each, as future work.

**Cost basis.** Measured paces only, from the repository:
- L8 WikiText-103 run ≈ 2 h on the 4070 (report Ch4 l.274). L16 ≈ 3 h, scaled by forward FLOPs 86.5/56.4 (an estimate).
- ViT V8 run (50k steps) ≈ 1.07 h, V4 ≈ 0.53 h on the 4070 (`docs/superpowers/specs/2026-09-16-controlled-vit-design.md`
  l.126).
- 124M training ≈ 34.7k tok/s on the 4070, measured before `torch.compile` (spec `2026-08-20-research-program-design.md`
  l.278), so ≈ 8 h per 1B tokens; compile gave +29% locally (report Ch4 l.250).
- 80k-step p-hop runs took 777–2,811 s each on the RTX 3070 Ti (`results/synth/*-80k.json` `train_seconds`).
- Evaluation-only 124M times are estimates from FLOPs (5M test tokens per perplexity evaluation; minutes each). The
  Exp 16 run time was not recorded.

Checkpoints: the 12 `final_tpp<T>.pt` of the 124M pair are in the local Hugging Face cache
(`~/.cache/huggingface/hub/models--hallm-thesis--hallm-124m/`); the branch bases `base_tpp<T>/main.pt` are on the Hub
only. Pilot checkpoints are on the Hub (`hallm-thesis/hallm-wikitext103`), a few locally in `~/Dev/hallm/runs/`.
ImageNet-1k is on disk (`~/Dev/hallm/data/in1k`, 61 GB). Each new study should get its own pre-registration first, as
every earlier one did.

---

## Cheapest first

### E1. Quantizer robustness at 124M (evaluation only) — ≈1 GPU-hour
- **Settles:** cluster 4 (is the 24% int4 loss the quantizer?) and cluster 11 (is A2's fragility the group axis?).
  Q015, Q010, Q098, Q115, Q062, Q071, Q025.
- **Run:** on `final_tpp640.pt` and `final_tpp160.pt`, both arms, through `scripts/run_quant_124m.py`'s evaluation
  path with new quantizer variants added next to `rtn_fake_quant` (`src/hallm/quant.py`):
  1. asymmetric RTN with a zero-point, g128;
  2. symmetric RTN at g64 and g32;
  3. per-group MSE clipping search (calibration-free);
  4. A2 only: groups along the stored first dimension (the Wᵀ role's reduction axis), and int4 on FFN matrices only /
     attention matrices only;
  5. GPT-2 124M (`openai-community/gpt2`) under the existing quantizer on the same test windows (its fp32 reference,
     27.63 at context 1024, is already known);
  6. CPU, seconds: per-group max/RMS ratio and kurtosis per matrix for both arms at all six T.
- **Estimate:** ≈20–30 perplexity evaluations at a few minutes each.
- **What changes:** if A0's int4 loss at 640 falls to a few percent under (1)–(3) and P2 turns negative again, withdraw
  "the one matched-resource comparison W+Wᵀ wins" from Summary, Contribution 5 and Ch6 item 4 (FIXES F04). If A2's int4
  loss falls sharply under (4), the fragility verdict is a grouping artefact and must be restated. If GPT-2 loses a few
  percent under our RTN while A0@640 loses 24%, the fragility belongs to long training (Kumar et al.), not to the
  quantizer, and the cell stands with its conditions.

### E2. Look inside the weights (evaluation only) — ≈0.5 GPU-hour
- **Settles:** cluster 9 (what the tie constrains) and the "no internal measurement" questions (Q021, Q141, Q005, Q018).
- **Run:** on the 124M 640 pair (local) and, if downloaded, the L8 seed-1337 pair: singular spectra and entropy-effective
  rank of A2's W against A0's W₁, W₂, W_Q, W_K; on real test tokens, the fraction of negative eigenvalues of WᵀD(z)W in
  A2's FFNs and the distance of A0's FFN Jacobian from the symmetric matrices; a calibration of the rotation share on a
  randomly initialised model and on the T = 16 checkpoints. `scripts/ffn_symmetry.py` already computes the rotation
  share; the rest is new analysis code.
- **What changes:** gives the derivation in FIXES F09 a measured companion; no headline changes. If A0's FFN Jacobians
  are far from symmetric while A2's are symmetric by construction, that is a concrete, checkable account of what the tie
  removes.

### E15. Decode speed and memory of both arms (measurement only) — ≈0.2 GPU-hour
- **Settles:** Q031, Q076, Q077 (serving reality), part of cluster 25.
- **Run:** batch-1 and batch-8 decode tokens/s and peak `torch.cuda.memory_allocated` for 124M A0 and A2 at 640, eager
  and compiled; optionally the same on CPU.
- **What changes:** if A2 decodes as fast as A0 at half the weight bytes, the report can state it; if not, the
  deployment framing should be cut (FIXES F27).

### E17. Rare-token loss at 124M (evaluation only) — ≈0.3 GPU-hour
- **Settles:** Q081 (knowledge capacity), supports cluster 8.
- **Run:** `scripts/capability_eval.py`'s per-frequency loss on the 124M 640 pair (code exists for the pilot shapes;
  check it loads the 124M checkpoint format).
- **What changes:** if A2's deficit concentrates in rare tokens, it supports the capacity reading with a measurement.

### E12. Test/validation split statistics (CPU, plus one evaluation) — ≈0.3 GPU-hour
- **Settles:** cluster 26 (Q026).
- **Run:** `scripts/eval_split.py` and a short script: document-length and EOT statistics of the 5M-token validation and
  test slices of `sample/10BT/013_00000.parquet`; g for the 124M 640 pair on a 5M-token slice of a second held-out shard
  (one never used for training).
- **What changes:** an explained offset closes the question; a g on the new slice far from 15.06% would mean the split
  matters for the headline number.

### E3. Zero-shot on the quantized P2 pair — ≈1–2 GPU-hours (rough)
- **Settles:** Q136 (is the P2 flip visible beyond perplexity?).
- **Run:** `scripts/zeroshot_eval.py` on A0@640 int4 and A2@640 int8 (apply `hallm.quant.apply_condition` before
  scoring), fp32, same five tasks.
- **What changes:** if benchmarks do not show the flip, the Summary must say the win is in perplexity only.

### E4. Bracket A2's learning rate at L8 — 2 GPU-hours (one run); ≈10 GPU-hours (seeded)
- **Settles:** cluster 3 (Q137, Q110, Q133, Q065) at pilot scale.
- **Run:** `L8-A2-s1337` at 4× peak LR (new config next to `configs/runs/L8-A2-s1337-lr2x.yaml`). Seeded version: A0
  and A2 at 2× for seeds 1338 and 1339 (four more runs).
- **What changes:** if A2 at 4× beats 29.43, its optimum lies above 2× and the best-vs-best L8 cost falls below 12.9%;
  Exp 5 and Threats "One recipe" must say so, and the 124M plateau must be stated as recipe-dependent. If 4× is worse,
  the optimum is bracketed and 12.9% is the fair L8 number. Neither outcome reaches the 2% bar.

### E14. Alternative attention pairings at L8 — ≈2 GPU-hours each
- **Settles:** cluster 30 (Q009, Q024, Q051).
- **Run:** two new pairing flags in `src/hallm/model/sharing.py`: (a) O = Vᵀ with Q, K unshared or K = Q; (b) a
  head-aligned variant; L8, seed 1337, standard recipe. Small code change plus tests (parameter count, gradient flow).
- **What changes:** if an alternative pairing is much cheaper than HaLViT's K/V–Q/O pairing, the "attention is cheaper
  than FFN" inversion is pairing-specific, and the report must scope Exp 4 to HaLViT's pairing.

### E9. Permuted tied FFN, Wᵀ P GELU(Wz) — ≈2 GPU-hours
- **Settles:** Q022 (does breaking the gradient-field symmetry at zero storage cost recover part of the cost?).
- **Run:** a fixed random permutation P between the two uses in the FFN, L8 seed 1337; small code change.
- **What changes:** a clear gain would turn the gradient-field constraint (cluster 9) from an explanation into a measured
  cause; no gain would weaken it.

### E10. Partial sharing at small storage removal — ≈2 GPU-hours per seed
- **Settles:** cluster 15 (Q084, Q132, Q134: is "2% buys 8.4%" right at small s?).
- **Run:** W+Wᵀ in attention of half the L8 layers (s ≈ 8.3%); needs a per-layer sharing flag in the config.
- **What changes:** a cost near 2% would show the price is convex and the viability bar reachable at small s, reversing
  the "8.4%" reading; a cost near 0.24 × 8.3 ≈ 2% confirms the linear reading.

### E16. Other 50% structural baselines — ≈1 GPU-hour (2:4, post-hoc) / ≈2 GPU-hours (low-rank, one run)
- **Settles:** Q092, Q109 (W+Wᵀ shown only against depth, looping and RTN).
- **Run:** (a) 2:4 magnitude or SparseGPT-style pruning of the stored L16 A0 checkpoints, no training, compared with
  `L16-A2` at equal stored non-zeros (needs new pruning code); (b) one L8 A0 with every block matrix factorised at rank
  chosen to store 12.59M, trained with the standard recipe (new module).
- **What changes:** if either beats W+Wᵀ at equal storage, the report's "not a better use than … quantization" list
  grows; if not, the scope sentence in FIXES F25 can say so with a number.

### E7. A0-L16 with GPT-2 residual scaling — ≈3 GPU-hours per seed
- **Settles:** cluster 14 (Q114: is the L16 baseline handicapped?), and the bias on ρ (cluster 7).
- **Run:** `L16-A0` with 1/√(2L) on W_O and W₂ init, seed 1337 (A0 can take it); compare with 23.98.
- **What changes:** a material improvement means the ladder's falling g is partly a weaker baseline at depth; H-S and ρ
  would need restating against the better baseline.

### E8. p-hop 80k item-level rescoring — minutes if checkpoints exist; ≈3.3 GPU-hours (3070 Ti) if not
- **Settles:** cluster 2 fully (Q093 asks for item-level disagreement counts).
- **Run:** if the nine 80k checkpoints exist on the machine that trained them (not in this workspace), rescore with
  per-item output; otherwise rerun `scripts/run_synth.py` for the nine configs with item-level logging (sum of recorded
  `train_seconds` = 11,860 s).
- **What changes:** nothing in the verdict is expected; it removes the "bug" suspicion with item counts.

---

## Local but overnight (more than a few hours)

### E5. The fired ViT follow-up seeds — ≈5.3 GPU-hours
- **Settles:** cluster 13's protocol problem (Q028): the pre-registration makes these runs the only path to a verdict.
- **Run:** `V4-A0`, `V8-A2`, `V8-A1u4` on ImageNet-1k, seeds 1338 and 1339, unchanged recipe, via
  `scripts/run_vision_queue.py` (configs as for seed 1337).
- **What changes:** V8-A2 below V4-A0 in all three seeds lets the report keep its vision verdict, still scoped to a
  short recipe (FIXES F02); split signs mean the verdict must be withdrawn.
- **Recommended first among the training runs:** cheapest way to remove a protocol deviation that a statistics juror will
  find.

### E6. ViT at 4× budget (40 passes) — ≈11 GPU-hours
- **Settles:** the domain-vs-regime confound (Q035, Q087, Q113).
- **Run:** `V4-A0`, `V8-A2`, `V8-A1u4` at 200k steps, seed 1337.
- **What changes:** if V8-A2's loss against V4-A0 shrinks with budget the way the language cost does, the ViT result
  says "same regime behaviour", not "domain does not matter".

### E13. Two more seeds of A1 and A3 at L8 — ≈8 GPU-hours
- **Settles:** cluster 28 (composability from one seed).
- **Run:** `L8-A1`, `L8-A3`, seeds 1338 and 1339.
- **What changes:** a consistent positive excess makes "super-additive" the stated result.

### E11. Decay-to-zero cooldown at T = 16 — ≈6–7 GPU-hours
- **Settles:** part of cluster 19 (Q130), only at the earliest point.
- **Run:** from `base_tpp16/main.pt` (step 3,035) of both arms, a 759-step cooldown to LR 0 instead of 6×10⁻⁵ (0.4B
  tokens per arm). Needs a small driver around `hallm.big.trainer` and a check that one GPU with gradient accumulation
  reproduces the two-GPU batch composition.
- **What changes:** shows whether the cooldown floor moves A2's gap. It does not test the plateau, which lives at
  T ≥ 160 (UHeM).

### X1. Dense iso-storage model at 124M scale, T = 16 — ≈8–11 GPU-hours
- **Settles:** cluster 1 at one point (Q073, Q038).
- **Run:** an unshared 6-layer, d = 768 model (≈42.5M non-embedding, ≈81.9M total, A2's bytes) with the 124M WSD
  schedule to 2.0B tokens; compare with A2's T = 16 (37.88). Estimate scales the measured 124M pace by ≈1.5× for half the
  blocks (the LM head is unchanged).
- **What changes:** a dense model beating A2 at equal bytes and lower FLOPs extends the fixed-storage verdict to 124M at
  that point; the T = 16 regime is recipe-sensitive (cluster 19), so it is one point, not the curve.

---

## UHeM-scale (future work, one line each)

- **U1.** Dense iso-storage 124M-shape model (6L or d ≈ 544) and a looped 12-layer model storing 6 blocks, to T = 64–640 on
  the same WSD schedule (8–80B tokens per arm).
- **U2.** A2 LR check at 124M: a fresh pair at 2× peak to T = 32–64, or main-run continuations at a different LR.
- **U3.** A second 124M seed, at least for T ≤ 64 (≈8B tokens per arm), to replace the borrowed noise band.
- **U4.** A smaller-batch 124M pair to ~8B tokens (more optimizer steps per token), the report's own Future Work item.
- **U5.** Longer or decay-to-zero cooldowns from the T = 160/320 branch bases (4–8B tokens per arm per branch).
- **U6.** WSD reruns of the L4/L16 training-length grids, so cross-study comparisons need no schedule offset.
- **U7.** A HaLViT shared/unshared twin under HaLViT's own recipe (100–600 epochs at 224 px); ImageNet does not fit the 25 GB
  UHeM quota, so this needs another storage plan.
- **U8.** A data-constrained language study trained until the unshared model overfits (many passes over a 10–20M-token
  subset), the direct test of the data-reuse mechanism.
- **U9.** GPTQ/AWQ or short QAT of the 124M 640 pair (GPTQ itself is local-scale once implemented; the shared tensor
  needs a choice of which role's Hessian to use).
