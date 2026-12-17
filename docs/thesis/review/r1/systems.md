# Jury review r1: systems and inference (Eng. M.)

Reviewer angle: serving LLMs on GPUs and edge devices: memory traffic, KV cache, kernels, file formats,
deployment cost. Read from the report alone (chapters 00–06, references.bib, figures f2–f9).

Numbers I derived from the report's own tables, to use in the questions:

- At 124M the embeddings are 39.38M of A0's 124.34M parameters (Table 4-1). W+Wᵀ halves the 85M non-embedding
  weights, but the whole bf16 checkpoint only goes from about 249 MB to about 164 MB (−34%), not −50%.
- In the quantization comparison the embeddings stay in bf16 (about 79 MB) for both arms. So at the P2 point
  (A0 int4 43.8 MB against A2 int8 43.1 MB, Table 4-4) the embeddings are about 64% of the file, and that part
  is never quantized.
- The 124M pair processed about 94B token-steps per arm: the main run to 0.8 × 79.6B, plus 20% cooldowns on six
  branches. At 409k tokens/s that is about 64 h, which matches the 64 node-hour estimate and the 70 h of wall clock.
  So the 124M pair cost about 280 A100-hours. The report never states this number. With 291.6 forward GFLOPs per
  1024-token sequence, 409k tokens/s implies about 175 TFLOP/s per A100, about 55% MFU (model FLOPs utilisation,
  the share of peak bf16 throughput actually used).

---

## 1. Questions

### Q1. "When I load your A2 model into vLLM, TensorRT-LLM or llama.cpp, does it actually use half the GPU memory, or does the engine materialise Wᵀ?"
- **Why it hurts:** Production engines fuse Q/K/V into one GEMM and pre-pack each weight into a layout that
  their kernels need (Marlin, ExLlama, llama.cpp blocks are all laid out along the reduction dimension). V = W_kvᵀz
  next to K = W_kv z cannot go into a fused QKV GEMM without a second, transposed copy. If the engine keeps that
  copy, the saving shrinks to disk and download size, and quantization or plain zstd already handles those better.
- **Where:** Ch. 4.1 ("A2 still performs all six matrix products"); Ch. 5.1 memory accounting ("stored, downloaded
  and loaded weight size"); Summary ("store half the non-embedding weights").
- **Satisfying answer:** An argument that names the kernel path: cuBLAS `transa` flags for unquantized
  bf16, and what happens under fused-QKV and pre-packed int4 kernels. Better: peak `torch.cuda.memory_allocated`
  for both arms in a real inference loop, with and without `torch.compile`.
- **Severity: 4**

### Q2. "Decode at batch 1 is memory-bandwidth bound. Does A2 read each stored W once per token or twice? You never measured tokens per second."
- **Why it hurts:** This is the only way W+Wᵀ could beat "same FLOPs, same KV" at serving time: if both uses hit the
  same bytes while they are still in cache, the weight traffic halves. In the FFN, W and Wᵀ are used back to back.
  One 3072×768 bf16 matrix is 4.7 MB, which fits in an A100's 40 MB L2, so the second read could be close to free.
  In attention, W_q is used at the start and again at the end of the sublayer, so its second read may come from
  DRAM. The report claims nothing either way, so the one plausible systems upside of the method is left untested.
- **Where:** Ch. 3.1 (ITU-T F.748.11 is cited for metrics, and there are "no requirements on latency"); Ch. 5.1
  memory accounting; Ch. 6 (no latency anywhere).
- **Satisfying answer:** A small new measurement: batch-1 and batch-8 decode tokens/s and DRAM bytes read
  (Nsight Compute `dram__bytes_read`) for A0 and A2 at 124M. Do it once on the 4070 SUPER and once on a CPU with
  llama.cpp-style memory, where a 124M model is bandwidth-bound and not launch-bound. Or an honest statement that
  at 124M a GPU decode step is launch-bound, so bandwidth savings cannot show there.
- **Severity: 4**

### Q3. "Your one win for W+Wᵀ (P2 at 124M, +7.93%) rests on symmetric, zero-point-free, g128 RTN int4 with 15 levels. Why should I believe any real int4 format would lose 24% on A0?"
- **Why it hurts:** Nobody ships plain symmetric RTN g128 int4. llama.cpp Q4_0 uses g32 at 4.5 bits per weight,
  Q4_K adds per-block minimums, GPTQ/AWQ g128 carry zero-points (about 4.25 bpw), and HQQ needs no calibration data
  and still beats RTN. A 24% int4 loss on a 124M model trained 640 tokens/param is large. It could be a quirk of the
  quantizer (no zero-point, max-abs scaling with no clipping search, fp16 scale) rather than a property of the
  model. The Summary and Conclusions still headline the cell.
- **Where:** Ch. 4.4 RTN quantization; Table 5-23; Summary last sentence; Ch. 6 item 4.
- **Satisfying answer:** A new, cheap measurement. All checkpoints exist, it needs no calibration, and it costs
  minutes per checkpoint: asymmetric g32/g64 RTN, or HQQ, on A0 at 640, plus a check of their own quantizer against
  a reference implementation on GPT-2. Failing that, drop the cell from the Summary or state its quantizer dependence
  there.
- **Severity: 4**

### Q4. "At 124M, where is the unshared model with the same stored bytes as A2? That is the model a deployer would actually pick."
- **Why it hurts:** The deployment alternative to an 81.9M-total A2 is an unshared model of about 82M total
  parameters. It is also cheaper to run: fewer FLOPs, and a smaller KV cache if it is shallower. The 124M study
  compares only the same shape (A0 against A2), so at the largest and most relevant scale the "W+Wᵀ loses at fixed
  storage" claim rests on 25–50M pilot results at about 16 tokens/param, carried over to 640 tokens/param.
- **Where:** Ch. 5.2 Exp. 6 (iso-storage only at L4/L8/L16); Exp. 14; Summary and Conclusions generalise it.
- **Satisfying answer:** An argument from existing numbers: A2 at 640 ≈ A0 at 64, and A0 int8 has A2-bf16's
  bytes. Better: one iso-storage unshared run at 124M-scale (for example d = 544 or 6 layers) at one training length.
- **Severity: 4**

### Q5. "Isn't W+Wᵀ simply dominated on every axis a practitioner pays for? A2 at 640 tokens/param scores like A0 at 64, and A0 at 64 in int8 has the same bytes, the same FLOPs per token, the same KV, and one tenth of the training compute."
- **Why it hurts:** This argument closes the practical question with numbers the report already has, and the
  report never makes it. Instead it spreads the verdict over six partial comparisons. An examiner who makes this
  argument in the room and hears no prepared answer will conclude that the authors did not think in cost terms.
- **Where:** Table 5-19 (A0 at 64 row), Table 5-23, Ch. 5.8 Discussion, Ch. 6.
- **Satisfying answer:** An argument: a short Pareto statement over (weight bytes, inference FLOPs, KV,
  training FLOPs, quality) built from existing numbers, ideally as one table or figure.
- **Severity: 3**

### Q6. "Modern decoders use grouped-query attention. With GQA, W_kv is d_kv × d, so V = W_kvᵀ z doesn't even type-check. Isn't your attention scheme structurally incompatible with every model people deploy today?"
- **Why it hurts:** The report lists GQA as "untested" (C5, Ch. 6 future work). It is worse than untested: K = W z
  needs W ∈ R^{d_kv×d}, and then Wᵀz needs z ∈ R^{d_kv}. Under GQA the K/V projections are also already small, so
  little is left to save. For SwiGLU (three FFN matrices), tying up and down projections saves one third of the FFN,
  not half.
- **Where:** Ch. 2.3 sub-question 1, C5, Ch. 6 "Modern decoder components".
- **Satisfying answer:** An argument: say which of the four ties survive under GQA and SwiGLU, and the resulting
  storage saving for, for example, a Llama-3-8B shape (likely well under 50%).
- **Severity: 3**

### Q7. "Your headline is '50% of the non-embedding weights'. What is the actual file-size reduction of the checkpoint you published, and of a GGUF of it?"
- **Why it hurts:** At 124M the embeddings are 32% of A0, so the bf16 checkpoint shrinks by about 34%. In the
  quantized comparison the bf16 embeddings make up about 64% of the file at the P2 point. Real formats quantize the
  embeddings too (llama.cpp typically keeps the output tensor at Q6_K). "Matched memory" on linear weights only is a
  narrower claim than the reader takes from it.
- **Where:** Summary; Table 4-1; Table 4-4 ("non-embedding linear weights"); Ch. 5.6.
- **Satisfying answer:** Existing numbers plus `ls -l` on the published files. Add one row per arm with the total
  bytes at bf16, at a Q8_0-style format and at a Q4-style format.
- **Severity: 3**

### Q8. "The shared model degrades 61% at int4. Did you check whether that is the group axis? A group of 128 along W's last dimension runs along the reduction axis for one role and along the output axis for the other."
- **Why it hurts:** For y = Wx the groups (along d) line up with the dot product. For Wᵀu the same groups run along
  the output dimension, so a single per-group scale is shared by different output channels and the reduction axis
  has no group structure. This is also why a real int4 GEMM kernel cannot serve both roles from one packed tensor
  (see Q1). "Rounding error enters twice" (Ch. 5.6) is offered as an untested reason, but the group axis is a more
  specific and directly testable one.
- **Where:** Ch. 4.4 ("groups of 128 consecutive weights along each tensor's stored last dimension"); Table 5-22;
  Table 5-23; Exp. 13 caveat.
- **Satisfying answer:** A new, minutes-long measurement: quantize A2 with groups along the other axis, or
  per-role. Also report the weight kurtosis or max/RMS ratio of A0 and A2 at 640.
- **Severity: 3**

### Q9. "You judge a deployment trade-off on perplexity alone. Did you run the zero-shot benchmarks on the quantized models?"
- **Why it hurts:** A 61% perplexity increase and the P2 flip are read only on FineWeb-Edu test perplexity at
  context 1024. Quantization damage is known to be uneven across tasks, and the report itself argues (Ch. 2, Ch.
  5.5) that perplexity hides which abilities are lost. The adapter and checkpoints exist.
- **Where:** Ch. 5.6 vs Ch. 5.5; Ch. 3.4 (primary metric).
- **Satisfying answer:** A new, cheap measurement: lm-eval on the four P2 checkpoints at 640 (A0 int4, A2
  int8). Or an argument for why perplexity is sufficient here.
- **Severity: 3**

### Q10. "Your motivation lists edge hardware and downloads. Name one device or product where going from 170 MB to 85 MB of weights for a 124M model changes a deployment decision."
- **Why it hurts:** At 124M, weight bytes are trivial on every target, and the KV cache overtakes the weights at
  modest batch and context (Table 5-7). The intro's motivation (storing, downloading, edge) and the declared scope
  ("research only … no deployment work") pull against each other, and the jury will ask which one the grade
  should follow.
- **Where:** Ch. 1.1 first paragraph vs "no deployment work"; Ch. 3 opening ("no requirements on … latency").
- **Satisfying answer:** An argument: restate the practical claim as "a mechanism study whose cost rate
  (0.24–0.29% per % of storage) is what would carry to larger models", and drop the edge framing.
- **Severity: 2**

### Q11. "Did the shared arm train at the same wall-clock speed? '409k tokens per second per arm' — is that the same number for A0 and A2?"
- **Why it hurts:** "Compute is unchanged" is an analytic FLOP claim. In practice the transposed use, the summed
  gradient of one parameter used in two roles, and `torch.compile`'s handling of a tied parameter can change step
  time. A2 also halves the AdamW state (about 0.5 GB less at 124M), a training-memory upside the report never
  claims. Either way the authors should know.
- **Where:** Ch. 4.3 ("about 409k tokens per second per arm"); Ch. 4.1; Table 4-1 Fwd GFLOPs.
- **Satisfying answer:** An existing number: per-arm tokens/s and peak memory from the training logs, plus
  MFU.
- **Severity: 2**

### Q12. "What did the whole project cost in A100-hours, and what did the 124M pair cost? I see CPU-hours, estimates, and an account balance 'lagging by six hours'."
- **Why it hurts:** For a pipeline that is meant to be reproducible, the cost of reproducing it is the first number
  a reader needs. The report gives an estimate (64 node-hours) and not the actual. By my arithmetic the actual was
  about 70 h on 4 A100s ≈ 280 A100-hours, and about 94B token-steps per arm, not the 79.6B quoted.
- **Where:** Ch. 3.3 NFR-6; Ch. 4.3 Compute; Ch. 6 "What the Project Delivered".
- **Satisfying answer:** Existing numbers: one table of A100-hours (and local GPU-hours) per study, with actual
  values next to the estimates.
- **Severity: 2**

### Q13. "Your FineWeb-Edu test split sits 8.4% above validation, cause unknown, and every 124M number uses that split. How do you know your evaluation pipeline has no bug?"
- **Why it hurts:** An unexplained offset in the evaluation pipeline that is as large as the measured effects is a
  red flag to an engineer, even if it cancels within a pair. Possible causes include document-boundary handling at
  window edges, the EOT separator, or one shard differing in domain or length. A2 and A0 might also be affected
  differently on long documents.
- **Where:** Ch. 5.1 Exp. 8; Threats to Validity "Corpora and splits".
- **Satisfying answer:** A cheap measurement: per-split token-length and domain statistics, perplexity on a
  re-drawn split from another shard, and whether g is the same on both.
- **Severity: 2**

### Q14. "Under tensor parallelism, K for head j uses the rows of W_kv's block j, and V for head j uses its columns. How do you shard that?"
- **Why it hurts:** The FFN tie happens to align with Megatron's column-then-row split (the rows of W serve both
  roles), and so does the Q/O tie. The K/V tie mixes every row block into each head's values, so it needs either
  replication or an all-gather per layer. The model might not even be servable with standard TP. Students rarely
  prepare for this one.
- **Where:** Ch. 4.1 W+Wᵀ, the paragraph on per-head alignment ("values and keys are tied across heads").
- **Satisfying answer:** An argument: say so, and note that this makes A2attn costlier to serve than A2ffn
  at scale. That would refine the "recommended configuration is A2attn" of Exp. 4.
- **Severity: 2**

### Q15. "Your iso-storage arms (looped and W+Wᵀ) double the depth, so they double latency and roughly double the KV cache. Is '−3.2% perplexity for 2× latency' a win anyone would deploy?"
- **Why it hurts:** "Looping beats W+Wᵀ at fixed storage" is presented as the positive takeaway (Contribution 3,
  Ch. 6 item 2). From a serving view both arms pay 2× FLOPs, and the unshared model with the extra storage is 8–11%
  better at the same compute. Storage is rarely the binding constraint at these sizes.
- **Where:** Table 5-8; Figure 5-4; Ch. 5.2 "What the claim covers" (KV is handled, latency is not).
- **Satisfying answer:** An argument from existing numbers: state the latency cost next to every fixed-storage
  claim, and say in which regime (storage-bound, compute-free) the result applies.
- **Severity: 2**

### Q16. "Why didn't you include a low-rank baseline? Rank-d/2 factorisation of the same matrices halves storage *and* FLOPs."
- **Why it hurts:** From a systems view the obvious same-storage competitor is SVD or a trained low-rank
  factorisation, which also cuts compute and therefore latency. W+Wᵀ saves no compute. The report places W+Wᵀ next
  to tensor decomposition (Ch. 2.1) but tests only looping and quantization.
- **Where:** Ch. 2.1 Tensor Decomposition; Ch. 5.6 (only quantization as "the standard alternative").
- **Satisfying answer:** An argument for leaving it out (scope, time), or an L8 low-rank arm at matched storage from
  the existing harness (about 2 GPU-hours).
- **Severity: 2**

---

## 2. Weak spots in the report

1. **No deployment measurement under a deployment motivation.** *Place:* Ch. 1.1 (edge, downloads), Ch. 2.4/3.1
   (ITU-T F.748.11 cited as the basis for metrics). *Problem:* F.748.11 is a standard for benchmarking
   accelerators (latency, throughput, energy), yet the report gives none of those, only parameter counts and
   analytic FLOPs. *Fix:* Add one small table (batch-1/8 decode tokens/s and peak memory, both arms, 124M, one GPU
   and one CPU), or cite the standard only for what is reported and narrow the motivation paragraph.

2. **"Bytes" are analytic, linear-only, and simulated.** *Place:* Table 4-4, Ch. 5.6. *Problem:* Embeddings
   are left out even though they are 32% of parameters at 124M, quantization is simulated in fp32, and no file was
   ever written. *Fix:* Add total checkpoint bytes per arm at bf16 / 8-bit / 4-bit with the embeddings included, and
   say plainly that the quantized evaluation is simulated (weights dequantized, fp32 compute).

3. **The single W+Wᵀ win is promoted beyond its support.** *Place:* Summary last sentence, Contribution 5, Ch. 6
   item 4. *Problem:* It rests on one seed, the weakest int4 quantizer, and perplexity only. *Fix:* Run asymmetric
   g32 RTN or HQQ on the 640 checkpoints (minutes). Otherwise rephrase the Summary as "under plain RTN int4 only"
   and add a 124M panel to Figure 5-8 (the figure currently shows only L16, although 124M holds the headline cell).

4. **Internal inconsistencies a jury will spot in minutes.** *Place:* Ch. 1 ("Two claims … were later withdrawn")
   vs Ch. 5.7 (six) and Ch. 6 ("six retracted claims"); Ch. 5 ("experiment numbers (1 to 15)") vs Ch. 3/4
   ("Experiment 16"), while the 124M quantization section has no number and no Experiment 15 heading exists; Ch. 1
   "Chapter 7 lists the references". *Fix:* Settle the count and the numbering in one pass, and give every
   Chapter 5 study a numbered heading.

5. **Leftover `[TODO]` markers.** *Place:* Ch. 3.5 (work split), Ch. 4.5 (L4 decomposition hardware), Ch. 5.8
   (HaLViT 300/600 epochs). *Problem:* The Ch. 4.5 one concerns how a reported verdict was computed. *Fix:* Resolve
   all three before submission. Any remaining TODO in a final report costs credibility with every examiner.

6. **Conclusions contradict the Discussion on the data-reuse hypothesis.** *Place:* Ch. 6 ("Our reading of why
   HaLViT succeeds … is the data-reuse hypothesis: W+Wᵀ is cheap when the unshared model cannot use its capacity")
   vs Ch. 5.8 ("the mechanism it proposed … is not what we observe"; A0 kept improving; same fall without
   repetition). *Fix:* Rewrite the Ch. 6 paragraph to the Ch. 5.8 position: longer training narrows the gap, the
   capacity-saturation mechanism is not supported, and the 124M plateau is unexplained.

7. **Compute reported in the scheduler's units, as estimates.** *Place:* NFR-6, Ch. 4.3. *Problem:* The report
   gives CPU-hours, an estimate for the 124M run and a lagging account balance, but no total GPU-hours, no per-arm
   throughput and no MFU. *Fix:* Add one table: per study, A100-hours (actual), local GPU-hours, tokens processed
   (including cooldown branches, about 94B per 124M arm) and tokens/s per arm.

8. **No iso-storage comparator at the scale that matters.** *Place:* Exp. 14, Summary ("quantization or looping
   are better uses of the same storage … up to 124M"). *Problem:* At 124M neither looping nor an iso-storage unshared
   model was trained, so "up to 124M" for the fixed-storage claim is an extrapolation from 25–50M. *Fix:* Scope the
   sentence ("looping: measured up to 50M non-embedding"), and add the Q5 Pareto argument, which needs no new run.

9. **Unexplained evaluation offset left open.** *Place:* Exp. 8, Threats to Validity. *Fix:* Give split
   statistics (mean document length, share of windows that cross an EOT), or recompute g on a second held-out
   shard. Half a page closes it.

10. **Architecture limits understated.** *Place:* C5, Ch. 6 future work. *Problem:* GQA is listed as "untested"
    when the K/V tie cannot be applied to it as defined, and SwiGLU lowers the maximum saving to one third of the
    FFN. *Fix:* Two sentences in Ch. 6 "Modern decoder components" giving the achievable saving for a GQA + SwiGLU
    shape.

---

## 3. What I found convincing

- The controlled pairing (same seed, same data order, same code version, generated configs) and the pre-registered
  reading rules. Failed predictions are scored, not hidden, so the negative result is credible.
- The KV-cache accounting (Table 5-7, Exp. 6 "What the claim covers"). This is rare in student work and exactly
  right: it caps the claim at stored weights and shows that depth bought with saved storage is partly paid back in
  the cache.
- The 124M pipeline engineering: a deterministic (seed, step) → batch mapping, exact resume tested bit-for-bit on
  CPU, WSD branches stored for later cooldowns, the add-only Hub rule, and an honest write-up of both disk-quota
  incidents, including the deleted-but-mmapped files lesson. Implied MFU of about 55% on 2 A100s is solid.
- Evaluation hygiene: the lm-eval adapter checked against the `hf` backend item by item, and fp32 vs bf16 flips
  caught. Every reused checkpoint must reproduce its stored perplexity before any new number is read.

---

## 4. Verdict

As a systems examiner I accept the negative result. The pairing is tight, the cost of W+Wᵀ is measured carefully
across scale, sublayer and training length, and the authors already scope their claim to stored weights because
FLOPs and the KV cache are unchanged. The weakness is that the report talks about deployment (edge, downloads,
"matched memory", a quantization win) without one deployment measurement. Its bytes are analytic and leave out a
third of the model. Its quantizer is the weakest int4 baseline in use, and that quantizer produces the only result
favouring W+Wᵀ. It never asks whether a real inference engine can keep a single copy of W for both roles at all,
which is the precondition for any runtime saving. None of this overturns the conclusion; if anything, the Q5
dominance argument makes it stronger. But the team should expect to be pushed on Q1–Q4. Before the defence they
should (a) settle the internal inconsistencies and TODOs, (b) run a calibration-free asymmetric or g32 int4 check on
the 640 checkpoints, and (c) either measure decode tokens/s and memory for both arms or remove the deployment
framing. With those fixes I would grade the work as strong for a Design II project. As written, I would grade it as
rigorous research whose practical claims run ahead of its measurements.
