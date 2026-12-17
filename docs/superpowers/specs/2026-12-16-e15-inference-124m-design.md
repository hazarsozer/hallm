# E15: inference memory and speed of the 124M models (descriptive)

> Pre-registration of a measurement, 2026-12-16, before any number exists. Settles review clusters 25 ("who is the
> user?") and the systems juror's questions on what W+Wᵀ saves at inference (docs/thesis/review/QUESTION-BANK.md).

Models: `124M-A0` (unshared, 12 layers), `124M-A2` (W+Wᵀ, 12 layers), `124M-L6-A0` (unshared, 6 layers, A2's stored
weights), `final_tpp160.pt`. RTX 4070 SUPER, bf16 autocast, eager and torch.compile. Measured: weight bytes resident on
the GPU (fp32 as stored), prefill throughput (one forward over B × 1024 tokens, B = 1, 8), naive decode tokens/s (prompt
128, 128 new tokens; our GPT has no KV cache, so each step re-runs the context — eager only), peak memory of a B = 8
prefill. Script: `scripts/inference_bench_124m.py`; output `results/analysis/inference-bench-124m.json`.

Expectations stated in advance (no verdict): A2 holds ~66% of A0's weight bytes (81.87M vs 124.34M parameters, the
embeddings dominate the rest) and has about the same per-token compute as A0, so prefill and decode speed ≈ A0's;
L6 holds the same bytes as A2 at about 0.7× the compute (the LM head is shared by all). If A2 is materially slower than
A0, the transposed use of the shared matrices costs time on this stack.

Limits: one GPU, one framework, no KV cache, no quantized kernels; it says what this code does, not what a tuned
serving stack would.
