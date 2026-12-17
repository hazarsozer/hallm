# E15 inference memory and speed of the 124M models: outcome

Spec: `docs/superpowers/specs/2026-12-16-e15-inference-124m-design.md` (9afa50e). Run: RTX 4070 SUPER, 2026-12-16 ~08:00,
torch 2.13, bf16 autocast, `final_tpp160.pt`. Artifact: `results/analysis/inference-bench-124m.json`.

| model | weights on GPU (fp32) | prefill B=1 eager / compiled | prefill B=8 eager / compiled | naive decode B=1 | naive decode B=8 |
|---|---|---|---|---|---|
| A0, 12 layers | 498.2 MB | 104k / 137k tok/s | 144k / 193k tok/s | 320 tok/s | 996 tok/s |
| A2 W+Wᵀ, 12 layers | 328.3 MB | 121k / 145k | 142k / 196k | 371 | 1,059 |
| L6, 6 layers | 328.2 MB | 147k / 190k | 200k / 306k | 511 | 1,801 |

Reading (descriptive, as pre-registered):
- **Memory:** W+Wᵀ holds 34% fewer weight bytes than A0 (66% of A0, as expected: the 39.4M embedding parameters are
  not shared), exactly L6's footprint.
- **Speed:** sharing costs no speed. At batch 8 A2 runs at A0's speed (−1% eager, +1% compiled), so using each matrix as
  W and as Wᵀ adds no visible overhead on this stack. At batch 1, where weight reads dominate, A2 is 16% faster than A0
  in naive decode and 17% faster in eager prefill, consistent with reading fewer unique weight bytes; with compilation
  the gap shrinks to 6%.
- **Against L6 (same bytes):** the half-depth model is 1.2–1.7× faster than A2 everywhere (half the layers). So at equal
  storage W+Wᵀ trades speed for quality: 2.1% better perplexity at 320 tokens/param (Exp 21) for 17–41% lower throughput.

Not reliable, not used: peak memory during prefill (allocator caching across models in one process made eager and
compiled peaks inconsistent). Limits: no KV cache in our GPT (naive decode re-runs the context), no quantized kernels,
one GPU; a tuned serving stack may differ.
