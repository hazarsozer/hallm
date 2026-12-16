# E7 GPT-2 residual-projection init scaling at L16: outcome

Spec: `docs/superpowers/specs/2026-12-16-e7-residual-scaling-l16-design.md` (96f1c36; code f56a5a6). Run `L16-A0-s1337-rs`,
RTX 4070 SUPER, 2026-12-16 23:02 → 2026-12-17 02:01 (179 min; a first attempt at 22:00 stopped on a CUDA out-of-memory
error at step 0 with desktop apps holding ~2.9 GB; rerun with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, an
allocator setting only). Artifact: `results/runs/L16-A0-s1337-rs.json`.

| L16-A0, seed 1337 | val_ppl | test_ppl |
|---|---|---|
| as trained (no residual scaling) | 23.977 | 24.269 |
| with GPT-2 1/√(2L) on attn.proj and mlp.proj | **24.117** | 24.506 |
| (three-seed mean, no scaling) | 23.955 | — |

**Pre-registered rule: no handicap detected** (24.117 lies in 23.77–24.18, the ±0.85% band; the scaled run is 0.58% worse,
not better). Dropping GPT-2's residual scaling did not handicap the deep unshared baseline under this recipe, so the
depth ladder's L16 cost, the H-S slope and ρ stand. The report should say the scaling was omitted for both arms to keep
one recipe (it can only be applied to A0), and that an A0-L16 run with it was no better (this experiment).
One seed; the reference run is from the older harness (2026-08-18), covered by the pooled band.
