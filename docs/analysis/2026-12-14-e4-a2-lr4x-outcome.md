# E4 A2 learning rate at 4× (L8): outcome

Spec: `docs/superpowers/specs/2026-12-14-e4-a2-lr4x-l8-design.md` (a54bfdd). Run: `L8-A2-s1337-lr4x`, RTX 4070 SUPER,
2026-12-14 19:59 → 22:19 (140 min), 50,000 steps, commit 79fdee6+. Artifact: `results/runs/L8-A2-s1337-lr4x.json`.

| A2, L8, seed 1337 | 1× | 2× | 4× |
|---|---|---|---|
| val_ppl | 29.677 | 29.429 | **30.388** |
| test_ppl | 30.182 | 29.658 | 30.435 |

**Pre-registered rule: bracketed** (v₄ = 30.39 > v₂ + 0.29 = 29.72). A2's learning-rate optimum lies between 1× and 4×,
near 2×. The best-vs-best L8 cost of 12.9% (A2 at 2× against A0 at 1×, 26.06) is the fair number; the default-lr
14.4% overstates the cost by about 1.5 points, and tuning does not come near the 2% bar. One seed; the 2× run was on
the RTX 3070 Ti, this one on the 4070 (band ±1% of the 2× value, per the spec).
