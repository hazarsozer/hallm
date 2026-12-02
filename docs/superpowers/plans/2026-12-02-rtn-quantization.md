# RTN quantization of the L16 FineWeb models — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Code to fake-quantize the 18 L16 FineWeb checkpoints (fp32 / bf16 / int8 / int4), measure test perplexity, and read the pre-registered verdicts. Nothing in this plan runs the 72 evaluations.

**Architecture:** One library module `src/hallm/quant.py` (quantizer, byte accounting, per-checkpoint evaluation, reading rules), separate from the training path. Two thin CLIs: `scripts/run_quant.py` (evaluations → `results/quant/<run-id>.json`) and `scripts/read_quant.py` (verdict tables from those JSONs). The reading code is written and tested **before** any evaluation runs.

**Tech Stack:** Python, PyTorch, pytest, `uv run`.

**Spec:** `docs/superpowers/specs/2026-12-02-rtn-quantization-design.md` (merged, PR #25).

## Global Constraints

- No change to model, sharing, eval, data, train code or `configs/`. Reuse `build_model_from_checkpoint` (`src/hallm/train.py:222`), `evaluate_perplexity` (`src/hallm/eval.py:22`), `load_bin`, `file_sha256`.
- Quantized set = every 2-D tensor whose name starts with `blocks.`. Never `tok_emb`, `pos_emb`, `head`, LayerNorm.
- Group size 128 along the stored last dim; symmetric; `qmax = 2^(b−1) − 1`; scale fp32 → fp16 → fp32 before dividing; `torch.round`; clamp to ±qmax; zero scale → zeros.
- Effective bits: bf16 16, int8 8.125, int4 4.125. Expected linear-weight counts: A0 50,331,648; A2 25,165,824.
- Eval: `evaluate_perplexity(model, test, 512, 8, device)`, fp32, no autocast; fresh model per condition.
- fp32 gate: |ppl_fp32 / json test_ppl − 1| ≤ 0.001, else raise and stop. Test-split sha256 must equal the JSON's `test_split_sha256`.
- Verdict rule form: same sign in all 3 seeds **and** |mean| > 2·SE, SE = sample SD / √3.

## Review Focus

1. A2 shared tensor: the in-place quantization must hit the single `nn.Parameter`, so both the W and Wᵀ roles see ŵ. Tested in Task 1.
2. `head.weight` is tied to `tok_emb.weight`. Iterating `state_dict()` would list it under `blocks.`-free names, but quantizing via `named_parameters()` must never touch it. Tested in Task 1.
3. A missing or mismatched checkpoint or test split must stop the run, not write a partial JSON. Tested in Task 2.
4. Re-running must not silently overwrite an existing `results/quant/<run-id>.json`; skip unless `--overwrite`. Tested in Task 2.
5. The reader must refuse to give a verdict when any of the 3 seeds is missing for a cell. Tested in Task 3.

---

### Task 1: Quantizer and byte accounting

**Files:** Create `src/hallm/quant.py`, `tests/test_quant.py`.

**Interfaces — Produces:**
- `CONDITIONS = ("fp32", "bf16", "int8", "int4")`, `EFFECTIVE_BITS = {"bf16": 16.0, "int8": 8.125, "int4": 4.125}`
- `rtn_fake_quant(w: Tensor, bits: int, group: int = 128) -> Tensor` (new tensor, same shape and dtype as `w`)
- `quantized_param_names(model: GPT) -> list[str]`
- `apply_condition(model: GPT, condition: str) -> None` (in place, under `torch.no_grad()`)
- `linear_weight_count(model: GPT) -> int`
- `stored_bytes(n_weights: int, condition: str) -> int` (= n_weights · bits / 8; fp32 → 4 bytes/weight)

- [ ] **Step 1: Write the failing tests** in `tests/test_quant.py`:
  - `test_rtn_int_range_and_error_bound`: random `(64, 256)` fp32, bits 4 and 8. Reconstruct `q = ŵ / s`, where `s` comes from each group's fp16 scale. `q` is integral and |q| ≤ qmax. |ŵ − w| ≤ s/2 + 1e-6 per group.
  - `test_rtn_groups_along_last_dim`: a `(2, 256)` tensor whose first 128 columns are ×1000 larger. The small group's error stays ≤ its own s/2, which proves the scales are separate per 128 columns.
  - `test_rtn_zero_group`: an all-zero tensor gives zeros, with no NaN.
  - `test_rtn_rejects_bad_group`: last dim 100 raises `ValueError`.
  - `test_quantized_names_a0_a2`: built from `SHAPES["s30x2"]` (`src/hallm/model/config.py`) via `dataclasses.replace(..., n_layer=2)` then `arm_config(base, "A0"|"A2")`. For A0, the names are exactly `attn.{q,k,v,proj}.weight` and `mlp.{fc,proj}.weight` per block. For A2, they are `attn.w_q`, `attn.w_kv` and `mlp.w`. Neither list contains `tok_emb`, `head` or `ln`.
  - `test_shared_tensor_quantized_once`: an A2 model after `apply_condition(m, "int4")`. `m.blocks[0].mlp.w` equals `rtn_fake_quant(orig, 4)`. The forward output equals that of a manual model whose `w` was set to ŵ.
  - `test_embeddings_untouched`: `tok_emb.weight` and `head.weight` are bit-identical before and after `int4` and `bf16`.
  - `test_bf16_condition`: the quantized tensors equal `orig.bfloat16().float()`, and the others are unchanged. `fp32` changes nothing.
  - `test_byte_counts_s30x2`: full 16-layer `s30x2` models give `linear_weight_count` = 50,331,648 for A0 and 25,165,824 for A2. `stored_bytes(A0, "int8")` = 51,118,080. `stored_bytes(A2, "bf16")` = 50,331,648. `stored_bytes(A0, "int4")` = 25,952,256. `stored_bytes(A2, "int8")` = 25,559,040.
- [ ] **Step 2:** `uv run pytest tests/test_quant.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `src/hallm/quant.py` per Global Constraints. In `rtn_fake_quant`, reshape to `(-1, group)` over the last dim, compute `s32 = amax / qmax`, then `s = s32.half().float()`. Where `s == 0`, output 0; otherwise output `clamp(round(w / s), −qmax, qmax) · s`, then reshape back. `apply_condition` iterates `named_parameters()`, so the tied head appears once, as `tok_emb`, and is excluded by the `blocks.` prefix.
- [ ] **Step 4:** `uv run pytest tests/test_quant.py -q`. Expected: all pass. Then `uv run pytest -q` shows no new failures (the 5 known Windows failures stay).
- [ ] **Step 5: Commit:** `feat(quant): RTN fake-quantizer and byte accounting (spec 2026-12-02)`.

### Task 2: Per-checkpoint evaluation and runner CLI

**Files:** Modify `src/hallm/quant.py`. Create `scripts/run_quant.py`. Extend `tests/test_quant.py`.

**Interfaces:**
- Consumes: Task 1.
- Produces: `evaluate_checkpoint(ckpt: Path, test_bin: Path, ref_json: Path, device, eval_fn=evaluate_perplexity) -> dict` with keys `run`, `arm`, `budget` (1/2/4, parsed from `-fw<b>x`), `seed`, `ref_test_ppl`, `ppl` {condition: float, 4 d.p.}, `bytes` {condition: int}, `linear_weights`, `test_split_sha256`, `git_commit`, `device_name`, `torch_version`. Also `GateError(RuntimeError)`.
- CLI: `uv run python scripts/run_quant.py [--runs RUN_ID ...] [--overwrite] [--dry-run]`. Defaults to the 18 runs `L16-{A0,A2}-s{1337,1338,1339}-fw{1,2,4}x`. Writes `results/quant/<run-id>.json`. `--dry-run` only checks that the files exist and that the sha256 matches, then prints the plan.

- [ ] **Step 1: Write the failing tests.** Use a tiny checkpoint saved with `save_checkpoint` to `tmp_path`: `ModelConfig(vocab_size=256, block_size=64, n_embd=128, n_layer=2, n_head=2, ffn_mult=4)` (not `smoke`: its n_embd 64 is not a multiple of 128) with arm A2, plus a tiny random `uint16` test.bin and a ref JSON:
  - `test_evaluate_checkpoint_order_and_fresh_model`: with a stub `eval_fn` that records the condition's first quantized tensor, the conditions run in order fp32 → bf16 → int8 → int4. Each one starts from the original weights (int8 sees the original, not bf16 output). The ref JSON gets `test_ppl` set to the stub's fp32 value.
  - `test_gate_fails`: a ref `test_ppl` 0.2% off raises `GateError`, and the stub is called only once (for fp32).
  - `test_sha_mismatch`: a wrong `test_split_sha256` raises `GateError` before any eval.
  - `test_runner_skips_existing`: `run_quant.main(["--runs", X])` with an existing output and no `--overwrite` leaves the file unchanged.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3: Implement.** Load a fresh model per condition with `build_model_from_checkpoint(ckpt, map_location=device)`. Set `torch.backends.cuda.matmul.allow_tf32 = False` explicitly in the CLI. Write the JSON only after all 4 conditions succeed. Paths are resolved with `pathlib`, never by splitting strings on `/` (see the known Windows path-split bug).
- [ ] **Step 4:** `uv run pytest tests/test_quant.py -q`, all pass. `uv run python scripts/run_quant.py --dry-run` prints 18 runs and "sha256 ok" for each, without loading a model onto the GPU.
- [ ] **Step 5: Commit:** `feat(quant): per-checkpoint evaluation with fp32 gate, runner CLI`.

### Task 3: Reading rules (written before any result exists)

**Files:** Modify `src/hallm/quant.py`. Create `scripts/read_quant.py`. Extend `tests/test_quant.py`.

**Interfaces:**
- Consumes: the JSON schema from Task 2.
- Produces:
  - `verdict(values: list[float]) -> str`, returning `"neg"`, `"pos"` or `"none"`. It needs exactly 3 values, otherwise `ValueError`. Returns `"neg"` if all < 0 and |mean| > 2·SE, `"pos"` if all > 0 and mean > 2·SE.
  - `q1_cells(rows) -> list[dict]`, one dict per (pair P1/P2, budget) with per-seed m, mean, SE and label. A `"neg"` result is labelled "Fewer bits wins", `"pos"` "Sharing wins", and `"none"` "Inconclusive".
  - `q2_cells(rows) -> list[dict]`, one dict per (int8/int4, budget) with per-seed F, mean, SE and label. A `"pos"` result is labelled "Sharing is more fragile", `"neg"` "Sharing is more robust", and `"none"` "No difference shown".
  - `scripts/read_quant.py` prints markdown tables (Q1, Q2, deg per arm, and all 72 perplexities) from `results/quant/*.json`. It prints nothing interpretive beyond the labels.

- [ ] **Step 1: Write the failing tests:**
  - `test_verdict_rules`: `[-1, -1.1, -0.9]` gives `"neg"`. `[1, 1.2, 0.8]` gives `"pos"`. `[-1, 0.5, -2]` gives `"none"` (sign mixed). `[-0.1, -5, -0.1]` gives `"none"` (|mean| ≤ 2 SE). Two values raise `ValueError`.
  - `test_q1_formula`: with hand-made rows where A0@int8 = 99 and A2@bf16 = 100 in every seed, m = −1.0 per seed and P1 reads "Fewer bits wins". P2 compares A0@int4 with A2@int8.
  - `test_q2_formula`: with A0 bf16/int4 = 100/101 and A2 = 100/103, F = 2.0 percentage points and the label is "Sharing is more fragile".
  - `test_missing_seed_refuses`: rows with only 2 seeds for a budget raise `ValueError` naming the cell.
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3: Implement** using the §6 formulas verbatim (spec lines in `## 6`).
- [ ] **Step 4:** All tests pass. `uv run pytest -q` shows no new failures.
- [ ] **Step 5: Commit:** `feat(quant): pre-registered reading rules and report CLI`.

### After the plan (not part of this branch's work)

Open the code PR and get it merged with Alper's approval. Then, **only on Alper's explicit go-ahead**, run `scripts/run_quant.py` (about 2–3 h on the laptop) and open a results PR with the JSONs, the outcome doc, RESULTS.md and CHANGELOG.
