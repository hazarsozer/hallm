"""Post-training RTN fake-quantization of the L16 FineWeb models.

Spec: docs/superpowers/specs/2026-12-02-rtn-quantization-design.md (pre-registered, PR #25).
Simulated only: each quantized tensor is rounded to b-bit integers with one fp16 scale per group of
128 weights along its stored last dimension, then dequantized back to fp32 in place. Separate from the
training path; no model, sharing, eval or data code is changed.

For a W+Wᵀ (A2) model the shared tensor is ONE ``nn.Parameter``, so quantizing it in place means both
the W and the Wᵀ role see the same dequantized values, and the stored-bytes count is honest.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
import torch.nn as nn

from hallm.data import load_bin
from hallm.eval import evaluate_perplexity
from hallm.manifest import _git_commit, file_sha256
from hallm.train import build_model_from_checkpoint

CONDITIONS = ("fp32", "bf16", "int8", "int4")
EFFECTIVE_BITS = {"fp32": 32.0, "bf16": 16.0, "int8": 8.125, "int4": 4.125}  # int: +fp16 scale / 128
GROUP = 128
_INT_BITS = {"int8": 8, "int4": 4}


def rtn_fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Symmetric round-to-nearest, per group of ``group`` along the last dim (spec §5).

    s = fp16(max|w| / qmax) used as fp32; q = clamp(round(w / s), ±qmax); ŵ = q·s; s == 0 → ŵ = 0.
    """
    if w.shape[-1] % group != 0:
        raise ValueError(f"last dim {w.shape[-1]} is not a multiple of group size {group}")
    qmax = 2 ** (bits - 1) - 1
    g = w.detach().float().reshape(-1, group)
    s = (g.abs().amax(dim=1, keepdim=True) / qmax).half().float()
    safe = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round(g / safe), -qmax, qmax)
    out = torch.where(s == 0, torch.zeros_like(g), q * s)
    return out.reshape(w.shape).to(w.dtype)


def quantized_param_names(model: nn.Module) -> list[str]:
    """Every 2-D parameter inside the transformer blocks (spec §4). The tied head is reported by
    ``named_parameters`` once, as ``tok_emb.weight``, so it is excluded with the embeddings."""
    return [n for n, p in model.named_parameters() if n.startswith("blocks.") and p.dim() == 2]


@torch.no_grad()
def apply_condition(model: nn.Module, condition: str) -> None:
    """Put the quantized tensors of ``model`` into ``condition`` in place (spec §5 conditions)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    if condition == "fp32":
        return
    names = set(quantized_param_names(model))
    for n, p in model.named_parameters():
        if n not in names:
            continue
        if condition == "bf16":
            p.copy_(p.bfloat16().float())
        else:
            p.copy_(rtn_fake_quant(p, _INT_BITS[condition]))


def linear_weight_count(model: nn.Module) -> int:
    params = dict(model.named_parameters())
    return sum(params[n].numel() for n in quantized_param_names(model))


def stored_bytes(n_weights: int, condition: str) -> int:
    """Bytes to store ``n_weights`` quantized weights, scales included (spec §4)."""
    return int(n_weights * EFFECTIVE_BITS[condition] / 8)


# --- per-checkpoint evaluation (spec §5) --------------------------------------------------------

GATE_REL_TOL = 0.001          # fp32 must reproduce the stored test_ppl within 0.1% (spec §5)
EVAL_BATCH = 8
_RUN_ID = re.compile(r"L16-(A0|A2)-s(\d+)-fw([124])x")


class GateError(RuntimeError):
    """A pre-registered check failed: stop, report, do not run further conditions."""


def parse_run_id(run: str) -> tuple[str, int, int]:
    m = _RUN_ID.fullmatch(run)
    if not m:
        raise ValueError(f"not an L16 FineWeb run id: {run!r}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def evaluate_checkpoint(ckpt: Path, test_bin: Path, ref_json: Path, device,
                        eval_fn=evaluate_perplexity) -> dict:
    """All four conditions for one checkpoint, each on a freshly loaded model (spec §5).

    Raises GateError if the test split's sha256 differs from the run's result JSON (before any
    evaluation) or if fp32 misses the stored test_ppl by more than 0.1% (before any quantized one).
    """
    ckpt, test_bin, ref_json = Path(ckpt), Path(test_bin), Path(ref_json)
    run = ckpt.stem
    arm, seed, budget = parse_run_id(run)
    ref = json.loads(ref_json.read_text(encoding="utf-8"))
    sha = file_sha256(test_bin)
    if sha != ref["test_split_sha256"]:
        raise GateError(f"{run}: test split sha256 {sha} != result JSON {ref['test_split_sha256']}")
    test = load_bin(test_bin)

    ppl: dict[str, float] = {}
    n_weights = None
    for cond in CONDITIONS:
        model, cfg = build_model_from_checkpoint(ckpt, map_location="cpu")
        model.to(device)
        apply_condition(model, cond)
        if n_weights is None:
            n_weights = linear_weight_count(model)
        ppl[cond] = round(float(eval_fn(model, test, cfg.block_size, EVAL_BATCH, device)), 4)
        del model
        if cond == "fp32":
            rel = abs(ppl["fp32"] / ref["test_ppl"] - 1.0)
            if rel > GATE_REL_TOL:
                raise GateError(f"{run}: fp32 test_ppl {ppl['fp32']} vs stored {ref['test_ppl']} "
                                f"({rel:.4%} > {GATE_REL_TOL:.1%})")

    dev = torch.device(device)
    return {
        "run": run, "arm": arm, "seed": seed, "budget": budget,
        "ref_test_ppl": ref["test_ppl"],
        "ppl": ppl,
        "linear_weights": n_weights,
        "bytes": {c: stored_bytes(n_weights, c) for c in CONDITIONS},
        "test_split_sha256": sha,
        "group_size": GROUP,
        "git_commit": _git_commit(Path(__file__).resolve().parents[2]),
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
    }


# --- reading rules (spec §6, pre-registered; written before any result existed) -----------------

SEEDS = (1337, 1338, 1339)
BUDGETS = (1, 2, 4)
PAIRS = {"P1": ("int8", "bf16"), "P2": ("int4", "int8")}   # (A0 condition, A2 condition)
Q1_LABELS = {"neg": "Fewer bits wins", "pos": "Sharing wins", "none": "Inconclusive"}
Q2_LABELS = {"pos": "Sharing is more fragile", "neg": "Sharing is more robust",
             "none": "No difference shown"}


def mean_se(values: list[float]) -> tuple[float, float]:
    """Mean and SE = sample SD / sqrt(n)."""
    t = torch.tensor(values, dtype=torch.float64)
    return float(t.mean()), float(t.std(unbiased=True) / len(values) ** 0.5)


def verdict(values: list[float]) -> str:
    """'neg' / 'pos' if every seed has that sign AND |mean| > 2 SE, else 'none' (spec §6)."""
    if len(values) != 3:
        raise ValueError(f"need exactly 3 paired seeds, got {len(values)}")
    mean, se = mean_se(values)
    if all(v < 0 for v in values) and abs(mean) > 2 * se:
        return "neg"
    if all(v > 0 for v in values) and abs(mean) > 2 * se:
        return "pos"
    return "none"


def _index(rows: list[dict], cell: str, budget: int) -> dict[tuple[str, int], dict]:
    idx = {(r["arm"], r["seed"]): r["ppl"] for r in rows if r["budget"] == budget}
    missing = [f"{a} s{s}" for s in SEEDS for a in ("A0", "A2") if (a, s) not in idx]
    if missing:
        raise ValueError(f"{cell} budget {budget}: missing {', '.join(missing)}; no verdict")
    return idx


def _cell(per_seed: dict[int, float], labels: dict[str, str]) -> dict:
    vals = [per_seed[s] for s in SEEDS]
    mean, se = mean_se(vals)
    return {"per_seed": per_seed, "mean": mean, "se": se, "label": labels[verdict(vals)]}


def q1_cells(rows: list[dict]) -> list[dict]:
    """Q1, matched memory: m = 100·(ppl[A0 quantized] − ppl[A2 side]) / ppl[A2 side]."""
    out = []
    for pair, (c0, c2) in PAIRS.items():
        for b in BUDGETS:
            idx = _index(rows, pair, b)
            m = {s: 100 * (idx["A0", s][c0] - idx["A2", s][c2]) / idx["A2", s][c2] for s in SEEDS}
            out.append({"pair": pair, "budget": b, "a0": c0, "a2": c2, **_cell(m, Q1_LABELS)})
    return out


def degradation(ppl: dict, bits: str) -> float:
    """deg = 100·(ppl[bits] − ppl[bf16]) / ppl[bf16] (spec §6)."""
    return 100 * (ppl[bits] - ppl["bf16"]) / ppl["bf16"]


def q2_cells(rows: list[dict]) -> list[dict]:
    """Q2, fragility: F = deg(A2) − deg(A0), percentage points."""
    out = []
    for bits in ("int8", "int4"):
        for b in BUDGETS:
            idx = _index(rows, bits, b)
            f = {s: degradation(idx["A2", s], bits) - degradation(idx["A0", s], bits) for s in SEEDS}
            out.append({"bits": bits, "budget": b, **_cell(f, Q2_LABELS)})
    return out


# --- result files ------------------------------------------------------------------------------

SESSION_KEYS = ("git_commit", "device_name", "torch_version", "group_size")


def write_json_atomic(path: Path, obj: dict) -> None:
    """Write via a temp file + os.replace, so an interrupted run never leaves a truncated JSON
    that a later run would skip as 'exists'."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_quant_rows(d: Path) -> list[dict]:
    """The 18 result rows, strictly: every *.json must be a full L16 run id whose ``run`` field
    matches its file name, no (arm, seed, budget) twice, exactly 18 rows, all from one measurement
    session (same commit, device, torch, group size). Anything else raises instead of reading."""
    rows, seen = [], set()
    for p in sorted(Path(d).glob("*.json")):
        if not _RUN_ID.fullmatch(p.stem):
            raise ValueError(f"unexpected file in {d}: {p.name}")
        row = json.loads(p.read_text(encoding="utf-8"))
        if row.get("run") != p.stem:
            raise ValueError(f"{p.name}: run field {row.get('run')!r} does not match the file name")
        key = (row["arm"], row["seed"], row["budget"])
        if key in seen:
            raise ValueError(f"duplicate {key} in {d}")
        seen.add(key)
        rows.append(row)
    if len(rows) != 2 * len(SEEDS) * len(BUDGETS):
        raise ValueError(f"expected 18 result files in {d}, found {len(rows)}")
    for k in SESSION_KEYS:
        values = {str(r.get(k)) for r in rows}
        if len(values) != 1:
            raise ValueError(f"rows come from different sessions: {k} = {sorted(values)}")
    return rows
