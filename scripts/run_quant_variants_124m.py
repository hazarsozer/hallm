"""E1: quantizer robustness at 124M (spec docs/superpowers/specs/2026-12-14-e1-quantizer-robustness-124m-design.md).

    uv run --group eval python scripts/run_quant_variants_124m.py            # GPU: 4 checkpoints + GPT-2, skips done
    uv run --group eval python scripts/run_quant_variants_124m.py --stats    # CPU: per-group max/RMS + kurtosis, 12 ckpts
    uv run --group eval python scripts/run_quant_variants_124m.py --read     # tables + pre-registered verdicts
    uv run --group eval python scripts/run_quant_variants_124m.py --dry-run  # CPU, 2 windows, scratch output, no gates

Same evaluation as scripts/run_quant_124m.py (its `ppl_fp32`, imported, not copied): fp32 compute, context 1024,
Exp 14's test_1024 windows. One JSON per model in results/quant124m-e1/, written after every condition, so an
interrupted run resumes at the next missing condition."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location("run_quant_124m", Path(__file__).with_name("run_quant_124m.py"))
rq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq)

HUB = rq.HUB
OUT = Path("results/quant124m-e1")
BASE = Path("results/quant124m")          # the Exp 16 numbers (stored int8/int4 sym g128)
TPPS = [160, 640]
STATS_TPPS = [16, 32, 64, 160, 320, 640]
VARIANTS_Q = ["int4-asym-g128", "int4-sym-g64", "int4-sym-g32", "int4-mse-g128"]   # the "better quantizers"
CONDS = (["fp32", "bf16", "int4-sym-g128"]
         + [v.replace("int4", b) for v in VARIANTS_Q for b in ("int8", "int4")]
         + ["int4-sym-g128-ffn", "int4-sym-g128-attn", "int4-sym-g128-dim0"])
GPT2_ID = "openai-community/gpt2"
GPT2_CONDS = ["fp32", "bf16", "int8", "int4"]
GPT2_REF = 27.63                          # docs/analysis/2026-11-23-124m-long-training-outcome.md §1 (bf16, 4070)
GATE = 0.005                              # fp32 vs stored, as Exp 16
REPRO = 0.001                             # int4-sym-g128 vs the Exp 16 JSON (same code path, same windows)

# Single-run bands (spec §5): 2 × seed SD, SD = Exp 13's 4× seed SE × √3 (three seeds).
SQ3 = math.sqrt(3)
BAND = {"P1": 2 * 0.20 * SQ3, "P2": 2 * 0.34 * SQ3, "int8": 2 * 0.012 * SQ3, "int4": 2 * 7.60 * SQ3}


class HFCausalLM(nn.Module):
    """`model(x, y) -> (logits, loss)` over a Hugging Face causal LM, so `ppl_fp32` scores GPT-2 with the
    same windows and the same mean token cross-entropy as our models."""

    def __init__(self, hf: nn.Module) -> None:
        super().__init__()
        self.hf = hf

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        logits = self.hf(input_ids=x).logits
        return logits, F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))


def _load_ours(arm: str, tpp: int, device: str):
    from huggingface_hub import hf_hub_download
    from hallm.zeroshot import load_checkpoint
    return load_checkpoint(hf_hub_download(HUB, f"124M-{arm}-s1337/final_tpp{tpp}.pt"), device)


def _load_gpt2(device: str) -> HFCausalLM:
    from transformers import GPT2LMHeadModel
    hf = GPT2LMHeadModel.from_pretrained(GPT2_ID, dtype=torch.float32)
    return HFCausalLM(hf).to(device).eval()


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(row, indent=1) + "\n")
    os.replace(tmp, path)


def _stored(arm: str, tpp: int) -> tuple[float, dict | None]:
    from huggingface_hub import hf_hub_download
    ref = json.loads(Path(hf_hub_download(HUB, f"124M-{arm}-s1337/result_tpp{tpp}.json")).read_text())
    base = BASE / f"124M-{arm}-s1337-tpp{tpp}.json"
    return ref["test_1024"]["ppl"], (json.loads(base.read_text()) if base.exists() else None)


def run_ours(arm: str, tpp: int, tokens, device: str, out: Path, gates: bool = True) -> dict:
    from hallm.quant import apply_condition, apply_variant, linear_weight_count, variant_effective_bits

    ref, base = _stored(arm, tpp)
    row = json.loads(out.read_text()) if out.exists() else {
        "arm": arm, "tpp": tpp, "stored_test_1024": ref, "ppl": {}, "eff_bits": {},
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__}
    for cond in CONDS:
        if cond in row["ppl"]:
            continue
        m = _load_ours(arm, tpp, device)
        if cond in ("fp32", "bf16"):
            apply_condition(m, cond)
            row["linear_weights"] = linear_weight_count(m)
        else:
            apply_variant(m, cond)
            row["eff_bits"][cond] = variant_effective_bits(cond)
        t0 = time.time()
        row["ppl"][cond] = rq.ppl_fp32(m, tokens, device=device)
        print(f"{arm} tpp{tpp} {cond}: {row['ppl'][cond]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
        if gates and cond == "fp32":
            row["gate_rel"] = abs(row["ppl"]["fp32"] / ref - 1)
            row["gate"] = "pass" if row["gate_rel"] <= GATE else "FAIL"
        if gates and cond == "int4-sym-g128" and base is not None:
            row["repro_rel"] = abs(row["ppl"][cond] / base["ppl"]["int4"] - 1)
            row["repro"] = "pass" if row["repro_rel"] <= REPRO else "FAIL"
        _write(out, row)
        if row.get("gate") == "FAIL" or row.get("repro") == "FAIL":
            raise SystemExit(f"{out.name}: gate {row.get('gate')} / repro {row.get('repro')}; stopping (spec §4)")
    return row


def run_gpt2(tokens, device: str, out: Path, gates: bool = True) -> dict:
    from hallm.quant import apply_condition_gpt2, stored_bytes

    row = json.loads(out.read_text()) if out.exists() else {
        "model": GPT2_ID, "reference_bf16": GPT2_REF, "ppl": {},
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__}
    for cond in GPT2_CONDS:
        if cond in row["ppl"]:
            continue
        m = _load_gpt2(device)
        n_w = apply_condition_gpt2(m.hf, cond)
        row["linear_weights"] = n_w
        row.setdefault("bytes", {})[cond] = stored_bytes(n_w, cond) if cond != "fp32" else None
        t0 = time.time()
        row["ppl"][cond] = rq.ppl_fp32(m, tokens, device=device)
        print(f"gpt2 {cond}: {row['ppl'][cond]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
        if gates and cond == "fp32":
            # Amendment 2026-12-14 (spec §4a): 27.63 was measured with bf16 autocast, so the gate re-measures GPT-2
            # the same way (trainer.eval_ppl, bf16 autocast, batch 4) and compares that; fp32 is then the reference.
            from hallm.big.trainer import eval_ppl
            mb = _load_gpt2(device)
            row["ppl_bf16_autocast"] = eval_ppl(mb, tokens, 1024, device)["ppl"]
            del mb
            row["gate_rel"] = abs(row["ppl_bf16_autocast"] / GPT2_REF - 1)
            row["gate"] = "pass" if row["gate_rel"] <= GATE else "FAIL"
            print(f"gpt2 gate: bf16-autocast {row['ppl_bf16_autocast']:.4f} vs {GPT2_REF} -> {row['gate']}", flush=True)
        _write(out, row)
        if row.get("gate") == "FAIL":
            raise SystemExit(f"{out.name}: GPT-2 bf16-autocast {row.get('ppl_bf16_autocast')} vs {GPT2_REF}; stopping (spec §4a)")
    return row


# --- item 6: weight statistics (CPU, descriptive) -------------------------------------------------

def group_stats(w: torch.Tensor, group: int = 128) -> dict:
    """Per-group max|w| / RMS(w) along the last and the first dim (mean, p99, max over groups), and the
    matrix's excess kurtosis."""
    out = {}
    for axis, t in (("last", w), ("first", w.t().contiguous())):
        g = t.float().reshape(-1, group)
        r = g.abs().amax(1) / g.pow(2).mean(1).sqrt().clamp_min(1e-30)
        out[f"maxrms_{axis}"] = {"mean": float(r.mean()), "p99": float(r.quantile(0.99)), "max": float(r.max())}
    x = w.double().flatten()
    z = (x - x.mean()) / x.std()
    out["kurtosis_excess"] = float(z.pow(4).mean() - 3)
    return out


def stats(out: Path) -> None:
    from hallm.quant import quantized_param_names
    rows = []
    for tpp in STATS_TPPS:
        for arm in ("A0", "A2"):
            m = _load_ours(arm, tpp, "cpu")
            p = dict(m.named_parameters())
            per = {n: group_stats(p[n].detach()) for n in quantized_param_names(m)}
            rows.append({"arm": arm, "tpp": tpp, "matrices": per})
            mean = lambda k: float(np.mean([v[k]["mean"] for v in per.values()]))
            print(f"{arm} tpp{tpp}: max/RMS last {mean('maxrms_last'):.2f} first {mean('maxrms_first'):.2f} "
                  f"kurtosis {np.mean([v['kurtosis_excess'] for v in per.values()]):.2f}", flush=True)
            del m
    _write(out, {"group": 128, "rows": rows})


# --- reading (spec §5, pre-registered) -----------------------------------------------------------

def deg(p: dict, q: str) -> float:
    return 100 * (p[q] - p["bf16"]) / p["bf16"]


def p2(a0: dict, a2: dict, q4: str) -> float:
    q8 = q4.replace("int4", "int8", 1)
    return 100 * (a0[q4] - a2[q8]) / a2[q8]


def p2_verdict(values: dict[str, float]) -> str:
    """Spec §5 R1, per T: the cell keeps 'sharing wins' only if every better quantizer leaves P2 > +band."""
    b = BAND["P2"]
    if any(v < -b for v in values.values()):
        return "WITHDRAWN: fewer bits wins under " + ", ".join(k for k, v in values.items() if v < -b)
    if all(v > b for v in values.values()):
        return "STANDS: sharing wins under every variant"
    return "WITHDRAWN as a method claim: inconclusive under " + ", ".join(k for k, v in values.items() if v <= b)


def grouping_verdict(a0: dict, a2: dict) -> str:
    """Spec §5 R2 at T = 640."""
    d_std, d_dim0 = deg(a2, "int4-sym-g128"), deg(a2, "int4-sym-g128-dim0")
    f_std = d_std - deg(a0, "int4-sym-g128")
    f_dim0 = d_dim0 - deg(a0, "int4-sym-g128")
    if d_dim0 <= 0.5 * d_std and f_dim0 <= BAND["int4"] < f_std:
        return f"GROUPING ARTEFACT (deg A2 {d_std:.1f} -> {d_dim0:.1f}%, F {f_std:.1f} -> {f_dim0:.1f})"
    if d_dim0 <= 0.75 * d_std:
        return f"PARTLY GROUPING (deg A2 {d_std:.1f} -> {d_dim0:.1f}%, F {f_std:.1f} -> {f_dim0:.1f})"
    return f"NOT THE GROUP AXIS (deg A2 {d_std:.1f} -> {d_dim0:.1f}%, F {f_std:.1f} -> {f_dim0:.1f})"


def gpt2_verdict(g: dict, a0_640: dict) -> str:
    """Spec §5 R3."""
    dg, da = deg(g, "int4"), deg(a0_640, "int4-sym-g128")
    if dg <= da / 3:
        return f"QUANTIZER NOT WEAK PER SE (GPT-2 {dg:.1f}% vs A0@640 {da:.1f}%)"
    if dg >= 2 * da / 3:
        return f"QUANTIZER WEAK ON THIS ARCHITECTURE (GPT-2 {dg:.1f}% vs A0@640 {da:.1f}%)"
    return f"UNDECIDED (GPT-2 {dg:.1f}% vs A0@640 {da:.1f}%)"


def read(out: Path) -> None:
    rows = {(r["arm"], r["tpp"]): r for r in (json.loads(p.read_text()) for p in sorted(out.glob("124M-*.json")))}
    print(f"bands (2 x single-run SD): P2 {BAND['P2']:.2f}%, P1 {BAND['P1']:.2f}%, F int4 {BAND['int4']:.1f} pts\n")
    print("| tpp | arm | gate | repro | " + " | ".join(CONDS) + " |")
    print("|---|---|---|---|" + "---|" * len(CONDS))
    for (arm, t), r in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"| {t} | {arm} | {r.get('gate')} | {r.get('repro')} | "
              + " | ".join(f"{r['ppl'][c]:.3f}" if c in r["ppl"] else "—" for c in CONDS) + " |")
    complete = lambda r: r and all(c in r["ppl"] for c in CONDS) and r.get("gate") == "pass"
    print("\nR1 — P2 = A0@int4_q vs A2@int8_q (%), byte ratio A0/A2:")
    cells = {}
    for t in TPPS:
        a0, a2 = rows.get(("A0", t)), rows.get(("A2", t))
        if not (complete(a0) and complete(a2)):
            print(f"  tpp {t}: incomplete")
            continue
        vals = {q: p2(a0["ppl"], a2["ppl"], q) for q in VARIANTS_Q}
        from hallm.quant import variant_effective_bits as eb
        for q, v in vals.items():
            ratio = 2 * eb(q) / eb(q.replace("int4", "int8", 1))
            print(f"  tpp {t} {q}: P2 {v:+.2f}%  (A0/A2 bytes {ratio:.3f})")
        cells[t] = p2_verdict(vals)
        print(f"  tpp {t}: {cells[t]}")
    if len(cells) == 2:
        keep = all(v.startswith("STANDS") for v in cells.values())
        print(f"  => 'P2: sharing wins from 160' {'KEPT (with its conditions)' if keep else 'WITHDRAWN'}")
    print("\nR2 — grouping axis (T = 640):")
    a0, a2 = rows.get(("A0", 640)), rows.get(("A2", 640))
    if complete(a0) and complete(a2):
        print("  " + grouping_verdict(a0["ppl"], a2["ppl"]))
        for q in ["int4-sym-g128"] + VARIANTS_Q + ["int4-sym-g128-ffn", "int4-sym-g128-attn", "int4-sym-g128-dim0"]:
            f = deg(a2["ppl"], q) - deg(a0["ppl"], q)
            lab = "more fragile" if f > BAND["int4"] else "more robust" if f < -BAND["int4"] else "no difference shown"
            print(f"  {q}: deg A0 {deg(a0['ppl'], q):.2f}%  A2 {deg(a2['ppl'], q):.2f}%  F {f:+.2f} ({lab})")
    g = out / "gpt2.json"
    print("\nR3 — GPT-2 under RTN g128:")
    if g.exists() and complete(a0):
        gr = json.loads(g.read_text())
        if all(c in gr["ppl"] for c in GPT2_CONDS):
            print("  gate", gr.get("gate"), {c: round(v, 4) for c, v in gr["ppl"].items()})
            print("  " + gpt2_verdict(gr["ppl"], a0["ppl"]))


def is_complete(out: Path) -> bool:
    """Every model JSON has every condition with passing gates, GPT-2 too, and the weight statistics exist."""
    for t in TPPS:
        for arm in ("A0", "A2"):
            p = out / f"124M-{arm}-s1337-tpp{t}.json"
            if not p.exists():
                return False
            r = json.loads(p.read_text())
            if r.get("gate") != "pass" or r.get("repro") != "pass" or not all(c in r["ppl"] for c in CONDS):
                return False
    g = out / "gpt2.json"
    if not g.exists():
        return False
    r = json.loads(g.read_text())
    return r.get("gate") == "pass" and all(c in r["ppl"] for c in GPT2_CONDS) and (out / "weight-stats.json").exists()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="CPU, --windows windows, scratch --out, no gates")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only", default=None, help="dry-run subset: comma list of conditions")
    ap.add_argument("--check", action="store_true", help="exit 0 iff every E1 output is complete")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if is_complete(a.out) else 1)
    if a.read:
        read(a.out)
        return
    if a.stats:
        stats(a.out / "weight-stats.json")
        return
    tokens = np.memmap(rq.TEST, dtype=np.uint16, mode="r")
    device, gates = "cuda", True
    if a.dry_run:
        if a.out == OUT:
            raise SystemExit("--dry-run needs a scratch --out")
        tokens, device, gates = tokens[: a.windows * 1025], "cpu", False
        if a.only:
            CONDS[:] = a.only.split(",")          # our models only; GPT-2 always runs its four conditions
    a.out.mkdir(parents=True, exist_ok=True)
    for t in TPPS:
        for arm in ("A0", "A2"):
            run_ours(arm, t, tokens, device, a.out / f"124M-{arm}-s1337-tpp{t}.json", gates)
    run_gpt2(tokens, device, a.out / "gpt2.json", gates)


if __name__ == "__main__":
    main()
