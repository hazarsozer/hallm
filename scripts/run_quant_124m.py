"""RTN quantization of the 124M pair (spec docs/superpowers/specs/2026-12-14-rtn-quantization-124m-design.md).

    uv run --group eval python scripts/run_quant_124m.py          # 12 checkpoints × fp32/bf16/int8/int4, skips done
    uv run --group eval python scripts/run_quant_124m.py --read   # tables + verdicts

One JSON per checkpoint in results/quant124m/."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

HUB = "hallm-thesis/hallm-124m"
OUT = Path("results/quant124m")
TEST = Path(os.environ.get("HALLM_TEST_BIN", "/home/hazarsozer/Dev/hallm/data/fineweb/test.bin"))
TPPS = [16, 32, 64, 160, 320, 640]
CONDS = ["fp32", "bf16", "int8", "int4"]
GATE = 0.005
SE = {"P1": 0.20, "P2": 0.34, "int8": 0.012, "int4": 7.60}   # Exp 13, 4× seed SE (spec §5)


@torch.no_grad()
def ppl_fp32(model, tokens: np.ndarray, block: int = 1024, batch: int = 4, device: str = "cuda") -> float:
    """Exp 14's test_1024 windows (trainer.eval_ppl logic) in fp32, no autocast."""
    model.eval()
    span = block + 1
    n = len(tokens) // span
    total, count = 0.0, 0
    for i in range(0, n, batch):
        idx = range(i, min(n, i + batch))
        chunk = np.stack([np.asarray(tokens[j * span:(j + 1) * span], dtype=np.int64) for j in idx])
        x = torch.from_numpy(chunk[:, :-1]).to(device)
        y = torch.from_numpy(chunk[:, 1:]).to(device)
        _, loss = model(x, y)
        total += loss.item() * y.numel()
        count += y.numel()
    return math.exp(total / count)


def run_one(arm: str, tpp: int, tokens: np.ndarray, device: str) -> dict:
    from huggingface_hub import hf_hub_download
    from hallm.quant import apply_condition, linear_weight_count, stored_bytes
    from hallm.zeroshot import load_checkpoint

    ckpt = hf_hub_download(HUB, f"124M-{arm}-s1337/final_tpp{tpp}.pt")
    stored = json.loads(Path(hf_hub_download(HUB, f"124M-{arm}-s1337/result_tpp{tpp}.json")).read_text())
    ref = stored["test_1024"]["ppl"]
    row = {"arm": arm, "tpp": tpp, "stored_test_1024": ref, "ppl": {}, "bytes": {}, "device":
           torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__}
    for cond in CONDS:
        m = load_checkpoint(ckpt, device)
        apply_condition(m, cond)
        t0 = time.time()
        row["ppl"][cond] = ppl_fp32(m, tokens, device=device)
        row["bytes"][cond] = stored_bytes(linear_weight_count(m), cond) if cond != "fp32" else None
        print(f"{arm} tpp{tpp} {cond}: {row['ppl'][cond]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        del m
        torch.cuda.empty_cache()
        if cond == "fp32":
            rel = abs(row["ppl"]["fp32"] / ref - 1)
            row["gate_rel"] = rel
            if rel > GATE:
                row["gate"] = "FAIL"
                print(f"GATE FAIL {arm} tpp{tpp}: {row['ppl']['fp32']:.4f} vs stored {ref:.4f}", flush=True)
                return row
            row["gate"] = "pass"
    return row


def verdict(x: float, se: float, neg: str, pos: str, none: str) -> str:
    return neg if x < -2 * se else pos if x > 2 * se else none


def read() -> None:
    rows = {(r["arm"], r["tpp"]): r for r in (json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")))}
    print("| tok/param | gate A0/A2 | A0 fp32 | A0 bf16 | A0 int8 | A0 int4 | A2 fp32 | A2 bf16 | A2 int8 | A2 int4 |")
    print("|---|---|" + "---|" * 8)
    for t in TPPS:
        a0, a2 = rows.get(("A0", t)), rows.get(("A2", t))
        if not (a0 and a2):
            continue
        cells = [f"{r['ppl'].get(c, float('nan')):.3f}" for r in (a0, a2) for c in CONDS]
        print(f"| {t} | {a0['gate']}/{a2['gate']} | " + " | ".join(cells) + " |")
    print("\nQ1 m (%) and Q2 F (points), with verdicts; deg per arm:")
    print("| tok/param | P1 m | P2 m | F int8 | F int4 | deg A0 int8 | deg A2 int8 | deg A0 int4 | deg A2 int4 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in TPPS:
        a0, a2 = rows.get(("A0", t)), rows.get(("A2", t))
        if not (a0 and a2 and a0["gate"] == a2["gate"] == "pass"):
            continue
        p0, p2 = a0["ppl"], a2["ppl"]
        p1 = 100 * (p0["int8"] - p2["bf16"]) / p2["bf16"]
        pp2 = 100 * (p0["int4"] - p2["int8"]) / p2["int8"]
        deg = {(a, q): 100 * (p[q] - p["bf16"]) / p["bf16"] for a, p in (("A0", p0), ("A2", p2)) for q in ("int8", "int4")}
        f8 = deg[("A2", "int8")] - deg[("A0", "int8")]
        f4 = deg[("A2", "int4")] - deg[("A0", "int4")]
        q1 = lambda x, k: f"{x:+.2f} {verdict(x, SE[k], 'fewer bits wins', 'sharing wins', 'inconclusive')}"
        q2 = lambda x, k: f"{x:+.3f} {verdict(x, SE[k], 'more robust', 'more fragile', 'no difference')}"
        print(f"| {t} | {q1(p1, 'P1')} | {q1(pp2, 'P2')} | {q2(f8, 'int8')} | {q2(f4, 'int4')} | "
              f"{deg[('A0', 'int8')]:.3f} | {deg[('A2', 'int8')]:.3f} | {deg[('A0', 'int4')]:.2f} | {deg[('A2', 'int4')]:.2f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", action="store_true")
    a = ap.parse_args()
    if a.read:
        read()
        return
    tokens = np.memmap(TEST, dtype=np.uint16, mode="r")
    OUT.mkdir(parents=True, exist_ok=True)
    for t in TPPS:
        for arm in ("A0", "A2"):
            out = OUT / f"124M-{arm}-s1337-tpp{t}.json"
            if out.exists():
                continue
            row = run_one(arm, t, tokens, "cuda")
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=1) + "\n")
            os.replace(tmp, out)
            if row["gate"] == "FAIL":
                raise SystemExit(f"gate failed for {out.name}; stopping (spec §4)")


if __name__ == "__main__":
    main()
