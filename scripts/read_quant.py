"""Print the pre-registered RTN quantization verdicts (spec 2026-12-02-rtn-quantization-design.md §6)
and the descriptive tables (§7) from results/quant/*.json. Prints labels only, no interpretation.

    uv run python scripts/read_quant.py [--dir results/quant]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from hallm.quant import (  # noqa: E402
    BUDGETS, CONDITIONS, SEEDS, degradation, mean_se, q1_cells, q2_cells,
)


def load_rows(d: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("L16-*.json"))]


def render(rows: list[dict]) -> str:
    out = ["## Q1 — matched memory (m, % = 100·(A0 quantized − A2) / A2)", "",
           "| pair | budget | A0 vs A2 | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean ± SE | verdict |",
           "|---|---|---|" + "---|" * len(SEEDS) + "---|---|"]
    for c in q1_cells(rows):
        seeds = " | ".join(f"{c['per_seed'][s]:+.2f}" for s in SEEDS)
        out.append(f"| {c['pair']} | {c['budget']}× | A0@{c['a0']} vs A2@{c['a2']} | {seeds} | "
                   f"{c['mean']:+.2f} ± {c['se']:.2f} | {c['label']} |")
    out += ["", "## Q2 — fragility (F, pp = deg(A2) − deg(A0))", "",
            "| bits | budget | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean ± SE | verdict |",
            "|---|---|" + "---|" * len(SEEDS) + "---|---|"]
    for c in q2_cells(rows):
        seeds = " | ".join(f"{c['per_seed'][s]:+.3f}" for s in SEEDS)
        out.append(f"| {c['bits']} | {c['budget']}× | {seeds} | {c['mean']:+.3f} ± {c['se']:.3f} | {c['label']} |")
    out += ["", "## Degradation vs bf16 (%, mean ± SE over seeds; descriptive)", "",
            "| arm | budget | int8 | int4 | bf16 vs fp32 |", "|---|---|---|---|---|"]
    for arm in ("A0", "A2"):
        for b in BUDGETS:
            rs = [r for r in rows if r["arm"] == arm and r["budget"] == b]
            cols = []
            for bits in ("int8", "int4"):
                m, se = mean_se([degradation(r["ppl"], bits) for r in rs])
                cols.append(f"{m:+.3f} ± {se:.3f}")
            m, se = mean_se([100 * (r["ppl"]["bf16"] - r["ppl"]["fp32"]) / r["ppl"]["fp32"] for r in rs])
            out.append(f"| {arm} | {b}× | {cols[0]} | {cols[1]} | {m:+.4f} ± {se:.4f} |")
    out += ["", "## All test perplexities", "",
            "| run | stored | " + " | ".join(CONDITIONS) + " |", "|---|---|" + "---|" * len(CONDITIONS)]
    for r in sorted(rows, key=lambda r: (r["budget"], r["seed"], r["arm"])):
        out.append(f"| {r['run']} | {r['ref_test_ppl']} | " + " | ".join(f"{r['ppl'][c]}" for c in CONDITIONS) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=REPO / "results" / "quant")
    args = ap.parse_args(argv)
    print(render(load_rows(args.dir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
