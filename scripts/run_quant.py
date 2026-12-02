"""Run the pre-registered RTN quantization evaluations (spec 2026-12-02-rtn-quantization-design.md).

    uv run python scripts/run_quant.py --dry-run          # check files + test-split sha256 only
    uv run python scripts/run_quant.py                    # all 18 runs x 4 conditions (~2-3 h, GPU)
    uv run python scripts/run_quant.py --runs L16-A0-s1337-fw4x [--overwrite]

Writes results/quant/<run-id>.json once all four conditions of a checkpoint succeed. Existing outputs
are skipped unless --overwrite. Any GateError stops the whole run (spec §5: stop and report).
Evaluation only: never trains, never touches configs/ or checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from hallm.manifest import file_sha256  # noqa: E402
from hallm.quant import evaluate_checkpoint  # noqa: E402


def default_runs() -> list[str]:
    return [f"L16-{arm}-s{seed}-fw{b}x"
            for b in (1, 2, 4) for seed in (1337, 1338, 1339) for arm in ("A0", "A2")]


def _paths(root: Path, run: str) -> tuple[Path, Path, Path]:
    return (root / "runs" / "ladder" / run / f"{run}.pt",
            root / "results" / "runs" / f"{run}.json",
            root / "results" / "quant" / f"{run}.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    runs = args.runs or default_runs()
    test_bin = root / "data" / "fineweb" / "test.bin"

    todo = []
    for run in runs:
        ckpt, ref, out = _paths(root, run)
        if out.exists() and not args.overwrite:
            print(f"[skip] {run}: {out.relative_to(root)} exists (use --overwrite)")
            continue
        todo.append(run)
    if not todo:
        return 0

    sha = file_sha256(test_bin) if test_bin.exists() else None
    problems = []
    for run in todo:
        ckpt, ref, _ = _paths(root, run)
        if not ckpt.exists():
            problems.append(f"{run}: missing checkpoint {ckpt}")
        elif not ref.exists():
            problems.append(f"{run}: missing result JSON {ref}")
        elif sha is None:
            problems.append(f"missing test split {test_bin}")
        elif json.loads(ref.read_text(encoding="utf-8")).get("test_split_sha256") != sha:
            problems.append(f"{run}: test split sha256 differs from its result JSON")
        else:
            print(f"[ok  ] {run}: checkpoint + result JSON present, sha256 ok")
    if problems:
        for p in problems:
            print(f"[STOP] {p}")
        return 1
    if args.dry_run:
        print(f"dry run: {len(todo)} run(s) x 4 conditions would be evaluated")
        return 0

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for i, run in enumerate(todo, 1):
        ckpt, ref, out = _paths(root, run)
        print(f"[{i}/{len(todo)}] {run} on {device}", flush=True)
        row = evaluate_checkpoint(ckpt, test_bin, ref, device)   # GateError propagates: stop
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"        {row['ppl']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
