"""Verify a data directory against the SHA-256 recorded in a reference manifest (COLLABORATOR.md: "Verify data
with SHA-256 before any run. Mismatch means stop."). Exit 1 on any mismatch or missing file.

    uv run python scripts/verify_data_sha.py --data /home/hazarsozer/Dev/hallm/data/in1k \
        --manifest results/manifests/V8-A2-s1337-in1k.json
    uv run python scripts/verify_data_sha.py --data <dir> --manifest <m.json> --test-from results/runs/<run>.json"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hallm.manifest import file_sha256


def expected(manifest: Path, test_from: Path | None) -> dict[str, str]:
    exp = dict(json.loads(manifest.read_text())["data_sha256"])
    if test_from is not None:
        exp["test.bin"] = json.loads(test_from.read_text())["test_split_sha256"]
    return exp


def verify(data: Path, exp: dict[str, str]) -> list[str]:
    bad = []
    for name, sha in exp.items():
        p = data / name
        got = file_sha256(p) if p.exists() else "missing"
        print(f"{'ok  ' if got == sha else 'FAIL'} {p}: {got}")
        if got != sha:
            bad.append(name)
    return bad


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--test-from", type=Path, default=None, help="a result JSON whose test_split_sha256 to check")
    a = ap.parse_args(argv)
    if verify(a.data, expected(a.manifest, a.test_from)):
        sys.exit(1)


if __name__ == "__main__":
    main()
