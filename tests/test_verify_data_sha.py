from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "verify_data_sha", Path(__file__).resolve().parents[1] / "scripts" / "verify_data_sha.py")
v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v)


def test_verify_passes_and_fails(tmp_path):
    (tmp_path / "train.bin").write_bytes(b"abc")
    (tmp_path / "test.bin").write_bytes(b"xyz")
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"data_sha256": {"train.bin": hashlib.sha256(b"abc").hexdigest()}}))
    r = tmp_path / "r.json"
    r.write_text(json.dumps({"test_split_sha256": hashlib.sha256(b"xyz").hexdigest()}))
    v.main(["--data", str(tmp_path), "--manifest", str(m), "--test-from", str(r)])
    m.write_text(json.dumps({"data_sha256": {"train.bin": "0" * 64, "val.bin": "1" * 64}}))
    with pytest.raises(SystemExit):
        v.main(["--data", str(tmp_path), "--manifest", str(m)])
