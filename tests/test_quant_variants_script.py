"""E1 runner: pre-registered reading rules, weight statistics, GPT-2 adapter, completeness check."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "run_quant_variants_124m", Path(__file__).resolve().parents[1] / "scripts" / "run_quant_variants_124m.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)


def test_bands_are_single_run_sd_based():
    assert e1.BAND["P2"] == pytest.approx(2 * 0.34 * math.sqrt(3))      # ≈ 1.18, as the review's cluster 12
    assert e1.BAND["P2"] == pytest.approx(1.178, abs=1e-3)
    assert e1.BAND["int4"] == pytest.approx(26.33, abs=1e-2)


def test_p2_verdict():
    assert e1.p2_verdict({"a": 3.0, "b": 2.0}).startswith("STANDS")
    assert e1.p2_verdict({"a": 3.0, "b": -2.0}).startswith("WITHDRAWN: fewer bits wins under b")
    assert e1.p2_verdict({"a": 3.0, "b": 1.0}).startswith("WITHDRAWN as a method claim: inconclusive under b")


def test_p2_pairs_same_variant_int8_on_the_a2_side():
    a0 = {"int4-asym-g128": 21.0}
    a2 = {"int8-asym-g128": 20.0}
    assert e1.p2(a0, a2, "int4-asym-g128") == pytest.approx(5.0)


def _p(bf16, std, dim0):
    return {"bf16": bf16, "int4-sym-g128": std, "int4-sym-g128-dim0": dim0}


def test_grouping_verdict():
    a0 = _p(18.0, 22.5, 25.0)                                  # deg A0 = 25%
    assert e1.grouping_verdict(a0, _p(21.0, 33.6, 25.2)).startswith("GROUPING ARTEFACT")   # 60% -> 20%
    assert e1.grouping_verdict(a0, _p(21.0, 33.6, 30.0)).startswith("PARTLY")            # 60% -> 42.9%
    assert e1.grouping_verdict(a0, _p(21.0, 33.6, 33.0)).startswith("NOT THE GROUP AXIS")


def test_gpt2_verdict():
    a0 = {"bf16": 18.0, "int4-sym-g128": 22.5}                 # 25%
    assert e1.gpt2_verdict({"bf16": 30.0, "int4": 31.5}, a0).startswith("QUANTIZER NOT WEAK")   # 5%
    assert e1.gpt2_verdict({"bf16": 30.0, "int4": 36.0}, a0).startswith("QUANTIZER WEAK")       # 20%
    assert e1.gpt2_verdict({"bf16": 30.0, "int4": 33.0}, a0).startswith("UNDECIDED")            # 10%


def test_group_stats():
    w = torch.ones(4, 256)
    w[0, 0] = 9.0
    s = e1.group_stats(w)
    assert s["maxrms_last"]["max"] == pytest.approx(9 / math.sqrt((81 + 127) / 128))
    assert s["maxrms_first"]["mean"] < s["maxrms_last"]["max"]
    assert s["kurtosis_excess"] > 0


def test_hf_adapter_loss_is_mean_token_ce():
    class Fake(torch.nn.Module):
        def forward(self, input_ids):
            out = torch.zeros(*input_ids.shape, 5)
            out[..., 2] = 1.0
            return type("O", (), {"logits": out})()
    x = torch.zeros(2, 3, dtype=torch.long)
    y = torch.full((2, 3), 2)
    _, loss = e1.HFCausalLM(Fake())(x, y)
    assert loss.item() == pytest.approx(-math.log(math.e / (math.e + 4)))


def test_is_complete(tmp_path):
    assert not e1.is_complete(tmp_path)
    full = {c: 1.0 for c in e1.CONDS}
    for t in e1.TPPS:
        for arm in ("A0", "A2"):
            (tmp_path / f"124M-{arm}-s1337-tpp{t}.json").write_text(
                json.dumps({"gate": "pass", "repro": "pass", "ppl": full}))
    (tmp_path / "gpt2.json").write_text(json.dumps({"gate": "pass", "ppl": {c: 1.0 for c in e1.GPT2_CONDS}}))
    assert not e1.is_complete(tmp_path)                       # weight stats missing
    (tmp_path / "weight-stats.json").write_text("{}")
    assert e1.is_complete(tmp_path)
    (tmp_path / "gpt2.json").write_text(json.dumps({"gate": "FAIL", "ppl": {c: 1.0 for c in e1.GPT2_CONDS}}))
    assert not e1.is_complete(tmp_path)


def test_condition_list():
    assert e1.CONDS[0] == "fp32"                                # gate first
    assert len(e1.CONDS) == len(set(e1.CONDS)) == 14
    from hallm.quant import parse_variant
    for c in e1.CONDS[2:]:
        parse_variant(c)
