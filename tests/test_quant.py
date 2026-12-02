"""RTN fake-quantization (spec 2026-12-02-rtn-quantization-design.md)."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch

from hallm.model import GPT
from hallm.model.config import SHAPES, arm_config
from hallm.quant import (
    apply_condition,
    linear_weight_count,
    quantized_param_names,
    rtn_fake_quant,
    stored_bytes,
)


def _groups(t: torch.Tensor, group: int = 128) -> torch.Tensor:
    return t.reshape(-1, group)


def _fp16_scale(w: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    return (_groups(w, group).abs().amax(dim=1, keepdim=True) / qmax).half().float()


def _small(arm: str, n_layer: int = 2) -> GPT:
    torch.manual_seed(0)
    return GPT(arm_config(replace(SHAPES["s30x2"], n_layer=n_layer), arm))


@pytest.mark.parametrize("bits", [4, 8])
def test_rtn_int_range_and_error_bound(bits):
    torch.manual_seed(1)
    w = torch.randn(64, 256) * 0.02
    wq = rtn_fake_quant(w, bits)
    assert wq.shape == w.shape and wq.dtype == w.dtype
    s = _fp16_scale(w, bits)
    q = _groups(wq) / s
    qmax = 2 ** (bits - 1) - 1
    assert torch.allclose(q, q.round(), atol=1e-4)
    assert q.abs().max() <= qmax + 1e-4
    err = (_groups(wq) - _groups(w)).abs()
    assert (err <= s / 2 + 1e-6).all()


def test_rtn_groups_along_last_dim():
    torch.manual_seed(2)
    w = torch.randn(2, 256) * 0.01
    w[:, :128] *= 1000.0
    wq = rtn_fake_quant(w, 4)
    s_small = _fp16_scale(w, 4)[1::2]          # second group of each row: the small columns
    err_small = (wq[:, 128:] - w[:, 128:]).abs()
    assert (err_small <= s_small / 2 + 1e-7).all()
    # a scale shared with the large group would be ~1000x coarser and zero the small weights
    assert (wq[:, 128:] != 0).any()


def test_rtn_zero_group():
    w = torch.zeros(4, 128)
    wq = rtn_fake_quant(w, 4)
    assert torch.equal(wq, torch.zeros_like(w))
    assert not torch.isnan(wq).any()


def test_rtn_rejects_bad_group():
    with pytest.raises(ValueError):
        rtn_fake_quant(torch.randn(4, 100), 4)


def test_quantized_names_a0_a2():
    a0 = quantized_param_names(_small("A0"))
    a2 = quantized_param_names(_small("A2"))
    exp_a0 = [f"blocks.{i}.{n}" for i in range(2) for n in (
        "attn.q.weight", "attn.k.weight", "attn.v.weight", "attn.proj.weight",
        "mlp.fc.weight", "mlp.proj.weight")]
    exp_a2 = [f"blocks.{i}.{n}" for i in range(2) for n in ("attn.w_q", "attn.w_kv", "mlp.w")]
    assert sorted(a0) == sorted(exp_a0)
    assert sorted(a2) == sorted(exp_a2)
    for names in (a0, a2):
        assert not any(("tok_emb" in n) or ("head" in n) or ("ln" in n) for n in names)


def test_shared_tensor_quantized_once():
    m = _small("A2")
    m.eval()
    orig = m.blocks[0].mlp.w.detach().clone()
    manual = copy.deepcopy(m)
    with torch.no_grad():
        for name, p in manual.named_parameters():
            if name in quantized_param_names(manual):
                p.copy_(rtn_fake_quant(p, 4))
    apply_condition(m, "int4")
    assert torch.equal(m.blocks[0].mlp.w, rtn_fake_quant(orig, 4))
    x = torch.randint(0, 50257, (2, 16))
    with torch.no_grad():
        assert torch.equal(m(x)[0], manual(x)[0])


@pytest.mark.parametrize("cond", ["int4", "bf16"])
def test_embeddings_untouched(cond):
    m = _small("A0")
    tok = m.tok_emb.weight.detach().clone()
    pos = m.pos_emb.weight.detach().clone()
    apply_condition(m, cond)
    assert torch.equal(m.tok_emb.weight, tok)
    assert torch.equal(m.head.weight, tok)
    assert torch.equal(m.pos_emb.weight, pos)


def test_bf16_condition():
    m = _small("A2")
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    apply_condition(m, "bf16")
    q = set(quantized_param_names(m))
    for n, p in m.named_parameters():
        if n in q:
            assert torch.equal(p, before[n].bfloat16().float())
        else:
            assert torch.equal(p, before[n])
    m2 = _small("A2")
    before2 = {n: p.detach().clone() for n, p in m2.named_parameters()}
    apply_condition(m2, "fp32")
    assert all(torch.equal(p, before2[n]) for n, p in m2.named_parameters())


def test_apply_condition_rejects_unknown():
    with pytest.raises(ValueError):
        apply_condition(_small("A0"), "int3")


def test_byte_counts_s30x2():
    a0 = linear_weight_count(GPT(arm_config(SHAPES["s30x2"], "A0")))
    a2 = linear_weight_count(GPT(arm_config(SHAPES["s30x2"], "A2")))
    assert a0 == 50_331_648
    assert a2 == 25_165_824
    assert stored_bytes(a0, "int8") == 51_118_080
    assert stored_bytes(a2, "bf16") == 50_331_648
    assert stored_bytes(a0, "int4") == 25_952_256
    assert stored_bytes(a2, "int8") == 25_559_040
    assert stored_bytes(a2, "fp32") == 4 * a2


# --- Task 2: per-checkpoint evaluation and runner ---------------------------------------------

import json
import sys
from pathlib import Path

import numpy as np

from hallm.manifest import file_sha256
from hallm.model.config import ModelConfig
from hallm.quant import GateError, evaluate_checkpoint
from hallm.train import TrainConfig, save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TINY = ModelConfig(vocab_size=256, block_size=64, n_embd=128, n_layer=2, n_head=2, ffn_mult=4)
RUN = "L16-A2-s1338-fw2x"


def _fixture(tmp_path: Path, ref_ppl: float = 10.0, sha: str | None = None):
    torch.manual_seed(3)
    model = GPT(arm_config(TINY, "A2"))
    ckpt = tmp_path / f"{RUN}.pt"
    save_checkpoint(model, arm_config(TINY, "A2"), TrainConfig(), ckpt)
    test_bin = tmp_path / "test.bin"
    np.random.default_rng(0).integers(0, 256, 1000, dtype=np.uint16).tofile(test_bin)
    ref = tmp_path / f"{RUN}.json"
    ref.write_text(json.dumps({"test_ppl": ref_ppl,
                               "test_split_sha256": sha or file_sha256(test_bin)}))
    return model, ckpt, test_bin, ref


class _Stub:
    """Stands in for evaluate_perplexity: records what each condition's model looked like."""

    def __init__(self, values):
        self.values, self.seen = list(values), []

    def __call__(self, model, data, block_size, batch_size, device):
        assert (block_size, batch_size) == (64, 8)
        self.seen.append(model.blocks[0].mlp.w.detach().cpu().clone())
        return self.values[len(self.seen) - 1]


def test_evaluate_checkpoint_order_and_fresh_model(tmp_path):
    model, ckpt, test_bin, ref = _fixture(tmp_path, ref_ppl=10.0)
    orig = model.blocks[0].mlp.w.detach().clone()
    stub = _Stub([10.0, 10.01, 10.2, 11.5])
    row = evaluate_checkpoint(ckpt, test_bin, ref, "cpu", eval_fn=stub)
    assert len(stub.seen) == 4
    assert torch.equal(stub.seen[0], orig)
    assert torch.equal(stub.seen[1], orig.bfloat16().float())
    assert torch.equal(stub.seen[2], rtn_fake_quant(orig, 8))   # fresh copy, not bf16's output
    assert torch.equal(stub.seen[3], rtn_fake_quant(orig, 4))
    assert row["ppl"] == {"fp32": 10.0, "bf16": 10.01, "int8": 10.2, "int4": 11.5}
    assert (row["run"], row["arm"], row["seed"], row["budget"]) == (RUN, "A2", 1338, 2)
    assert row["ref_test_ppl"] == 10.0
    n = linear_weight_count(model)
    assert row["linear_weights"] == n
    assert row["bytes"] == {c: stored_bytes(n, c) for c in ("fp32", "bf16", "int8", "int4")}
    for k in ("test_split_sha256", "git_commit", "device_name", "torch_version"):
        assert k in row


def test_gate_fails(tmp_path):
    _, ckpt, test_bin, ref = _fixture(tmp_path, ref_ppl=10.0)
    stub = _Stub([10.02, 1.0, 1.0, 1.0])        # 0.2% off the stored number
    with pytest.raises(GateError):
        evaluate_checkpoint(ckpt, test_bin, ref, "cpu", eval_fn=stub)
    assert len(stub.seen) == 1


def test_gate_passes_within_tolerance(tmp_path):
    _, ckpt, test_bin, ref = _fixture(tmp_path, ref_ppl=10.0)
    row = evaluate_checkpoint(ckpt, test_bin, ref, "cpu", eval_fn=_Stub([10.009, 1, 1, 1]))
    assert row["ppl"]["fp32"] == 10.009


def test_sha_mismatch(tmp_path):
    _, ckpt, test_bin, ref = _fixture(tmp_path, sha="0" * 64)
    stub = _Stub([10.0] * 4)
    with pytest.raises(GateError):
        evaluate_checkpoint(ckpt, test_bin, ref, "cpu", eval_fn=stub)
    assert stub.seen == []


def test_runner_skips_existing(tmp_path):
    from scripts import run_quant

    out = tmp_path / "results" / "quant" / f"{RUN}.json"
    out.parent.mkdir(parents=True)
    out.write_text('{"keep": true}')
    assert run_quant.main(["--root", str(tmp_path), "--runs", RUN]) == 0
    assert out.read_text() == '{"keep": true}'


def test_runner_default_runs():
    from scripts import run_quant

    runs = run_quant.default_runs()
    assert len(runs) == 18 and len(set(runs)) == 18
    assert "L16-A0-s1337-fw1x" in runs and "L16-A2-s1339-fw4x" in runs


# --- Task 3: pre-registered reading rules (spec §6) ---------------------------------------------

from hallm.quant import q1_cells, q2_cells, verdict


def _rows(a0: dict, a2: dict, seeds=(1337, 1338, 1339), budgets=(1, 2, 4)) -> list[dict]:
    return [{"arm": arm, "seed": s, "budget": b, "ppl": dict(p)}
            for b in budgets for s in seeds for arm, p in (("A0", a0), ("A2", a2))]


def test_verdict_rules():
    assert verdict([-1, -1.1, -0.9]) == "neg"
    assert verdict([1, 1.2, 0.8]) == "pos"
    assert verdict([-1, 0.5, -2]) == "none"          # sign mixed
    assert verdict([-0.1, -5, -0.1]) == "none"       # |mean| <= 2 SE
    with pytest.raises(ValueError):
        verdict([1.0, 2.0])


def test_q1_formula():
    rows = _rows(a0={"fp32": 99, "bf16": 99, "int8": 99, "int4": 104},
                 a2={"fp32": 100, "bf16": 100, "int8": 101, "int4": 120})
    cells = {(c["pair"], c["budget"]): c for c in q1_cells(rows)}
    assert len(cells) == 6
    p1 = cells[("P1", 4)]
    assert p1["per_seed"] == {1337: -1.0, 1338: -1.0, 1339: -1.0}   # A0@int8 99 vs A2@bf16 100
    assert p1["label"] == "Fewer bits wins"
    p2 = cells[("P2", 4)]                                            # A0@int4 104 vs A2@int8 101
    assert p2["per_seed"][1337] == pytest.approx(100 * 3 / 101)
    assert p2["label"] == "Sharing wins"


def test_q1_inconclusive_label():
    rows = _rows(a0={"fp32": 1, "bf16": 1, "int8": 100, "int4": 1},
                 a2={"fp32": 1, "bf16": 100, "int8": 1, "int4": 1})
    assert {c["label"] for c in q1_cells(rows) if c["pair"] == "P1"} == {"Inconclusive"}


def test_q2_formula():
    rows = _rows(a0={"fp32": 100, "bf16": 100, "int8": 100, "int4": 101},
                 a2={"fp32": 100, "bf16": 100, "int8": 100, "int4": 103})
    cells = {(c["bits"], c["budget"]): c for c in q2_cells(rows)}
    assert len(cells) == 6
    c = cells[("int4", 4)]
    assert c["per_seed"][1338] == pytest.approx(2.0)
    assert c["label"] == "Sharing is more fragile"
    assert cells[("int8", 1)]["label"] == "No difference shown"
    rows_r = _rows(a0={"fp32": 100, "bf16": 100, "int8": 100, "int4": 103},
                   a2={"fp32": 100, "bf16": 100, "int8": 100, "int4": 101})
    assert {c["label"] for c in q2_cells(rows_r) if c["bits"] == "int4"} == {"Sharing is more robust"}


def test_missing_seed_refuses():
    rows = _rows(a0={"fp32": 1, "bf16": 1, "int8": 1, "int4": 1},
                 a2={"fp32": 1, "bf16": 1, "int8": 1, "int4": 1})
    rows = [r for r in rows if not (r["budget"] == 2 and r["seed"] == 1339 and r["arm"] == "A2")]
    with pytest.raises(ValueError, match="budget 2"):
        q1_cells(rows)
    with pytest.raises(ValueError, match="budget 2"):
        q2_cells(rows)


def test_read_quant_renders(tmp_path, capsys):
    from scripts import read_quant

    _write_grid(tmp_path)
    assert read_quant.main(["--dir", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "Fewer bits wins" in text and "Sharing is more fragile" in text
    assert text.count("| L16-") == 18


# --- final-review fixes ---------------------------------------------------------------------------

from hallm.quant import load_quant_rows, write_json_atomic

_SESSION = {"git_commit": "abc", "device_name": "GPU", "torch_version": "2.x", "group_size": 128}


def _write_grid(d: Path, **override) -> None:
    for r in _rows(a0={"fp32": 99, "bf16": 99, "int8": 99, "int4": 104},
                   a2={"fp32": 100, "bf16": 100, "int8": 101, "int4": 120}):
        run = f"L16-{r['arm']}-s{r['seed']}-fw{r['budget']}x"
        (d / f"{run}.json").write_text(json.dumps({**r, **_SESSION, **override, "run": run,
                                                  "ref_test_ppl": r["ppl"]["fp32"]}))


def test_load_rows_ignores_nothing_and_rejects_stray_file(tmp_path):
    _write_grid(tmp_path)
    assert len(load_quant_rows(tmp_path)) == 18
    (tmp_path / "L16-A0-s1337-fw4x.old.json").write_text(
        (tmp_path / "L16-A0-s1337-fw4x.json").read_text())
    with pytest.raises(ValueError, match="old"):
        load_quant_rows(tmp_path)


def test_load_rows_rejects_run_mismatch_and_count(tmp_path):
    _write_grid(tmp_path)
    p = tmp_path / "L16-A0-s1337-fw4x.json"
    row = json.loads(p.read_text())
    row["run"] = "L16-A0-s1338-fw4x"
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="run"):
        load_quant_rows(tmp_path)
    p.unlink()
    with pytest.raises(ValueError, match="18"):
        load_quant_rows(tmp_path)


def test_load_rows_rejects_mixed_sessions(tmp_path):
    _write_grid(tmp_path)
    p = tmp_path / "L16-A2-s1339-fw1x.json"
    row = json.loads(p.read_text())
    row["device_name"] = "other GPU"
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="device_name"):
        load_quant_rows(tmp_path)


def test_write_json_atomic(tmp_path):
    out = tmp_path / "sub" / "x.json"
    write_json_atomic(out, {"a": 1})
    assert json.loads(out.read_text()) == {"a": 1}
    assert [p.name for p in out.parent.iterdir()] == ["x.json"]
