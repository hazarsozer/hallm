"""E1 quantizer variants (spec 2026-12-14-e1-quantizer-robustness-124m-design.md): asymmetric RTN,
smaller groups, MSE clipping, groups along the first dim, sublayer subsets, GPT-2 Conv1D layout."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from hallm.model import GPT
from hallm.model.config import SHAPES, arm_config
from hallm.quant import (
    apply_condition,
    apply_condition_gpt2,
    apply_variant,
    gpt2_quantized_param_names,
    mse_clip_fake_quant,
    parse_variant,
    quantized_param_names,
    rtn_asym_fake_quant,
    rtn_fake_quant,
    variant_effective_bits,
    variant_fake_quant,
)


def _small(arm: str, n_layer: int = 2) -> GPT:
    torch.manual_seed(0)
    return GPT(arm_config(replace(SHAPES["s30x2"], n_layer=n_layer), arm))


@pytest.mark.parametrize("bits", [4, 8])
def test_asym_levels_zero_point_and_error_bound(bits):
    torch.manual_seed(1)
    w = torch.randn(32, 256) * 0.02 + 0.005           # off-centre groups: where a zero-point helps
    wq = rtn_asym_fake_quant(w, bits)
    g, gq = w.reshape(-1, 128), wq.reshape(-1, 128)
    s = ((g.amax(1, keepdim=True) - g.amin(1, keepdim=True)) / (2 ** bits - 1)).half().float()
    for row, srow in zip(gq, s):                       # at most 2^b distinct levels per group
        assert row.unique().numel() <= 2 ** bits
        steps = (row - row.min()) / srow
        assert torch.allclose(steps, steps.round(), atol=1e-3)
    # half a step of rounding, plus up to half a step lost at a range edge to the integer zero-point
    assert ((gq - g).abs() <= s + 1e-6).all()
    assert ((gq - g).abs() <= s / 2 + 1e-6).float().mean() > 0.95


def test_asym_beats_sym_on_one_sided_groups():
    torch.manual_seed(2)
    w = torch.rand(16, 128) * 0.04                     # all-positive: symmetric wastes half the levels
    e_sym = (rtn_fake_quant(w, 4) - w).pow(2).sum()
    e_asym = (rtn_asym_fake_quant(w, 4) - w).pow(2).sum()
    assert e_asym < 0.5 * e_sym


def test_asym_constant_group():
    w = torch.full((2, 128), 0.0123)
    assert torch.allclose(rtn_asym_fake_quant(w, 4), w, atol=1e-5)


@pytest.mark.parametrize("bits", [4, 8])
def test_mse_clip_never_worse_per_group_and_alpha1_is_rtn(bits):
    torch.manual_seed(3)
    w = torch.randn(64, 256) * 0.02
    w[0, 5] = 0.4                                      # an outlier: clipping should help elsewhere
    base = rtn_fake_quant(w, bits)
    mse = mse_clip_fake_quant(w, bits)
    eb = (base - w).reshape(-1, 128).pow(2).sum(1)
    em = (mse - w).reshape(-1, 128).pow(2).sum(1)
    assert (em <= eb + 1e-12).all()
    assert torch.equal(mse_clip_fake_quant(w, bits, grid=(1.0,)), base)


def test_mse_clip_improves_heavy_tailed_int4():
    torch.manual_seed(4)
    w = torch.distributions.StudentT(2.0).sample((64, 256)) * 0.01
    assert (mse_clip_fake_quant(w, 4) - w).pow(2).sum() < (rtn_fake_quant(w, 4) - w).pow(2).sum()


@pytest.mark.parametrize("group", [32, 64])
def test_smaller_groups_use_one_scale_per_group(group):
    torch.manual_seed(5)
    w = torch.randn(8, 256) * 0.02
    wq = variant_fake_quant(w, 4, "sym", group)
    assert torch.equal(wq, rtn_fake_quant(w, 4, group))
    s = (w.reshape(-1, group).abs().amax(1, keepdim=True) / 7).half().float()
    q = wq.reshape(-1, group) / s
    assert torch.allclose(q, q.round(), atol=1e-4)


def test_first_axis_groups_are_columns():
    torch.manual_seed(6)
    w = torch.randn(256, 128) * 0.02
    w[3, 7] = 1.0                       # outlier: under dim0 grouping it only coarsens column 7's first group
    wq = variant_fake_quant(w, 4, "sym", 128, axis="first")
    assert torch.equal(wq, rtn_fake_quant(w.t().contiguous(), 4).t())
    # column 8 is untouched by the outlier; row 3 shares its group only with column 7, rows 0..127
    assert (wq[:128, 8] - w[:128, 8]).abs().max() < 0.01
    assert (wq[:128, 7] - w[:128, 7]).abs().max() > 0.01


def test_variant_names_and_bits():
    assert parse_variant("int4-sym-g128") == {"bits": 4, "scheme": "sym", "group": 128, "axis": "last", "subset": "all"}
    assert parse_variant("int8-asym-g128")["scheme"] == "asym"
    assert parse_variant("int4-sym-g128-dim0")["axis"] == "first"
    assert parse_variant("int4-sym-g128-ffn")["subset"] == "ffn"
    assert variant_effective_bits("int4-sym-g128") == 4.125
    assert variant_effective_bits("int4-sym-g64") == 4.25
    assert variant_effective_bits("int4-sym-g32") == 4.5
    assert variant_effective_bits("int4-asym-g128") == 4 + 20 / 128
    assert variant_effective_bits("int8-asym-g128") == 8 + 24 / 128
    for bad in ("int3-sym-g128", "int4-foo-g128", "int4-sym-128", "int4-sym-g128-bar"):
        with pytest.raises(ValueError):
            parse_variant(bad)


@pytest.mark.parametrize("arm", ["A0", "A2"])
def test_variant_sym_g128_equals_existing_condition(arm):
    a, b = _small(arm), _small(arm)
    apply_condition(a, "int4")
    apply_variant(b, "int4-sym-g128")
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p, q), n


@pytest.mark.parametrize("arm", ["A0", "A2"])
def test_subsets_touch_only_their_sublayer(arm):
    ref = _small(arm)
    for subset, owner in (("ffn", ".mlp."), ("attn", ".attn.")):
        m = copy.deepcopy(ref)
        n_w = apply_variant(m, f"int4-sym-g128-{subset}")
        changed = {n for (n, p), (_, q) in zip(m.named_parameters(), ref.named_parameters()) if not torch.equal(p, q)}
        assert changed and all(owner in n for n in changed)
        assert changed == {n for n in quantized_param_names(ref) if owner in n}
        assert n_w == sum(dict(ref.named_parameters())[n].numel() for n in changed)


def test_shared_tensor_quantized_once_under_dim0():
    m = _small("A2")
    w_before = m.blocks[0].mlp.w.detach().clone()
    apply_variant(m, "int4-sym-g128-dim0")
    assert torch.equal(m.blocks[0].mlp.w, rtn_fake_quant(w_before.t().contiguous(), 4).t())
    assert torch.equal(m.tok_emb.weight, _small("A2").tok_emb.weight)     # embeddings untouched


class _Conv1D(nn.Module):           # the HF Conv1D layout: weight (in, out), y = x @ W + b
    def __init__(self, nx: int, nf: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(nx, nf) * 0.02)
        self.bias = nn.Parameter(torch.zeros(nf))


class _FakeGPT2(nn.Module):
    def __init__(self, d: int = 256) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.wte = nn.Embedding(100, d)
        self.transformer.wpe = nn.Embedding(64, d)
        blk = nn.Module()
        blk.ln_1 = nn.LayerNorm(d)
        blk.attn = nn.Module()
        blk.attn.c_attn, blk.attn.c_proj = _Conv1D(d, 3 * d), _Conv1D(d, d)
        blk.mlp = nn.Module()
        blk.mlp.c_fc, blk.mlp.c_proj = _Conv1D(d, 4 * d), _Conv1D(4 * d, d)
        self.transformer.h = nn.ModuleList([blk])


def test_gpt2_names_and_conv1d_axis():
    torch.manual_seed(7)
    m = _FakeGPT2()
    names = gpt2_quantized_param_names(m)
    assert sorted(names) == sorted(f"transformer.h.0.{s}" for s in
                                   ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"))
    w = m.transformer.h[0].mlp.c_proj.weight.detach().clone()           # (in=1024, out=256)
    emb = m.transformer.wte.weight.detach().clone()
    n_w = apply_condition_gpt2(m, "int4")
    # groups of 128 along the INPUT axis (the stored first dim of a Conv1D weight)
    assert torch.equal(m.transformer.h[0].mlp.c_proj.weight, rtn_fake_quant(w.t().contiguous(), 4).t())
    assert torch.equal(m.transformer.wte.weight, emb)
    assert n_w == 256 * 768 + 256 * 256 + 256 * 1024 + 1024 * 256
