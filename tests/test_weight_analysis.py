"""E2 weight analysis helpers (spec 2026-12-14-e2-weight-analysis-124m-design.md)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from hallm.model import GPT
from hallm.model.config import SHAPES, arm_config
from hallm.weight_analysis import (
    effective_rank,
    ffn_inputs,
    ffn_jacobians,
    ffn_layer_metrics,
    gelu_negative_threshold,
    jacobian_metrics,
    spectrum,
    stable_rank,
)


def _small(arm: str, n_layer: int = 2) -> GPT:
    torch.manual_seed(0)
    return GPT(arm_config(replace(SHAPES["s30x2"], n_layer=n_layer), arm)).eval()


def test_effective_and_stable_rank():
    assert effective_rank(torch.ones(10)) == pytest.approx(10.0)
    assert effective_rank(torch.tensor([3.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert stable_rank(torch.tensor([2.0, 2.0, 2.0])) == pytest.approx(3.0)
    sp = spectrum(torch.eye(6)[:, :4] * 5)
    assert sp["erank"] == pytest.approx(4.0) and sp["erank_frac"] == pytest.approx(1.0)
    assert len(sp["sv"]) == 4


def test_jacobian_matches_autograd():
    torch.manual_seed(1)
    w_up, w_down, u = torch.randn(32, 8), torch.randn(8, 32), torch.randn(3, 8)
    J, _ = ffn_jacobians(w_up, w_down, u)
    f = lambda x: w_down.double() @ torch.nn.functional.gelu(w_up.double() @ x)
    for i in range(3):
        assert torch.allclose(J[i], torch.autograd.functional.jacobian(f, u[i].double()), atol=1e-10)


def test_metrics_on_known_matrices():
    sym_pos = torch.diag(torch.tensor([1.0, 2.0, 3.0, -1.0])).double()[None]
    m = jacobian_metrics(sym_pos)
    assert float(m["asym_share"]) == 0.0
    assert float(m["neg_eig_frac"]) == pytest.approx(0.25)
    assert float(m["neg_eig_mass"]) == pytest.approx(1 / 7)
    rot = torch.tensor([[0.0, -1.0], [1.0, 0.0]]).double()[None]
    assert float(jacobian_metrics(rot)["asym_share"]) == pytest.approx(1.0)
    assert float(jacobian_metrics(rot)["dist_from_sym"]) == pytest.approx(1.0)


def test_gelu_threshold():
    assert gelu_negative_threshold() == pytest.approx(-0.7518, abs=1e-4)


def test_a2_ffn_jacobian_symmetric_by_construction_a0_not():
    idx = torch.randint(0, 50257, (2, 16), generator=torch.Generator().manual_seed(0))
    for arm, symmetric in (("A2", True), ("A0", False)):
        m = _small(arm)
        inputs = ffn_inputs(m, idx)
        assert len(inputs) == 2 and inputs[0].shape == (32, m.cfg.n_embd)
        for block, u in zip(m.blocks, inputs):
            r = ffn_layer_metrics(block.mlp, u[:8])
            if symmetric:
                assert r["asym_share_max"] < 1e-20
            else:
                assert 0.3 < r["asym_share"] < 0.7          # random untied matrices: ~0.5
            assert 0.0 <= r["neg_eig_frac"] <= 1.0


def test_a2_negative_eigenvalues_only_from_negative_gelu_grad():
    """WᵀDW with every pre-activation above the GELU′ zero is positive semi-definite."""
    torch.manual_seed(2)
    w = torch.randn(64, 8).abs()
    u = torch.rand(5, 8)                       # positive inputs, positive weights → pre > 0 > threshold
    J, g = ffn_jacobians(w, w.t(), u)
    assert (g > 0).all()
    assert float(jacobian_metrics(J)["neg_eig_frac"].max()) == 0.0
