"""E7 (spec docs/superpowers/specs/2026-12-16-e7-residual-scaling-l16-design.md): GPT-2's residual-projection init
as a ModelConfig flag. Off by default, and then bit-identical to the init every earlier run used; on, it scales only
attn.proj and mlp.proj to std 0.02/sqrt(2L) and changes nothing else."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from hallm.experiment import load_experiment
from hallm.model import GPT, SHAPES, arm_config
from hallm.model.config import VSHAPES, ModelConfig

# sha256 over (name, bytes) of every state_dict tensor, smoke shape at L4, torch.manual_seed(1337), CPU. Captured
# from the code BEFORE the flag existed (2026-12-16, torch 2.13). A torch upgrade that changes CPU normal_ would
# move all four at once; one moving alone means the init changed.
PRE_FLAG_INIT_SHA256 = {
    "A0": "a0a306de0808ca8ba367bead3c9f9d47ddcc491c75d0f21c6af24f19b505bef2",
    "A2": "85c55828199528485f99486df3c99663b36ccb3de9dc6c91000898fb049d4e77",
    "A1": "f54815a006f687b464b1cb1c4c217684ca415462ff1191ac7f39fd5025b31473",
    "A1u2t": "aab9b568db02c3080869672494717a56cd9c36807111c22d0becd5d527d3f802",
}


def _init(cfg: ModelConfig, seed: int = 1337) -> GPT:
    torch.manual_seed(seed)
    return GPT(cfg)


def _state_sha256(model: GPT) -> str:
    d = hashlib.sha256()
    for k, v in model.state_dict().items():
        d.update(k.encode())
        d.update(v.detach().numpy().tobytes())
    return d.hexdigest()


@pytest.mark.parametrize("arm", sorted(PRE_FLAG_INIT_SHA256))
def test_default_init_is_bit_identical_to_before_the_flag(arm: str) -> None:
    cfg = arm_config(replace(SHAPES["smoke"], n_layer=4), arm)
    assert cfg.residual_scale_init is False
    assert _state_sha256(_init(cfg)) == PRE_FLAG_INIT_SHA256[arm]


def _pair(n_layer: int = 16, n_embd: int = 128) -> tuple[GPT, GPT]:
    base = replace(SHAPES["smoke"], n_layer=n_layer, n_embd=n_embd, n_head=2)
    return _init(base), _init(replace(base, residual_scale_init=True))


def test_flag_scales_only_the_two_output_projections() -> None:
    plain, scaled = _pair()
    k = 1.0 / math.sqrt(2 * 16)
    sp, ss = plain.state_dict(), scaled.state_dict()
    assert sp.keys() == ss.keys()
    touched = {n for n in sp if n.endswith(("attn.proj.weight", "mlp.proj.weight"))}
    assert len(touched) == 2 * 16
    for name in sp:
        if name in touched:
            assert torch.equal(ss[name], sp[name] * k), name   # same draw, multiplied: no RNG consumed
        else:
            assert torch.equal(ss[name], sp[name]), name       # everything else bit-identical


def test_flagged_projections_have_gpt2_std() -> None:
    _, scaled = _pair()
    target = 0.02 / math.sqrt(2 * 16)
    attn = torch.cat([b.attn.proj.weight.flatten() for b in scaled.blocks])   # 16 · 128² = 262k draws
    mlp = torch.cat([b.mlp.proj.weight.flatten() for b in scaled.blocks])     # 16 · 128·512 = 1.05M draws
    for w in (attn, mlp):
        assert abs(w.std().item() / target - 1) < 0.01
        assert abs(w.mean().item()) < 0.01 * target
    q = torch.cat([b.attn.q.weight.flatten() for b in scaled.blocks])
    assert abs(q.std().item() / 0.02 - 1) < 0.01                               # the queries keep 0.02


def test_flag_leaves_the_parameter_count_unchanged() -> None:
    plain, scaled = _pair()
    assert scaled.num_parameters() == plain.num_parameters()
    assert scaled.num_parameters(non_embedding=True) == plain.num_parameters(non_embedding=True)
    l16 = arm_config(SHAPES["s30x2"], "A0")
    assert GPT(replace(l16, residual_scale_init=True)).num_parameters(non_embedding=True) == \
        GPT(l16).num_parameters(non_embedding=True) == 50_348_544


@pytest.mark.parametrize("arm", ["A1", "A2", "A3", "A2-ffn", "A2-attn", "A1u2", "A1u2t"])
def test_flag_is_refused_for_every_shared_arm(arm: str) -> None:
    with pytest.raises(ValueError, match="unshared arm"):
        arm_config(replace(SHAPES["smoke"], n_layer=4, residual_scale_init=True), arm)


def test_vit_refuses_the_flag() -> None:
    from hallm.model.vit import ViT

    with pytest.raises(ValueError, match="GPT only"):
        ViT(replace(VSHAPES["v4"], residual_scale_init=True))


def test_old_checkpoint_and_manifest_configs_load_with_the_flag_off() -> None:
    old = json.loads(Path("results/manifests/L16-A0-s1338.json").read_text())["model_cfg"]
    assert "residual_scale_init" not in old
    assert ModelConfig(**old).residual_scale_init is False


def test_e7_config_is_l16_a0_s1337_plus_the_flag() -> None:
    m0, t0 = load_experiment("configs/runs/L16-A0-s1337.yaml")
    m, t = load_experiment("configs/runs/L16-A0-s1337-rs.yaml")
    assert m.residual_scale_init is True and m.arm == "A0" and m.n_layer == 16
    assert replace(m, residual_scale_init=False) == m0
    assert t.out_dir == "runs/ladder/L16-A0-s1337-rs"
    assert replace(t, out_dir=t0.out_dir) == t0


def test_every_other_committed_config_keeps_the_flag_off() -> None:
    for path in sorted(Path("configs/runs").glob("L*.yaml")):
        m, _ = load_experiment(path)
        assert m.residual_scale_init is path.stem.endswith("-rs"), path.name


def test_model_overrides_rejects_unknown_fields(tmp_path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("shape: smoke\narm: A0\nmodel_overrides:\n  residual_scaling: true\n")
    with pytest.raises(TypeError):
        load_experiment(bad)
