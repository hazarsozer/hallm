"""WSD schedule for the 124M run: warmup → constant → (1-sqrt) cooldown, and decay-branch planning."""
from __future__ import annotations

import math

import pytest

from hallm.big.schedule import branch_plan, wsd_lr


def test_warmup_is_linear_to_peak():
    assert wsd_lr(0, warmup=10, stable_end=100, decay_steps=20, lr=1.0, min_lr=0.1) == pytest.approx(0.1)
    assert wsd_lr(9, warmup=10, stable_end=100, decay_steps=20, lr=1.0, min_lr=0.1) == pytest.approx(1.0)


def test_stable_phase_is_constant():
    for s in (10, 50, 99):
        assert wsd_lr(s, warmup=10, stable_end=100, decay_steps=20, lr=1.0, min_lr=0.1) == 1.0


def test_cooldown_is_one_minus_sqrt_and_ends_at_min_lr():
    f = lambda s: wsd_lr(s, warmup=10, stable_end=100, decay_steps=20, lr=1.0, min_lr=0.1)
    assert f(100) == pytest.approx(1.0)
    assert f(105) == pytest.approx(0.1 + 0.9 * (1 - math.sqrt(5 / 20)))
    assert f(120) == pytest.approx(0.1)
    assert f(500) == pytest.approx(0.1)


def test_no_decay_means_constant_forever():
    assert wsd_lr(10**9, warmup=10, stable_end=None, decay_steps=0, lr=1.0, min_lr=0.1) == 1.0


def test_branch_plan_from_tokens_per_param():
    # 100M params, 1M tokens/step: 16 tok/param = 1.6B tokens = step 1600; cooldown 20% of that.
    plan = branch_plan([16, 32], n_params=100_000_000, tokens_per_step=1_000_000, cooldown_frac=0.2)
    assert plan == [
        {"tpp": 16, "branch_step": 1280, "decay_steps": 320, "end_step": 1600},
        {"tpp": 32, "branch_step": 2560, "decay_steps": 640, "end_step": 3200},
    ]


def test_branch_plan_rejects_unsorted_points():
    with pytest.raises(ValueError):
        branch_plan([32, 16], n_params=10**8, tokens_per_step=10**6, cooldown_frac=0.2)
