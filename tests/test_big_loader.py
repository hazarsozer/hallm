"""Shard loader for the 124M run: non-overlapping windows, each seen once per epoch, stateless by index."""
from __future__ import annotations

import numpy as np
import pytest

from hallm.big.loader import ShardLoader


def _shards(tmp_path, sizes):
    paths, base = [], 0
    for k, n in enumerate(sizes):
        p = tmp_path / f"train_{k:03d}.bin"
        np.arange(base, base + n, dtype=np.uint16).tofile(p)
        base += n
        paths.append(p)
    return paths


def test_every_window_once_per_epoch_and_x_y_shifted(tmp_path):
    ld = ShardLoader(_shards(tmp_path, [50, 33, 41]), block_size=4, seed=1)
    # windows of 5 tokens (x=4 + 1 target): 10 + 6 + 8 = 24
    assert ld.n_windows == 24
    starts = set()
    for g in range(ld.n_windows):
        x, y = ld.window(g)
        assert (y[:-1] == x[1:]).all() and y[-1] == x[-1] + 1
        starts.add(int(x[0]))
    assert len(starts) == 24


def test_deterministic_and_seed_dependent(tmp_path):
    paths = _shards(tmp_path, [50, 33, 41])
    a = [ShardLoader(paths, 4, seed=1).window(g)[0][0] for g in range(24)]
    b = [ShardLoader(paths, 4, seed=1).window(g)[0][0] for g in range(24)]
    c = [ShardLoader(paths, 4, seed=2).window(g)[0][0] for g in range(24)]
    assert a == b and a != c


def test_batches_split_across_ranks_without_overlap(tmp_path):
    ld = ShardLoader(_shards(tmp_path, [200, 200]), block_size=4, seed=3)
    x0, _ = ld.batch(step=5, micro=1, rank=0, world=2, micro_batch=3, grad_accum=2)
    x1, _ = ld.batch(step=5, micro=1, rank=1, world=2, micro_batch=3, grad_accum=2)
    assert x0.shape == (3, 4)
    assert not set(x0[:, 0].tolist()) & set(x1[:, 0].tolist())


def test_running_past_one_epoch_raises(tmp_path):
    ld = ShardLoader(_shards(tmp_path, [50]), block_size=4, seed=1)
    with pytest.raises(IndexError):
        ld.window(ld.n_windows)
