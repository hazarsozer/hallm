"""Streaming store: fixed order with appendable groups, prefetch/delete by cursors, sha-checked re-prepare."""
from __future__ import annotations

import hashlib
import threading

import numpy as np
import pytest

from hallm.big.store import (Prefetcher, Registry, StreamLoader, read_cursors, shard_file, shard_order,
                             write_cursor)

SIZES = {f"s/{i:03d}": 40 + 7 * i for i in range(6)}   # tokens per fake shard


def fake_prepare(log=None, corrupt=()):
    base = {n: 1000 * i for i, n in enumerate(sorted(SIZES))}

    def prepare(name, out):
        arr = np.arange(base[name], base[name] + SIZES[name], dtype=np.uint16)
        if name in corrupt:
            arr[0] += 1
        arr.tofile(out)
        if log is not None:
            log.append(name)
        return arr.size, hashlib.sha256(arr.tobytes()).hexdigest()
    return prepare


def test_order_is_fixed_and_appending_a_group_keeps_the_prefix():
    a = shard_order([list(SIZES)[:4]], seed=1)
    b = shard_order([list(SIZES)[:4], list(SIZES)[4:]], seed=1)
    assert b[:4] == a and sorted(b[4:]) == list(SIZES)[4:]
    assert shard_order([list(SIZES)], 1) == shard_order([list(SIZES)], 1)


def test_loader_matches_a_full_pass_and_prefetcher_prepares_in_order(tmp_path):
    order = shard_order([list(SIZES)], seed=3)
    made = []
    pf = Prefetcher(tmp_path, order, block_size=4, seed=3, prepare=fake_prepare(made), ahead=10, log=lambda *_: None)
    while pf.step():
        pass
    assert made == order
    ld = StreamLoader(tmp_path, order, block_size=4, seed=3, poll_s=0.01)
    total = sum(SIZES[n] // 5 for n in order)
    starts = [int(ld.window(g)[0][0]) for g in range(total)]
    assert len(set(starts)) == total                      # every window once
    x, y = ld.window(0)
    assert (y[:-1] == x[1:]).all()
    with pytest.raises(IndexError):
        ld.window(total)


def test_cursors_bound_the_disk_and_old_shards_come_back_identically(tmp_path):
    order = shard_order([list(SIZES)], seed=5)
    made = []
    pf = Prefetcher(tmp_path, order, block_size=4, seed=5, prepare=fake_prepare(made), ahead=1, log=lambda *_: None)
    write_cursor(tmp_path, "A0", 0, 0)
    while pf.step():
        pass
    assert len(made) == 2                                  # shard 0 + 1 ahead
    ld = StreamLoader(tmp_path, order, block_size=4, seed=5, poll_s=0.01)
    ld._extend_prefix()
    far = ld._offsets[-1]                                  # first window of shard 2 (registry knows 0, 1)
    write_cursor(tmp_path, "A0", far, far)
    while pf.step():
        pass
    assert not shard_file(tmp_path, order[0]).exists()     # behind the cursor: deleted
    assert shard_file(tmp_path, order[2]).exists()
    write_cursor(tmp_path, "A0", 0, far)                   # a resume from an older checkpoint needs shard 0 again
    pf.step()
    assert shard_file(tmp_path, order[0]).exists()         # re-made; its sha matched the registry (else it raises)
    x, _ = StreamLoader(tmp_path, order, block_size=4, seed=5, poll_s=0.01, timeout_s=2).window(0)
    assert x.size == 4


def test_reprepared_shard_with_a_different_sha_is_refused(tmp_path):
    order = shard_order([list(SIZES)], seed=5)
    pf = Prefetcher(tmp_path, order, block_size=4, seed=5, prepare=fake_prepare(), ahead=0, log=lambda *_: None)
    pf.step()
    shard_file(tmp_path, order[0]).unlink()
    bad = Prefetcher(tmp_path, order, block_size=4, seed=5, prepare=fake_prepare(corrupt={order[0]}), ahead=0,
                     log=lambda *_: None)
    with pytest.raises(RuntimeError, match="differs"):
        bad.step()


def test_loader_waits_for_a_shard_the_prefetcher_is_still_making(tmp_path):
    order = shard_order([list(SIZES)], seed=2)
    pf = Prefetcher(tmp_path, order, block_size=4, seed=2, prepare=fake_prepare(), ahead=0, log=lambda *_: None)
    ld = StreamLoader(tmp_path, order, block_size=4, seed=2, poll_s=0.01, timeout_s=10)
    got = {}
    t = threading.Thread(target=lambda: got.setdefault("w", ld.window(0)))
    t.start()
    pf.step()
    t.join(5)
    assert "w" in got


def test_cursor_files_roundtrip(tmp_path):
    write_cursor(tmp_path, "A2", 3, 9)
    assert read_cursors(tmp_path)[0]["oldest"] == 3
    assert Registry(tmp_path).load() == {}
