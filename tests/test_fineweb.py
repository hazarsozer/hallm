"""FineWeb-Edu writer: EOT-separated documents, exact token budgets, disjoint sequential splits.
Network-free: a fake byte-level batch encoder stands in for tiktoken."""
from __future__ import annotations

import numpy as np

from hallm.data.fineweb import EOT, write_until


def _enc(texts):
    return [[ord(c) for c in t] for t in texts]


def _read(p):
    return np.fromfile(p, dtype=np.uint16).tolist()


def test_documents_are_separated_by_eot(tmp_path):
    assert write_until([["ab", "c"]], _enc, tmp_path / "x.bin", 100) == 5
    assert _read(tmp_path / "x.bin") == [97, 98, EOT, 99, EOT]


def test_stops_exactly_at_the_budget(tmp_path):
    assert write_until([["abcdef"]], _enc, tmp_path / "x.bin", 4) == 4
    assert _read(tmp_path / "x.bin") == [97, 98, 99, 100]


def test_returns_fewer_when_the_corpus_runs_out(tmp_path):
    assert write_until([["ab"]], _enc, tmp_path / "x.bin", 100) == 3


def test_sequential_calls_on_one_stream_are_disjoint(tmp_path):
    stream = iter([["aa"], ["bb"], ["cc"]])
    write_until(stream, _enc, tmp_path / "v.bin", 3)
    write_until(stream, _enc, tmp_path / "t.bin", 3)
    assert _read(tmp_path / "v.bin") == [97, 97, EOT]
    assert _read(tmp_path / "t.bin") == [98, 98, EOT]


def test_write_shard_drops_heldout_ids_and_counts(tmp_path):
    from hallm.data.fineweb import write_shard
    stats = write_shard([(["a", "b"], ["xy", "z"]), (["c"], ["w"])], _enc, tmp_path / "s.bin", {"b"})
    assert _read(tmp_path / "s.bin") == [120, 121, EOT, 119, EOT]
    import hashlib
    assert stats == {"tokens": 5, "docs": 2, "dropped": 1,
                     "sha256": hashlib.sha256((tmp_path / "s.bin").read_bytes()).hexdigest()}


def test_write_shard_keeps_everything_without_exclusions(tmp_path):
    from hallm.data.fineweb import write_shard
    stats = write_shard([(["a", "b"], ["x", "y"])], _enc, tmp_path / "s.bin", set())
    assert _read(tmp_path / "s.bin") == [120, EOT, 121, EOT]
    assert stats["dropped"] == 0


def test_write_shard_calls_on_flush_every_n_tokens(tmp_path):
    from hallm.data.fineweb import write_shard
    calls = []
    write_shard([(["a"], ["xy"]), (["b"], ["z"]), (["c"], ["w"])], _enc, tmp_path / "s.bin", set(),
                on_flush=calls.append, flush_every=2)
    assert len(calls) == 3  # one write (and flush check) per batch since 2026-12-15: 3, 2, 2 tokens → a flush after each


def test_write_shard_bytes_match_the_per_document_format(tmp_path):
    """Batched writes (2026-12-15) produce exactly the bytes and sha256 of the original per-document writer:
    every kept document's tokens followed by EOT, uint16, in source order."""
    import hashlib
    import numpy as np
    from hallm.data.fineweb import EOT, write_shard
    batches = [(["a", "b", "x"], ["hello world", "", "dropped"]), (["c"], ["more text here"]), ([], [])]
    stats = write_shard(batches, _enc, tmp_path / "s.bin", {"x"})
    want = b"".join(np.asarray(list(e) + [EOT], dtype=np.uint16).tobytes()
                    for e in _enc(["hello world", "", "more text here"]))
    got = (tmp_path / "s.bin").read_bytes()
    assert got == want
    assert stats["sha256"] == hashlib.sha256(want).hexdigest()
    assert stats["docs"] == 3 and stats["dropped"] == 1 and stats["tokens"] == len(want) // 2
