"""FineWeb-Edu → uint16 token bins (spec 2026-09-14 §4.3, §7).

Documents are GPT-2-BPE encoded and each is followed by the end-of-text token, the nanoGPT
convention for document corpora: a training window may span a boundary, and EOT marks it. Held-out
splits come from a shard never used for training, so no document is on both sides. When a budget
is reached mid-batch, the rest of that batch is dropped — deterministic, and it keeps sequential
splits drawn from one stream disjoint.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

EOT = 50256  # GPT-2 <|endoftext|>


def write_until(batches: Iterable[list[str]], encode_batch: Callable[[list[str]], list[list[int]]],
                out_path: str | Path, max_tokens: int) -> int:
    """Encode documents in order and write them (EOT after each) to `out_path` until exactly
    `max_tokens` tokens are written, or the stream runs out. Returns the token count."""
    n = 0
    with open(out_path, "wb") as f:
        for texts in batches:
            for ids in encode_batch(texts):
                arr = np.asarray(list(ids) + [EOT], dtype=np.uint16)[: max_tokens - n]
                arr.tofile(f)
                n += arr.size
                if n >= max_tokens:
                    return n
    return n


def write_shard(batches: Iterable[tuple[list[str], list[str]]],
                encode_batch: Callable[[list[str]], list[list[int]]],
                out_path: str | Path, exclude_ids: frozenset[str] | set[str],
                on_flush: Callable[[int], None] | None = None,
                flush_every: int = 32 * 1024 * 1024) -> dict[str, int]:
    """Encode one whole source shard (every document, EOT after each) to `out_path`, skipping
    documents whose id is in `exclude_ids` (the held-out set). `batches` yields (ids, texts) pairs
    in source order. Returns token, kept-document and dropped-document counts and the sha256 of the bytes written.

    `on_flush(fd)` is called after every ~`flush_every` tokens written (the file is flushed first),
    so a caller can fsync + evict the written bytes from the page cache while a large file grows."""
    import hashlib

    tokens = kept = dropped = 0
    since = 0
    h = hashlib.sha256()
    with open(out_path, "wb") as f:
        for ids, texts in batches:
            keep = [t for i, t in zip(ids, texts, strict=True) if i not in exclude_ids]
            dropped += len(texts) - len(keep)
            for enc in encode_batch(keep):
                arr = np.asarray(list(enc) + [EOT], dtype=np.uint16)
                arr.tofile(f)
                h.update(arr.tobytes())
                tokens += arr.size
                kept += 1
                since += arr.size
                if on_flush is not None and since >= flush_every:
                    f.flush()
                    on_flush(f.fileno())
                    since = 0
    return {"tokens": tokens, "docs": kept, "dropped": dropped, "sha256": h.hexdigest()}
