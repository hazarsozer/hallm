"""Token loader for the 124M run over many uint16 shard bins.

Each shard is cut into non-overlapping windows of block_size + 1 tokens. One epoch visits every
window exactly once: shards in a seeded random order, windows within a shard in a seeded random
order. The loader is stateless: global window g, and therefore the batch at (step, micro-step, rank),
is a pure function of the seed, so resuming needs only the step number, and ranks never overlap.
Only training shards are ever passed in; the held-out val/test files are read by eval code alone.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np


class ShardLoader:
    def __init__(self, paths: list[str | Path], block_size: int, seed: int) -> None:
        self.block_size = block_size
        self.span = block_size + 1
        self.seed = seed
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(paths))
        self.paths = [Path(paths[i]) for i in order]
        self.data = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.paths]
        self.counts = [len(d) // self.span for d in self.data]
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)]).tolist()
        self.n_windows = int(self.offsets[-1])

    @lru_cache(maxsize=4)
    def _perm(self, k: int) -> np.ndarray:
        return np.random.default_rng((self.seed, k)).permutation(self.counts[k])

    def window(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= g < self.n_windows:
            raise IndexError(f"window {g} outside one epoch ({self.n_windows})")
        k = bisect_right(self.offsets, g) - 1
        w = int(self._perm(k)[g - self.offsets[k]])
        chunk = np.asarray(self.data[k][w * self.span:(w + 1) * self.span], dtype=np.int64)
        return chunk[:-1], chunk[1:]

    def batch(self, *, step: int, micro: int, rank: int, world: int, micro_batch: int,
              grad_accum: int) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) of shape (micro_batch, block_size) for one rank's micro-step."""
        per_step = world * grad_accum * micro_batch
        start = step * per_step + (micro * world + rank) * micro_batch
        xs, ys = zip(*(self.window(start + i) for i in range(micro_batch)))
        return np.stack(xs), np.stack(ys)
