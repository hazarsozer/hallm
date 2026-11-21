"""Streaming token store for the 124M run on UHeM: shards appear on disk as a prefetcher prepares them
and disappear once both training processes are past them.

Pieces:
- `shard_order(groups, seed)`: the run's fixed shard order. Each group (e.g. sample-100BT, later an
  extension sample) is permuted on its own and appended after the previous groups, so adding a group
  later never changes the order (or the windows) of the earlier ones.
- `Registry`: `sizes.json`, append-only {shard: {tokens, sha256}} in run order. A shard prepared again
  (after deletion or on a fresh disk) must reproduce its recorded sha256, or preparation fails.
- `StreamLoader`: windows of block_size + 1 tokens, non-overlapping within a shard, shuffled within a
  shard by (seed, position); global window g is a pure function of the order and the recorded sizes.
  If the shard holding g is not on disk yet it waits for the prefetcher.
- `Prefetcher`: keeps shards ready from the oldest window any process may still resume from (the
  `cursor_*.json` files the trainers write) to `ahead` shards past the newest, deletes the rest.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np


def shard_order(groups: list[list[str]], seed: int) -> list[str]:
    order: list[str] = []
    for gi, names in enumerate(groups):
        names = sorted(names)
        perm = np.random.default_rng((seed, gi)).permutation(len(names))
        order += [names[i] for i in perm]
    return order


def shard_file(store: Path, name: str) -> Path:
    return Path(store) / (name.replace("/", "__") + ".bin")


class Registry:
    def __init__(self, store: Path) -> None:
        self.path = Path(store) / "sizes.json"

    def load(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def record(self, name: str, tokens: int, sha256: str) -> None:
        reg = self.load()
        if name in reg:
            if reg[name]["sha256"] != sha256 or reg[name]["tokens"] != tokens:
                raise RuntimeError(f"{name}: re-prepared shard differs from its recorded sha256")
            return
        reg[name] = {"tokens": tokens, "sha256": sha256}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, indent=0))
        os.replace(tmp, self.path)


class StreamLoader:
    def __init__(self, store: str | Path, order: list[str], block_size: int, seed: int,
                 poll_s: float = 5.0, timeout_s: float = 3 * 3600) -> None:
        self.store, self.order, self.block_size = Path(store), order, block_size
        self.span, self.seed, self.poll_s, self.timeout_s = block_size + 1, seed, poll_s, timeout_s
        self.registry = Registry(self.store)
        self._counts: list[int] = []        # windows per shard, for the known prefix of `order`
        self._offsets: list[int] = [0]
        self._mm: dict[str, np.memmap] = {}
        self._perm: dict[int, np.ndarray] = {}

    # --- index -----------------------------------------------------------------------------------
    def _extend_prefix(self) -> None:
        reg = self.registry.load()
        while len(self._counts) < len(self.order) and self.order[len(self._counts)] in reg:
            c = reg[self.order[len(self._counts)]]["tokens"] // self.span
            self._counts.append(c)
            self._offsets.append(self._offsets[-1] + c)

    def locate(self, g: int, wait: bool = True) -> tuple[int, int] | None:
        """(shard position k, window index within shard), waiting for the registry if needed."""
        t0 = time.time()
        while True:
            if g < self._offsets[-1]:
                k = int(np.searchsorted(self._offsets, g, side="right") - 1)
                return k, g - self._offsets[k]
            self._extend_prefix()
            if g < self._offsets[-1]:
                continue
            if len(self._counts) == len(self.order):
                raise IndexError(f"window {g} is past the end of every shard ({self._offsets[-1]})")
            if not wait:
                return None
            if time.time() - t0 > self.timeout_s:
                raise TimeoutError(f"window {g}: shard {self.order[len(self._counts)]} never became ready")
            time.sleep(self.poll_s)

    def shard_of_window(self, g: int) -> int | None:
        loc = self.locate(g, wait=False)
        return None if loc is None else loc[0]

    # --- data ------------------------------------------------------------------------------------
    def _data(self, k: int) -> np.ndarray:
        name = self.order[k]
        if name not in self._mm:
            f = shard_file(self.store, name)
            t0 = time.time()
            while not f.exists():
                if time.time() - t0 > self.timeout_s:
                    raise TimeoutError(f"{f} never appeared")
                time.sleep(self.poll_s)
            # current + next shard only: a map keeps a deleted shard's space allocated (quota counts it, du not)
            while len(self._mm) >= 2:
                self._mm.pop(next(iter(self._mm)))
            self._mm[name] = np.memmap(f, dtype=np.uint16, mode="r")
        return self._mm[name]

    def window(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        k, i = self.locate(g)
        if k not in self._perm:
            if len(self._perm) > 4:
                self._perm.pop(next(iter(self._perm)))
            self._perm[k] = np.random.default_rng((self.seed, 1_000_003, k)).permutation(self._counts[k])
        w = int(self._perm[k][i])
        try:
            chunk = np.asarray(self._data(k)[w * self.span:(w + 1) * self.span], dtype=np.int64)
        except (OSError, ValueError):   # file replaced/deleted under an old map: reopen once
            self._mm.pop(self.order[k], None)
            chunk = np.asarray(self._data(k)[w * self.span:(w + 1) * self.span], dtype=np.int64)
        return chunk[:-1], chunk[1:]

    def batch(self, *, step: int, micro: int, rank: int, world: int, micro_batch: int,
              grad_accum: int) -> tuple[np.ndarray, np.ndarray]:
        per_step = world * grad_accum * micro_batch
        start = step * per_step + (micro * world + rank) * micro_batch
        xs, ys = zip(*(self.window(start + i) for i in range(micro_batch)))
        return np.stack(xs), np.stack(ys)


def write_cursor(store: Path, who: str, oldest_window: int, newest_window: int) -> None:
    """A trainer says: I may still resume from `oldest_window`, I am reading at `newest_window`."""
    p = Path(store) / f"cursor_{who}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"oldest": int(oldest_window), "newest": int(newest_window), "t": time.time()}))
    os.replace(tmp, p)


def read_cursors(store: Path) -> list[dict]:
    out = []
    for p in Path(store).glob("cursor_*.json"):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            pass
    return out


class Prefetcher:
    """`prepare(name, out_path) -> (tokens, sha256)` writes one shard; injected so tests need no network."""

    def __init__(self, store: str | Path, order: list[str], block_size: int, seed: int,
                 prepare: Callable[[str, Path], tuple[int, str]], ahead: int = 3,
                 log: Callable[[str], None] = print) -> None:
        self.store, self.order, self.prepare, self.ahead, self.log = Path(store), order, prepare, ahead, log
        self.store.mkdir(parents=True, exist_ok=True)
        self.index = StreamLoader(store, order, block_size, seed)
        self.registry = Registry(self.store)

    def _shard_for(self, g: int) -> int | None:
        return self.index.shard_of_window(g)

    def step(self) -> bool:
        """One pass: prepare the next missing shard in the wanted range (at most one), delete shards
        behind every cursor. Returns True if it prepared something."""
        cursors = read_cursors(self.store)
        oldest = min((c["oldest"] for c in cursors), default=0)
        newest = max((c["newest"] for c in cursors), default=0)
        reg = self.registry.load()
        # shard range wanted: from the shard holding `oldest` to `ahead` shards past the one holding `newest`
        lo = self._shard_for(oldest)
        hi = self._shard_for(newest)
        n_known = sum(1 for n in self.order if n in reg)
        lo = n_known if lo is None else lo
        hi = n_known if hi is None else hi
        want = range(lo, min(len(self.order), hi + self.ahead + 1))
        for k, name in enumerate(self.order):
            f = shard_file(self.store, name)
            if f.exists() and k < lo:
                f.unlink()
                self.log(f"[prefetch] deleted {name} (behind every cursor)")
        for k in want:
            name = self.order[k]
            f = shard_file(self.store, name)
            if f.exists():
                continue
            if k > 0 and self.order[k - 1] not in reg:
                break   # sizes must be known in order; earlier shard first
            part = f.with_suffix(".part")
            tokens, sha = self.prepare(name, part)
            self.registry.record(name, tokens, sha)
            os.replace(part, f)
            self.log(f"[prefetch] ready {name}: {tokens:,} tokens")
            return True
        return False

    def run(self, stop: Callable[[], bool], idle_s: float = 10.0) -> None:
        while not stop():
            try:
                if not self.step():
                    time.sleep(idle_s)
            except Exception as e:  # keep the node's training alive; the loader's wait timeout reports a stall
                self.log(f"[prefetch] error: {e!r}; retrying in 60 s")
                time.sleep(60)
