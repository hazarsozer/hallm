"""On-node data prep for the 124M run: FineWeb-Edu shards from the Hub → GPT-2 tokens in the store.

Same bytes as scripts/prepare_fineweb100bt.py (tokenizer gpt2, EOT after every document, documents of
the held-out shard sample/10BT/013 dropped): `write_shard` is shared, and the registry pins every
shard's sha256, seeded from the local reference build (`--reference PROGRESS.json`).

    python -m hallm.big.prefetch --store <dir> --groups <groups.json> --seed 1337 --block-size 1024
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

REPO = "HuggingFaceFW/fineweb-edu"
HELDOUT = "sample/10BT/013_00000.parquet"


def _url(name: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/main/{name}"


def _fetch(name: str, token: str | None) -> bytes:
    req = urllib.request.Request(_url(name), headers={"Authorization": f"Bearer {token}"} if token else {})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("unreachable")


def heldout_ids(store: Path, token: str | None) -> frozenset[str]:
    p = store / "heldout_ids.txt"
    if not p.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq

        ids = pq.read_table(pa.BufferReader(_fetch(HELDOUT, token)), columns=["id"]).column(0).to_pylist()
        tmp = p.with_suffix(".tmp")
        tmp.write_text("\n".join(ids) + "\n")
        os.replace(tmp, p)
    return frozenset(p.read_text().split())


def make_prepare(store: Path, threads: int, token: str | None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tiktoken

    from hallm.data.fineweb import write_shard

    enc = tiktoken.get_encoding("gpt2")
    exclude = heldout_ids(store, token)

    def encode_batch(texts):
        return enc.encode_ordinary_batch(texts, num_threads=threads)

    def prepare(name: str, out: Path) -> tuple[int, str]:
        pf = pq.ParquetFile(pa.BufferReader(_fetch(name, token)))

        def batches():
            for rb in pf.iter_batches(batch_size=1024, columns=["id", "text"]):
                yield rb.column(0).to_pylist(), rb.column(1).to_pylist()

        stats = write_shard(batches(), encode_batch, out, exclude)
        return stats["tokens"], stats["sha256"]

    return prepare


def seed_registry(store: Path, reference: Path) -> int:
    """Pin the sha256 of every shard already built locally (PROGRESS.json of the reference build)."""
    from hallm.big.store import Registry

    ref = json.loads(reference.read_text())["shards"]
    reg = Registry(store)
    for name, s in ref.items():
        reg.record(name, s["tokens"], s["sha256"])
    return len(ref)


def main() -> None:
    from hallm.big.store import Prefetcher, shard_order

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True)
    ap.add_argument("--groups", required=True, help="JSON list of shard-name lists (appendable groups)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--ahead", type=int, default=3)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--reference", default=None, help="PROGRESS.json of the local build: pins sha256s")
    ap.add_argument("--stop-file", default=None, help="exit when this file exists")
    args = ap.parse_args()
    store = Path(args.store)
    store.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    if args.reference:
        print(f"[prefetch] pinned {seed_registry(store, Path(args.reference))} reference sha256s", flush=True)
    order = shard_order(json.loads(Path(args.groups).read_text()), args.seed)
    pf = Prefetcher(store, order, args.block_size, args.seed, make_prepare(store, args.threads, token),
                    ahead=args.ahead, log=lambda m: print(m, flush=True))
    pf.run(stop=lambda: bool(args.stop_file) and Path(args.stop_file).exists())


if __name__ == "__main__":
    main()
