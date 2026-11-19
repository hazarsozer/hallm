"""FineWeb-Edu sample-100BT → one uint16 token bin per source shard, for the 124M run.

Every shard of `sample/100BT/` is downloaded, GPT-2-BPE encoded (EOT 50256 after every document,
the same convention as prepare_fineweb.py), written to `<out>/train_<NNN>.bin`, and its parquet
deleted, so peak disk is the bins plus one parquet. Documents whose id appears in the held-out shard
(`sample/10BT/013_00000.parquet`, the source of data/fineweb/{val,test}.bin) are dropped, so the
124M never trains on the shared val/test text.

Resumable: progress lives in `<out>/PROGRESS.json`; a shard listed there is skipped. At the end
`<out>/SOURCE.json` records shards, token/doc/drop counts and sha256 per bin.

Usage: uv run --group data python scripts/prepare_fineweb100bt.py --out data/fineweb100bt --ipv4
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

from hallm.data.fineweb import write_shard

REPO = "HuggingFaceFW/fineweb-edu"
PREFIX = "sample/100BT/"
HELDOUT = "sample/10BT/013_00000.parquet"


def _force_ipv4() -> None:
    """IPv4-only resolution for this process (see prepare_imagenet100.py: blackholed IPv6 to the HF CDN)."""
    _gai = socket.getaddrinfo

    def _v4(host, port, family=0, type=0, proto=0, flags=0):
        return _gai(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _v4


def _download(name: str, rate_mb: float) -> bytes:
    """Fetch one public shard into memory at a capped rate. Nothing is written to disk for the
    download, so the only disk traffic is the token bin (fsynced + evicted as it grows)."""
    import time
    import urllib.request

    from huggingface_hub import hf_hub_url

    url = hf_hub_url(REPO, name, repo_type="dataset")
    for attempt in range(5):
        try:
            buf, t0 = bytearray(), time.monotonic()
            with urllib.request.urlopen(url, timeout=60) as r:
                while chunk := r.read(1 << 20):
                    buf += chunk
                    ahead = len(buf) / (rate_mb * 1e6) - (time.monotonic() - t0)
                    if ahead > 0:
                        time.sleep(ahead)
            return bytes(buf)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(10)
    raise RuntimeError("unreachable")


def _evict(fd: int) -> None:
    """fsync an open file and drop its written bytes from the page cache."""
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def _drop_cache(path: Path) -> None:
    """Flush and evict a finished file from the page cache so a 200 GB writer doesn't push out the desktop."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main() -> None:
    import pyarrow.parquet as pq
    import tiktoken
    from huggingface_hub import hf_hub_download, list_repo_files

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/fineweb100bt")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--limit-shards", type=int, default=None, help="process at most N new shards (smoke runs)")
    ap.add_argument("--ipv4", action="store_true")
    ap.add_argument("--rate-mb", type=float, default=40.0, help="shard download cap in MB/s")
    args = ap.parse_args()
    if args.ipv4:
        _force_ipv4()
    out = Path(args.out)
    tmp = out / "_dl"
    tmp.mkdir(parents=True, exist_ok=True)
    progress_path = out / "PROGRESS.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"shards": {}}

    enc = tiktoken.get_encoding("gpt2")

    def encode_batch(texts: list[str]) -> list[list[int]]:
        return enc.encode_ordinary_batch(texts, num_threads=args.threads)

    if "heldout_ids" not in progress:
        p = hf_hub_download(REPO, HELDOUT, repo_type="dataset", local_dir=tmp)
        ids = pq.read_table(p, columns=["id"]).column(0).to_pylist()
        (out / "heldout_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        progress["heldout_ids"] = len(ids)
        Path(p).unlink()
    exclude = frozenset((out / "heldout_ids.txt").read_text(encoding="utf-8").split())

    shards = sorted(f for f in list_repo_files(REPO, repo_type="dataset")
                    if f.startswith(PREFIX) and f.endswith(".parquet"))
    done_now = 0
    for k, name in enumerate(shards):
        if name in progress["shards"]:
            continue
        if args.limit_shards is not None and done_now >= args.limit_shards:
            break
        import pyarrow as pa

        pf = pq.ParquetFile(pa.BufferReader(_download(name, args.rate_mb)))

        def batches():
            for rb in pf.iter_batches(batch_size=1024, columns=["id", "text"]):
                yield rb.column(0).to_pylist(), rb.column(1).to_pylist()

        bin_path = out / f"train_{k:03d}.bin"
        part = bin_path.with_suffix(".bin.part")
        stats = write_shard(batches(), encode_batch, part, exclude, on_flush=_evict, flush_every=4 * 1024 * 1024)
        _drop_cache(part)
        part.rename(bin_path)
        stats["file"] = bin_path.name
        progress["shards"][name] = stats
        progress_path.write_text(json.dumps(progress, indent=1) + "\n", encoding="utf-8")
        del pf
        done_now += 1
        total = sum(s["tokens"] for s in progress["shards"].values())
        print(f"[{len(progress['shards'])}/{len(shards)}] {name}: {stats['tokens']:,} tok, "
              f"{stats['dropped']} dropped, total {total:,}", flush=True)

    if len(progress["shards"]) == len(shards):
        source = {"repo": REPO, "prefix": PREFIX, "heldout_shard_excluded": HELDOUT,
                  "heldout_ids": progress["heldout_ids"], "tokenizer": "gpt2",
                  "separator": "EOT 50256 after every document",
                  "tokens": sum(s["tokens"] for s in progress["shards"].values()),
                  "dropped_docs": sum(s["dropped"] for s in progress["shards"].values()),
                  "shards": progress["shards"]}
        (out / "SOURCE.json").write_text(json.dumps(source, indent=1) + "\n", encoding="utf-8")
        print("complete:", source["tokens"], "tokens")


if __name__ == "__main__":
    main()
