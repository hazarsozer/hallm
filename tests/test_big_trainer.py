"""124M trainer on a micro shape (CPU): branches finish and evaluate; kill + resume == uninterrupted."""
from __future__ import annotations

import json

import numpy as np
import torch

from hallm.big.trainer import BigConfig, run


def _data(tmp_path):
    rng = np.random.default_rng(0)
    d, h = tmp_path / "train", tmp_path / "held"
    d.mkdir()
    h.mkdir()
    for k in range(2):
        rng.integers(0, 256, 2000, dtype=np.uint16).tofile(d / f"train_{k:03d}.bin")
    for name in ("val", "test"):
        rng.integers(0, 256, 1200, dtype=np.uint16).tofile(h / f"{name}.bin")
    return d, h


def _cfg(tmp_path, d, h, out):
    # tokens/step = 1 GPU × 2 accum × 2 seqs × 16 = 64; n_params_ref 64 ⇒ tpp == step
    return BigConfig(arm="A2", n_layer=2, n_embd=32, n_head=2, block_size=16, vocab_size=256,
                     warmup_steps=2, short_eval_block=8, micro_batch=2, grad_accum=2, tpp_points=[4, 8], n_params_ref=64,
                     cooldown_frac=0.25, checkpoint_every=2, log_every=1, val_every=0,
                     data_dir=str(d), heldout_dir=str(h), out_dir=str(tmp_path / out))


def _final(tmp_path, out, tpp):
    return torch.load(tmp_path / out / f"final_tpp{tpp}.pt", weights_only=True)["model"]


def test_branches_finish_with_results(tmp_path):
    d, h = _data(tmp_path)
    state = run(_cfg(tmp_path, d, h, "a"), device="cpu")
    assert state["done"] == [0, 1]
    plan = json.loads((tmp_path / "a" / "plan.json").read_text())["plan"]
    assert [(p["branch_step"], p["end_step"]) for p in plan] == [(3, 4), (6, 8)]
    r = json.loads((tmp_path / "a" / "result_tpp8.json").read_text())
    assert r["tokens"] == 8 * 64 and set(r) >= {"test_16", "test_8", "val_16", "val_8"}
    assert r["test_8"]["tokens"] > 0


def test_kill_and_resume_matches_uninterrupted(tmp_path):
    d, h = _data(tmp_path)
    run(_cfg(tmp_path, d, h, "full"), device="cpu")
    cfg = _cfg(tmp_path, d, h, "cut")
    for _ in range(20):  # one step per call: stops inside main AND inside both branches
        if run(cfg, stop_after_steps=1, device="cpu")["done"] == [0, 1]:
            break
    for tpp in (4, 8):
        a, b = _final(tmp_path, "full", tpp), _final(tmp_path, "cut", tpp)
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_rolling_checkpoints_are_kept_and_bounded(tmp_path):
    d, h = _data(tmp_path)
    cfg = _cfg(tmp_path, d, h, "roll")
    cfg.checkpoint_every, cfg.keep_ckpts, cfg.tpp_points = 1, 3, [16]
    run(cfg, stop_after_steps=8, device="cpu")
    names = sorted(p.name for p in (tmp_path / "roll").glob("main*.pt"))
    assert names == ["main.prev1.pt", "main.prev2.pt", "main.pt"]


def test_corrupt_latest_checkpoint_falls_back_and_still_matches(tmp_path):
    d, h = _data(tmp_path)
    run(_cfg(tmp_path, d, h, "full"), device="cpu")
    cfg = _cfg(tmp_path, d, h, "bad")
    cfg.checkpoint_every, cfg.keep_ckpts = 1, 2              # the fallback needs a previous copy
    run(cfg, stop_after_steps=2, device="cpu")          # inside main, before the first branch
    (tmp_path / "bad" / "main.pt").write_bytes(b"truncated")
    run(cfg, device="cpu")
    for tpp in (4, 8):
        a, b = _final(tmp_path, "full", tpp), _final(tmp_path, "bad", tpp)
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_wall_time_stop_saves_and_resume_matches(tmp_path):
    d, h = _data(tmp_path)
    run(_cfg(tmp_path, d, h, "full"), device="cpu")
    cfg = _cfg(tmp_path, d, h, "wall")
    cfg.max_wall_s = 1e-9                                 # stop at the first check of every call
    for _ in range(40):
        if run(cfg, device="cpu")["done"] == [0, 1]:
            break
    for tpp in (4, 8):
        a, b = _final(tmp_path, "full", tpp), _final(tmp_path, "wall", tpp)
        assert all(torch.equal(a[k], b[k]) for k in a)


class FakeApi:
    def __init__(self, fail=False):
        self.files, self.fail = {}, fail

    def file_exists(self, repo_id, path):
        return path in self.files

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
        if self.fail:
            raise ConnectionError("no network")
        with open(path_or_fileobj, "rb") as f:
            self.files[path_in_repo] = f.read()


def test_hub_final_is_add_only_and_rolling_replaces(tmp_path):
    from hallm.big.hub import HubSync

    api = FakeApi()
    run_dir = tmp_path / "124M-A2-s1337"
    run_dir.mkdir()
    hub = HubSync("org/repo", run_dir, api=api, log=lambda *_: None)
    (run_dir / "final_tpp4.pt").write_bytes(b"one")
    hub.final(run_dir / "final_tpp4.pt")
    hub.flush()
    (run_dir / "final_tpp4.pt").write_bytes(b"two")
    hub.final(run_dir / "final_tpp4.pt")
    (run_dir / "main.pt").write_bytes(b"s1")
    hub.rolling(run_dir / "main.pt", "latest/main.pt")
    hub.flush()
    (run_dir / "main.pt").write_bytes(b"s2")
    hub.rolling(run_dir / "main.pt", "latest/main.pt")
    hub.flush()
    assert api.files["124M-A2-s1337/final_tpp4.pt"] == b"one"
    assert api.files["124M-A2-s1337/latest/main.pt"] == b"s2"


def test_hub_failure_never_stops_training(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: FakeApi(fail=True))
    d, h = _data(tmp_path)
    cfg = _cfg(tmp_path, d, h, "nonet")
    cfg.hf_repo = "org/repo"
    assert run(cfg, device="cpu")["done"] == [0, 1]


def test_ddp_two_cpu_ranks_finish_and_agree_with_single(tmp_path):
    """torchrun with 2 gloo ranks (micro_batch m) vs 1 process (micro_batch 2m): same tokens per step,
    same windows; results must match to float tolerance, and the stop/resume path must work in DDP."""
    import os
    import subprocess
    import sys

    d, h = _data(tmp_path)
    run(_cfg(tmp_path, d, h, "single"), device="cpu")  # micro_batch 2, accum 2, world 1
    args = ["--arm", "A2", "--n-layer", "2", "--n-embd", "32", "--n-head", "2", "--block-size", "16",
            "--vocab-size", "256", "--short-eval-block", "8", "--warmup-steps", "2", "--micro-batch", "1",
            "--grad-accum", "2", "--tpp-points", "4,8", "--n-params-ref", "64", "--cooldown-frac", "0.25",
            "--checkpoint-every", "2", "--log-every", "1", "--val-every", "0", "--data-dir", str(d),
            "--heldout-dir", str(h), "--out-dir", str(tmp_path / "ddp")]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", "29613",
           "scripts/train_big.py", *args]
    r = subprocess.run(cmd + ["--stop-after-steps", "3"], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    for tpp in (4, 8):
        a, b = _final(tmp_path, "single", tpp), _final(tmp_path, "ddp", tpp)
        assert all(torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-4) for k in a)


def _stream_setup(tmp_path, name, n_shards=8, tokens=700):
    import json as _json
    import hashlib as _h

    from hallm.big.store import Prefetcher, shard_order

    store = tmp_path / f"store-{name}"
    names = [f"fw/{i:03d}" for i in range(n_shards)]
    gfile = tmp_path / f"groups-{name}.json"
    gfile.write_text(_json.dumps([names]))
    made = []

    def prepare(n, out):
        arr = np.random.default_rng(int(n[-3:])).integers(0, 256, tokens, dtype=np.uint16)
        arr.tofile(out)
        made.append(n)
        return arr.size, _h.sha256(arr.tobytes()).hexdigest()

    pf = Prefetcher(store, shard_order([names], 1337), block_size=16, seed=1337, prepare=prepare, ahead=1,
                    log=lambda *_: None)
    return store, gfile, pf, made


def _run_with_prefetch(cfg, pf, **kw):
    import threading as _t

    stop = _t.Event()
    th = _t.Thread(target=pf.run, kwargs={"stop": stop.is_set, "idle_s": 0.01}, daemon=True)
    th.start()
    try:
        return run(cfg, device="cpu", **kw)
    finally:
        stop.set()
        th.join(5)


def test_stream_mode_resume_matches_and_disk_stays_bounded(tmp_path, monkeypatch):
    import hallm.big.store as st

    monkeypatch.setattr(st.StreamLoader.__init__, "__defaults__", (0.01, 60.0))
    d, h = _data(tmp_path)
    results = {}
    for name, cut in (("full", None), ("cut", 3)):
        store, gfile, pf, made = _stream_setup(tmp_path, name)
        cfg = _cfg(tmp_path, d, h, f"s-{name}")
        cfg.stream_store, cfg.groups_file, cfg.checkpoint_every = str(store), str(gfile), 1
        if cut is None:
            assert _run_with_prefetch(cfg, pf)["done"] == [0, 1]
        else:
            for _ in range(30):
                if _run_with_prefetch(cfg, pf, stop_after_steps=cut)["done"] == [0, 1]:
                    break
        results[name] = made
        assert len(list(store.glob("*.bin"))) <= 3          # cursor-bounded: never the whole corpus on disk
    for tpp in (4, 8):
        a, b = _final(tmp_path, "s-full", tpp), _final(tmp_path, "s-cut", tpp)
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_hub_gets_branch_bases_and_local_finals_are_removed(tmp_path, monkeypatch):
    import huggingface_hub

    api = FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    d, h = _data(tmp_path)
    cfg = _cfg(tmp_path, d, h, "124M-A2-s1337")
    cfg.hf_repo = "org/repo"
    assert run(cfg, device="cpu")["done"] == [0, 1]
    keys = set(api.files)
    for tpp in (4, 8):
        assert f"124M-A2-s1337/base_tpp{tpp}/main.pt" in keys
        assert f"124M-A2-s1337/final_tpp{tpp}.pt" in keys
        assert not (tmp_path / "124M-A2-s1337" / f"final_tpp{tpp}.pt").exists()
    assert "124M-A2-s1337/latest/main.pt" in keys


def test_cursor_follows_newest_checkpoint_after_a_branch(tmp_path, monkeypatch):
    """Back on main after a branch, the prefetcher must keep windows only from the newest main checkpoint,
    not from where that main stretch began (the 124M run kept 20 GB of shards that way, 2026-11-20)."""
    import hallm.big.store as st

    monkeypatch.setattr(st.StreamLoader.__init__, "__defaults__", (0.01, 60.0))
    calls = []
    real = st.write_cursor
    monkeypatch.setattr(st, "write_cursor", lambda s, arm, o, n: (calls.append((o, n)), real(s, arm, o, n))[1])
    d, h = _data(tmp_path)
    store, gfile, pf, _ = _stream_setup(tmp_path, "cur")
    cfg = _cfg(tmp_path, d, h, "cur")
    cfg.stream_store, cfg.groups_file, cfg.checkpoint_every, cfg.tpp_points = str(store), str(gfile), 1, [2, 8]
    assert _run_with_prefetch(cfg, pf)["done"] == [0, 1]
    wps = 1 * cfg.grad_accum * cfg.micro_batch
    assert max(n - o for o, n in calls) <= 2 * wps, calls
