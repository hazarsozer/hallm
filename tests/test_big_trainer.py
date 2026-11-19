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
    cfg.checkpoint_every = 1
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
