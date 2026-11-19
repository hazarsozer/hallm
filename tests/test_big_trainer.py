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
