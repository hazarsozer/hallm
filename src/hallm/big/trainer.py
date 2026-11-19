"""Trainer for the 124M run: DDP over the GPUs given by torchrun, WSD with inline decay branches.

Flow. The main run warms up and holds the peak lr. When it reaches a branch's `branch_step`, its state
is saved to `main.pt` (the branch base), the branch cools down to `end_step`, is evaluated on the
held-out files at two context lengths, and its weights are kept as `final_<tpp>.pt`. Then `main.pt`
is reloaded and the main run continues. The batch at a step is a pure function of (seed, step), so a
branch sees exactly the tokens the main run would have seen at those steps.

Resume. `state.json` says which phase is active. Kill the job at any point and rerun the same command:
the main run resumes from `main.pt`, an unfinished branch from `branch.pt`, finished branches are
skipped. A plan with more points can be given later to extend the run.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from hallm.big.loader import ShardLoader
from hallm.big.schedule import branch_plan, wsd_lr
from hallm.model import GPT
from hallm.model.config import ModelConfig, arm_config


@dataclass
class BigConfig:
    arm: str = "A0"
    seed: int = 1337
    # shape: GPT-2 small at context 1024
    n_layer: int = 12
    n_embd: int = 768
    n_head: int = 12
    block_size: int = 1024
    vocab_size: int = 50257
    short_eval_block: int = 512    # second eval context: same windows as the L4–L16 ladder
    # optimisation
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 700
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    micro_batch: int = 32          # sequences per GPU per micro-step
    grad_accum: int = 8            # micro-steps per step (per GPU)
    # measuring points, tokens per parameter (total params of THIS model's A0 twin, see n_params_ref)
    tpp_points: list[float] = field(default_factory=lambda: [16, 32, 64, 160, 320, 640])
    n_params_ref: int = 0          # 0 = count the A0 twin at this shape
    cooldown_frac: float = 0.2
    # housekeeping
    checkpoint_every: int = 500
    log_every: int = 10
    val_every: int = 250
    val_batches: int = 20
    compile: bool = False
    data_dir: str = "data/fineweb100bt"
    heldout_dir: str = "data/fineweb"
    out_dir: str = "runs/big/124M-A0-s1337"

    def model_config(self) -> ModelConfig:
        base = ModelConfig(vocab_size=self.vocab_size, block_size=self.block_size, n_embd=self.n_embd,
                           n_layer=self.n_layer, n_head=self.n_head)
        return arm_config(base, self.arm)

    def ref_params(self) -> int:
        """Tokens/param is counted on the unshared (A0) twin's total params for BOTH arms, so the pair
        branches at the same steps and sees the same tokens."""
        if self.n_params_ref:
            return self.n_params_ref
        cfg = arm_config(self.model_config(), "A0")
        return sum(p.numel() for p in GPT(cfg).parameters())


# ----------------------------------------------------------------------------------------------- dist

def _dist() -> tuple[int, int, int]:
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def _barrier(world: int) -> None:
    if world > 1:
        dist.barrier()


# ----------------------------------------------------------------------------------------------- eval

@torch.no_grad()
def eval_ppl(model: torch.nn.Module, tokens: np.ndarray, block: int, device, batch: int = 16) -> dict:
    """Perplexity over ALL non-overlapping windows of `block` tokens (+1 target) in `tokens`."""
    model.eval()
    span = block + 1
    n = len(tokens) // span
    total, count = 0.0, 0
    for i in range(0, n, batch):
        idx = range(i, min(n, i + batch))
        chunk = np.stack([np.asarray(tokens[j * span:(j + 1) * span], dtype=np.int64) for j in idx])
        x = torch.from_numpy(chunk[:, :-1]).to(device)
        y = torch.from_numpy(chunk[:, 1:]).to(device)
        with torch.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16,
                            enabled=str(device) != "cpu"):
            logits, _ = model(x, y)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total += loss.item()
        count += y.numel()
    model.train()
    nll = total / max(1, count)
    return {"nll": nll, "ppl": math.exp(nll), "tokens": count}


# ----------------------------------------------------------------------------------------------- io

def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _read_state(out: Path) -> dict:
    p = out / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"phase": "main", "done": []}


def _write_state(out: Path, state: dict) -> None:
    tmp = out / "state.json.tmp"
    tmp.write_text(json.dumps(state) + "\n")
    os.replace(tmp, out / "state.json")


# ----------------------------------------------------------------------------------------------- run

def run(cfg: BigConfig, *, stop_after_steps: int | None = None, device: str | None = None) -> dict:
    """Train until every branch in the plan is finished (or `stop_after_steps` optimizer steps were
    taken in this call, for tests and bounded jobs). Returns the state dict."""
    rank, world, local = _dist()
    device = device or (f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1) + "\n")
    _barrier(world)

    torch.manual_seed(cfg.seed)
    raw = GPT(cfg.model_config()).to(device)
    model: torch.nn.Module = raw
    if cfg.compile:
        model = torch.compile(model)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])

    decay, no_decay = [], []
    for p in raw.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=str(device) != "cpu")

    shards = sorted(Path(cfg.data_dir).glob("train_*.bin"))
    if not shards:
        raise FileNotFoundError(f"no train_*.bin in {cfg.data_dir}")
    loader = ShardLoader(shards, cfg.block_size, cfg.seed)
    val = np.memmap(Path(cfg.heldout_dir) / "val.bin", dtype=np.uint16, mode="r")
    test = np.memmap(Path(cfg.heldout_dir) / "test.bin", dtype=np.uint16, mode="r")

    tokens_per_step = world * cfg.grad_accum * cfg.micro_batch * cfg.block_size
    plan = branch_plan(cfg.tpp_points, n_params=cfg.ref_params(), tokens_per_step=tokens_per_step,
                       cooldown_frac=cfg.cooldown_frac)
    if plan and plan[-1]["end_step"] * tokens_per_step > loader.n_windows * cfg.block_size:
        raise ValueError("plan needs more tokens than one epoch of the shards")
    if rank == 0:
        (out / "plan.json").write_text(json.dumps({"tokens_per_step": tokens_per_step, "world": world,
                                                   "plan": plan}, indent=1) + "\n")

    def load(path: Path) -> int:
        ck = torch.load(path, map_location=device, weights_only=True)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        return int(ck["step"])

    def save(path: Path, step: int) -> None:
        if rank == 0:
            _atomic_save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step}, path)
        _barrier(world)

    def log(rec: dict) -> None:
        if rank == 0:
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")

    taken = 0

    def train_steps(start: int, end: int, lr_at, ckpt: Path, tag: str) -> bool:
        """Steps [start, end). Returns False if stopped early by stop_after_steps."""
        nonlocal taken
        t0 = time.time()
        for step in range(start, end):
            if stop_after_steps is not None and taken >= stop_after_steps:
                save(ckpt, step)
                return False
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for micro in range(cfg.grad_accum):
                xb, yb = loader.batch(step=step, micro=micro, rank=rank, world=world,
                                      micro_batch=cfg.micro_batch, grad_accum=cfg.grad_accum)
                x = torch.from_numpy(xb).to(device, non_blocking=True)
                y = torch.from_numpy(yb).to(device, non_blocking=True)
                sync = world == 1 or micro == cfg.grad_accum - 1
                ctx = model.no_sync() if (world > 1 and not sync) else _null()
                with ctx, torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16,
                                         enabled=device != "cpu"):
                    _, loss = model(x, y)
                    loss = loss / cfg.grad_accum
                loss.backward()
                loss_sum += loss.item()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.grad_clip)
            opt.step()
            taken += 1
            if not math.isfinite(loss_sum):
                raise FloatingPointError(f"{tag} step {step}: loss {loss_sum}")
            done = step + 1
            if step % cfg.log_every == 0 or done == end:
                rec = {"phase": tag, "step": step, "loss": loss_sum, "lr": lr,
                       "tok_per_s": tokens_per_step * (step - start + 1) / max(1e-9, time.time() - t0)}
                if rank == 0 and cfg.val_every and step % cfg.val_every == 0:
                    rec["val_loss"] = _quick_val(raw, val, cfg, device)
                log(rec)
            if done % cfg.checkpoint_every == 0 and done != end:
                save(ckpt, done)
        return True

    state = _read_state(out)
    main_pt, branch_pt = out / "main.pt", out / "branch.pt"
    for i, b in enumerate(plan):
        if i in state["done"]:
            continue
        if state["phase"] == "branch" and state.get("idx") == i:
            start = load(branch_pt) if branch_pt.exists() else load(main_pt)
        else:
            start = load(main_pt) if main_pt.exists() else 0
            main_lr = lambda s: wsd_lr(s, warmup=cfg.warmup_steps, stable_end=None, decay_steps=0,
                                       lr=cfg.lr, min_lr=cfg.min_lr)
            if not train_steps(start, b["branch_step"], main_lr, main_pt, "main"):
                return state
            save(main_pt, b["branch_step"])
            state = {"phase": "branch", "idx": i, "done": state["done"]}
            if rank == 0:
                _write_state(out, state)
            start = b["branch_step"]
        br_lr = lambda s, b=b: wsd_lr(s, warmup=cfg.warmup_steps, stable_end=b["branch_step"],
                                      decay_steps=b["decay_steps"], lr=cfg.lr, min_lr=cfg.min_lr)
        if not train_steps(start, b["end_step"], br_lr, branch_pt, f"branch{b['tpp']:g}"):
            return state
        if rank == 0:
            res = {"arm": cfg.arm, "seed": cfg.seed, "tpp": b["tpp"], "step": b["end_step"],
                   "tokens": b["end_step"] * tokens_per_step,
                   **{f"{name}_{blk}": eval_ppl(raw, arr, blk, device)
                      for name, arr in (("test", test), ("val", val))
                      for blk in (cfg.block_size, cfg.short_eval_block)}}
            (out / f"result_tpp{b['tpp']:g}.json").write_text(json.dumps(res, indent=1) + "\n")
            _atomic_save({"model": raw.state_dict(), "model_cfg": asdict(cfg.model_config())},
                         out / f"final_tpp{b['tpp']:g}.pt")
            state = {"phase": "main", "done": state["done"] + [i]}
            _write_state(out, state)
            branch_pt.unlink(missing_ok=True)
        _barrier(world)
        state = _read_state(out)
    return state


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@torch.no_grad()
def _quick_val(raw: GPT, val: np.ndarray, cfg: BigConfig, device) -> float:
    """Cheap val-loss signal: the first `val_batches` × micro_batch windows of val.bin."""
    span = cfg.block_size + 1
    n = min(len(val) // span, cfg.val_batches * cfg.micro_batch)
    if n == 0:
        return float("nan")
    return eval_ppl(raw, val[: n * span], cfg.block_size, device, batch=cfg.micro_batch)["nll"]
