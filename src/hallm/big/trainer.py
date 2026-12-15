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
    stream_store: str = ""         # UHeM: shards prepared on the node by hallm.big.prefetch ("" = data_dir)
    groups_file: str = ""          # JSON list of shard-name groups (fixed, appendable order)
    heldout_dir: str = "data/fineweb"
    out_dir: str = "runs/big/124M-A0-s1337"
    # safety
    keep_ckpts: int = 1            # rolling checkpoints kept per phase (X.pt, X.prev1.pt, …); 1 since 11-20: 124M copies are 1.5 GB and the project disk is 25 GB (atomic saves + Hub latest/ cover corruption)
    max_wall_s: float = 0.0        # stop cleanly (save + upload) after this many seconds; 0 = never
    hf_repo: str = ""              # Hub repo for off-cluster copies; "" = off
    hub_every_s: float = 3 * 3600  # rolling checkpoint upload interval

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
            # 3 h, not the 10 min default: a rank waiting for the prefetcher's next shard must pause the job, not
            # abort it (the 124M-L6 run, 2026-12-15, died on a 10-min all-reduce timeout while waiting for data).
            from datetime import timedelta
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=timedelta(hours=3))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def _barrier(world: int) -> None:
    if world > 1:
        dist.barrier()


# ----------------------------------------------------------------------------------------------- eval

@torch.no_grad()
def eval_ppl(model: torch.nn.Module, tokens: np.ndarray, block: int, device, batch: int = 4) -> dict:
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
            _, loss = model(x, y)   # mean token CE; no extra full-vocab logits copy
        total += loss.item() * y.numel()
        count += y.numel()
    model.train()
    nll = total / max(1, count)
    return {"nll": nll, "ppl": math.exp(nll), "tokens": count}


# ----------------------------------------------------------------------------------------------- io

def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _prev(path: Path, i: int) -> Path:
    return path.with_name(f"{path.stem}.prev{i}{path.suffix}")


def _rolling_save(obj, path: Path, keep: int) -> None:
    """Atomic save that keeps the `keep - 1` previous versions as X.prev1.pt, X.prev2.pt, …"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    if path.exists() and keep > 1:
        for i in range(keep - 1, 1, -1):
            if _prev(path, i - 1).exists():
                os.replace(_prev(path, i - 1), _prev(path, i))
        os.replace(path, _prev(path, 1))
    os.replace(tmp, path)


def _load_newest_good(path: Path, keep: int, device) -> dict:
    """Load X.pt, falling back to X.prev1.pt, … if a file is unreadable."""
    for cand in [path] + [_prev(path, i) for i in range(1, keep)]:
        if not cand.exists():
            continue
        try:
            return torch.load(cand, map_location=device, weights_only=True)
        except Exception as e:  # truncated / corrupt file
            print(f"[ckpt] {cand.name} unreadable ({e!r}); trying an older one")
    raise FileNotFoundError(f"no readable checkpoint for {path}")


def _clear_ckpts(path: Path, keep: int) -> None:
    for cand in [path] + [_prev(path, i) for i in range(1, keep)]:
        cand.unlink(missing_ok=True)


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

    hub = None
    if cfg.hf_repo and rank == 0:
        from hallm.big.hub import HubSync

        hub = HubSync(cfg.hf_repo, out)
        if not (out / "main.pt").exists() and not (out / "state.json").exists():
            got = hub.fetch_latest(out)
            if got:
                print(f"[hub] restored {got} from {cfg.hf_repo}")
    _barrier(world)

    import signal

    t_start = time.time()
    term = {"flag": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: term.__setitem__("flag", True))
    except ValueError:  # not the main thread (tests)
        pass

    torch.manual_seed(cfg.seed)
    raw = GPT(cfg.model_config()).to(device)
    model: torch.nn.Module = raw
    if cfg.compile:
        model = torch.compile(model)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local] if device.startswith("cuda") else None)

    decay, no_decay = [], []
    for p in raw.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=str(device) != "cpu")

    store = Path(cfg.stream_store) if cfg.stream_store else None
    if store is not None:
        from hallm.big.store import StreamLoader, shard_order, write_cursor

        order = shard_order(json.loads(Path(cfg.groups_file).read_text()), cfg.seed)
        loader = StreamLoader(store, order, cfg.block_size, cfg.seed)
    else:
        shards = sorted(Path(cfg.data_dir).glob("train_*.bin"))
        if not shards:
            raise FileNotFoundError(f"no train_*.bin in {cfg.data_dir}")
        loader = ShardLoader(shards, cfg.block_size, cfg.seed)
    val = np.memmap(Path(cfg.heldout_dir) / "val.bin", dtype=np.uint16, mode="r")
    test = np.memmap(Path(cfg.heldout_dir) / "test.bin", dtype=np.uint16, mode="r")

    tokens_per_step = world * cfg.grad_accum * cfg.micro_batch * cfg.block_size
    plan = branch_plan(cfg.tpp_points, n_params=cfg.ref_params(), tokens_per_step=tokens_per_step,
                       cooldown_frac=cfg.cooldown_frac)
    if store is None and plan and plan[-1]["end_step"] * tokens_per_step > loader.n_windows * cfg.block_size:
        raise ValueError("plan needs more tokens than one epoch of the shards")
    if rank == 0:
        (out / "plan.json").write_text(json.dumps({"tokens_per_step": tokens_per_step, "world": world,
                                                   "plan": plan}, indent=1) + "\n")

    def load(path: Path) -> int:
        ck = _load_newest_good(path, cfg.keep_ckpts, device)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        return int(ck["step"])

    last_hub = {"t": time.time()}
    windows_per_step = world * cfg.grad_accum * cfg.micro_batch
    kept_path = out / "ckpt_steps.json"
    kept: dict[str, list[int]] = json.loads(kept_path.read_text()) if kept_path.exists() else {}

    active = {"ckpt": "main.pt", "start": 0}

    def cursor(newest_step: int) -> None:
        """Tell the prefetcher which windows may still be needed and where this run reads now. Only the
        ACTIVE phase's checkpoints count: during a long branch the main run's windows may be deleted and
        are re-made (sha-checked) when it resumes, which keeps the 25 GB project disk enough."""
        if store is None or rank != 0:
            return
        # a resume restarts from the oldest kept checkpoint of the active phase; before its first save,
        # from the phase start. (Taking min with the start kept every shard of a main stretch: 20 GB, 11-20.)
        ks = kept.get(active["ckpt"], [])
        oldest = min(min(ks) if ks else active["start"], newest_step)
        write_cursor(store, cfg.arm, oldest * windows_per_step, (newest_step + 1) * windows_per_step)

    def to_hub(force: bool = False) -> None:
        """Rolling off-cluster copy of the newest state (rank 0)."""
        if hub is None or not (force or time.time() - last_hub["t"] >= cfg.hub_every_s):
            return
        for f in ("main.pt", "branch.pt"):
            hub.rolling(out / f, f"latest/{f}")
        hub.rolling(out / "state.json", "latest/state.json")
        for f in ("metrics.jsonl", "config.json", "plan.json"):
            hub.rolling(out / f)
        if store is not None:
            hub.rolling(store / "sizes.json", "sizes.json")
        last_hub["t"] = time.time()

    def save(path: Path, step: int) -> None:
        if rank == 0:
            _rolling_save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step}, path,
                          cfg.keep_ckpts)
            kept[path.name] = (kept.get(path.name, []) + [step])[-cfg.keep_ckpts:]
            kept_path.write_text(json.dumps(kept))
            cursor(step)
            to_hub()
        _barrier(world)

    def should_stop() -> str | None:
        reason = None
        if stop_after_steps is not None and taken >= stop_after_steps:
            reason = "stop_after_steps"
        elif cfg.max_wall_s and taken >= 1 and time.time() - t_start >= cfg.max_wall_s:  # ≥1 step per job
            reason = "wall_time"
        elif term["flag"]:
            reason = "sigterm"
        if world > 1:  # every rank must stop at the same step
            flag = torch.tensor([0 if reason is None else 1], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item() and reason is None:
                reason = "peer"
        return reason

    def log(rec: dict) -> None:
        if rank == 0:
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")

    taken = 0

    def train_steps(start: int, end: int, lr_at, ckpt: Path, tag: str) -> bool:
        """Steps [start, end). Returns False if stopped early by stop_after_steps."""
        nonlocal taken
        t0 = time.time()
        active.update(ckpt=ckpt.name, start=start)
        cursor(start)
        for step in range(start, end):
            reason = should_stop()
            if reason:
                save(ckpt, step)
                if rank == 0:
                    print(f"[stop] {reason} at {tag} step {step}; state saved, rerun to resume")
                    to_hub(force=True)
                    if hub is not None:
                        hub.flush()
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
                cursor(step)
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
            if hub is not None:   # the stable state each branch starts from: lets any branch be rerun later
                hub.final(main_pt, f"base_tpp{b['tpp']:g}/main.pt", snapshot=True)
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
            final = out / f"final_tpp{b['tpp']:g}.pt"
            _atomic_save({"model": raw.state_dict(), "model_cfg": asdict(cfg.model_config())}, final)
            state = {"phase": "main", "done": state["done"] + [i]}
            _write_state(out, state)
            _clear_ckpts(branch_pt, cfg.keep_ckpts)
            kept.pop(branch_pt.name, None)
            kept_path.write_text(json.dumps(kept))
            if hub is not None:
                hub.final(final, delete_after=True)
                hub.final(out / f"result_tpp{b['tpp']:g}.json")
                to_hub(force=True)
        _barrier(world)
        state = _read_state(out)
    if hub is not None:
        hub.flush()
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
    return eval_ppl(raw, val[: n * span], cfg.block_size, device)["nll"]
