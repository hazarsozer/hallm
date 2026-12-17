"""Launch the 124M run (hallm.big.trainer). Single GPU: `uv run python scripts/train_big.py --arm A0`.
Multi-GPU: `torchrun --nproc_per_node 2 scripts/train_big.py --arm A0 ...`. Rerun the same command to resume.
Any BigConfig field can be set as --field value (lists as comma-separated numbers)."""

from __future__ import annotations

import argparse
import dataclasses

from hallm.big.trainer import BigConfig, run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for f in dataclasses.fields(BigConfig):
        ap.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, default=None)
    ap.add_argument("--stop-after-steps", type=int, default=None)
    args = vars(ap.parse_args())
    stop = args.pop("stop_after_steps")
    kw = {}
    for f in dataclasses.fields(BigConfig):
        v = args[f.name]
        if v is None:
            continue
        default = getattr(BigConfig(), f.name)
        if isinstance(default, bool):
            kw[f.name] = v.lower() in ("1", "true", "yes")
        elif isinstance(default, list):
            kw[f.name] = [float(x) for x in v.split(",")]
        else:
            kw[f.name] = type(default)(v)
    cfg = BigConfig(**kw)
    if "out_dir" not in kw:
        cfg.out_dir = f"runs/big/124M-{cfg.arm}-s{cfg.seed}"
    print(run(cfg, stop_after_steps=stop))


if __name__ == "__main__":
    main()
