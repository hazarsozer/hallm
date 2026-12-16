"""Generate the Tier-1 ladder configs (wiki/roadmap/06-scaling-campaign.md §4).

18 configs = 3 rungs (L4/L8/L16) × 2 arms (A0/A2) × 3 seeds; the 4 pairs already trained in
Experiment 1 / the iso 2×2 (seed 1337 at L8 and L16) are generated for the record but excluded
from queue.txt. Protocol constants are the Experiment-1 recipe verbatim — never edit them here.

Usage: uv run python scripts/gen_ladder_configs.py [--out configs/ladder]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

RUNGS = {"L4": "s30h", "L8": "s30", "L16": "s30x2"}  # order = drain order (cheapest evidence first)
ARMS = ["A0", "A2"]
SEEDS = [1337, 1338, 1339]
EXISTING = {"L8-A0-s1337", "L8-A2-s1337", "L16-A0-s1337", "L16-A2-s1337"}  # runs/{A0,A2}.pt, runs_iso/

TRAIN = dict(
    lr=6.0e-4, min_lr=6.0e-5, warmup_steps=200, max_steps=50_000, weight_decay=0.1,
    grad_clip=1.0, batch_size=12, grad_accum=2, dtype="bfloat16", deterministic=True,
    eval_interval=1000, checkpoint_interval=1000,
)


def generate(out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue: list[str] = []
    for rung, shape in RUNGS.items():
        for seed in SEEDS:
            for arm in ARMS:
                name = f"{rung}-{arm}-s{seed}"
                spec = {
                    "shape": shape,
                    "arm": arm,
                    "train": {**TRAIN, "seed": seed, "out_dir": f"runs/ladder/{name}"},
                }
                (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
                if name not in EXISTING:
                    queue.append(str(out / f"{name}.yaml"))
    (out / "queue.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue



# --- P1 mechanism decomposition (program spec P1) -------------------------------------------
# Which sublayer's sharing causes the ~14% tax? The FFN path has a genuine nonlinearity between
# W and W-transpose (strong column-space argument); the attention path has K and V both linear in
# the same x (weak path, risk R1). These ARMS entries are implemented and unit-tested but have
# never been run. Run-ID arm tags carry no hyphen, per the artifact-layout run-ID grammar.
P1_ARMS = {"A2ffn": "A2-ffn", "A2attn": "A2-attn"}
# Seed 1339 included so P1 matches the seed coverage of the main ladder. NOTE: its tax
# needs L8-A0-s1339 as the baseline, which is assigned to Alper on issue #1 — the s1339
# ablations are therefore queued LAST, so seeds 1337/1338 (whose baselines we already
# hold) produce a complete, self-contained decomposition first.
P1_SEEDS = [1337, 1338, 1339]


def generate_ablations(out_dir: str | Path, rung: str = "L8", seeds: list[int] | None = None,
                       queue_name: str | None = None) -> list[str]:
    """Generate the mechanism-decomposition configs at one rung; queue entries in drain order.

    Protocol constants come from TRAIN verbatim, because an ablation is only meaningful against
    the already-completed A0 baseline at the same rung and seed — any recipe drift invalidates it.

    Seed-major ordering: both arms of a seed land together, so a complete decomposition exists as
    early as possible rather than only after every run finishes.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shape = RUNGS[rung]
    seeds = seeds if seeds is not None else list(P1_SEEDS)
    queue: list[str] = []
    for seed in seeds:
        for tag, arm in P1_ARMS.items():
            name = f"{rung}-{tag}-s{seed}"
            spec = {
                "shape": shape,
                "arm": arm,
                "train": {**TRAIN, "seed": seed, "out_dir": f"runs/ladder/{name}"},
            }
            (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
            queue.append(str(out / f"{name}.yaml"))
    qn = queue_name or f"queue-ablations-{rung.lower()}.txt"
    (out / qn).write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue


def generate_p1(out_dir: str | Path) -> list[str]:
    """The original P1 cohort: mechanism decomposition at L8, three seeds."""
    return generate_ablations(out_dir, rung="L8", seeds=list(P1_SEEDS), queue_name="queue-p1.txt")


# --- Fixed-storage pilot (spec 2026-09-14 §4.1) --------------------------------------------
# Every run here is compared against an EXISTING run at the same stored size (and, for the looped
# arms, the same compute), so the recipe is TRAIN verbatim. Seed-major: each comparison gets a
# complete seed-1337 point before any second seed starts.
PILOT = [  # (rung, shape, run-ID arm tag, seeds)
    ("L8", "s30", "A1u4", [1337, 1338, 1339]),     # vs L8-A2 (matched) and L4-A0 (iso-storage)
    ("L16", "s30x2", "A1u8", [1337, 1338, 1339]),  # vs L16-A2 (matched) and L8-A0 (iso-storage)
    ("L9", "s30l9", "A2attn", [1337]),             # vs L8-A0 (iso-storage, −6%)
    # vs L8-A0 (iso-storage, +4%). Seeds 1338/1339 added 2026-09-15: seed 1337 landed within 1% of
    # L8-A0 (+0.05%), the §4.1 trigger for extra A2attn seeds.
    ("L10", "s30l10", "A2attn", [1337, 1338, 1339]),
]
ARM_FOR_TAG = {"A2attn": "A2-attn"}  # run-ID tags carry no hyphen; ARMS keys do


def generate_pilot(out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue: list[str] = []
    for seed in (1337, 1338, 1339):
        for rung, shape, tag, seeds in PILOT:
            if seed not in seeds:
                continue
            name = f"{rung}-{tag}-s{seed}"
            spec = {"shape": shape, "arm": ARM_FOR_TAG.get(tag, tag),
                    "train": {**TRAIN, "seed": seed, "out_dir": f"runs/ladder/{name}"}}
            (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
            queue.append(str(out / f"{name}.yaml"))
    (out / "queue-pilot.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue


# --- FineWeb-Edu bridge (spec 2026-09-14 §4.3) ---------------------------------------------
# Experiment 2's iso-storage pair re-trained on FineWeb-Edu with the WikiText recipe verbatim, so
# the WikiText numbers connect to the 124M rung's corpus. The `-fw` segment keeps these IDs out of
# the WikiText ladder tables (README run-ID grammar). Drain with `--data data/fineweb`.
BRIDGE = [("L8", "s30", "A0"), ("L16", "s30x2", "A2")]


def generate_bridge(out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue: list[str] = []
    for rung, shape, arm in BRIDGE:
        name = f"{rung}-{arm}-s1337-fw"
        spec = {"shape": shape, "arm": arm,
                "train": {**TRAIN, "dataset": "fineweb-edu", "seed": 1337, "out_dir": f"runs/ladder/{name}"}}
        (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        queue.append(str(out / f"{name}.yaml"))
    (out / "queue-bridge.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue


# --- Transposed loop (spec 2026-09-15 §2, exploratory) ----------------------------------------
# Three pass-2 variants of the plain loop L8-A1u4 at identical storage and FLOPs, the pilot recipe
# verbatim. Seed 1337 only: follow-up seeds are added by a later commit if spec §3's rule fires.
TRANSPOSED = [("L8", "s30", "A1u4t"), ("L8", "s30", "A1u4n"), ("L8", "s30", "A1u4a")]


def generate_transposed(out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue: list[str] = []
    for rung, shape, arm in TRANSPOSED:
        name = f"{rung}-{arm}-s1337"
        spec = {"shape": shape, "arm": arm,
                "train": {**TRAIN, "seed": 1337, "out_dir": f"runs/ladder/{name}"}}
        (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        queue.append(str(out / f"{name}.yaml"))
    (out / "queue-transposed.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue


# --- Data reuse (spec 2026-11-07, HANDOVER D5) ------------------------------------------------
# The L4 A0/A2 pair at 1x, 2x and 4x the standard step budget, so WikiText-103 is seen ~5, ~10 and
# ~20 times. Everything else is TRAIN verbatim; the cosine schedule stretches with max_steps. All
# runs train on UHeM, so the 1x point is re-run there under its own ID (`-uhem`) instead of pairing
# cluster runs with the existing local ones. One a100x4q node per seed; each GPU drains one queue:
# g0/g1 the 4x runs, g2/g3 the 1x then the 2x run, so every node finishes a complete seed.
REUSE_RUNG, REUSE_SHAPE = "L4", "s30h"
REUSE_BUDGETS = {"uhem": 1, "tok2x": 2, "tok4x": 4}  # run-ID segment -> step multiple
REUSE_SLOTS = [["tok4x"], ["tok4x"], ["uhem", "tok2x"], ["uhem", "tok2x"]]  # per GPU, A0 on g0/g2
REUSE_SLOT_ARMS = ["A0", "A2", "A0", "A2"]


def generate_reuse(out_dir: str | Path) -> list[str]:
    """Write the 18 data-reuse configs and one queue per (seed, GPU); return all queue paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queues: list[str] = []
    for seed in SEEDS:
        for gpu, (segments, arm) in enumerate(zip(REUSE_SLOTS, REUSE_SLOT_ARMS)):
            entries = []
            for segment in segments:
                name = f"{REUSE_RUNG}-{arm}-s{seed}-{segment}"
                train = {**TRAIN, "max_steps": TRAIN["max_steps"] * REUSE_BUDGETS[segment],
                         "seed": seed, "out_dir": f"runs/ladder/{name}"}
                spec = {"shape": REUSE_SHAPE, "arm": arm, "train": train}
                (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
                entries.append((out / f"{name}.yaml").as_posix())  # queues are drained on Linux
            queue = out / f"queue-reuse-s{seed}-g{gpu}.txt"
            queue.write_text("\n".join(entries) + "\n", encoding="utf-8")
            queues.append(str(queue))
    return queues


# --- L16 FineWeb-Edu budget grid (spec 2026-11-19, issue #20) ----------------------------------
# The L16 A0/A2 pair at 1x, 2x and 4x the step budget on FineWeb-Edu, where 4x is about one pass, so
# training gets longer without repeating data. TRAIN verbatim plus `dataset`; same node layout as
# the reuse grid. Drain with `--data data/fineweb`.
L16FW_RUNG, L16FW_SHAPE = "L16", "s30x2"
L16FW_SLOTS = [[4], [4], [1, 2], [1, 2]]  # step multiples per GPU, A0 on g0/g2
L16FW_SLOT_ARMS = ["A0", "A2", "A0", "A2"]


def generate_l16fw(out_dir: str | Path) -> list[str]:
    """Write the 18 L16 FineWeb-Edu budget configs and one queue per (seed, GPU); return all queue paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queues: list[str] = []
    for seed in SEEDS:
        for gpu, (budgets, arm) in enumerate(zip(L16FW_SLOTS, L16FW_SLOT_ARMS)):
            entries = []
            for budget in budgets:
                name = f"{L16FW_RUNG}-{arm}-s{seed}-fw{budget}x"
                train = {**TRAIN, "max_steps": TRAIN["max_steps"] * budget, "dataset": "fineweb-edu",
                         "seed": seed, "out_dir": f"runs/ladder/{name}"}
                spec = {"shape": L16FW_SHAPE, "arm": arm, "train": train}
                (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
                entries.append((out / f"{name}.yaml").as_posix())  # queues are drained on Linux
            queue = out / f"queue-l16fw-s{seed}-g{gpu}.txt"
            queue.write_text("\n".join(entries) + "\n", encoding="utf-8")
            queues.append(str(queue))
    return queues


# --- Learning-rate probes (P5 / T-002, T-005; E4 of docs/thesis/review/EXPERIMENTS.md) ------------------
# A probe is a ladder run at its rung's shape with lr and min_lr both scaled by one factor; everything else is
# TRAIN verbatim. The ½× and 2× probes of 2026-08-31 were written by hand (commit b26763d); this generator
# reproduces them byte for byte (tests/test_ladder_configs.py) and adds A2's 4× probe at L8 (spec
# docs/superpowers/specs/2026-12-14-e4-a2-lr4x-l8-design.md). The 4-part run ids stay invisible to
# parse_run_id, as before, so probes never enter the ladder tables.
LR_SEGMENTS = {"lrhalf": 0.5, "lr2x": 2.0, "lr4x": 4.0}
LR_PROBES = [  # (rung, shape, run-ID arm tag, segments); the A2 4× probe is E4
    ("L8", "s30", "A0", ["lr2x", "lrhalf"]),
    ("L8", "s30", "A2", ["lr2x", "lrhalf", "lr4x"]),
    ("L7", "s30l7", "A0", ["lr2x"]),
    ("L8", "s30", "A2attn", ["lr2x"]),
]
LR_QUEUES = {  # queue file -> its entries, in drain order
    "queue-t002-lr.txt": ["L8-A0-s1337-lr2x", "L8-A2-s1337-lr2x", "L8-A0-s1337-lrhalf", "L8-A2-s1337-lrhalf"],
    "queue-t005-a2attn-lr.txt": ["L8-A2attn-s1337-lr2x", "L7-A0-s1337-lr2x"],
    "queue-e4-lr4x.txt": ["L8-A2-s1337-lr4x"],
}


def generate_lr_probes(out_dir: str | Path, seed: int = 1337) -> list[str]:
    """Write every LR-probe config and its queues; return the E4 queue's entries."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rung, shape, tag, segments in LR_PROBES:
        for segment in segments:
            name = f"{rung}-{tag}-s{seed}-{segment}"
            k = LR_SEGMENTS[segment]
            train = {**TRAIN, "lr": TRAIN["lr"] * k, "min_lr": TRAIN["min_lr"] * k,
                     "seed": seed, "out_dir": f"runs/ladder/{name}"}
            spec = {"shape": shape, "arm": ARM_FOR_TAG.get(tag, tag), "train": train}
            (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    for qname, names in LR_QUEUES.items():
        (out / qname).write_text("\n".join((out / f"{n}.yaml").as_posix() for n in names) + "\n", encoding="utf-8")
    return [(out / f"{n}.yaml").as_posix() for n in LR_QUEUES["queue-e4-lr4x.txt"]]


# --- ViT follow-up seeds (spec 2026-09-18-vit-pass-matched-design.md §6 trigger) ---------------------------
# The ImageNet-1k arms of 2026-09-18 were written by hand (commit 12f5996); this generator reproduces the
# seed-1337 files byte for byte and writes the fired §6 follow-up: V8-A2 and V4-A0 at seeds 1338/1339, plus
# V8-A1u4 at the same two seeds "so the three-way comparison stays paired". Recipe unchanged.
VIT_TRAIN = dict(
    lr=6.0e-4, min_lr=6.0e-5, warmup_steps=200, max_steps=50_000, weight_decay=0.1, grad_clip=1.0,
    batch_size=256, grad_accum=1, crop_size=112, label_smoothing=0.1, dtype="bfloat16", deterministic=True,
    eval_interval=1000, checkpoint_interval=1000,
)
VIT_IN1K_ARMS = [("V4", "v4-in1k", "A0"), ("V8", "v8-in1k", "A0"), ("V8", "v8-in1k", "A2"),
                 ("V8", "v8-in1k", "A1u4"), ("V8", "v8-in1k", "A1u4t")]
VIT_FOLLOWUP = [("V8", "A2"), ("V4", "A0"), ("V8", "A1u4")]   # spec §6: the trigger pair, then V8-A1u4
VIT_FOLLOWUP_SEEDS = [1338, 1339]


def _vit_in1k_spec(depth: str, vshape: str, arm: str, seed: int) -> tuple[str, dict]:
    name = f"{depth}-{arm}-s{seed}-in1k"
    return name, {"vshape": vshape, "arm": arm,
                  "train": {**VIT_TRAIN, "seed": seed, "out_dir": f"runs/vision/{name}",
                            "dataset": "imagenet-1k", "eval_subsample": 10}}


def generate_vit_seeds(out_dir: str | Path, include_1337: bool = False) -> list[str]:
    """Write the six follow-up configs (seed-major: both seeds' trigger pair first) and
    queue-vision-in1k-seeds.txt; with include_1337 also the five seed-1337 arms (for the byte-identity test)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shapes = {(d, a): v for d, v, a in VIT_IN1K_ARMS}
    if include_1337:
        for depth, vshape, arm in VIT_IN1K_ARMS:
            name, spec = _vit_in1k_spec(depth, vshape, arm, 1337)
            (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    queue: list[str] = []
    for seed in VIT_FOLLOWUP_SEEDS:
        for depth, arm in VIT_FOLLOWUP:
            name, spec = _vit_in1k_spec(depth, shapes[(depth, arm)], arm, seed)
            (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
            queue.append((out / f"{name}.yaml").as_posix())
    (out / "queue-vision-in1k-seeds.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue


# --- E7: GPT-2 residual init on the deep unshared baseline (docs/thesis/review/EXPERIMENTS.md E7) --------------
# Spec docs/superpowers/specs/2026-12-16-e7-residual-scaling-l16-design.md. L16-A0-s1337 with the attention and FFN
# output projections initialised at std 0.02/sqrt(2L), via `model_overrides`; shape, arm and TRAIN verbatim.
# The 4-part id keeps the run out of the ladder tables, as the LR probes.
E7_RUNS = [("L16", "s30x2", "A0", 1337)]


def generate_e7(out_dir: str | Path) -> list[str]:
    """Write E7's config and queue-e7-rs.txt; return the queue's entries."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue: list[str] = []
    for rung, shape, arm, seed in E7_RUNS:
        name = f"{rung}-{arm}-s{seed}-rs"
        spec = {"shape": shape, "arm": arm, "model_overrides": {"residual_scale_init": True},
                "train": {**TRAIN, "seed": seed, "out_dir": f"runs/ladder/{name}"}}
        (out / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        queue.append((out / f"{name}.yaml").as_posix())
    (out / "queue-e7-rs.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    return queue


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="configs/runs")
    ap.add_argument("--p1", action="store_true",
                    help="generate the P1 mechanism-decomposition configs + queue-p1.txt instead")
    ap.add_argument("--pilot", action="store_true", help="generate the fixed-storage pilot configs + queue-pilot.txt")
    ap.add_argument("--bridge", action="store_true", help="generate the FineWeb-Edu bridge configs + queue-bridge.txt")
    ap.add_argument("--transposed", action="store_true",
                    help="generate the transposed-loop configs + queue-transposed.txt")
    ap.add_argument("--reuse", action="store_true",
                    help="generate the data-reuse configs + queue-reuse-s<seed>-g<gpu>.txt")
    ap.add_argument("--l16fw", action="store_true",
                    help="generate the L16 FineWeb-Edu budget configs + queue-l16fw-s<seed>-g<gpu>.txt")
    ap.add_argument("--lr-probes", action="store_true",
                    help="generate the LR-probe configs (½×, 2×, and E4's A2 4×) + their queues")
    ap.add_argument("--vit-seeds", action="store_true",
                    help="generate the ViT ImageNet-1k follow-up seeds + queue-vision-in1k-seeds.txt")
    ap.add_argument("--e7", action="store_true",
                    help="generate E7's residual-init L16-A0 config + queue-e7-rs.txt")
    args = ap.parse_args()
    if args.e7:
        queue = generate_e7(args.out)
        print(f"wrote {len(queue)} E7 config to {args.out}/, queue-e7-rs.txt lists it")
        return
    if args.lr_probes:
        queue = generate_lr_probes(args.out)
        print(f"wrote the LR-probe configs to {args.out}/; queue-e4-lr4x.txt lists {len(queue)} run")
        return
    if args.vit_seeds:
        queue = generate_vit_seeds(args.out)
        print(f"wrote {len(queue)} ViT follow-up configs to {args.out}/, queue-vision-in1k-seeds.txt lists them")
        return
    if args.l16fw:
        queues = generate_l16fw(args.out)
        print(f"wrote 18 L16 FineWeb-Edu configs to {args.out}/ and {len(queues)} per-GPU queues")
        return
    if args.reuse:
        queues = generate_reuse(args.out)
        print(f"wrote 18 data-reuse configs to {args.out}/ and {len(queues)} per-GPU queues")
        return
    if args.transposed:
        queue = generate_transposed(args.out)
        print(f"wrote {len(queue)} transposed-loop configs to {args.out}/, queue-transposed.txt lists them")
        return
    if args.bridge:
        queue = generate_bridge(args.out)
        print(f"wrote {len(queue)} bridge configs to {args.out}/, queue-bridge.txt lists them in drain order")
        return
    if args.pilot:
        queue = generate_pilot(args.out)
        print(f"wrote {len(queue)} pilot configs to {args.out}/, queue-pilot.txt lists them in drain order")
        return
    if args.p1:
        queue = generate_p1(args.out)
        print(f"wrote {len(queue)} P1 configs to {args.out}/, queue-p1.txt lists them in drain order")
        return
    queue = generate(args.out)
    print(f"wrote 18 configs to {args.out}/, queue.txt has {len(queue)} pending runs")


if __name__ == "__main__":
    main()
