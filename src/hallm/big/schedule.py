"""Warmup–stable–decay (WSD) learning rate and the decay-branch plan.

The main run warms up and then holds the peak lr. A measuring point at T tokens/param is a *branch*:
the stable-phase checkpoint at step `branch_step` is copied and cooled down for `decay_steps`, ending
exactly at T tokens/param, so every point is a fully decayed model of that length (cf. Hägele et al.
2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations": a 1-sqrt cooldown of
~20% of the run matches cosine). The main run never decays, so it can be extended at any time.
"""

from __future__ import annotations

import math


def wsd_lr(step: int, *, warmup: int, stable_end: int | None, decay_steps: int,
           lr: float, min_lr: float) -> float:
    """lr at `step`: linear warmup over `warmup` steps, constant until `stable_end`, then a 1-sqrt
    cooldown to `min_lr` over `decay_steps`. `stable_end=None` means no cooldown (the main run)."""
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if stable_end is None or step < stable_end:
        return lr
    t = min(1.0, (step - stable_end) / max(1, decay_steps))
    return min_lr + (lr - min_lr) * (1.0 - math.sqrt(t))


def branch_plan(tpp_points: list[float], *, n_params: int, tokens_per_step: int,
                cooldown_frac: float) -> list[dict]:
    """For each tokens-per-parameter point: the step where the branch leaves the main run, its
    cooldown length and its end step (= the point itself)."""
    if list(tpp_points) != sorted(tpp_points):
        raise ValueError("tpp points must be ascending")
    plan = []
    for tpp in tpp_points:
        end = round(tpp * n_params / tokens_per_step)
        decay = round(end * cooldown_frac)
        plan.append({"tpp": tpp, "branch_step": end - decay, "decay_steps": decay, "end_step": end})
    return plan
