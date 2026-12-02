"""Post-training RTN fake-quantization of the L16 FineWeb models.

Spec: docs/superpowers/specs/2026-12-02-rtn-quantization-design.md (pre-registered, PR #25).
Simulated only: each quantized tensor is rounded to b-bit integers with one fp16 scale per group of
128 weights along its stored last dimension, then dequantized back to fp32 in place. Separate from the
training path; no model, sharing, eval or data code is changed.

For a W+Wᵀ (A2) model the shared tensor is ONE ``nn.Parameter``, so quantizing it in place means both
the W and the Wᵀ role see the same dequantized values, and the stored-bytes count is honest.
"""

from __future__ import annotations

import torch
import torch.nn as nn

CONDITIONS = ("fp32", "bf16", "int8", "int4")
EFFECTIVE_BITS = {"fp32": 32.0, "bf16": 16.0, "int8": 8.125, "int4": 4.125}  # int: +fp16 scale / 128
GROUP = 128
_INT_BITS = {"int8": 8, "int4": 4}


def rtn_fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """Symmetric round-to-nearest, per group of ``group`` along the last dim (spec §5).

    s = fp16(max|w| / qmax) used as fp32; q = clamp(round(w / s), ±qmax); ŵ = q·s; s == 0 → ŵ = 0.
    """
    if w.shape[-1] % group != 0:
        raise ValueError(f"last dim {w.shape[-1]} is not a multiple of group size {group}")
    qmax = 2 ** (bits - 1) - 1
    g = w.detach().float().reshape(-1, group)
    s = (g.abs().amax(dim=1, keepdim=True) / qmax).half().float()
    safe = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round(g / safe), -qmax, qmax)
    out = torch.where(s == 0, torch.zeros_like(g), q * s)
    return out.reshape(w.shape).to(w.dtype)


def quantized_param_names(model: nn.Module) -> list[str]:
    """Every 2-D parameter inside the transformer blocks (spec §4). The tied head is reported by
    ``named_parameters`` once, as ``tok_emb.weight``, so it is excluded with the embeddings."""
    return [n for n, p in model.named_parameters() if n.startswith("blocks.") and p.dim() == 2]


@torch.no_grad()
def apply_condition(model: nn.Module, condition: str) -> None:
    """Put the quantized tensors of ``model`` into ``condition`` in place (spec §5 conditions)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    if condition == "fp32":
        return
    names = set(quantized_param_names(model))
    for n, p in model.named_parameters():
        if n not in names:
            continue
        if condition == "bf16":
            p.copy_(p.bfloat16().float())
        else:
            p.copy_(rtn_fake_quant(p, _INT_BITS[condition]))


def linear_weight_count(model: nn.Module) -> int:
    params = dict(model.named_parameters())
    return sum(params[n].numel() for n in quantized_param_names(model))


def stored_bytes(n_weights: int, condition: str) -> int:
    """Bytes to store ``n_weights`` quantized weights, scales included (spec §4)."""
    return int(n_weights * EFFECTIVE_BITS[condition] / 8)
