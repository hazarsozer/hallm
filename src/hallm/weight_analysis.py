"""E2: what the tie constrains, measured on trained weights (spec
docs/superpowers/specs/2026-12-14-e2-weight-analysis-124m-design.md). Evaluation only, descriptive.

- Singular spectra of every 2-D block weight, with the entropy effective rank (Roy & Vetterli 2007):
  erank = exp(−Σ pᵢ log pᵢ), pᵢ = σᵢ / Σσ, and the stable rank ‖W‖²_F / σ₁².
- The FFN input Jacobian J(u) = W_down · diag(GELU′(W_up u + b)) · W_up at real inputs u = LN2(x). For a
  W+Wᵀ FFN, J = Wᵀ D W is symmetric by construction (a gradient field: Wᵀ GELU(Wu) = ∇ Σᵢ G(wᵢᵀu), G′ = GELU).
  Per position we report the antisymmetric share ‖½(J − Jᵀ)‖²_F / ‖J‖²_F (as `hallm.symmetry`), the relative
  distance from the symmetric matrices ‖J − sym J‖_F / ‖J‖_F (its square root), and, for the symmetric part
  S = ½(J + Jᵀ), the fraction of negative eigenvalues and their share of Σ|λ|. Negative eigenvalues of WᵀDW
  can only come from negative GELU′ (pre-activations below ≈ −0.75), whose fraction is reported too.
Computed in float64."""

from __future__ import annotations

import torch

from hallm.symmetry import antisymmetric_share, effective_ffn_weights, gelu_grad


def effective_rank(s: torch.Tensor) -> float:
    """Entropy effective rank of a vector of singular values (zeros ignored)."""
    s = s.double()
    s = s[s > 0]
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def stable_rank(s: torch.Tensor) -> float:
    s = s.double()
    return float(s.pow(2).sum() / s.max().pow(2))


@torch.no_grad()
def spectrum(w: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(w.detach().double())
    return {"shape": list(w.shape), "erank": effective_rank(s), "stable_rank": stable_rank(s),
            "erank_frac": effective_rank(s) / min(w.shape), "sv": [float(x) for x in s.float()]}


@torch.no_grad()
def ffn_jacobians(w_up: torch.Tensor, w_down: torch.Tensor, u: torch.Tensor,
                  b_up: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(J (n, d, d), gate derivative (n, h)) for u (n, d); w_up (h, d), w_down (d, h); float64."""
    w_up, w_down, u = w_up.double(), w_down.double(), u.double()
    pre = u @ w_up.T
    if b_up is not None:
        pre = pre + b_up.double()
    g = gelu_grad(pre)
    return torch.einsum("ih,nh,hj->nij", w_down, g, w_up), g


@torch.no_grad()
def jacobian_metrics(J: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-matrix metrics for J (n, d, d); each value is an (n,) tensor."""
    share = antisymmetric_share(J)
    S = 0.5 * (J + J.transpose(1, 2))
    lam = torch.linalg.eigvalsh(S)
    neg = lam < 0
    return {"asym_share": share, "dist_from_sym": share.clamp_min(0).sqrt(),
            "neg_eig_frac": neg.double().mean(1),
            "neg_eig_mass": (lam.abs() * neg).sum(1) / lam.abs().sum(1)}


@torch.no_grad()
def ffn_layer_metrics(mlp, u: torch.Tensor, chunk: int = 32) -> dict[str, float]:
    """Means over the positions in u of `jacobian_metrics`, plus the fraction of negative GELU′."""
    w_up, w_down, b_up = effective_ffn_weights(mlp, transposed=False)
    acc: dict[str, list[torch.Tensor]] = {}
    neg_gate = []
    for i in range(0, u.shape[0], chunk):
        J, g = ffn_jacobians(w_up, w_down, u[i:i + chunk], b_up)
        for k, v in jacobian_metrics(J).items():
            acc.setdefault(k, []).append(v)
        neg_gate.append((g < 0).double().mean(1))
    out = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
    out["asym_share_max"] = float(torch.cat(acc["asym_share"]).max())
    out["neg_gelu_grad_frac"] = float(torch.cat(neg_gate).mean())
    return out


@torch.no_grad()
def ffn_inputs(model, idx: torch.Tensor) -> list[torch.Tensor]:
    """The LN2 output (the FFN's input) of every block for one forward pass over idx, flattened to (B·T, d)."""
    caught: list[torch.Tensor] = []
    hooks = [b.mlp.register_forward_pre_hook(lambda m, args: caught.append(args[0].detach().reshape(-1, args[0].shape[-1])))
             for b in model.blocks]
    was = model.training
    model.eval()
    try:
        model(idx)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    return caught


def gelu_negative_threshold() -> float:
    """Where GELU′ crosses zero (≈ −0.7518); below it a neuron contributes a negative eigen-direction."""
    lo, hi = -2.0, 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(gelu_grad(torch.tensor(mid, dtype=torch.float64))) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


__all__ = ["effective_rank", "stable_rank", "spectrum", "ffn_jacobians", "jacobian_metrics",
           "ffn_layer_metrics", "ffn_inputs", "gelu_negative_threshold"]
