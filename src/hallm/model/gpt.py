"""Decoder-only GPT assembled from the sharing-aware sublayers.

The model is deliberately nanoGPT-class and minimal (ROADMAP.md §4): token + learned-position
embeddings, L pre-LN transformer blocks, a final LayerNorm, and a weight-tied LM head. The only thing
that varies across the four arms is which weights are shared — all handled inside `sharing.py` and the
`build_blocks` cross-layer helper, so this file is identical for every arm (NFR-6).

Residual-projection init: by default every weight starts at N(0, 0.02²), the GPT-2 1/sqrt(2L) scaling
of the output projections is not applied. `ModelConfig.residual_scale_init` turns it on for the unshared
arm (E7, spec 2026-12-16): the attention and FFN output projections are multiplied by 1/sqrt(2L) after
the plain init, so the RNG stream, and with it every other weight, is the same as without the flag.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hallm.model.config import ModelConfig
from hallm.model.sharing import CausalSelfAttention, MLP, build_blocks


class Block(nn.Module):
    """Pre-LN transformer block: x + attn(LN(x)); x + mlp(LN(x)).

    Transposed loop (spec 2026-09-15): on a transposed pass the sublayers use their weights
    transposed and each update is multiplied by +1 ("transpose"), −1 ("negate") or a learned
    per-sublayer α initialised to 1 ("scaled"). LayerNorm gains are shared by both passes."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)
        self.pass2 = cfg.loop_pass2
        if cfg.loop_pass2 == "scaled":
            self.alpha_attn = nn.Parameter(torch.ones(()))
            self.alpha_mlp = nn.Parameter(torch.ones(()))

    def _pass2_scales(self) -> tuple[float | torch.Tensor, float | torch.Tensor]:
        if self.pass2 == "negate":
            return -1.0, -1.0
        if self.pass2 == "scaled":
            return self.alpha_attn, self.alpha_mlp
        return 1.0, 1.0

    def forward(self, x: torch.Tensor, transposed: bool = False) -> torch.Tensor:
        if not transposed:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x
        s_attn, s_mlp = self._pass2_scales()
        x = x + s_attn * self.attn(self.ln1(x), transposed=True)
        x = x + s_mlp * self.mlp(self.ln2(x), transposed=True)
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = build_blocks(cfg, Block)   # 1 block (cross-layer) or L blocks
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight   # weight tying (counted once)

        self.apply(self._init_weights)
        if cfg.residual_scale_init:
            self._scale_residual_projections()

    @torch.no_grad()
    def _scale_residual_projections(self) -> None:
        """GPT-2's residual init: std 0.02 → 0.02/sqrt(2·n_layer) on the two matrices that write to the
        residual stream (attn.proj, mlp.proj). A multiply after the plain init, not a second draw, so no
        random numbers are consumed and every other tensor is bit-identical to the unflagged model."""
        scale = 1.0 / math.sqrt(2 * self.cfg.n_layer)
        for block in self.blocks:
            block.attn.proj.weight.mul_(scale)
            block.mlp.proj.weight.mul_(scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        n_unique = len(self.blocks)
        for i in range(self.cfg.n_layer):
            block = self.blocks[i % n_unique]   # cross-layer: n_unique==1 ⇒ block 0 reused L times
            if self.cfg.loop_pass2 is not None and (i // n_unique) % 2 == 1:
                x = block(x, transposed=True)   # transposed loop: odd passes use Wᵀ (spec 2026-09-15)
            else:
                x = block(x)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
            return logits, loss
        logits = self.head(x[:, [-1], :])   # only the last position is needed at inference
        return logits, None

    def loop_scales(self) -> dict[str, float]:
        """Learned pass-2 multipliers of the transposed loop's `a` variant; empty for every other arm."""
        if self.cfg.loop_pass2 != "scaled":
            return {}
        out: dict[str, float] = {}
        for j, block in enumerate(self.blocks):
            out[f"alpha_attn_{j}"] = round(block.alpha_attn.item(), 6)
            out[f"alpha_mlp_{j}"] = round(block.alpha_mlp.item(), 6)
        return out

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Total unique parameters (tied/shared tensors counted once via the id memo in parameters())."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
        return total
