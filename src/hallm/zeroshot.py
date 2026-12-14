"""Zero-shot benchmarks for the 124M pair through lm-eval-harness (prereg 2026-11-19-124m-long-training §3,
"reported alongside, descriptive only").

One lm-eval `TemplateLM` adapter scores any causal model given as a function `ids (B, T) -> logits (B, T, V)`:
our GPT checkpoints (A0, A2) and Hugging Face GPT-2 go through the same code, so the reference row differs from
ours only in the weights. Only loglikelihood requests are needed (HellaSwag, PIQA, ARC-Easy, LAMBADA, BLiMP are
all scored by loglikelihood); generation and rolling loglikelihood raise."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from lm_eval.api.model import TemplateLM

from hallm.model import GPT
from hallm.model.config import ModelConfig

GPT2_EOT = 50256
TASKS = ["hellaswag", "piqa", "arc_easy", "lambada_openai", "blimp"]

LogitsFn = Callable[[torch.Tensor], torch.Tensor]


def gpt_logits_fn(model: GPT) -> LogitsFn:
    """Full-sequence logits from our GPT (its forward returns all positions only when targets are given)."""
    def fn(idx: torch.Tensor) -> torch.Tensor:
        logits, _ = model(idx, torch.zeros_like(idx))
        return logits
    return fn


def load_checkpoint(path: str | Path, device: str) -> GPT:
    """A `final_tpp*.pt` from hallm.big: {"model": state_dict, "model_cfg": asdict(ModelConfig)}."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**obj["model_cfg"]))
    state = {k.removeprefix("_orig_mod."): v for k, v in obj["model"].items()}
    model.load_state_dict(state)
    return model.to(device).eval()


class LogitsLM(TemplateLM):
    """Scores (context, continuation) token pairs with a logits function; left-truncates to `max_len`."""

    def __init__(self, logits_fn: LogitsFn, max_len: int, device: str,
                 tokens_per_batch: int = 16384, eot: int = GPT2_EOT, bf16: bool = True) -> None:
        super().__init__()
        import tiktoken
        self._enc = tiktoken.get_encoding("gpt2")
        self._fn, self._max_len, self._device = logits_fn, max_len, device
        self._budget, self._eot, self._bf16 = tokens_per_batch, eot, bf16

    @property
    def eot_token_id(self) -> int:
        return self._eot

    @property
    def tokenizer_name(self) -> str:
        return "gpt2"

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs) -> list[int]:
        return self._enc.encode_ordinary(string)

    @torch.no_grad()
    def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, **kwargs):
        items = []
        for i, (_, ctx, cont) in enumerate(requests):
            assert cont, "empty continuation"
            whole = (list(ctx) + list(cont))[-(self._max_len + 1):]
            items.append((i, whole[:-1], whole[1:], len(cont)))
        # long first: a bad batch size fails at the start, and similar lengths pad little
        order = sorted(range(len(items)), key=lambda j: -len(items[j][1]))
        out: list[tuple[float, bool] | None] = [None] * len(items)
        k = 0
        while k < len(order):
            T = len(items[order[k]][1])
            n = max(1, self._budget // T)
            batch = [items[j] for j in order[k:k + n]]
            k += len(batch)
            x = torch.full((len(batch), T), self._eot, dtype=torch.long)
            for r, (_, inp, _, _) in enumerate(batch):
                x[r, :len(inp)] = torch.tensor(inp)          # right padding: causal, so pads never leak back
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._bf16 and self._device.startswith("cuda")):
                logits = self._fn(x.to(self._device))
            for r, (idx, inp, tgt, n_cont) in enumerate(batch):
                L = len(inp)
                lg = logits[r, L - n_cont:L].float()
                lp = F.log_softmax(lg, dim=-1)
                t = torch.tensor(tgt[-n_cont:], device=lp.device)
                ll = lp.gather(1, t[:, None]).sum().item()
                greedy = bool((lg.argmax(-1) == t).all().item())
                out[idx] = (ll, greedy)
        return out

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("not needed for the pre-registered tasks")

    def generate_until(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("not needed for the pre-registered tasks")
