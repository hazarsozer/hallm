"""E15: inference memory and speed of the 124M models (descriptive; spec 2026-12-16-e15-inference-124m-design.md).

    uv run --group eval python scripts/inference_bench_124m.py            # RTX 4070 SUPER, writes results/analysis/

Models: 124M-A0 (unshared 12 layers), 124M-A2 (W+Wᵀ 12 layers), 124M-L6-A0 (unshared 6 layers, A2's stored weights),
final checkpoints at T = 160 (the point all three have). Our GPT has no KV cache, so "decode" here is naive
autoregressive generation that re-runs the whole context each step; real serving stacks use a KV cache. Reported:
weight bytes resident on the GPU, prefill throughput (one forward over B × 1024 tokens), naive decode tokens/s
(prompt 128, 128 new tokens), each in bf16 autocast, eager and torch.compile, median of repeats."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

HUB = "hallm-thesis/hallm-124m"
MODELS = {"A0 (12 layers)": "124M-A0-s1337", "A2 W+Wᵀ (12 layers)": "124M-A2-s1337",
          "L6 (6 layers, A2's storage)": "124M-L6-A0-s1337"}
OUT = Path("results/analysis/inference-bench-124m.json")


def timed(fn, reps: int) -> float:
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


@torch.no_grad()
def bench(run: str, compiled: bool) -> dict:
    from huggingface_hub import hf_hub_download
    from hallm.zeroshot import load_checkpoint

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    m = load_checkpoint(hf_hub_download(HUB, f"{run}/final_tpp160.pt"), "cuda")
    weights_gpu = torch.cuda.memory_allocated() - base
    n_params = sum(p.numel() for p in m.parameters())
    f = torch.compile(m) if compiled else m
    out = {"params": n_params, "weight_bytes_gpu_fp32": weights_gpu}
    g = torch.Generator(device="cuda").manual_seed(0)
    for B in (1, 8):
        x = torch.randint(0, 50257, (B, 1024), device="cuda", generator=g)
        def prefill():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f(x, x)
        prefill(); prefill()                                   # warm-up / compile
        dt = timed(prefill, 10)
        out[f"prefill_b{B}_tok_s"] = B * 1024 / dt
        prompt = torch.randint(0, 50257, (B, 128), device="cuda", generator=g)
        def decode():
            ids = prompt
            for _ in range(128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = f(ids)
                ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        if not compiled:   # compiled naive decode recompiles per length; eager only
            decode()
            dt = timed(decode, 3)
            out[f"naive_decode_b{B}_tok_s"] = B * 128 / dt
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f(torch.randint(0, 50257, (8, 1024), device="cuda"), torch.randint(0, 50257, (8, 1024), device="cuda"))
    out["peak_mem_prefill_b8_bytes"] = torch.cuda.max_memory_allocated()
    del m, f
    return out


def main() -> None:
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "checkpoint": "final_tpp160", "models": {}}
    for name, run in MODELS.items():
        for compiled in (False, True):
            key = f"{name} [{'compiled' if compiled else 'eager'}]"
            res["models"][key] = r = bench(run, compiled)
            print(key, {k: (round(v / 1e6, 1) if "bytes" in k else round(v)) for k, v in r.items()}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("→", OUT)


if __name__ == "__main__":
    main()
