"""Zero-shot HellaSwag, PIQA, ARC-Easy, LAMBADA (OpenAI) and BLiMP for the 124M pair and GPT-2 124M.

    uv run python scripts/zeroshot_eval.py --model gpt2                    # reference row
    uv run python scripts/zeroshot_eval.py --model 124M-A0-s1337/final_tpp640.pt
    uv run python scripts/zeroshot_eval.py --all                           # 12 checkpoints + GPT-2, skips done
    uv run python scripts/zeroshot_eval.py --model gpt2 --backend hf --limit 200   # adapter check

Checkpoints come from the Hub repo hallm-thesis/hallm-124m. One JSON per model in results/zeroshot/
(metrics per task + lm-eval's per-task config hashes + versions)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

HUB = "hallm-thesis/hallm-124m"
OUT = Path("results/zeroshot")
TPPS = [16, 32, 64, 160, 320, 640]


def run(model: str, backend: str, limit: int | None, tasks: list[str], out: Path, device: str,
        fp32: bool = False) -> dict:
    import lm_eval
    from hallm.zeroshot import LogitsLM, gpt_logits_fn, load_checkpoint

    t0 = time.time()
    if backend == "hf":
        res = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={model},dtype={'float32' if fp32 else 'bfloat16'}",
                                      tasks=tasks, num_fewshot=0, limit=limit, device=device, batch_size=32)
    else:
        if model == "gpt2":
            from transformers import GPT2LMHeadModel
            m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(device).eval()
            fn, max_len = (lambda idx: m(idx).logits), 1024
        else:
            from huggingface_hub import hf_hub_download
            m = load_checkpoint(hf_hub_download(HUB, model), device)
            fn, max_len = gpt_logits_fn(m), m.cfg.block_size
        lm = LogitsLM(fn, max_len, device, bf16=not fp32, tokens_per_batch=4096 if fp32 else 16384)
        res = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=0, limit=limit)
    keep = {
        "model": model, "backend": backend, "fp32": fp32, "limit": limit, "seconds": round(time.time() - t0, 1),
        "results": res["results"], "groups": res.get("groups", {}), "versions": res.get("versions", {}),
        "n_samples": res.get("n-samples", {}), "lm_eval": lm_eval.__version__, "torch": torch.__version__,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(keep, indent=1, default=str) + "\n")
    return keep


def main() -> None:
    from hallm.zeroshot import TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--backend", choices=["adapter", "hf"], default="adapter")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    models = (["gpt2"] + [f"124M-{arm}-s1337/final_tpp{t}.pt" for t in TPPS for arm in ("A0", "A2")]
              if a.all else [a.model])
    for model in models:
        name = model.replace("/", "__").removesuffix(".pt")
        suffix = f".{a.backend}" + (".fp32" if a.fp32 else "") + (f".limit{a.limit}" if a.limit else "")
        out = OUT / f"{name}{suffix}.json"
        if out.exists():
            print(f"skip {out} (done)", flush=True)
            continue
        r = run(model, a.backend, a.limit, tasks, out, a.device, a.fp32)
        print(f"{model}: {r['seconds']} s → {out}", flush=True)


if __name__ == "__main__":
    main()
