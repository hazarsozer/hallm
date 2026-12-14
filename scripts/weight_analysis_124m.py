"""E2: look inside the 124M weights (spec docs/superpowers/specs/2026-12-14-e2-weight-analysis-124m-design.md).

    uv run --group eval python scripts/weight_analysis_124m.py             # GPU; skips models already done
    uv run --group eval python scripts/weight_analysis_124m.py --read      # summary tables
    uv run --group eval python scripts/weight_analysis_124m.py --dry-run --out <scratch>   # CPU, tiny inputs

Models: 124M A0/A2 at T = 640 and T = 16 (final_tpp*.pt, hf.co/hallm-thesis/hallm-124m), and both arms at random
initialisation (same config, torch seed 0). Inputs: the first --windows windows of Exp 14's test_1024 split, of
which --n-positions positions (seed 0) are used for every layer and every model. One JSON, written after each
model, in results/analysis/weight-analysis-124m.json."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from hallm.quant import quantized_param_names
from hallm.weight_analysis import ffn_inputs, ffn_layer_metrics, spectrum

HUB = "hallm-thesis/hallm-124m"
TEST = Path(os.environ.get("HALLM_TEST_BIN", "/home/hazarsozer/Dev/hallm/data/fineweb/test.bin"))
OUT = Path("results/analysis/weight-analysis-124m.json")
MODELS = [("A0", 640), ("A2", 640), ("A0", 16), ("A2", 16), ("A0", "init"), ("A2", "init")]
SYM_TOL = 1e-20          # A2's antisymmetric share must be 0 to float64 precision (spec §3 check)


def label(arm: str, t) -> str:
    return f"124M-{arm}-s1337-" + ("init" if t == "init" else f"tpp{t}")


def load(arm: str, t, device: str):
    from huggingface_hub import hf_hub_download
    from hallm.model import GPT
    from hallm.model.config import ModelConfig
    from hallm.zeroshot import load_checkpoint
    if t != "init":
        return load_checkpoint(hf_hub_download(HUB, f"124M-{arm}-s1337/final_tpp{t}.pt"), device)
    obj = torch.load(hf_hub_download(HUB, f"124M-{arm}-s1337/final_tpp640.pt"), map_location="cpu", weights_only=True)
    torch.manual_seed(0)
    return GPT(ModelConfig(**obj["model_cfg"])).to(device).eval()


def test_windows(n: int, block: int = 1024) -> torch.Tensor:
    tokens = np.memmap(TEST, dtype=np.uint16, mode="r")
    span = block + 1
    return torch.from_numpy(np.stack([np.asarray(tokens[j * span:j * span + block], dtype=np.int64) for j in range(n)]))


@torch.no_grad()
def analyse(model, idx: torch.Tensor, n_positions: int, arm: str) -> dict:
    params = dict(model.named_parameters())
    spectra = {n: spectrum(params[n]) for n in quantized_param_names(model)}
    inputs = ffn_inputs(model, idx)
    pick = torch.randperm(inputs[0].shape[0], generator=torch.Generator().manual_seed(0))[:n_positions]
    layers = [ffn_layer_metrics(b.mlp, u[pick.to(u.device)]) for b, u in zip(model.blocks, inputs)]
    if arm == "A2":
        worst = max(l["asym_share_max"] for l in layers)
        if worst > SYM_TOL:
            raise SystemExit(f"A2 FFN Jacobian not symmetric: max antisymmetric share {worst:.3e} > {SYM_TOL}")
    return {"spectra": spectra, "ffn": layers}


def summary(rows: dict) -> str:
    L = ["| model | FFN asym share (mean over layers) | dist from sym | neg eig frac (sym part) | neg eig mass | "
         "neg GELU' frac | erank/dim W_up (A2: W) | erank/dim W_down | erank/dim W_Q | erank/dim W_K (A2: W_kv) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        f = r["ffn"]
        mean = lambda k: np.mean([l[k] for l in f])
        sp = r["spectra"]
        def er(*suffixes):
            v = [s["erank_frac"] for n, s in sp.items() if n.endswith(suffixes)]
            return f"{np.mean(v):.3f}" if v else "—"
        a2 = any(n.endswith("mlp.w") for n in sp)
        L.append(f"| {name} | {mean('asym_share'):.3g} | {mean('dist_from_sym'):.3g} | {mean('neg_eig_frac'):.3f} | "
                 f"{mean('neg_eig_mass'):.3f} | {mean('neg_gelu_grad_frac'):.3f} | "
                 f"{er('mlp.w') if a2 else er('mlp.fc.weight')} | {er('mlp.w') if a2 else er('mlp.proj.weight')} | "
                 f"{er('attn.w_q') if a2 else er('attn.q.weight')} | {er('attn.w_kv') if a2 else er('attn.k.weight')} |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--n-positions", type=int, default=256)
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--check", action="store_true", help="exit 0 iff every model is done")
    ap.add_argument("--dry-run", action="store_true", help="CPU; use with small --windows/--n-positions and a scratch --out")
    a = ap.parse_args()
    rows = json.loads(a.out.read_text())["models"] if a.out.exists() else {}
    if a.check:
        raise SystemExit(0 if all(label(*m) in rows for m in MODELS) else 1)
    if a.read:
        print(summary(rows))
        return
    if a.dry_run and a.out == OUT:
        raise SystemExit("--dry-run needs a scratch --out")
    device = "cpu" if a.dry_run else "cuda"
    idx = test_windows(a.windows).to(device)
    for arm, t in MODELS:
        name = label(arm, t)
        if name in rows:
            continue
        m = load(arm, t, device)
        rows[name] = analyse(m, idx, a.n_positions, arm)
        del m
        meta = {"test_bin": str(TEST), "windows": a.windows, "n_positions": a.n_positions, "position_seed": 0,
                "init_seed": 0, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_name(a.out.name + ".tmp")
        tmp.write_text(json.dumps({"meta": meta, "models": rows}) + "\n")
        os.replace(tmp, a.out)
        f = rows[name]["ffn"]
        print(f"{name}: asym share {np.mean([l['asym_share'] for l in f]):.3g}, "
              f"neg eig frac {np.mean([l['neg_eig_frac'] for l in f]):.3f}", flush=True)
    print(summary(rows))


if __name__ == "__main__":
    main()
