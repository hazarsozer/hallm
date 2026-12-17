"""Tables (and figure F8) from results/zeroshot/*.adapter.fp32.json.

    uv run python scripts/read_zeroshot.py            # markdown tables to stdout
    uv run python scripts/read_zeroshot.py --plot docs/thesis/figures/f8-zeroshot.png

Metrics: HellaSwag acc_norm (lm-eval's headline; acc also printed), PIQA acc, ARC-Easy acc, LAMBADA (OpenAI) acc and
perplexity, BLiMP mean acc over its 67 paradigms. GPT-3 Small: zero-shot, GPT-3 paper (arXiv 2005.14165) Appendix H
table, its own prompt formats and splits (HellaSwag/PIQA dev, ARC-E/LAMBADA test) -> reference only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

D = Path("results/zeroshot")
TPPS = [16, 32, 64, 160, 320, 640]
COLS = [("hellaswag", "acc_norm,none", "HellaSwag"), ("piqa", "acc,none", "PIQA"),
        ("arc_easy", "acc,none", "ARC-E"), ("lambada_openai", "acc,none", "LAMBADA"),
        ("lambada_openai", "perplexity,none", "LAMBADA ppl"), ("blimp", "acc,none", "BLiMP")]
GPT3_SMALL = {"HellaSwag": 33.7, "PIQA": 64.6, "ARC-E": 43.6, "LAMBADA": 42.7, "LAMBADA ppl": 18.6}


def load(name: str) -> dict | None:
    p = D / f"{name}.adapter.fp32.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    out = {}
    for task, key, label in COLS:
        src = d["results"].get(task) or d["groups"].get(task)
        v = src[key]
        se = src.get(key.replace(",", "_stderr,"))
        out[label] = (v if "ppl" in label else 100 * v, (se if "ppl" in label else 100 * se) if se else None)
    return out


def fmt(x) -> str:
    return "—" if x is None else f"{x[0]:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot")
    a = ap.parse_args()
    labels = [c[2] for c in COLS]
    rows: dict = {"gpt2": load("gpt2")}
    for t in TPPS:
        for arm in ("A0", "A2"):
            rows[(arm, t)] = load(f"124M-{arm}-s1337__final_tpp{t}")
    print("| model | tok/param | " + " | ".join(labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for t in TPPS:
        for arm in ("A0", "A2"):
            r = rows[(arm, t)]
            if r:
                print(f"| {arm} | {t} | " + " | ".join(fmt(r[l]) for l in labels) + " |")
    if rows["gpt2"]:
        print("| GPT-2 124M (ours, same harness) | — | " + " | ".join(fmt(rows["gpt2"][l]) for l in labels) + " |")
    print("| GPT-3 Small (paper) | 2,400 | " + " | ".join(
        f"{GPT3_SMALL[l]:.1f}" if l in GPT3_SMALL else "—" for l in labels) + " |")
    print("\nA2 − A0 (points; ppl: A2/A0 − 1 in %), largest stderr of the pair in brackets:")
    print("| tok/param | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for t in TPPS:
        a0, a2 = rows[("A0", t)], rows[("A2", t)]
        if a0 and a2:
            cells = []
            for l in labels:
                if "ppl" in l:
                    cells.append(f"{100 * (a2[l][0] / a0[l][0] - 1):+.1f}%")
                else:
                    se = max(a0[l][1] or 0, a2[l][1] or 0)
                    cells.append(f"{a2[l][0] - a0[l][0]:+.2f} ({se:.2f})")
            print(f"| {t} | " + " | ".join(cells) + " |")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        acc = [l for l in labels if "ppl" not in l]
        plt.rcParams.update({"font.size": 8})
        fig, grid = plt.subplots(2, 3, figsize=(6.3, 4.4), sharex=True)
        axes = list(grid.flat[:len(acc)])
        grid.flat[-1].axis("off")
        for ax, l in zip(axes, acc):
            for arm, c in (("A0", "#1f5fa8"), ("A2", "#c8642a")):
                xs = [t for t in TPPS if rows[(arm, t)]]
                ax.plot(xs, [rows[(arm, t)][l][0] for t in xs], "o-", color=c,
                        label={"A0": "unshared (A0)", "A2": "W+Wᵀ (A2)"}[arm])
            if rows["gpt2"]:
                ax.axhline(rows["gpt2"][l][0], color="#555", ls="--", lw=1, label="GPT-2 124M")
            if l in GPT3_SMALL:
                ax.axhline(GPT3_SMALL[l], color="#999", ls=":", lw=1, label="GPT-3 Small (paper)")
            ax.set_xscale("log", base=2)
            ax.set_xticks(TPPS, [str(t) for t in TPPS])
            ax.set_title(l)
            ax.set_xlabel("tokens / parameter")
            ax.tick_params(axis="x", labelsize=7)
        axes[0].set_ylabel("accuracy (%)")
        axes[3].set_ylabel("accuracy (%)")
        h, l = axes[0].get_legend_handles_labels()
        grid.flat[-1].legend(h, l, loc="center", frameon=False)
        fig.tight_layout()
        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=200)
        print(f"\nfigure → {a.plot}")


if __name__ == "__main__":
    main()
