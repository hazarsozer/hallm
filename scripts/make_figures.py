"""Regenerate the report's results figures (F2-F7, F9) from the repo's result files.

    uv run --group eval python scripts/make_figures.py            # all figures + check table
    uv run --group eval python scripts/make_figures.py f2 f9      # a subset

Writes docs/thesis/figures/<name>.png at 200 dpi (F8 is scripts/read_zeroshot.py's and is not touched), plus
docs/thesis/figures/f6-cost-vs-training-length.txt (the tokens-per-parameter definition and values used in F6).

Data sources, all read here, nothing typed in by hand:
  F2  results/runs/L{4,8,16}-A{0,2}-s133?.json            val_ppl (the campaign metric; RESULTS.md Exp 3 is validation)
  F3  results/runs/L{4,8}-A{0,2,2attn,2ffn}-s133?.json     val_ppl (Exp 4)
  F4  results/runs/L*-*.json (val_ppl, Exp 6), results/runs/V*-in1k.json (top1, Exp 9)
  F5  results/synth/synth-p_hop-p{2,4,8}-*.json (20k-step grid, Exp 10)
  F6  results/runs/L4-*-{uhem,tok2x,tok4x}.json and L16-*-fw{1,2,4}x.json (test_ppl, Exp 11/12),
      Hub hallm-thesis/hallm-124m <arm>/result_tpp<T>.json (test_1024, Exp 14); token budgets from
      results/manifests/*.json and the Hub plan.json; parameter counts by instantiating the A0 model on CPU
  F7  Hub hallm-thesis/hallm-124m 124M-A{0,2}-s1337/metrics.jsonl
  F9  results/quant/*.json through hallm.quant (Exp 13)
No figure is built from RESULTS.md tables. RESULTS.md is only parsed for the check table printed at the end, which
puts every plotted number that RESULTS.md also states next to the RESULTS.md value.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hallm.reports import mean_se, paired, regress, tax  # noqa: E402
from hallm.results import read_run_results  # noqa: E402

OUT = REPO / "docs" / "thesis" / "figures"
RUNS = REPO / "results" / "runs"
HUB_REPO = "hallm-thesis/hallm-124m"
SEEDS = (1337, 1338, 1339)
DPI = 200

# Style: A4 single column is ~16 cm = 6.3 in. Figures are drawn at that width, so 8 pt here is 8 pt in print.
W = 6.3
C_A0, C_A2 = "#1f5fa8", "#c8642a"          # as in F8 (read_zeroshot.py)
C_LOOP, C_4 = "#1b9e77", "#7b4fa0"         # third/fourth categorical hue; validated with A0/A2 (dataviz CVD check)
C_REF, C_REF2 = "#555555", "#999999"       # references: grey dashed / dotted, as in F8
C_CEIL = "#b0b0b0"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "lines.linewidth": 1.4, "errorbar.capsize": 2.5,
})

CHECKS: list[tuple[str, str, str, str, bool]] = []   # (figure, item, plotted, RESULTS.md, match)


# ------------------------------------------------------------------------------------------------ helpers

def runs_by_id() -> dict[str, dict]:
    return {r["run"]: r for r in read_run_results(RUNS) if "run" in r}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def seed_dots(ax, x, ys, color, jitter=0.0, **kw):
    xs = np.full(len(ys), float(x)) + np.linspace(-jitter, jitter, len(ys)) if len(ys) > 1 else [x]
    ax.scatter(xs, ys, s=12, color=color, alpha=0.55, linewidths=0, zorder=3, **kw)


def hub_file(path: str) -> Path:
    """A file of the public Hub repo; the local cache first, the network only if it is missing."""
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(HUB_REPO, path, local_files_only=True))
    except Exception:
        return Path(hf_hub_download(HUB_REPO, path))


# ------------------------------------------------------------------------------- RESULTS.md (checks only)

RESULTS_MD = (REPO / "RESULTS.md").read_text(encoding="utf-8")
_NUM = re.compile(r"[−+-]?\d[\d,]*\.?\d*")


def section(exp: int) -> str:
    m = re.search(rf"^## Experiment {exp} —.*?(?=^## )", RESULTS_MD, re.S | re.M)
    return m.group(0)


def tables(text: str) -> list[list[list[str]]]:
    """Markdown tables of `text`, each a list of rows of stripped cells (header and rule lines dropped)."""
    out, cur = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            cur.append(cells)
        elif cur:
            out.append([r for r in cur[2:]])
            cur = []
    return out


def nums(cell: str) -> list[str]:
    return [n.replace("−", "-").replace(",", "") for n in _NUM.findall(cell.replace("*", ""))]


def check(fig: str, item: str, plotted: float, ref: str) -> None:
    """Round the plotted value to the RESULTS.md string's decimals and compare."""
    d = len(ref.split(".")[1]) if "." in ref else 0
    ok = abs(round(plotted, d) - float(ref)) < 1e-9
    CHECKS.append((fig, item, f"{plotted:.{d}f}", ref, ok))


# ---------------------------------------------------------------------------------------- F2 (Exp 3)

def f2() -> None:
    by_id = runs_by_id()
    xs, ys, per_rung = [], [], {}
    for depth in (4, 8, 16):
        for s in SEEDS:
            a0, a2 = by_id[f"L{depth}-A0-s{s}"], by_id[f"L{depth}-A2-s{s}"]
            t = tax(a2["val_ppl"], a0["val_ppl"])
            n = a0["non_embedding_params_M"]
            xs.append(math.log2(n)), ys.append(t)
            per_rung.setdefault(depth, (n, []))[1].append(t)
    reg = regress(xs, ys)

    fig, ax = plt.subplots(figsize=(W, 3.0))
    for depth, (n, ts) in per_rung.items():
        lx = math.log2(n)
        seed_dots(ax, lx, ts, C_A2, jitter=0.06)
        m, se = mean_se(ts)
        ax.errorbar(lx, m, yerr=se, fmt="o", color=C_A2, ms=6, mec="white", mew=0.8, zorder=4)
        ax.annotate(f"{m:.2f}% ± {se:.2f}", (lx, m), xytext=(0, 12), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    lo, hi = min(xs) - 0.35, max(xs) + 0.35
    gx = np.array([lo, hi])
    ax.plot(gx, reg["intercept"] + reg["slope"] * gx, color=C_REF, lw=1, ls="-", zorder=2,
            label=f"OLS fit, 9 pairs: {reg['slope']:.2f} pt per doubling "
                  f"(95% CI {reg['ci_lo']:.2f} to {reg['ci_hi']:.2f})")
    ax.axhline(2.0, color=C_REF, ls="--", lw=1, label="2% viability bar")
    ax.scatter([], [], s=12, color=C_A2, alpha=0.55, label="one seed pair")
    ax.errorbar([], [], yerr=[], fmt="o", color=C_A2, ms=6, label="rung mean ± SE (3 seeds)")
    ticks = [n for n, _ in per_rung.values()]
    ax.set_xticks([math.log2(n) for n in ticks],
                  [f"{n:.2f}M\n(L{d})" for d, (n, _) in per_rung.items()])
    ax.set_xlim(lo, hi + 0.25)
    ax.set_ylim(0, 18)
    ax.set_xlabel("non-embedding parameters of the unshared model (log₂ scale)")
    ax.set_ylabel("cost of W+Wᵀ (% validation perplexity)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), ncols=2)
    save(fig, "f2-cost-vs-size.png")

    # checks
    t3 = tables(section(3))[0]
    for row in t3:
        rung = row[0].split()[0]
        if row[4] == "—":
            continue
        d, s = int(rung[1:]), int(row[1])
        t = tax(by_id[f"L{d}-A2-s{s}"]["val_ppl"], by_id[f"L{d}-A0-s{s}"]["val_ppl"])
        check("f2", f"tax {rung} s{s}", t, nums(row[4])[0])
    means = re.search(r"Per-rung means: (.*?)\(SE", section(3)).group(1)
    for rung, m_ref, se_ref in re.findall(r"(L\d+) \*\*([\d.]+)% ± ([\d.]+)\*\*", means):
        m, se = mean_se(per_rung[int(rung[1:])][1])
        check("f2", f"mean {rung}", m, m_ref)
        check("f2", f"SE {rung}", se, se_ref)
    slope_ref = re.search(r"slope ([−-][\d.]+) pp per doubling", section(3)).group(1).replace("−", "-")
    check("f2", "slope", reg["slope"], slope_ref)
    ci = re.search(r"95% CI \[([−\-\d.]+), ([−\-\d.]+)\]", section(3)).groups()
    check("f2", "CI low", reg["ci_lo"], ci[0].replace("−", "-"))
    check("f2", "CI high", reg["ci_hi"], ci[1].replace("−", "-"))


# ---------------------------------------------------------------------------------------- F3 (Exp 4)

STORAGE_SAVED = {"A2attn": 16.7, "A2ffn": 33.3, "A2": 50.0}   # per layer: attention 4d², FFN 8d² of 12d²
ARM_STYLE = {"A2attn": ("attention only", C_LOOP), "A2ffn": ("FFN only", C_4), "A2": ("both (A2)", C_A2)}


def f3() -> None:
    by_id = runs_by_id()
    res: dict[tuple[int, str], list[float]] = {}
    for depth in (4, 8):
        for arm in STORAGE_SAVED:
            for s in SEEDS:
                a, b = by_id.get(f"L{depth}-{arm}-s{s}"), by_id.get(f"L{depth}-A0-s{s}")
                if a and b:
                    res.setdefault((depth, arm), []).append(tax(a["val_ppl"], b["val_ppl"]))

    fig, ax = plt.subplots(figsize=(W, 3.1))
    off = {8: -0.9, 4: 0.9}
    for (depth, arm), ts in res.items():
        label, c = ARM_STYLE[arm]
        x = STORAGE_SAVED[arm] + off[depth]
        m, se = mean_se(ts)
        seed_dots(ax, x, ts, c, jitter=0.25)
        filled = depth == 8
        ax.errorbar(x, m, yerr=se, fmt="o" if filled else "s", ms=6, color=c,
                    mfc=c if filled else "white", mec=c, mew=1.2, zorder=4)
        ratio = m / STORAGE_SAVED[arm]
        ax.annotate(f"L{depth}: {ratio:.3f}", (x, m), xytext=(-6 if filled else 6, 0),
                    textcoords="offset points", ha="right" if filled else "left", va="center", fontsize=8)
    ax.axhline(2.0, color=C_REF, ls="--", lw=1)
    ax.text(1, 2.25, "2% viability bar", fontsize=8, color=C_REF)
    # legend: colour = arm, marker = rung
    for arm, (label, c) in ARM_STYLE.items():
        ax.scatter([], [], marker="o", color=c, s=30, label=label)
    ax.errorbar([], [], yerr=[], fmt="o", color="#333", ms=6, label="L8, 3 seeds (pre-registered)")
    ax.errorbar([], [], yerr=[], fmt="s", color="#333", mfc="white", ms=6, label="L4, 2 seeds (A2: 3)")
    ax.legend(loc="upper left", ncols=2)
    ax.set_xticks([16.7, 33.3, 50.0], ["16.7%", "33.3%", "50.0%"])
    ax.set_xlim(0, 58)
    ax.set_ylim(0, 19)
    ax.set_xlabel("non-embedding storage removed (%)")
    ax.set_ylabel("cost (% validation perplexity)")
    ax.text(0.99, 0.02, "labels: cost per % of storage removed (mean)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=C_REF)
    save(fig, "f3-cost-per-storage.png")

    sec = section(4)
    t4 = tables(sec)
    for depth, tab in ((4, t4[0]), (8, t4[1])):
        for row in tab:
            arm = row[0]
            m, _ = mean_se(res[(depth, arm)])
            check("f3", f"L{depth} {arm} mean tax", m, nums(row[3])[0])
            check("f3", f"L{depth} {arm} cost/% saved", m / STORAGE_SAVED[arm], nums(row[4])[0])


# ---------------------------------------------------------------------------------- F4 (Exp 6 and 9)

def f4() -> None:
    by_id = runs_by_id()
    panels = [  # (title, baseline label, [(label, a, color, hatch)])
        ("LM, 12.6M stored", "L4-A0", [("looped\nL8-A1u4", "L8-A1u4", C_LOOP, None),
                                             ("W+Wᵀ\nL8-A2", "L8-A2", C_A2, None),
                                             ("unshared ceiling\nL8-A0 (2× storage)", "L8-A0", C_CEIL, "///")]),
        ("LM, 25.2M stored", "L8-A0", [("looped\nL16-A1u8", "L16-A1u8", C_LOOP, None),
                                             ("W+Wᵀ\nL16-A2", "L16-A2", C_A2, None),
                                             ("unshared ceiling\nL16-A0 (2× storage)", "L16-A0", C_CEIL, "///")]),
    ]
    fig, ax4 = plt.subplots(1, 4, figsize=(W, 3.2), gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1, 0.42, 1]})
    ax4[2].set_visible(False)                 # spacer: room for the vision panel's own y label
    axes = [ax4[0], ax4[1], ax4[3]]
    axes[1].sharey(axes[0])
    lang = {}
    for ax, (title, base, arms) in zip(axes[:2], panels):
        for i, (label, a, c, h) in enumerate(arms):
            ds = [d for _, d in paired(by_id, a, base, "val_ppl")]
            lang[(a, base)] = ds
            m, se = mean_se(ds)
            ax.bar(i, m, width=0.62, color=c, hatch=h, edgecolor="white" if not h else "#777", lw=0.6)
            ax.errorbar(i, m, yerr=se, fmt="none", color="#333", lw=1)
            seed_dots(ax, i, ds, "#222", jitter=0.12)
            tip = max(ds) if m > 0 else min(ds)     # label beyond the furthest seed dot
            ax.annotate(f"{m:+.2f}", (i, tip), xytext=(0, 4 if m > 0 else -4), textcoords="offset points",
                        ha="center", va="bottom" if m > 0 else "top", fontsize=8)
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_xticks(range(len(arms)), [l for l, *_ in arms])
        ax.set_title(f"{title}\nvs {base}, 3 seeds", fontsize=8)
        ax.set_ylim(-13, 7)
    axes[0].set_ylabel("Δ validation perplexity (%)\n(lower is better)")
    axes[1].tick_params(labelleft=False)
    # vision
    ax = axes[2]
    v = {k: by_id[f"{k}-s1337-in1k"]["top1"] * 100 for k in ("V4-A0", "V8-A0", "V8-A2", "V8-A1u4")}
    arms = [("looped\nV8-A1u4", "V8-A1u4", C_LOOP, None), ("W+Wᵀ\nV8-A2", "V8-A2", C_A2, None),
            ("unshared ceiling\nV8-A0 (2× storage)", "V8-A0", C_CEIL, "///")]
    for i, (label, a, c, h) in enumerate(arms):
        d = v[a] - v["V4-A0"]
        ax.bar(i, d, width=0.62, color=c, hatch=h, edgecolor="white" if not h else "#777", lw=0.6)
        ax.annotate(f"{d:+.2f}", (i, d), xytext=(0, 3 if d > 0 else -3), textcoords="offset points",
                    ha="center", va="bottom" if d > 0 else "top", fontsize=8)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(range(3), [l for l, *_ in arms])
    ax.set_ylim(-10, 4)
    ax.set_title("ViT (ImageNet-1k), 12.6M stored\nvs V4-A0, 1 seed", fontsize=8)
    ax.set_ylabel("Δ top-1 accuracy (points)\n(higher is better)")
    for a in axes:
        for lab in a.get_xticklabels():
            lab.set_fontsize(8)
            lab.set_rotation(90)
            lab.set_va("top")
    save(fig, "f4-fixed-storage.png")

    t6 = tables(section(6))[0]
    for row in t6:
        a, b = re.search(r"`([^`]+)`", row[0]).group(1), row[1].strip("`")
        if (a, b) not in lang:
            continue
        ds = lang[(a, b)]
        for s, ref in zip(SEEDS, nums(row[3])):
            check("f4", f"{a} vs {b} s{s}", ds[SEEDS.index(s)], ref)
        check("f4", f"{a} vs {b} mean", mean_se(ds)[0], nums(row[4])[0])
    t9 = tables(section(9))[0]
    for row in t9:
        key = re.search(r"`([^`]+)`", row[0]).group(1).replace("-in1k", "")
        if key in v:
            check("f4", f"{key} top-1", v[key], nums(row[2])[0])
    check("f4", "V8-A2 vs V4-A0 (points)", v["V8-A2"] - v["V4-A0"],
          "-" + re.search(r"W\+Wᵀ loses ([\d.]+) points", section(9)).group(1))
    check("f4", "V8-A0 vs V4-A0 (depth gate)", v["V8-A0"] - v["V4-A0"],
          re.search(r"depth gate passes \(\+([\d.]+) points", section(9)).group(1))


# ---------------------------------------------------------------------------------------- F5 (Exp 10)

PHOP_ARMS = [  # (label, L, arm, color, hatch)
    ("unshared, 1 layer (12d²)", 1, "A0", C_A0, None),
    ("W+Wᵀ, 2 layers (12d²)", 2, "A2", C_A2, None),
    ("looped ×2 (12d²)", 2, "A1u1", C_LOOP, None),
    ("looped ×4 (12d²)", 4, "A1u1", C_LOOP, "////"),
    ("unshared, 2 layers (24d², ref.)", 2, "A0", C_CEIL, None),
    ("unshared, 4 layers (48d², ref.)", 4, "A0", C_CEIL, "////"),
]


def f5() -> None:
    d = REPO / "results" / "synth"
    acc = {}
    for p in (2, 4, 8):
        for _, L, arm, *_ in PHOP_ARMS:
            vals = []
            for s in SEEDS:
                r = json.loads((d / f"synth-p_hop-p{p}-L{L}-{arm}-s{s}.json").read_text())
                assert r["max_steps"] == 20000 and r["difficulty"] == p
                vals.append(100 * r["accuracy"])
            acc[(p, L, arm)] = vals
    fig, ax = plt.subplots(figsize=(W, 3.1))
    n, w = len(PHOP_ARMS), 0.13
    for gi, p in enumerate((2, 4, 8)):
        for i, (label, L, arm, c, h) in enumerate(PHOP_ARMS):
            x = gi + (i - (n - 1) / 2) * w
            vals = acc[(p, L, arm)]
            ax.bar(x, np.mean(vals), width=w * 0.9, color=c, hatch=h, edgecolor="white" if not h else "#555",
                   lw=0.5, label=label if gi == 0 else None)
            seed_dots(ax, x, vals, "#222", jitter=0.025)
    ax.axhline(25, color=C_REF2, ls=":", lw=1)
    ax.axhline(32, color=C_REF, ls="--", lw=1)
    ax.text(2.5, 25, " chance\n 25%", va="center", fontsize=8, color=C_REF)
    ax.text(2.5, 33.5, " no-hop\n floor ~32%", va="bottom", fontsize=8, color=C_REF)
    ax.set_xticks(range(3), ["p = 2", "p = 4", "p = 8"])
    ax.set_xlim(-0.5, 2.95)
    ax.set_ylim(0, 100)
    ax.set_ylabel("exact-match accuracy (%)")
    ax.set_xlabel("number of hops (20k steps, 3 seeds; bar = mean, dots = seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.27), ncols=3)
    save(fig, "f5-phop.png")

    for row in tables(section(10))[0]:
        arm_s = row[0].split("`")[1]
        arm, L = arm_s.split("@L")
        for p, cell in zip((2, 4, 8), row[2:5]):
            check("f5", f"{arm_s} p={p}", float(np.mean(acc[(p, int(L), arm)])), nums(cell)[0])


# ---------------------------------------------------------------------------------------- F6 (Exp 11/12/14)

def _a0_total_params(model_cfg: dict) -> int:
    """Total parameters of the unshared (A0) model at this shape, counted the way hallm.big.trainer.ref_params
    does (instantiate, sum numel; tied embeddings counted once)."""
    import torch  # noqa: F401
    from hallm.model import GPT
    from hallm.model.config import ModelConfig, arm_config
    keys = ("vocab_size", "block_size", "n_embd", "n_layer", "n_head")
    base = ModelConfig(**{k: model_cfg[k] for k in keys})
    with torch.device("meta"):
        model = GPT(arm_config(base, "A0"))
    return sum(p.numel() for p in model.parameters())


def _budget(run: str) -> tuple[int, int]:
    """(tokens seen, A0 total params) of a ladder run, from its frozen manifest."""
    m = json.loads((REPO / "results" / "manifests" / f"{run}.json").read_text())
    t = m["train_cfg"]
    tokens = t["max_steps"] * t["batch_size"] * t["grad_accum"] * t["block_size"]
    return tokens, _a0_total_params(m["model_cfg"])


def f6_data():
    by_id = runs_by_id()
    studies = []
    for name, depth, sfx in (("L4", 4, {1: "uhem", 2: "tok2x", 4: "tok4x"}),
                             ("L16", 16, {1: "fw1x", 2: "fw2x", 4: "fw4x"})):
        pts = []
        for b, x in sfx.items():
            costs, budgets = [], set()
            for s in SEEDS:
                a0, a2 = f"L{depth}-A0-s{s}-{x}", f"L{depth}-A2-s{s}-{x}"
                costs.append(tax(by_id[a2]["test_ppl"], by_id[a0]["test_ppl"]))
                budgets.add(_budget(a0))
                budgets.add(_budget(a2)[:1] + (_budget(a0)[1],))   # same tokens for A2; params counted on A0
            assert len(budgets) == 1, budgets
            tokens, n = budgets.pop()
            assert tokens % 12288 == 0
            pts.append({"budget": b, "tokens": tokens, "params": n, "tpp": tokens / n, "costs": costs,
                        "steps": tokens // 12288})   # ladder tokens/step = 12 × 2 × 512 (manifests)
        studies.append((name, pts))
    # 124M
    plan = json.loads(hub_file("124M-A0-s1337/plan.json").read_text())
    tps = plan["tokens_per_step"]
    n124 = _a0_total_params({"vocab_size": 50257, "block_size": 1024, "n_embd": 768, "n_layer": 12, "n_head": 12})
    pts = []
    for p in plan["plan"]:
        T = p["tpp"]
        r0 = json.loads(hub_file(f"124M-A0-s1337/result_tpp{T:g}.json").read_text())
        r2 = json.loads(hub_file(f"124M-A2-s1337/result_tpp{T:g}.json").read_text())
        assert r0["tokens"] == r2["tokens"] == p["end_step"] * tps
        assert p["end_step"] == round(T * n124 / tps), "plan was not made with this parameter count"
        pts.append({"budget": T, "tokens": r0["tokens"], "params": n124, "tpp": r0["tokens"] / n124,
                    "costs": [tax(r2["test_1024"]["ppl"], r0["test_1024"]["ppl"])], "steps": p["end_step"]})
    studies.append(("124M", pts))
    return studies


def f6() -> None:
    studies = f6_data()
    style = {
        "L4": (C_LOOP, "s", "L4 (12.6M non-emb.), WikiText-103 repeated, cosine, 3 seeds"),
        "L16": (C_4, "D", "L16 (50.3M non-emb.), FineWeb-Edu ≤ 1 pass, cosine, 3 seeds"),
        "124M": (C_A2, "o", "124M, FineWeb-Edu ≤ 1 pass, WSD, 1 seed"),
    }
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W, 5.8))
    for name, pts in studies:
        c, mk, label = style[name]
        ms = [mean_se(p["costs"]) if len(p["costs"]) > 1 else (p["costs"][0], 0.0) for p in pts]
        for axis, key in ((ax, "tpp"), (bx, "steps")):
            x = [p[key] for p in pts]
            axis.errorbar(x, [m for m, _ in ms], yerr=[se for _, se in ms], fmt=mk + "-", color=c, ms=5,
                          mec="white", mew=0.6, label=label, zorder=3)
            if len(pts[0]["costs"]) > 1:
                for p in pts:
                    seed_dots(axis, p[key], p["costs"], c)
    for axis in (ax, bx):
        axis.axhline(2.0, color=C_REF, ls="--", lw=1)
        axis.set_xscale("log", base=2)
        axis.minorticks_off()
        axis.set_ylim(0, 33)
        axis.set_ylabel("cost of W+Wᵀ (% test ppl)")
    ax.text(7, 2.4, "2% viability bar", fontsize=8, color=C_REF, ha="left")
    ax.axvline(20, color=C_REF2, ls=":", lw=1)
    ax.text(20.5, 31.5, "~20 (Chinchilla)", fontsize=8, color=C_REF, va="top")
    ticks = [8, 16, 32, 64, 160, 320, 640]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(6.5, 800)
    ax.set_xlabel("(a) training tokens per parameter (tokens seen ÷ total parameters of the A0 model)")
    bx.legend(*ax.get_legend_handles_labels(), loc="upper right")
    sticks = [3794, 7589, 15178, 37945, 50000, 100000, 200000]
    bx.set_xticks(sticks, ["3.8k", "7.6k", "15k", "38k", "50k", "100k", "200k"])
    bx.set_xlim(3000, 260000)
    bx.set_xlabel("(b) optimizer steps (ladder: 12,288 tokens/step; 124M: 524,288 tokens/step)")
    save(fig, "f6-cost-vs-training-length.png")

    lines = ["F6 x axis: training tokens per parameter.",
             "Definition (the one Experiment 14 uses, hallm.big.trainer.ref_params): tokens seen during training",
             "divided by the TOTAL parameter count of the unshared (A0) model at that shape, embeddings included and",
             "the tied input/output embedding counted once. Both arms of a pair get the A0 count.",
             "Tokens seen = max_steps x batch_size x grad_accum x block_size (results/manifests/<run>.json) for the",
             "ladder runs; step x tokens_per_step (Hub plan.json, result_tpp<T>.json 'tokens') for 124M.",
             "Parameter counts: hallm.model.GPT instantiated on the meta device, sum of numel.", "",
             "| study | budget | steps | tokens seen | A0 total params | tokens/param | cost % (mean over seeds) |",
             "|---|---|---|---|---|---|---|"]
    for name, pts in studies:
        for p in pts:
            b = f"{p['budget']}x" if name != "124M" else f"T={p['budget']:g}"
            lines.append(f"| {name} | {b} | {p['steps']:,} | {p['tokens']:,} | {p['params']:,} | {p['tpp']:.3f} | "
                         f"{np.mean(p['costs']):.2f} |")
    (OUT / "f6-cost-vs-training-length.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'f6-cost-vs-training-length.txt'}")

    for exp, (name, pts) in zip((11, 12), studies[:2]):
        for row, p in zip(tables(section(exp))[0], pts):
            m, se = mean_se(p["costs"])
            ref = nums(row[4])
            check("f6", f"Exp {exp} {name} {p['budget']}x mean", m, ref[0])
            check("f6", f"Exp {exp} {name} {p['budget']}x SE", se, ref[1])
    t14 = tables(section(14))[0]
    hdr = re.search(r"^\| tokens/param \|(.*)$", section(14), re.M).group(1)
    cost_row = next(r for r in t14 if r[0].startswith("cost"))
    for T, ref, p in zip(nums(hdr), cost_row[1:], studies[2][1]):
        check("f6", f"Exp 14 cost T={T}", p["costs"][0], nums(ref)[0])
        check("f6", f"Exp 14 tokens/param T={T}", p["tpp"], T)


# ---------------------------------------------------------------------------------------- F7 (Exp 14 curves)

BINS_PER_DECADE = 100


def _smooth(tokens: np.ndarray, loss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Light smoothing: mean of the logged training losses (one every 10 steps) inside log-spaced token bins,
    100 per decade, plotted at the mean token count of the bin. Each phase (main run, each branch) is binned on
    its own, so a branch never averages with the main run."""
    lo = np.floor(np.log10(tokens.min()) * BINS_PER_DECADE)
    hi = np.ceil(np.log10(tokens.max()) * BINS_PER_DECADE)
    edges = 10 ** (np.arange(lo, hi + 1) / BINS_PER_DECADE)
    idx = np.digitize(tokens, edges)
    xs, ys = [], []
    for i in np.unique(idx):
        sel = idx == i
        xs.append(tokens[sel].mean()), ys.append(loss[sel].mean())
    return np.array(xs), np.array(ys)


def f7() -> None:
    plan = json.loads(hub_file("124M-A0-s1337/plan.json").read_text())
    tps = plan["tokens_per_step"]
    n124 = _a0_total_params({"vocab_size": 50257, "block_size": 1024, "n_embd": 768, "n_layer": 12, "n_head": 12})
    fig, ax = plt.subplots(figsize=(W, 3.4))
    x_min = 3e8                                      # before this the loss is above the y range
    for arm, c in (("A0", C_A0), ("A2", C_A2)):
        phases: dict[str, list[tuple[int, float]]] = {}
        for line in hub_file(f"124M-{arm}-s1337/metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            phases.setdefault(r["phase"], []).append((r["step"], r["loss"]))
        for ph, rows in phases.items():
            st = np.array([s for s, _ in rows], dtype=float)
            ls = np.array([v for _, v in rows])
            tok = (st + 1) * tps                          # tokens seen after the logged step
            keep = tok >= x_min
            x, y = _smooth(tok[keep], ls[keep])
            if ph == "main":
                ax.plot(x, y, color=c, lw=1.0, alpha=0.55,
                        label=f"{'unshared (A0)' if arm == 'A0' else 'W+Wᵀ (A2)'}: main run (warmup, then constant LR)")
            else:
                ax.plot(x, y, color=c, lw=1.6,
                        label=f"{'unshared (A0)' if arm == 'A0' else 'W+Wᵀ (A2)'}: cooldown branches"
                        if ph == "branch16" else None)
                ax.plot(x[-1], y[-1], "o", color=c, ms=3.5, mec="white", mew=0.5)
    ax.set_xscale("log")
    ax.set_xlim(x_min, 1.15e11)
    ax.set_ylim(2.45, 4.6)
    ax.set_xlabel("training tokens (log scale)")
    ax.set_ylabel("training loss (nats per token)")
    sec = ax.secondary_xaxis("top", functions=(lambda t: t / n124, lambda q: q * n124))
    sec.set_xticks([p["tpp"] for p in plan["plan"]], [f"{p['tpp']:g}" for p in plan["plan"]])
    sec.minorticks_off()
    sec.set_xlabel("tokens per A0 parameter (branch end points)")
    for p in plan["plan"]:
        ax.axvline(p["end_step"] * tps, color="#dddddd", lw=0.6, zorder=0)
    ax.legend(loc="lower left")
    ax.text(0.99, 0.97, "smoothed: mean over log-spaced bins,\n100 per decade of tokens",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=C_REF)
    save(fig, "f7-124m-curves.png")
    total = plan["plan"][-1]["end_step"] * tps
    check("f7", "tokens per arm (B)", total / 1e9,
          re.search(r"([\d.]+)B tokens per arm", section(14)).group(1))


# ---------------------------------------------------------------------------------------- F9 (Exp 13)

def f9() -> None:
    from hallm.quant import BUDGETS, degradation, load_quant_rows, mean_se as q_mean_se, q1_cells
    rows = load_quant_rows(REPO / "results" / "quant")
    cells = q1_cells(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"wspace": 0.38})
    xb = np.log2(BUDGETS)
    for pair, c, mk, lab in (("P1", C_LOOP, "s", "P1: A0 int8 vs A2 bf16 (~51 MB)"),
                             ("P2", C_4, "D", "P2: A0 int4 vs A2 int8 (~26 MB)")):
        cs = [x for x in cells if x["pair"] == pair]
        a1.errorbar(xb, [x["mean"] for x in cs], yerr=[x["se"] for x in cs], fmt=mk + "-", color=c, ms=5,
                    mec="white", mew=0.6, label=lab, zorder=3)
        for x, cell in zip(xb, cs):
            seed_dots(a1, x, list(cell["per_seed"].values()), c, jitter=0.05)
    a1.axhline(0, color="#333", lw=0.8)
    a1.set_ylim(-16, 3.5)
    a1.text(0.02, 0.97, "above 0: W+Wᵀ better\nbelow 0: fewer bits better", transform=a1.transAxes,
            va="top", fontsize=8, color=C_REF)
    a1.set_ylabel("m: A0 quantized vs A2,\nsame bytes (% test perplexity)")
    a1.legend(loc="upper left", bbox_to_anchor=(-0.3, -0.2), fontsize=8)
    deg = {}
    for arm, c, lab in (("A0", C_A0, "unshared (A0)"), ("A2", C_A2, "W+Wᵀ (A2)")):
        ms = []
        for b, x in zip(BUDGETS, xb):
            ds = [degradation(r["ppl"], "int4") for r in rows if r["arm"] == arm and r["budget"] == b]
            deg[(arm, b)] = ds
            ms.append(q_mean_se(ds))
            seed_dots(a2, x, ds, c, jitter=0.05)
        a2.errorbar(xb, [m for m, _ in ms], yerr=[s for _, s in ms], fmt="o-", color=c, ms=5, mec="white",
                    mew=0.6, label=lab, zorder=3)
    a2.set_ylim(0, 52)
    a2.set_ylabel("int4 degradation vs bf16\n(% test perplexity)")
    a2.legend(loc="upper left")
    for a in (a1, a2):
        a.set_xticks(xb, [f"{b}×" for b in BUDGETS])
        a.set_xlim(-0.35, 2.35)
        a.set_xlabel("training budget (1× = 50k steps)")
    a1.set_title("(a) matched memory", fontsize=8.5)
    a2.set_title("(b) int4 fragility (3 seeds, mean ± SE)", fontsize=8.5)
    save(fig, "f9-quantization.png")

    t13 = tables(section(13))
    for row in t13[0]:
        pair = row[0].split(":")[0]
        for b, cell in zip(BUDGETS, row[1:4]):
            c = next(x for x in cells if x["pair"] == pair and x["budget"] == b)
            ref = nums(cell)
            check("f9", f"{pair} {b}x mean", c["mean"], ref[0])
            check("f9", f"{pair} {b}x SE", c["se"], ref[1])
    m = re.search(r"A0 ([\d.]+) → ([\d.]+)%, A2 ([\d.]+) → ([\d.]+)%", section(13)).groups()
    check("f9", "int4 deg A0 1x", q_mean_se(deg[("A0", 1)])[0], m[0])
    check("f9", "int4 deg A0 4x", q_mean_se(deg[("A0", 4)])[0], m[1])
    check("f9", "int4 deg A2 1x", q_mean_se(deg[("A2", 1)])[0], m[2])
    check("f9", "int4 deg A2 4x", q_mean_se(deg[("A2", 4)])[0], m[3])
    lo, hi = re.search(r"varies by seed \((\d+)–(\d+)%\)", section(13)).groups()
    check("f9", "int4 deg A2 4x min seed", min(deg[("A2", 4)]), lo)
    check("f9", "int4 deg A2 4x max seed", max(deg[("A2", 4)]), hi)


# ---------------------------------------------------------------------------------------------- main

FIGS = {"f2": f2, "f3": f3, "f4": f4, "f5": f5, "f6": f6, "f7": f7, "f9": f9}


def main(argv: list[str]) -> int:
    for name in argv or list(FIGS):
        FIGS[name]()
    print("\n| fig | item | plotted | RESULTS.md | match |\n|---|---|---|---|---|")
    for fig, item, p, r, ok in CHECKS:
        print(f"| {fig} | {item} | {p} | {r} | {'yes' if ok else '**NO**'} |")
    bad = [c for c in CHECKS if not c[4]]
    print(f"\n{len(CHECKS)} checks, {len(bad)} mismatch(es)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
