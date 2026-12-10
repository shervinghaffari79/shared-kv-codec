"""Validate, summarize, and plot Colab's on-disk cache preparation benchmark."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FILES = {
    "0.6B → 4B": "qwen_0.6b_4b_bitpacked_l4.json",
    "4B → 1.7B": "qwen_4b_1.7b_bitpacked_l4.json",
}
METHODS = {
    "packed16": ("16× bit-packed", "#0072B2", "o", "-"),
    "full_width": ("Full-width transfer", "#976135", "s", "--"),
    "exact": ("Exact prefill", "#252525", "D", "none"),
}
TASKS = {
    "wikitext": ("WikiText-2 perplexity", "neval"),
    "cnndm": ("CNN/DailyMail summary NLL", "ntask"),
}
RHOS = [0, 0.1, 0.3, 0.5]


def summarize(data, pair):
    meta = data["meta"]
    src, tgt = pair.split(" → ")
    assert (meta["source"], meta["target"]) == (f"Qwen/Qwen3-{src}", f"Qwen/Qwen3-{tgt}")
    assert meta["complete"] and meta["dtype"] == "torch.bfloat16"
    assert meta["ncal"] == 48 and meta["neval"] == 24 and meta["ntask"] == 100
    assert meta["batch_size"] == 1 and meta["fractions"] == RHOS and "L4" in meta["gpu"]
    groups = defaultdict(list)
    sizes = defaultdict(dict)
    for rec in data["samples"]:
        task, idx, method, rho = (rec[k] for k in ("task", "index", "method", "rho"))
        groups[task, method, rho].append(rec)
        assert rec["scored_tokens"] > 0 and math.isfinite(rec["nll"])
        assert 0 < sum(rec["stages_ms"].values()) <= rec["elapsed_ms"]
        assert (rec["bytes"] == 0 if method == "exact" else rec["bytes"] > 0)
        if method != "exact":
            slot = sizes[task, idx, rho]
            assert method not in slot
            slot[method] = rec["bytes"]
    assert all(s["full_width"] == 16 * s["packed16"] for s in sizes.values())
    assert len(groups) == len(TASKS) * 9
    summary = {}
    for task, (_, count_key) in TASKS.items():
        n = meta[count_key]
        for method in METHODS:
            for rho in ([0] if method == "exact" else RHOS):
                rows = groups[task, method, rho]
                assert sorted(r["index"] for r in rows) == list(range(n))
                if task == "wikitext":
                    quality = math.exp(sum(r["nll"] for r in rows) /
                                       sum(r["scored_tokens"] for r in rows))
                else:
                    quality = sum(r["nll"] / r["scored_tokens"] for r in rows) / n
                latencies = [r["elapsed_ms"] for r in rows]
                summary[task, method, rho] = {
                    "quality": quality,
                    "median_ms": median(latencies),
                    "p90_ms": quantiles(latencies, n=10, method="inclusive")[-1],
                    "median_bytes": median(r["bytes"] for r in rows),
                    "stages_ms": {stage: median(r["stages_ms"][stage] for r in rows)
                                  for stage in rows[0]["stages_ms"]},
                }
    return summary


def plot(pair, summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.71, bottom=0.23, wspace=0.39)
    for (task, (label, _)), ax in zip(TASKS.items(), axes):
        for method, (name, color, marker, linestyle) in METHODS.items():
            rows = [summary[task, method, rho] for rho in ([0] if method == "exact" else RHOS)]
            ax.plot([r["median_ms"] for r in rows], [r["quality"] for r in rows],
                    label=name, color=color, marker=marker, ms=5, ls=linestyle, lw=1.6)
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e3e6e8", linewidth=0.65)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.08, y=0.12)
    fig.text(0.11, 0.955, f"Qwen3 {pair}", fontsize=11, va="top")
    fig.text(0.97, 0.955, "NVIDIA L4 · bf16 · batch 1", ha="right", va="top")
    fig.legend(handles=[Line2D([], [], color=color, marker=marker, linestyle=ls, label=name)
                        for name, color, marker, ls in METHODS.values()],
               loc="upper left", bbox_to_anchor=(0.097, 0.892), ncol=3, frameon=False)
    fig.text(0.11, 0.757, "Lower is better on both axes", color="#555555", fontsize=8)
    fig.text(0.97, 0.757, "Recompute fractions: 0%, 10%, 30%, 50%",
             ha="right", color="#555555", fontsize=8)
    fig.supxlabel("End-to-end prefix preparation (median ms)", y=0.085, fontsize=9)
    # Methods:
    # 1. Pair each cache path and recompute fraction with the same prefixes.
    # 2. Summarize elapsed wall time with a median and aggregate each task's NLL.
    # 3. Plot one point for exact prefill and join transfer points in fraction order.
    fig.savefig(path, dpi=400, bbox_inches=None)
    if "render_check" in globals():
        print(render_check(fig, final_width_in=7.2, min_pt=7))
    plt.close(fig)


def main():
    if "apply_figure_style" in globals():
        apply_figure_style(sizes=(9, 8, 7))
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "standard"})
    lines = ["# Bit-packed Qwen3 prefix benchmark", "",
             "Batch 1, bf16, NVIDIA L4. Fractions are recomputed after the first four tokens.",
             "Lower quality scores are better. Latency percentiles are over prefixes.",
             "The stage medians below need not sum to the measured end-to-end median.", ""]
    for pair, name in FILES.items():
        summary = summarize(json.loads((RESULTS / "raw" / name).read_text()), pair)
        path = RESULTS / "figures" / name.replace(".json", ".png")
        plot(pair, summary, path)
        lines += [f"## Qwen3 {pair}", "", f"![Quality versus latency](../figures/{path.name})", ""]
        for task, (label, _) in TASKS.items():
            lines += [f"### {label}", "",
                      "| Path | Recompute | Quality | p50 (ms) | p90 (ms) | Median file bytes |",
                      "|---|---:|---:|---:|---:|---:|"]
            for (t, method, rho), row in summary.items():
                if t == task:
                    fraction = "—" if method == "exact" else f"{rho:.0%}"
                    lines.append(f"| {METHODS[method][0]} | {fraction} | {row['quality']:.3f} | "
                                 f"{row['median_ms']:.1f} | {row['p90_ms']:.1f} | "
                                 f"{row['median_bytes']:,.0f} |")
            lines += ["", "Median stage times at 30% recompute (ms):", ""]
            for method in ("packed16", "full_width"):
                stages = summary[task, method, 0.3]["stages_ms"]
                entries = ", ".join(f"{k} {v:.1f}" for k, v in stages.items())
                lines.append(f"- {METHODS[method][0]}: {entries}.")
            lines.append("")
    (RESULTS / "tables" / "13_bitpacked_qwen3.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
