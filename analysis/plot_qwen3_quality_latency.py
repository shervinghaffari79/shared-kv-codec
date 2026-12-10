"""Plot batch-1 Qwen3 quality versus summed receiver-stage timings."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
FIGURES = ROOT / "results" / "figures"
TIMING = "timing_batched_qwen3_l4_bf16.json"
PAIRS = {
    ("0.6B", "4B"): "rc_qwen_0.6b_4b.json",
    ("4B", "1.7B"): "rc_qwen_4b_1.7b.json",
}
METHODS = (
    ("16x w=1 top-8", "16× shared cache", "#0072B2", "o", "-", "code_dec"),
    ("full-width top-8 map", "Full-width transfer", "#976135", "s", "--", "fw_map"),
)
METRICS = (
    ("ppl", "ppl", "WikiText-2 perplexity"),
    ("cnndm", "ans_nll", "CNN/DailyMail summary NLL"),
)


def plot_pair(source, target, quality, timing, rhos):
    timing_points = {}
    for key, _, _, _, _, stage in METHODS:
        base = timing[stage] + timing["build"]
        timing_points[key] = [base] + [
            base + timing["rankdis"] + timing[f"recompute {rho:g}"] for rho in rhos
        ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True)
    fig.subplots_adjust(left=0.106, right=0.97, bottom=0.23, top=0.72, wspace=0.40)
    target_name = f"Qwen3-{target}"
    for ax, (task, metric, label) in zip(axes, METRICS):
        exact = quality[task]["exact"][target_name][metric]
        for key, method, color, marker, linestyle, _ in METHODS:
            configs = [f"{key} | rho 0"] + [
                f"{key} | rank disagreement {rho:g}" for rho in rhos
            ]
            ys = [quality[task][config][target_name][metric] for config in configs]
            xs = [ms / timing["prefill"] for ms in timing_points[key]]
            ax.plot(xs, ys, label=method, color=color, marker=marker,
                    linestyle=linestyle, ms=4.8, lw=1.7)
            print(f"{source} -> {target} {task} {method}:",
                  [(rho, round(ms, 2), round(x, 4), round(y, 4))
                   for rho, ms, x, y in zip([0, *rhos], timing_points[key], xs, ys)])
        ax.plot(1, exact, color="#252525", marker="D", linestyle="none", ms=5,
                label="Exact prefill")
        print(f"{source} -> {target} {task} exact: {timing['prefill']:.2f} ms, {exact:.4f}")
        ax.set_ylabel(label)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.08, y=0.12)
        ax.grid(axis="y", color="#e3e6e8", linewidth=0.65)

    fig.text(0.106, 0.955, f"Qwen3-{source} → Qwen3-{target}", fontsize=11, va="top")
    fig.text(0.97, 0.955, "NVIDIA L4 · bf16 · batch 1", ha="right", va="top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.093, 0.895), ncol=3, frameon=False)
    fig.supxlabel("Receiver latency (% of exact prefill)", y=0.085, fontsize=9)
    fig.text(0.106, 0.765, "Lower is better on both axes", color="#555555", fontsize=8)
    fig.text(0.97, 0.765, "Recompute fractions: 0%, 10%, 30%, 50%",
             ha="right", color="#555555", fontsize=8)

    # Methods:
    # 1. Read quality scores and batch-1 GPU stage timings from the committed JSON.
    # 2. Match both transfer methods at common fractions and use rank disagreement for both.
    # 3. Sum the stage medians, including selection with recompute, then divide by exact prefill.
    # 4. Plot the exact prefill at 100%; connect measured configurations in recompute order.
    path = FIGURES / f"qwen3_{source.lower()}_to_{target.lower()}_quality_latency.png"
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
    FIGURES.mkdir(parents=True, exist_ok=True)
    measured = json.loads((RAW / TIMING).read_text())
    meta = measured["meta"]
    assert meta["dtype"] == "torch.bfloat16" and meta["T"] == 1024 and "L4" in meta["gpu"]
    for (source, target), name in PAIRS.items():
        quality = json.loads((RAW / name).read_text())
        qmeta = quality["_meta"]
        assert qmeta["stage"] == "done" and qmeta["dtype"] == meta["dtype"]
        assert (qmeta["src"], qmeta["tgt"]) == (f"Qwen/Qwen3-{source}", f"Qwen/Qwen3-{target}")
        rhos = sorted(set(qmeta["rhos"]) & set(meta["rhos"]))
        assert rhos == [0.1, 0.3, 0.5]
        timing = measured["results"][f"Qwen3-{source} -> Qwen3-{target}"]["1"]
        assert not timing.get("oom")
        plot_pair(source, target, quality, timing, rhos)


if __name__ == "__main__":
    main()
