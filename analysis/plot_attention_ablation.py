"""Summarize the packed attention-weighting ablation and paired uncertainty."""

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
PAIRS = {
    ("0.6B", "4B"): ("attention_qwen_0.6b_4b_l4", "rc_qwen_0.6b_4b"),
    ("4B", "1.7B"): ("attention_qwen_4b_1.7b_l4", "rc_qwen_4b_1.7b"),
}
ARMS = ("neither", "basis", "bits", "both", "exact")
LABELS = ("Unweighted", "Basis only", "Bits only", "Both", "Exact")
TASKS = {"wikitext": ("WikiText-2", "neval"), "cnndm": ("CNN/DailyMail", "ntask")}
CONTRASTS = {
    "Basis only vs unweighted": (-1, 1, 0, 0, 0),
    "Bits only vs unweighted": (-1, 0, 1, 0, 0),
    "Both vs unweighted": (-1, 0, 0, 1, 0),
    "Basis main effect": (-0.5, 0.5, -0.5, 0.5, 0),
    "Bit-allocation main effect": (-0.5, -0.5, 0.5, 0.5, 0),
    "Interaction": (1, -1, -1, 1, 0),
}


def load_raw(name):
    return json.loads((RESULTS / "raw" / f"{name}.json").read_text())


def summarize(src, tgt, data, reference):
    meta = data["meta"]
    names = [f"Qwen/Qwen3-{m}" for m in (src, tgt)]
    assert [meta["source"], meta["target"]] == names
    assert meta["neval"] == 24 and meta["ntask"] == 100 and meta["ncal"] == 48
    assert meta["complete"] and meta["ratio"] == 16 and meta["rank"] == 256
    assert "L4" in meta["gpu"] and meta["dtype"] == "torch.bfloat16"
    assert meta["selected_layers"] == reference["_meta"]["sel"]
    groups = defaultdict(dict)
    total = 2 * len(ARMS) * (meta["neval"] + meta["ntask"])
    assert len(data["samples"]) == total
    for rec in data["samples"]:
        key = rec["task"], rec["model"], rec["arm"]
        assert rec["index"] not in groups[key] and rec["scored_tokens"] > 0
        assert math.isfinite(rec["nll"])
        # Qwen uses 8 KV heads × 128 channels, with 128 packed bytes per
        # non-sink token, per K/V slot, at exactly 16×.
        expected = 2 * reference["_meta"]["models"][f"Qwen3-{src}"]["L"] * 128
        expected *= rec["prefix_tokens"] - 4
        assert rec["bytes"] == (0 if rec["arm"] == "exact" else expected)
        groups[key][rec["index"]] = rec

    result = {}
    for task, (_, count_key) in TASKS.items():
        n = meta[count_key]
        draws = np.random.default_rng(42).integers(n, size=(10_000, n))
        for name in names:
            rows = []
            for arm in ARMS:
                arm_data = groups[task, name, arm]
                assert sorted(arm_data) == list(range(n))
                rows.append([arm_data[i] for i in range(n)])
            nll = np.array([[r["nll"] for r in row] for row in rows])
            tokens = np.array([[r["scored_tokens"] for r in row] for row in rows])
            assert np.all(tokens == tokens[0])
            if task == "wikitext":
                point = nll.sum(axis=1) / tokens.sum(axis=1)
                boot = nll[:, draws].sum(axis=2) / tokens[:, draws].sum(axis=2)
            else:
                per_item = nll / tokens
                point = per_item.mean(axis=1)
                boot = per_item[:, draws].mean(axis=2)
            stats = {}
            for contrast, weights in CONTRASTS.items():
                low, high = np.quantile(weights @ boot, [0.025, 0.975])
                stats[contrast] = (float(weights @ point), low, high)
            quality = np.exp(point) if task == "wikitext" else point
            result[task, name] = (quality, stats, n)
    return result


def plot(src, tgt, result, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="row")
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.15, top=0.82, wspace=0.18, hspace=0.62)
    for row, (task, (task_name, _)) in enumerate(TASKS.items()):
        for col, (role, model) in enumerate((("Source", src), ("Receiver", tgt))):
            ax = axes[row, col]
            _, contrasts, n = result[task, f"Qwen/Qwen3-{model}"]
            for y, (name, color) in enumerate(zip(CONTRASTS, ("#0072B2", "#976135", "#252525"))):
                delta, low, high = contrasts[name]
                ax.hlines(y, low, high, color=color, linewidth=1.2)
                ax.plot(delta, y, "o", color=color, ms=4)
            ax.axvline(0, color="#777777", lw=0.85)
            ax.set_yticks(range(3), LABELS[1:4] if col == 0 else [""] * 3)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(2.55, -0.55)
            ax.set_title(f"{role} · {task_name} (n={n})", loc="left")
            ax.grid(axis="x", color="#e7e9eb", linewidth=0.6)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.margins(x=0.12)
    fig.text(0.16, 0.955, f"Qwen3 {src} → {tgt} · 16× bit-packed", fontsize=11, va="top")
    fig.text(0.96, 0.955, "L4 · bf16", ha="right", va="top")
    fig.text(0.16, 0.885, "Dots show mean effects and lines show paired 95% intervals.",
             fontsize=8, color="#555555")
    fig.supxlabel("NLL difference versus unweighted (nats/token, lower is better)", y=0.055,
                  fontsize=9)
    # Methods:
    # 1. Pair each arm with the same source or receiver prompts and continuation targets.
    # 2. Subtract unweighted NLL using the dataset's token or item averaging rule.
    # 3. Resample whole prompts together across arms to obtain percentile intervals.
    fig.savefig(path, dpi=400, bbox_inches=None)
    if "render_check" in globals():
        print(render_check(fig, final_width_in=7.2, min_pt=7))
    plt.close(fig)


def main():
    if "apply_figure_style" in globals():
        apply_figure_style(sizes=(9, 8, 7))
    plt.rcParams.update({"font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "savefig.bbox": "standard"})
    lines = ["# Attention-weighted shared-cache ablation", "",
             "NVIDIA L4, bf16, rank 256, 16× packed payload. All four arms use the same prompts,",
             "byte budget, quantizer family, and top-eight source-layer selections. There is no",
             "selective recompute. Exact is each model's own uncompressed cache.", "",
             "Negative contrasts favor weighting. Intervals are pointwise 95% paired percentile",
             "bootstrap intervals from 10,000 prefix resamples. WikiText-2 pools tokens before",
             "exponentiating NLL for perplexity. CNN/DailyMail averages per-summary token NLL.",
             "The intervals describe variation across the scored prompts. They do not measure",
             "run-to-run variation or account for dependence among contiguous WikiText-2 chunks.", ""]
    for (src, tgt), (name, reference) in PAIRS.items():
        result = summarize(src, tgt, load_raw(name), load_raw(reference))
        figure = RESULTS / "figures" / f"{name}.png"
        plot(src, tgt, result, figure)
        lines += [f"## Qwen3 {src} → {tgt}", "", f"![Paired NLL contrasts](../figures/{figure.name})", ""]
        for (task, model), (quality, stats, _) in result.items():
            lines += [f"### {model.split('/')[-1]}, {TASKS[task][0]}", "",
                      "| Unweighted | Basis only | Bits only | Both | Exact |",
                      "|---:|---:|---:|---:|---:|",
                      "| " + " | ".join(f"{x:.4f}" for x in quality) + " |", "",
                      "| Contrast | Δ NLL | 95% interval |", "|---|---:|---:|"]
            for label, (delta, low, high) in stats.items():
                lines.append(f"| {label} | {delta:+.4f} | [{low:+.4f}, {high:+.4f}] |")
            lines.append("")
    (RESULTS / "tables" / "14_attention_ablation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
