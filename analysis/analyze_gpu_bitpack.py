"""Format tables for experiments/11_gpu_bitpack_and_sinkfold.py (stdlib only)."""
import json, math, sys
from collections import defaultdict
from statistics import median

def summarize(path):
    d = json.load(open(path))
    meta = d["meta"]
    src = meta["source"].split("/")[-1]; tgt = meta["target"].split("/")[-1]
    print(f"== {src} -> {tgt}  ({path}, {meta['gpu']}, {meta['dtype']}, T=1024)")

    by_key = defaultdict(list)
    for s in d["samples"]:
        by_key[(s["task"], s["method"], s["rho"])].append(s)

    order_methods = ["exact", "cpu_packed16", "gpu_packed16_sinkfold", "gpu_packed16_sinkfold_rankdis", "full_width_fast"]

    for task, tlabel in (("wikitext", "WikiText-2 perplexity"), ("cnndm", "CNN/DailyMail summary NLL")):
        print(f"\n-- {tlabel}")
        print(f"  {'method':30s} {'rho':>5s} {'quality':>9s} {'e2e p50':>9s} {'recv p50':>9s} {'recv+1Gbps':>11s} {'bytes':>11s}")
        keys_task = sorted([k for k in by_key if k[0] == task],
                           key=lambda k: (order_methods.index(k[1]) if k[1] in order_methods else 99, k[2]))
        for (_, method, rho) in keys_task:
            rows = by_key[(task, method, rho)]
            if task == "wikitext":
                qual = math.exp(sum(r["nll"] for r in rows) / sum(r["scored_tokens"] for r in rows))
            else:
                vals = [r["nll"] / r["scored_tokens"] for r in rows]
                qual = sum(vals) / len(vals)
            e2e = float(median([r["elapsed_ms"] for r in rows]))
            recv = float(median([r["receiver_only_ms"] for r in rows]))
            bmed = int(median([r["bytes"] for r in rows]))
            # Simulated cold remote fetch at 1 Gbps (= 125,000 bytes/ms) instead of warm local page-cache read
            read_med = float(median([r["stages_ms"].get("read", 0.0) for r in rows]))
            net_1gbps = (recv - read_med + bmed / 125_000.0) if bmed > 0 else recv
            print(f"  {method:30s} {rho:5.0%} {qual:9.3f} {e2e:8.1f}ms {recv:8.1f}ms {net_1gbps:10.1f}ms {bmed:11,d}")

        print("  Median stage breakdown at rho=30% (ms):")
        for m in ("cpu_packed16", "gpu_packed16_sinkfold", "gpu_packed16_sinkfold_rankdis", "full_width_fast"):
            rows = by_key.get((task, m, 0.3))
            if not rows:
                continue
            stage_names = list(rows[0]["stages_ms"].keys())
            parts = ", ".join(f"{sn}={median([r['stages_ms'][sn] for r in rows]):.1f}" for sn in stage_names)
            print(f"    {m:30s}: {parts}")
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
