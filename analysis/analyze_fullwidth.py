"""Full-width top-k uncompressed transfer vs the mapper-comparison results.

Usage: analyze_fullwidth.py fw_X.json m_X.json [fw_Y.json m_Y.json ...]
The refitted 3-neighbour map must reproduce the mapper run's "transfer 3-neighbour" (consistency check).
"""
import json, sys
from collections import Counter

def main(fw_path, m_path):
    fw, m = json.load(open(fw_path)), json.load(open(m_path))
    meta = fw["_meta"]; tgt = meta["tgt"].split("/")[-1]; src = meta["src"].split("/")[-1]; k = meta["ksel"]
    print(f"== {src} -> {tgt}   ({fw_path} + {m_path})")
    ch = Counter(meta["chosen"].values())
    print("   tuned ridge (per target layer and tensor):", ", ".join(f"{lam:g}: {n}" for lam, n in sorted(ch.items())))
    for task, key, label in (("ppl", "ppl", "WikiText-2 perplexity"), ("cnndm", "ans_nll", "CNN/DM summary NLL")):
        if task not in fw: continue
        f = lambda cfg: fw[task].get(cfg, {}).get(tgt, {}).get(key)
        g = lambda cfg: m[task].get(cfg, {}).get(tgt, {}).get(key)
        rows = [
            ("exact (receiver's own cache)", g("exact")),
            ("no prefix", g("no prefix")),
            ("uncompressed: 3-neighbour (mapper run)", g("transfer 3-neighbour")),
            ("uncompressed: 3-neighbour (refit, check)", f("transfer 3-neighbour (refit)")),
            (f"uncompressed: per-head top-{k}", g(f"transfer per-head top-{k}")),
            (f"uncompressed: full-width top-{k}, ridge 1e-3", f(f"transfer full-width top-{k} ridge 1e-3")),
            (f"uncompressed: full-width top-{k}, ridge tuned", f(f"transfer full-width top-{k} ridge tuned")),
        ]
        for ra in m["_meta"]["ratios"]:
            for w in m["_meta"]["map_ws"]:
                rows.append((f"compressed {ra}x, w={w}, top-{k} decoder", g(f"{ra}x w={w} top-{k}")))
        print(f"\n-- {label} (lower is better)")
        for name, v in rows:
            print(f"  {name:48s} {'' if v is None else f'{v:.3f}'}")
    print()

if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        main(a[i], a[i + 1])
