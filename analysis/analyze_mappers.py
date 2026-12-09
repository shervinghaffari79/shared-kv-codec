"""Tables for the mapper comparison (experiments/05_mapper_comparison.py).

Question: does the shared basis (w>0) still help the receiver when the receiver
uses the strongest closed-form decoder (per-head ridge over the top-8 source
layers, Heo et al. / CacheBridge style), not just the 3-neighbour decoder?
"""
import json, sys

def metric(task):
    return "ppl" if task == "ppl" else "ans_nll"

def main(path):
    d = json.load(open(path))
    m = d["_meta"]
    src, tgt = [x.split("/")[-1] for x in m["models"]] if "models" in m else (m["src"], m["tgt"])
    print(f"== {path}: reader {src} -> receiver {tgt} (stage={m.get('stage')}, dtype={m.get('dtype')}, top-k={m.get('ksel')})")
    for task in ("ppl", "cnndm"):
        if task not in d:
            continue
        r, key = d[task], metric(task)
        g = lambda c, n: r.get(c, {}).get(n, {}).get(key)
        label = "WikiText-2 perplexity" if task == "ppl" else "CNN/DM summary NLL"
        print(f"\n-- {label} (lower is better)")
        print(f"  exact: reader {g('exact', src):.3f}  receiver {g('exact', tgt):.3f}   no prefix (receiver) {g('no prefix', tgt):.3f}")
        t3, t8 = g("transfer 3-neighbour", tgt), g("transfer per-head top-8", tgt)
        print(f"  uncompressed transfer to receiver: 3-neighbour {t3:.3f}   per-head top-8 {t8:.3f}")
        print(f"  {'budget':>6} {'w':>5} | {'reader':>8} | {'recv slot':>9} {'recv top8':>9} | gap closed (top8)")
        for ra in m["ratios"]:
            base8 = g(f"{ra}x w=0 top-8", tgt)
            for w in m["map_ws"]:
                rd, rs, r8 = g(f"{ra}x w={w} slot", src), g(f"{ra}x w={w} slot", tgt), g(f"{ra}x w={w} top-8", tgt)
                tref = min(t3, t8)
                gap = "" if float(w) == 0 or base8 is None or base8 == tref else f"{(base8 - r8) / (base8 - tref) * 100:5.0f}%"
                print(f"  {ra:>5}x {w:>5} | {rd:8.3f} | {rs:9.3f} {r8:9.3f} | {gap}")
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
