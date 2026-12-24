"""Tables for experiment 15. Usage: python analysis/analyze_receiver_side.py results/raw/receiver_side_*.json"""
import json, math, re, sys
import numpy as np

rng = np.random.default_rng(0)

def ci(x, n=5000):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"

for path in sys.argv[1:]:
    d = json.load(open(path)); m = d["meta"]; L, mac = m["layers"], m["macs"]
    print(f"\n{'=' * 110}\n== {path}: {m['src'].split('/')[-1]} -> {m['tgt'].split('/')[-1]}, T={m['T']}, {m['gpu']}, "
          f"{m['ncal_tokens']} calibration tokens, {m['elapsed_s'] / 60:.1f} min{' (SMOKE)' if m['smoke'] else ''}")

    def cost(c):
        """Receiver compute as a share of its prefill, from parameter counts (attention cost ignored); not a latency."""
        if c == "exact": return 1.0
        if c == "drop": return 0.0
        k = int(x.group(1)) if (x := re.search(r"(?:own|joint|S_ex)(\d+)", c)) else 0
        per = (0 if c.startswith("own") else mac["source"]) + (0 if c.startswith("S") else mac["embed"] * (1.5 if "0p2" in c else 1) if k == 0 else mac["state"])
        return k / L + (L - k) / L * per / mac["layer"] + (m["rho"] if "+rc" in c else 0)

    print("\nexplained variance of the receiver's K / V (mean over the predicted layers, on the calibration text)")
    for n, r in m["r2"].items(): print("  " + f"{n:9s}" + "  ".join(f"{ {'k': 'K before norm', 'p': 'K after norm', 'v': 'V'}[x]} {np.mean(v):.3f}" for x, v in r.items()))
    sets = {k: [r["cond"] for r in v] for k, v in d["needle"].items()}
    wt = [r["cond"] for r in d["wt2"]]
    names = list(wt[0])
    print("\nexact match / right answer among 10 (chance 10%) / answer NLL; WikiText-2 perplexity")
    print(f"{'condition':24s}{'compute':>8s}" + "".join(f"{k + ' (' + str(len(v)) + ')':>22s}" for k, v in sets.items()) + f"{'wikitext (' + str(len(wt)) + ')':>16s}")
    for c in names:
        print(f"{c:24s}{cost(c):8.0%}" + "".join(f"{np.mean([x[c]['em'] for x in v]):8.0%}{np.mean([x[c]['pick'] == 0 for x in v]):6.0%}{np.mean([x[c]['nll'] for x in v]):8.2f}" for v in sets.values())
              + f"{math.exp(np.mean([x[c] for x in wt])):16.2f}")
    nl = lambda c: np.mean([x[c] for x in wt])
    print("\nshare of the WikiText loss from dropping the pages that each cache recovers (exact = 100%)")
    print("  " + "  ".join(f"{c} {(nl('drop') - nl(c)) / (nl('drop') - nl('exact')):.0%}" for c in names if c not in ("exact", "drop")))
    print("\npaired NLL differences [95% CI]; negative = first is better")
    sp = m["splits"]; rc = sorted({x.group(1) for c in names if (x := re.match(r"joint(\d+)\+rc", c))})
    pairs = [("S", "S_post"), ("S_var", "S_post")] + [x for k in sp for x in ((f"joint{k}", f"own{k}"), (f"joint{k}", f"S_ex{k}" if k else "S"), (f"joint{k}", f"joint{k}_wrong"))]
    pairs += [("S+rc10_surp2", "S+rc10_rand"), ("S+rc10_surp2", "S+rc10_surp")] + [x for k in rc for x in ((f"joint{k}+rc10_surp2", f"joint{k}+rc10_rand"), (f"joint{k}+rc10_surp2", f"own{k}+rc10_surp2"))]
    pairs += [("joint0p2", "joint0"), ("S", "S_plain")] + [(f"{n}{k}", f"{n}{k}_plain") for k in sp for n in ("own", "joint")]
    top = max(sp)                                        # few exact layers with the other model's cache vs many without it
    pairs += [(f"joint{k}", f"own{top}") for k in ["0p2"] + sp if k != top] + [(f"{n}+rc10_surp", f"{n}+rc10_rand") for n in ["S"] + [f"joint{k}" for k in rc]]
    pairs += [(f"joint{k}+rc10_surp", f"own{top}") for k in rc]
    for a, b in pairs:
        if a not in names or b not in names: continue
        cells = [f"{k} {ci([x[a]['nll'] - x[b]['nll'] for x in v])}" for k, v in sets.items()] + [f"wikitext {ci([x[a] - x[b] for x in wt])}"]
        print(f"{a + ' - ' + b:38s}" + "  ".join(cells))
    print("\nshare of the needle sentence that each 10% rule recomputes: " + "  ".join(
        f"{k}: " + ", ".join(f"{r} {np.mean([x['covered'][r] for x in v]):.0%}" for r in ("rand", "surp", "surp2")) for k, v in d["needle"].items()))
