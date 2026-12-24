"""Tables and the pre-set decisions for experiment 20 (screening of four ideas)."""
import json, math, sys
import numpy as np
rng = np.random.default_rng(0)

def ci(d):
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; D = {k: v for k, v in R["text"].items() if v}; N = R["needle"]; names = list(next(iter(D.values()))[0]["cond"]); I = me["idea"]
    nll = lambda c: {**{k: np.array([r["cond"][c] for r in v]) for k, v in D.items()}, **{k: np.array([r["cond"][c]["nll"] for r in v]) for k, v in N.items()}}
    print("=" * 120)
    print(f"== {path}: {I}, {me['src'] or 'one model'} -> {me['tgt']}, T={me['T']}, {me['gpu']}, {me['elapsed_s'] / 60:.1f} min")
    for k in ("state_r2", "bits_per_token", "small_cache_bits_per_token", "r2", "prior", "value_error_by_layer", "chunk", "checks"):
        if k in me: print(f"{k}: {me[k]}")
    print("\nperplexity and share of the loss from dropping the pages that is recovered; exact match / answer NLL")
    print(f"{'arm':14s}" + "".join(f"{k + ' (' + str(len(v)) + ')':>20s}" for k, v in {**D, **N}.items()))
    ex, dr = nll("exact"), nll("drop")
    for c in names:
        x = nll(c)
        print(f"{c:14s}" + "".join(f"{math.exp(x[k].mean()):12.2f} {(dr[k].mean() - x[k].mean()) / (dr[k].mean() - ex[k].mean()):7.0%}" for k in D) +
              "".join(f"{np.mean([r['cond'][c]['em'] for r in v]):13.0%}{x[k].mean():7.2f}" for k, v in N.items()))
    print("\npaired NLL differences [95% CI]; negative = first is better")
    def line(a, b):
        A, B = nll(a), nll(b); d = {k: ci(A[k] - B[k]) for k in A}
        print(f"  {a + ' - ' + b:26s}" + "  ".join(f"{k} {'%+.3f [%+.3f, %+.3f]' % d[k]}" for k in d)); return d
    dk = list(N)[0]; T = {}
    if I == "depth":
        jm, q, h = f"a16.{me['half']}", f"low{me['quarter']}+J", f"low{me['half']}+J"
        a, b = line("dp2", jm), line("dp4", q); line("dp2", h); line("dp2g", "dp2"); line("top", jm); line("dp2", "J"); line("dp4", jm)
        T = {f"dp2 beats {jm} (same latency) on WikiText-2": a["wikitext"][2] < 0, "and on 8 digits": a[dk][2] < 0}
        T2 = {f"dp4 beats {q} (same latency) on WikiText-2": b["wikitext"][2] < 0, "and on 8 digits": b[dk][2] < 0}
        rules = [("two devices", T), ("four devices", T2)]
    if I == "depthctl":
        jm = f"a16.{me['half']}"; w = line("dp2", "dp2 wrong"); line("dp2 wrong", "exact"); line("dp2 mean", "exact"); e = line("dp2g", "exact"); line("dp2", "exact"); b = line("dp2", jm); line("dp2", f"low{me['half']}+J"); line("dp2g wrong", "exact")
        rules = [("the WikiText-2 score of dp2 is about this document", {"dp2 beats dp2 wrong on every text": all(w[k][2] < 0 for k in D)}),
                 ("it carries over to text the map was not fitted on", {f"dp2 beats {jm} on {k}": b[k][2] < 0 for k in ("code", "german")}),
                 ("dp2g better than exact is an effect of the calibration text", {"below exact on WikiText-2": e["wikitext"][2] < 0, "but not on code or German": all(e[k][2] >= 0 for k in ("code", "german"))})]
    if I == "diff":
        r1 = {r: line(f"small{2 * r}", f"none{r}") for r in (32, 64)}; r2 = {r: line(f"small{r}", f"text{r}") for r in (64, 128)}
        for r in (32, 64, 128): line(f"small{r}", f"none{r}"); line(f"text{r}", f"none{r}")
        z = line("small64", "map only")
        T = {f"small{2 * r} not worse than none{r} (WikiText-2 < +0.005, digits < +0.05)": d["wikitext"][2] < .005 and d[dk][2] < .05 for r, d in r1.items()}
        T |= {f"small{r} beats text{r} on WikiText-2": d["wikitext"][2] < 0 for r, d in r2.items()} | {"small64 beats the map alone on WikiText-2": z["wikitext"][2] < 0}; rules = [("half the bits, all needed", T)]
    if I == "adapt":
        n = max(me["ns"]); a = line(f"A{n}", f"P{n}")
        ms = {x: line(f"A{x}", f"M{x}") for x in me["ns"]}
        for x in me["ns"]: line(f"P{x}", "J"); line(f"A{x}", f"P{x}")
        T = {f"A{n} beats P{n} on {k}": a[k][2] < 0 for k in ("code", "german") if k in a} | {f"A{n} beats the mean shift M{n} on {k}": ms[n][k][2] < 0 for k in ("code", "german") if k in a} | {"not worse on WikiText-2 (< +0.005)": a["wikitext"][2] < .005}; rules = [("adaptation, all needed", T)]
    if I == "chunk":
        re = next(c for c in names if c.startswith("re")); a, b = line("ridge", "naive"), line("ridge", re); line("ridge", "mean"); line("mean", "naive"); line(re, "naive"); line(f"ridge+{re}", re)
        w = {c: nll(c)["wikitext"].mean() for c in names}; share = (w["naive"] - w["ridge"]) / (w["naive"] - w["exact"]); print(f"  ridge closes {share:.0%} of the gap between naive and exact on WikiText-2")
        T = {"ridge beats naive on WikiText-2": a["wikitext"][2] < 0, "closes at least half of the gap": share >= .5, f"not worse than {re} (< +0.005)": b["wikitext"][2] < .005}; rules = [("correction without the model, all needed", T)]
    print("\ndecision, fixed before the run")
    for nm, t in rules: print(f"  {nm}: " + "; ".join(f"{k}: {'pass' if v else 'fail'}" for k, v in t.items())); print("   ->", ("yes" if all(t.values()) else "no") if I == "depthctl" else "GO" if all(t.values()) else "NO-GO")
