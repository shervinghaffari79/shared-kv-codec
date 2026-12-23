"""Tables and the pre-set decision for experiment 17 (store only what the text does not predict)."""
import json, math, sys
import numpy as np
rng = np.random.default_rng(0)

def ci(d):
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; N = R["needle"]
    S = {k: v for k, v in N.items()}; W = R["wt2"]; names = list(W[0]["cond"])
    nll = lambda c: {"wikitext": np.array([r["cond"][c] for r in W]), **{k: np.array([r["cond"][c]["nll"] for r in v]) for k, v in S.items()}}
    print("=" * 110)
    print(f"== {path}: {me['src']} -> {me['tgt']}, T={me['T']}, {me['gpu']}, {me['ncal_tokens']} calibration tokens, {me['elapsed_s'] / 60:.1f} min")
    L = len(me["text_r2"]) // 2
    print(f"share of the source's variance that its text predicts: K {np.mean(me['text_r2'][:L]):.2f}, V {np.mean(me['text_r2'][L:]):.2f} (mean over layers)")
    print("stored bits per token:", me["bits_per_token"])
    print("\nexact match / answer NLL; WikiText-2 perplexity and share of the loss from dropping the pages that is recovered")
    print(f"{'cache':16s}{'wikitext (' + str(len(W)) + ')':>18s}" + "".join(f"{k + ' (' + str(len(v)) + ')':>18s}" for k, v in S.items()) + f"{'expl. var. K / V':>20s}")
    ex, dr = nll("exact")["wikitext"].mean(), nll("drop")["wikitext"].mean()
    for c in names:
        w = nll(c)["wikitext"].mean(); r2 = me["r2"].get(c)
        print(f"{c:16s}{math.exp(w):10.2f} {(dr - w) / (dr - ex):7.0%}" + "".join(
            f"{np.mean([r['cond'][c]['em'] for r in v]):11.0%}{np.mean([r['cond'][c]['nll'] for r in v]):7.2f}" for v in S.values()) +
            (f"{np.mean(r2['k']):13.3f} / {np.mean(r2['v']):.3f}" if r2 else ""))
    print("\npaired NLL differences [95% CI]; negative = first is better")
    rates = sorted({int(c[3:].split(".")[0]) for c in names if c.startswith("cur") and "wrong" not in c}); m1 = max(int(c.split(".")[1]) for c in names if c.startswith("own"))
    def line(a, b):
        if a not in names or b not in names: return
        A, B = nll(a), nll(b)
        print(f"  {a + ' - ' + b:26s}" + "  ".join(f"{k} {'%+.3f [%+.3f, %+.3f]' % ci(A[k] - B[k])}" for k in A))
    for m in (0, m1):
        for r in rates:
            line(f"rem{r}.{m}", f"cur{r}.{m}"); line(f"rem{r}.{m}", f"full{r}.{m}"); line(f"full{r}.{m}", f"cur{r}.{m}")
            line(f"remslot{r}.{m}", f"cur{r}.{m}")
        for a, b in zip(rates[1:], rates): line(f"rem{a}.{m}", f"cur{b}.{m}")     # half the size against the current cache
    for r in rates: line(f"rem{r}.0", f"rem{r}.0_wrong")
    print("\ndecision, fixed before the run: with 0 exact layers, at the same size, the remainder cache must beat the current cache\n"
          "(95% interval of the NLL difference below zero) on WikiText-2 and on 8-digit passkeys, at two or more of the three sizes")
    good = 0
    for r in rates:
        if f"rem{r}.0" not in names: continue
        A, B = nll(f"rem{r}.0"), nll(f"cur{r}.0"); t = {k: ci(A[k] - B[k])[2] < 0 for k in ("wikitext", "digits8")}
        good += all(t.values()); print(f"  {r}x: " + ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in t.items()))
    print("  ->", "GO" if good >= 2 else "NO-GO")
