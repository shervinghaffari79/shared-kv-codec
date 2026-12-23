"""Tables and the pre-set decisions for experiment 18 (two source models, predicted key length, a non-Qwen pair)."""
import json, math, sys
import numpy as np
rng = np.random.default_rng(0)

def ci(d):
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; N, W = R["needle"], R["wt2"]; names = list(W[0]["cond"]); eq, m1 = me["eq"], me["splits"][1]
    nll = lambda c: {"wikitext": np.array([r["cond"][c] for r in W]), **{k: np.array([r["cond"][c]["nll"] for r in v]) for k, v in N.items()}}
    print("=" * 120)
    print(f"== {path}: {' + '.join(me['srcs'])} -> {me['tgt']}, T={me['T']}, {me['gpu']}, {me['ncal_tokens']} calibration tokens, {me['elapsed_s'] / 60:.1f} min")
    print("a, b = sources in this order; stored bits per token:", me["bits_per_token"])
    print("\nexact match / answer NLL; WikiText-2 perplexity and share of the loss from dropping the pages that is recovered")
    print(f"{'cache':17s}{'wikitext (' + str(len(W)) + ')':>18s}" + "".join(f"{k + ' (' + str(len(v)) + ')':>18s}" for k, v in N.items()) + f"{'expl. var. K / V':>20s}")
    ex, dr = nll("exact")["wikitext"].mean(), nll("drop")["wikitext"].mean()
    for c in names:
        w = nll(c)["wikitext"].mean(); r2 = me["r2"].get(c)
        print(f"{c:17s}{math.exp(w):10.2f} {(dr - w) / (dr - ex):7.0%}" + "".join(
            f"{np.mean([r['cond'][c]['em'] for r in v]):11.0%}{np.mean([r['cond'][c]['nll'] for r in v]):7.2f}" for v in N.values()) +
            (f"{np.mean(r2['k']):13.3f} / {np.mean(r2['v']):.3f}" if r2 else ""))
    print("\npaired NLL differences [95% CI]; negative = first is better")
    def line(a, b):
        if a not in names or b not in names: return None
        A, B = nll(a), nll(b); D = {k: ci(A[k] - B[k]) for k in A}
        print(f"  {a + ' - ' + b:30s}" + "  ".join(f"{k} {'%+.3f [%+.3f, %+.3f]' % D[k]}" for k in D))
        return D
    verdict = lambda D: {k: D[k][2] < 0 for k in ("wikitext", "digits8") if k in D}
    word = lambda t: ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in t.items())
    singles = ["a16", "b16"][:len(me["srcs"])]
    if len(me["srcs"]) == 2:
        two = {o: line(f"{eq}.0", f"{o}.0") for o in ("a16", "b16", "a16w", "b16w")}
        line("a16b16.0", "a16.0"); line("a16b16.0", "b16.0"); line(f"{eq}.{m1}", f"a16.{m1}"); line(f"{eq}.{m1}", f"b16.{m1}")
    side = {(s, o): line(f"{s}.0", o) for s in singles for o in ("own.0", f"S{s}.0")}
    length = {(c, q): line(f"{c}.0_{q}", f"{c}.0") for c in dict.fromkeys(singles + [eq]) for q in ("len", "orc")}
    for c in dict.fromkeys(singles + [eq]): line(f"{c}.0", f"{c}.0_wrong")

    print("\ndecisions, fixed before the run (95% interval of the NLL difference below zero on WikiText-2 and on 8-digit passkeys, 0 exact layers)")
    if len(me["srcs"]) == 2:
        print(f"1. two sources: {eq}.0 must beat every single cache of at least the same size, also those read with 16 source layers")
        for o, D in two.items(): print(f"   against {o}.0: {word(verdict(D))}")
        print("   ->", "GO" if all(all(verdict(D).values()) for D in two.values()) else "NO-GO")
    if me["len_r2"]:
        c = singles[-1]; print(f"2. key length: {c}.0_len must beat {c}.0; {c}.0_orc is the upper bound; explained variance of the log length {me['len_r2'][c]:.2f}")
        for q in ("len", "orc"): print(f"   {q}: {word(verdict(length[(c, q)]))}")
        print("   ->", "GO" if all(verdict(length[(c, 'len')]).values()) else "NO-GO")
    print("3. text + cache: must beat the text alone and the cache alone")
    for (s, o), D in side.items(): print(f"   {s}.0 against {o}: {word(verdict(D))}")
    for s in singles: print(f"   {s} ->", "HOLDS" if all(all(verdict(side[(s, o)]).values()) for o in ("own.0", f"S{s}.0")) else "DOES NOT HOLD")
