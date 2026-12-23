"""Tables and the pre-set decision for experiment 19 (page summaries + text + 16x cache, measured times)."""
import json, math, sys
import numpy as np
rng = np.random.default_rng(0)

def ci(d):
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; N, W = R["needle"], R["wt2"]; names = list(W[0]["cond"]); t = me["time_ms"]["arms"]; bm = max(me["budgets"])
    nll = lambda c: {"wikitext": np.array([r["cond"][c] for r in W]), **{k: np.array([r["cond"][c]["nll"] for r in v]) for k, v in N.items()}}
    print("=" * 120)
    print(f"== {path}: {me['src']} -> {me['tgt']}, T={me['T']}, {me['gpu']}, {me['ncal_tokens']} calibration tokens, {me['elapsed_s'] / 60:.1f} min")
    s, z, b = me["bytes_per_token"], me["summary_bytes_per_token"], me["receiver_bytes_per_token"]
    print(f"stored per token: codes {s} B + summaries {z:.0f} B = {(s + z) / b:.1%} of the receiver's cache ({b} B); source prefill + encoding {me['time_ms']['source']:.0f} ms (not in the times below)")
    print("\ntime to the first answer token (ms, share of a full prefill), exact match / answer NLL, WikiText-2 perplexity and share of the loss recovered")
    print(f"{'arm':14s}{'time':>16s}{'wikitext (' + str(len(W)) + ')':>18s}" + "".join(f"{k + ' (' + str(len(v)) + ')':>18s}" for k, v in N.items()))
    ex, dr = nll("exact")["wikitext"].mean(), nll("drop")["wikitext"].mean()
    for c in names:
        w = nll(c)["wikitext"].mean()
        print(f"{c:14s}{t[c]:9.0f} {t[c] / t['exact']:6.0%}{math.exp(w):10.2f} {(dr - w) / (dr - ex):7.0%}" + "".join(
            f"{np.mean([r['cond'][c]['em'] for r in v]):11.0%}{np.mean([r['cond'][c]['nll'] for r in v]):7.2f}" for v in N.values()))
    print("\nshare of prompts whose needed page is among the chosen ones, summaries mapped with (J) and without (S) the text")
    for q in [me["n_rc"]] + [max(1, round(x * me["pages"])) for x in me["budgets"]]:
        print(f"  best {q:3d} of {me['pages']}: " + "  ".join(f"{k} J {np.mean([r['rank']['J'] < q for r in v]):.0%} S {np.mean([r['rank']['S'] < q for r in v]):.0%}" for k, v in N.items()))
    print("\npaired NLL differences [95% CI]; negative = first is better")
    def line(a, c):
        if a not in names or c not in names: return None
        A, C = nll(a), nll(c); D = {k: ci(A[k] - C[k]) for k in A}
        print(f"  {a + ' - ' + c:24s}" + "  ".join(f"{k} {'%+.3f [%+.3f, %+.3f]' % D[k]}" for k in D)); return D
    m = f"J{me['m1']}"; g = f"@{bm:g}"
    full = line("J+r4", "rc" + g); part = line("J+r4" + g, "rc" + g)
    for x in me["budgets"]:
        q = f"@{x:g}"; line("J" + q, "own" + q); line("J" + q, "rc" + q); line(m + q, "J" + q); line("J+r4" + q, "J" + q)
    line("J", "S"); line("J+r4", "J"); line("J+r4", "r4"); line("J", "J" + g)
    print(f"\ndecisions, fixed before the run, against the page method of experiment 13 with the same first pages (rc{g}), all needed")
    lim = {"wikitext": 0.02, "digits8": 0.10, "multi": 0.10}
    a = {"WikiText-2 loss lower (interval below 0)": full["wikitext"][2] < 0, "digits8 loss at most 0.10 higher (upper bound)": full["digits8"][2] < .1,
         "multi loss at most 0.10 higher (upper bound)": full["multi"][2] < .1, "not slower": t["J+r4"] <= t["rc" + g]}
    c = {f"{k} loss at most {v:.2f} higher (upper bound)": part[k][2] < v for k, v in lim.items()} | {"at most 70% of the time": t["J+r4" + g] <= .7 * t["rc" + g]}
    for nm, v in (("A. better quality, J+r4 (all pages)", a), (f"B. faster, J+r4{g} (the same pages)", c)):
        print(f"  {nm}: " + "; ".join(f"{k}: {'pass' if x else 'fail'}" for k, x in v.items())); print("   ->", "GO" if all(v.values()) else "NO-GO")
