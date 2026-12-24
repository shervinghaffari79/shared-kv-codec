"""Tables and the pre-set decisions for experiment 21 (free draft cache, compute-assisted storage, context correction by a small model)."""
import json, math, sys
import numpy as np
rng = np.random.default_rng(0)

def ci(d):
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

def verdict(T):
    if diff: return
    print("\ndecision, fixed before the run"); [print(f"  {k}: {'pass' if v else 'fail'}") for k, v in T.items()]; print("   ->", "GO" if all(T.values()) else "NO-GO")

for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; print("=" * 120)
    diff = {k: me.get(k) for k, v in (("gpu", "NVIDIA L4"), ("T", 4096), ("ncal", 300)) if me.get(k) != v}  # the setting of experiment 20
    if diff: print(f"NOT COMPARABLE with the earlier results, no decision: {diff}")
    print(f"== {path}: {me['idea']}, {me['src'] or 'one model'} -> {me['tgt']}, T={me['T']}, {me['gpu']}, {me['elapsed_s'] / 60:.1f} min")
    for k in ("ms", "r2", "left_over", "bits_per_token", "captured", "chunk", "near"):
        if k in me: print(f"{k}: {me[k]}")
    if me["idea"] == "draft":
        D = R["sets"]; names = list(next(iter(D.values()))[0]["cond"]); f = lambda s, c, q="t4": np.array([r["cond"][c][q] for r in D[s]])
        for q, t in (("t4", "tokens per pass of the large model, drafts of 4"), ("t8", "the same, drafts of 8"), ("agree", "share of draft tokens equal to the large model's")):
            print(f"\n{t}\n{'draft cache':14s}" + "".join(f"{s + ' (' + str(len(v)) + ')':>16s}" for s, v in D.items()))
            for c in names: print(f"{c:14s}" + "".join(f"{f(s, c, q).mean():16.2f}" for s in D))
        print("\ntokens per pass (4) relative to the draft model's own cache [95% CI]")
        rel = {c: {s: ci(f(s, c) - f(s, "own")) for s in D} for c in names if c != "own"}
        for c in rel: print(f"  {c:12s}" + "  ".join(f"{s} {'%+.2f [%+.2f, %+.2f]' % rel[c][s]}" for s in D))
        docs = [s for s in ("cnndm", "squad", "digits8") if s in D]; best = "J+r"
        w = ci(np.concatenate([f(s, best) - f(s, "win") for s in docs])); share = np.mean([f(s, best).mean() / f(s, "own").mean() for s in D])
        print(f"\n  {best}: {share:.0%} of the own cache's tokens per pass on average over the sets; against the window on {', '.join(docs)}: {'%+.2f [%+.2f, %+.2f]' % w}")
        verdict({f"{best} keeps at least 95% of the own cache's tokens per pass": share >= .95, f"{best} beats the window where the answer is in the document": w[1] > 0,
                 "encoding and mapping take at most half of the draft model's prefill": me["ms"]["encode_and_map"] <= .5 * me["ms"]["draft_prefill"]}); continue
    D, N = R["text"], R["needle"]; names = list(next(iter(D.values()))[0]["cond"]); dk = list(N)[0]
    nll = lambda c: {**{k: np.array([r["cond"][c] for r in v]) for k, v in D.items()}, **{k: np.array([r["cond"][c]["nll"] for r in v]) for k, v in N.items()}}
    print("\nperplexity and share of the loss from dropping the pages that is recovered; exact match / answer NLL")
    print(f"{'arm':14s}" + "".join(f"{k + ' (' + str(len(v)) + ')':>20s}" for k, v in {**D, **N}.items())); ex, dr = nll("exact"), nll("drop")
    for c in names:
        x = nll(c); print(f"{c:14s}" + "".join(f"{math.exp(x[k].mean()):12.2f} {(dr[k].mean() - x[k].mean()) / (dr[k].mean() - ex[k].mean()):7.0%}" for k in D) + "".join(f"{np.mean([r['cond'][c]['em'] for r in v]):13.0%}{x[k].mean():7.2f}" for k, v in N.items()))
    print("\npaired NLL differences [95% CI]; negative = first is better")
    def line(a, b):
        A, B = nll(a), nll(b); d = {k: ci(A[k] - B[k]) for k in A}; print(f"  {a + ' - ' + b:26s}" + "  ".join(f"{k} {'%+.3f [%+.3f, %+.3f]' % d[k]}" for k in d)); return d
    if me["idea"] == "part":
        a, b, c = line("p9_128", "text_32"), line("p9_128", "p9"), line("p9_128", "text_128")
        for x, y in (("p9_64", "text_32"), ("p9_256", "text_64"), ("p9_512", "text_128"), ("p4_128", "text_64"), ("p4_256", "text_128"), ("p9_128", "p4_128")): line(x, y)
        verdict({f"p9_128 not worse than text_32 on {k}": a[k][2] < (.05 if k == dk else .005) for k in a} | {f"p9_128 beats p9 without storage on {k}": b[k][2] < 0 for k in D} | {f"p9_128 beats text_128 on {k}": c[k][2] < 0 for k in D})
    if me["idea"] == "ctx":
        q0, q1 = sorted((c for c in names if c.startswith("re") and c[2:].isdigit()), key=lambda c: int(c[2:]))
        a, b, w = line("ctx", "mean"), line("ctx", q1), line("ctx", "ctx wrong")
        for x, y in (("ctx", q0), ("ctx", "ridge"), ("mean", "naive"), ("mean", q0), (f"ctx+{q0}", q1), (f"mean+{q0}", q1)): line(x, y)
        verdict({f"ctx beats the fixed shift on {k}": a[k][2] < 0 for k in D} | {f"ctx beats {q1} (similar cost) on {k}": b[k][2] < 0 for k in D} | {f"ctx beats the change of another document on {k}": w[k][2] < 0 for k in D})
