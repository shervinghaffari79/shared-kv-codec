"""Tables and the pre-set decisions for experiment 22 (chunk caches: fixed table plus the first 64 tokens of every chunk). One file per model."""
import json, math, sys
import numpy as np

def ci(d):
    rng = np.random.default_rng(0); d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.percentile(m, [2.5, 97.5])
ALL = {}
for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; bad = {k: me.get(k) for k, v in (("gpu", "NVIDIA L4"), ("T", 4096), ("ncal", 300)) if me.get(k) != v}; q1, q2 = me["first"]
    print("=" * 130); print(f"== {path}: {me['tgt']}, T={me['T']}, {me['gpu']}, {me['elapsed_s'] / 60:.1f} min; milliseconds {me['ms']}; recomputed share {me['recomputed_share']}; table {me['table_mb_fp16']} MB in fp16")
    if bad: print("NOT COMPARABLE with the earlier results, no decision:", bad)
    D, N_ = R["text"], R["needle"]; arms = list(next(iter(D.values()))[0]["cond"]); x = lambda s, c: np.array([r["cond"][c] for r in D[s]]); y = lambda s, c, q: np.array([r["cond"][c][q] for r in N_[s]])
    print("\nperplexity and share recovered of the loss from dropping the pages; recall: exact match and answer NLL")
    print(f"{'arm':12s}" + "".join(f"{s + ' (' + str(len(v)) + ')':>20s}" for s, v in {**D, **N_}.items()))
    for c in arms: print(f"{c:12s}" + "".join(f"{math.exp(x(s, c).mean()):12.2f}{(x(s, 'drop').mean() - x(s, c).mean()) / (x(s, 'drop').mean() - x(s, 'exact').mean()):8.0%}" for s in D) + "".join(f"{y(s, c, 'em').mean():12.0%}{y(s, c, 'nll').mean():8.2f}" for s in N_))
    main, new = f"tab+re{q1}", f"surT+re{q1}"; print("\npaired NLL differences [95% CI], negative = first is better")
    def line(a, b):
        t = {s: ci(x(s, a) - x(s, b)) for s in D}; k = {s: ci(y(s, a, "nll") - y(s, b, "nll")) for s in N_}; pool = ci(np.concatenate([x(s, a) - x(s, b) for s in D]))
        print(f"  {a + ' - ' + b:22s}" + "  ".join(f"{s} {'%+.3f [%+.3f, %+.3f]' % v}" for s, v in {**t, 'all texts': pool, **k}.items())); return t, pool
    d = {b: line(main, b) for b in (f"re{q2}", f"re{q1}", f"sel{q1}", f"shift{q1}", f"sur+re{q1}", f"one+re{q1}", "exact")}; n = line(new, f"sur+re{q1}"); line(new, main); line(new, f"re{q2}"); line("tab", "sur"); line("sur", "naive"); line("tab", "naive")
    low = lambda b: all(v[2] < 0 for v in d[b][0].values()); near = lambda b: all(v[2] <= .005 for v in d[b][0].values())
    ok = [s for s in N_ if y(s, "exact", "em").mean() >= .8 and y(s, "naive", "em").mean() <= y(s, "exact", "em").mean() - .1]; print(f"\nrecall tests that can separate the methods (exact at least 80%, naive at least 10 points lower): {ok or 'none'}")
    V = {f"not worse than re{q2} on every text (at most +0.005)": near(f"re{q2}"), f"better than re{q1}, sel{q1} and shift{q1} on every text": low(f"re{q1}") and low(f"sel{q1}") and low(f"shift{q1}"),
         f"better than sur+re{q1} over all texts and not worse on any (at most +0.005)": d[f"sur+re{q1}"][1][2] < 0 and near(f"sur+re{q1}"),
         f"recall at most 5 points below re{q2} on every test that can separate": bool(ok) and all(y(s, main, "em").mean() >= y(s, f"re{q2}", "em").mean() - .05 for s in ok), f"table and re{q1} take less time than re{q2}": me["ms"]["table"] + me["ms"][f"re{q1}"] < me["ms"][f"re{q2}"]}
    W = {f"{new} better than sur+re{q1} on every text": all(v[2] < 0 for v in n[0].values())}
    if not bad: ALL[me["tgt"]] = (V, W)
    print("\ndecision, fixed before the run" if not bad else "\nconditions (no decision)"); [print(f"  {k}: {'pass' if v else 'fail'}") for k, v in {**V, "second question: " + next(iter(W)): next(iter(W.values()))}.items()]
if len(ALL) >= 2:
    print("\n" + "=" * 130); print("over both models:", main, "->", "GO" if all(all(v.values()) for v, _ in ALL.values()) else "NO-GO", "|", new, "->", "GO" if all(all(w.values()) for _, w in ALL.values()) else "NO-GO")
