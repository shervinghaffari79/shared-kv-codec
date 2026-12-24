"""Tables for experiment 16 (cross-model drafting, stage A): accepted draft tokens and the go / no-go of docs/experiment_plan.md."""
import json, sys
import numpy as np

KS = (8, 16, 32, 64)
rng = np.random.default_rng(0)

def ci(d):
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5])

for path in sys.argv[1:]:
    R = json.load(open(path)); me = R["meta"]; S = R["sets"]
    print("=" * 110)
    print(f"== {path}: {me['src']} -> {me['tgt']}, T={me['T']}, {me['gpu']}, {me['dtype']}, {me['elapsed_s'] / 60:.1f} min")
    print("accepted = draft tokens equal to normal greedy decoding before the first difference (one round, offline; no timing)")
    for kind, rows in S.items():
        short = kind in me["short"]; names = [c for c in rows[0]["cond"] if c != "exact"]
        acc = {c: np.array([r["cond"][c]["acc"] for r in rows]) for c in names}
        n = np.array([r["n"] for r in rows])
        print(f"\n{kind} ({len(rows)} prompts), " + (f"short answers, mean length {n.mean():.1f}" if short else f"{me['new']} tokens drafted"))
        print(f"  {'draft':14s}{'median':>8s}" + "".join(f"{'mean K=' + str(k):>11s}" for k in KS[: 1 if short else 4]) + f"{'none':>8s}{'all':>8s}{'agree':>8s}   mean difference to source [95% CI]")
        for c in names:
            a = acc[c]; d = ci(a - acc["source"])
            print(f"  {c:14s}{np.median(a):8.1f}" + "".join(f"{np.minimum(a, k).mean():11.1f}" for k in KS[: 1 if short else 4]) +
                  f"{(a == 0).mean():8.0%}{(a == n).mean():8.0%}{np.mean([r['cond'][c]['agree'] for r in rows]):8.2f}" + ("" if c == "source" else f"   {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"))
        for c in rows[0]["verify"]:
            v = [r["verify"][c] for r in rows]; g = [x["gap"] for x in v if not x["same"]]
            print(f"  verified output of {c} equals normal decoding: {sum(x['same'] for x in v)}/{len(v)}" + (f"; top-2 logit gaps at the differences: {g}" if g else ""))
    print("\ngo / no-go, fixed before the run: median >= 8 and longer than the source's own draft, on WikiText-2 and CNN/DailyMail")
    J = [c for c in S["wikitext"][0]["cond"] if c.startswith("joint") and "wrong" not in c]
    for c in J:
        ok = []
        for kind in ("wikitext", "cnndm"):
            a, s = ([r["cond"][x]["acc"] for r in S[kind]] for x in (c, "source"))
            lo = ci(np.subtract(a, s))[1]; ok.append(np.median(a) >= 8 and lo > 0)
            print(f"  {c:10s}{kind:10s} median {np.median(a):.1f} ({'pass' if np.median(a) >= 8 else 'fail'}), lower bound against source {lo:+.1f} ({'pass' if lo > 0 else 'fail'})")
        print(f"  {c}: {'GO' if all(ok) else 'NO-GO'}" + ("" if c == "joint0" else "   (not the pre-set condition, for information)"))
