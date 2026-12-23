"""Tables for experiment 14 (passkey-loss diagnosis). Usage: python analysis/analyze_passkey.py results/raw/passkey_*.json"""
import json, math, sys
from pathlib import Path
import numpy as np

rng = np.random.default_rng(0)

def ci(x, n=5000):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])

def rank(x): return np.argsort(np.argsort(x)).astype(float)

def spearman(a, b, n=5000):
    a, b = np.asarray(a), np.asarray(b)
    r = np.corrcoef(rank(a), rank(b))[0, 1]
    p = np.mean([abs(np.corrcoef(rank(a), rng.permutation(rank(b)))[0, 1]) >= abs(r) for _ in range(n)])
    return r, p

REF13 = {"Qwen3-4B": "paged_qwen3_0.6b_4b", "Qwen2.5-7B": "paged_qwen25_1.5b_7b", "Meta-Llama-3.1-8B": "paged_llama_1b_8b"}

for path in sys.argv[1:]:
    d = json.load(open(path)); m = d["meta"]
    print(f"\n{'=' * 100}\n== {path}: {m['src'].split('/')[-1]} -> {m['tgt'].split('/')[-1]}, T={m['T']}, {m['dtype']}, {m['gpu']}, "
          f"{m.get('elapsed_s', 0) / 60:.1f} min{' (SMOKE)' if m['smoke'] else ''}")
    for kind, rows in d["needle"].items():
        n = len(rows); C = lambda c, k: np.array([r["cond"][c][k] for r in rows])
        print(f"\n-- {kind}: {n} prompts. EM = exact match; choice = right answer among 10 (chance 10%); alt = picks the swapped passkey")
        print(f"{'condition':16s}{'EM':>8s}{'choice':>8s}{'alt':>7s}{'NLL':>8s}   NLL minus dropped pages [95% CI]")
        for c in rows[0]["cond"]:
            pick = C(c, "pick"); dn = ci(C(c, "nll") - C("drop", "nll"))
            print(f"{c:16s}{C(c, 'em').mean():8.1%}{(pick == 0).mean():8.1%}{(pick == 1).mean():7.1%}{C(c, 'nll').mean():8.3f}"
                  + ("" if c in ("drop", "source") else f"   {dn[0]:+.3f} [{dn[1]:+.3f}, {dn[2]:+.3f}]"))
        print("passkey evidence reaching the receiver: log-odds(true vs swapped), true document minus swapped document [95% CI]")
        for h in ("raw", "q16"):
            e = ci(C(h, "margin") - C(f"{h}_swap", "margin")); print(f"  {h}: {e[0]:+.2f} nats [{e[1]:+.2f}, {e[2]:+.2f}]")
        e = ci(2 * C("exact", "margin")); print(f"  exact (2 x its own margin, for scale): {e[0]:+.2f} nats [{e[1]:+.2f}, {e[2]:+.2f}]")
        E = lambda h, x, k: np.mean([r["err"][h][x][k] for r in rows])
        print("relative squared error at the needle / rest of the middle:")
        for h in rows[0]["err"]: print(f"  {h:10s} K {E(h, 'K', 'needle'):.3f} / {E(h, 'K', 'rest'):.3f}   V {E(h, 'V', 'needle'):.3f} / {E(h, 'V', 'rest'):.3f}")
        print("what the receiver answers, first prompts (true passkey -> exact | raw | q16 | q16_digit):")
        show = lambda r, c: "".join(t.replace("\u0120", " ").replace("\u010a", "\\n") for t in r["cond"][c]["pred"]).strip()
        for r in rows[:5]: print(f"  {r['text'][0]} -> " + " | ".join(show(r, c) for c in ("exact", "raw", "q16", "q16_digit") if c in r["cond"]))
    # A teacher-forced miss can be the receiver opening a quote or bold instead of getting the content wrong
    FMT = {'"', "**", "*", "'", "`", "not", "a", "the", "an"}
    clean = lambda t: t.replace("\u0120", "").strip()
    first = lambda r, c: next((clean(t) for t in r["cond"][c]["pred"] if clean(t)), "")
    print("\n-- misses whose first answer token is formatting or a filler word (quote, bold, 'not', 'a', 'the') / all misses")
    cols = [c for c in ("raw", "raw_K", "raw_V", "q16", "q16_K", "q16_V") if all(c in rows[0]["cond"] for rows in d["needle"].values())]
    print(f"{'':10s}" + "".join(f"{c:>10s}" for c in cols))
    for kind, rows in d["needle"].items():
        ms = {c: [first(r, c) in FMT for r in rows if not r["cond"][c]["em"]] for c in cols}
        print(f"{kind:10s}" + "".join(f"{sum(ms[c])}/{len(ms[c])}".rjust(10) for c in cols))
    pairs = [(f"{h}_{x}", h) for h in ("raw", "q16") for x in ("Kvar", "Kcal", "digit", "more")] + [("raw_K", "raw_V"), ("q16_K", "q16_V"), ("raw", "raw_wrong"), ("q16", "q16_wrong")]
    print("\n-- paired NLL differences [95% CI]; negative = first is better")
    sets = {k: [r["cond"] for r in v] for k, v in d["needle"].items()}
    sets["wikitext"] = [r["cond"] for r in d["wt2"]]
    val = lambda x: x["nll"] if isinstance(x, dict) else x
    for x, y in pairs:
        cells = [(k, ci([val(c[x]) - val(c[y]) for c in v])) for k, v in sets.items() if v and x in v[0] and y in v[0]]
        print(f"{x + ' - ' + y:20s}" + "  ".join(f"{k} {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]" for k, e in cells))
    if d["probe"]:
        print("\n-- digit identity in V at the passkey tokens (nearest class mean, chance 10%): mean / best layer")
        for v, r in d["probe"].items():
            print(f"{v:12s}" + "   ".join(f"{k}: {np.mean(x):.1%} / {np.max(x):.1%}" for k, x in r.items()))
    if d["wt2"]:
        W = lambda c: np.array([r["cond"][c] for r in d["wt2"]])
        print(f"\n-- WikiText-2, {len(d['wt2'])} documents: perplexity, NLL minus dropped pages [95% CI]")
        for c in d["wt2"][0]["cond"]:
            e = ci(W(c) - W("drop")); print(f"{c:12s}{math.exp(W(c).mean()):8.2f}   {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
        if len(d["wt2"]) >= 10:
            dmg = W("q16") - W("exact")
            for k in ("l0", "rest"):
                r, p = spearman([sum(x["err"]["q16"][y][k] for y in "KV") for x in d["wt2"]], dmg)
                print(f"does the {'layer-0' if k == 'l0' else 'all-layer'} K+V error predict damage per document? Spearman {r:+.2f} (permutation p = {p:.3f})")
    ref = Path("results/raw") / (REF13.get(m["tgt"].split("/")[-1], "") + ".json")
    if ref.is_file() and "digits" in d["needle"] and not m["smoke"]:
        r13 = json.load(open(ref))["per_T"].get(str(m["T"]), {}).get("needle", {})
        rows = d["needle"]["digits"][:24]
        print("\n-- same 24 passkeys as experiment 13: NLL there vs here")
        for a, b in (("exact", "exact"), ("paged_eviction", "drop"), ("cross_full_decode", "q16")):
            if r13.get(a): print(f"  {a:18s}{r13[a]['nll']:8.4f}{np.mean([x['cond'][b]['nll'] for x in rows]):8.4f}")
