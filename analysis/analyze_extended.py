import json, sys

def fmt(r, task):
    if r is None: return "-"
    if task == "ppl": return f"{r['ppl']:.2f}"
    if task == "hotpotqa": return f"{100 * r['acc']:.0f}% F1 {100 * r['f1']:.0f} nll {r['ans_nll']:.2f}"
    return f"nll {r['ans_nll']:.3f}"

for path in sys.argv[1:]:
    R = json.load(open(path)); m = R["_meta"]
    src = m["src"].split("/")[-1]; tg = [t.split("/")[-1] for t in m["tgts"]]
    cols = [src] + tg
    print(f"\n######## {src} reads -> {', '.join(tg)}   ({m['dtype']}, calib={m['ncal']}, "
          f"ppl seqs={m['neval']}, HotpotQA={m.get('ntask_qa')}, CNN/DM={m['ntask']})")
    W = 30
    for task in ("ppl", "hotpotqa", "cnndm"):
        if task not in R: continue
        T = R[task]
        ratios = m["ratios_ppl"] if task == "ppl" else m["ratios_task"]
        ws = m["ws"] if task == "ppl" else m.get("task_ws", m["ws"])
        unit = {"ppl": "WikiText-2 perplexity", "hotpotqa": "HotpotQA: answer found / F1 / answer NLL",
                "cnndm": "CNN/DailyMail summary NLL per token"}[task]
        print(f"\n== {unit}")
        print(f"{'config':24s}" + "".join(f"{c:>{W}s}" for c in cols))
        cfgs = ["exact", "no prefix", "transfer uncompressed"]
        for ra in ratios:
            cfgs += [f"{ra}x oracle own PCA"] + [f"{ra}x w={w}" for w in ws]
        for cfg in cfgs:
            if cfg not in T: continue
            print(f"{cfg:24s}" + "".join(f"{fmt(T[cfg].get(c), task):>{W}s}" for c in cols))
        key = "ppl" if task == "ppl" else "ans_nll"
        for c in tg:
            parts = []
            for ra in ratios:
                b0 = T[f"{ra}x w=0"][c][key]; tr = T["transfer uncompressed"][c][key]
                for w in ws[1:]:
                    v = T[f"{ra}x w={w}"][c][key]
                    if abs(b0 - tr) > 1e-9:
                        parts.append(f"{ra}x w={w}: {100 * (b0 - v) / (b0 - tr):+.0f}%")
            print(f"  share of gap to uncompressed transfer closed, {c} ({key}): " + ", ".join(parts))
