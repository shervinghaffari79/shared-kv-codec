import json, sys
for path in sys.argv[1:]:
    R = json.load(open(path))
    m = R["_meta"]
    full = 16 * m["hd"]          # bits per token per layer per tensor in fp16
    print(f"\n=== {m['src']} (A, reads prefix) -> {m['tgt']} (B)   calib={m['ncal']} eval={m['neval']}")
    for k in ("A exact", "B exact", "B no prefix", "B transfer, uncompressed"):
        print(f"  {k:26s} ppl={R[k]['ppl']:.3f}")
    print(f"\n{'bits':>5} {'ratio':>5} {'w':>4} {'scheme':>9} | {'A ppl':>7} {'B ppl':>7} | {'A_k':>5} {'A_v':>5} {'B_k':>5} {'B_v':>5}")
    for bud in m["budgets"]:
        o = R[f"oracle B-own PCA bits={bud} wf"]
        print(f"{bud:5d} {full // bud:4d}x {'':>4} {'B-own wf':>9} | {'':7s} {o['ppl']:7.3f} | {'':5s} {'':5s} {o['B_k']:5.3f} {o['B_v']:5.3f}")
        for w in m["ws"]:
            wn = "inf" if w == "inf" else f"{float(w):g}"
            tags = ["wf"] + [f"r{r}x{b}b" for r, b in m["uniform"][str(bud)]]
            for t in tags:
                a, b = R[f"bits={bud} w={wn} {t} | A"], R[f"bits={bud} w={wn} {t} | B"]
                print(f"{bud:5d} {full // bud:4d}x {wn:>4} {t:>9} | {a['ppl']:7.3f} {b['ppl']:7.3f} | "
                      f"{a['A_k']:5.3f} {a['A_v']:5.3f} {a['B_k']:5.3f} {a['B_v']:5.3f}")
        print()
    # compact summary: best scheme per (budget, w) by B ppl and the matching A ppl
    print("summary (water-filling): bits | w=0 A/B | w=0.25 A/B | w=1 A/B | w=inf A/B")
    for bud in m["budgets"]:
        row = []
        for w in m["ws"]:
            wn = "inf" if w == "inf" else f"{float(w):g}"
            a, b = R[f"bits={bud} w={wn} wf | A"]["ppl"], R[f"bits={bud} w={wn} wf | B"]["ppl"]
            row.append(f"{a:6.2f}/{b:6.2f}")
        print(f"{bud:5d} | " + " | ".join(row))
