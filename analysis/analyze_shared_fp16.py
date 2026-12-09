import json, sys
R = json.load(open(sys.argv[1]))
m = R["_meta"]
print(f"{m['src']} -> {m['tgt']}  prefix={m['P']} cont={m['C']} calib seqs={m['ncal']} eval seqs={m['neval']}")
for k in ("A exact", "B exact", "B no prefix", "B transfer, uncompressed"):
    d = R[k]
    print(f"  {k:28s} ppl={d['ppl']:.3f}" + (f"  B_k err={d['B_k']:.3f} B_v err={d['B_v']:.3f}" if "B_k" in d else ""))
print(f"\n{'rank':>4} {'ratio':>5} | {'w':>4} | {'A ppl':>7} {'B ppl':>7} | {'A_k':>5} {'A_v':>5} {'B_k':>5} {'B_v':>5}")
for r in m["ranks"]:
    o = R[f"B own PCA r={r} (oracle)"]
    print(f"{r:4d} {m['hd']//r:4d}x | B-own PCA (oracle) | {'':7s} {o['ppl']:7.3f} | {'':5s} {'':5s} {o['B_k']:5.3f} {o['B_v']:5.3f}")
    for w in m["ws"]:
        wn = "inf" if w == "inf" else f"{float(w):g}"
        a, b = R[f"shared r={r} w={wn} | A"], R[f"shared r={r} w={wn} | B"]
        print(f"{r:4d} {m['hd']//r:4d}x | {wn:>4} | {a['ppl']:7.3f} {b['ppl']:7.3f} | "
              f"{a['A_k']:5.3f} {a['A_v']:5.3f} {a['B_k']:5.3f} {a['B_v']:5.3f}")
    print()
F = R["_fit"]
L = m["layers"]
print("calibration R^2 of uncompressed ridge transfer, mean over layers: K %.3f  V %.3f" %
      (sum(F[f"k|{l}|full"] for l in range(L)) / L, sum(F[f"v|{l}|full"] for l in range(L)) / L))
