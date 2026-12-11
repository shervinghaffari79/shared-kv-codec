"""Format tables for experiments/12_l0_probe_eval.py (stdlib only)."""
import json, sys

def fmt_pair(path):
    d = json.load(open(path)); m = d["meta"]; R = d["results"]
    src, tgt = m["src"].split("/")[-1], m["tgt"].split("/")[-1]
    rhos = m["rhos"]
    print(f"== {src} (L={m['LA']}, NH={m['NHA']}, HD={m['HDA']}) -> {tgt} (L={m['LB']}, NH={m['NHB']}, HD={m['HDB']})")
    print(f"   ({path}, {m['gpu']}, {m['dtype']}, {m['bytes_per_token']} B/tok = {m['ratio']}x src, "
          f"n={m['nfast']} fast-attach={m['fast_attach_secs']:.1f}s, total={m['seconds']:.0f}s)")

    for task, key, label in (("ppl", "ppl", "WikiText-2 perplexity"), ("cnndm", "ans_nll", "CNN/DM summary NLL")):
        if task not in R:
            continue
        T_r = R[task]
        g = lambda arm: T_r.get(arm, {}).get(key)
        print(f"\n-- {label} (n={T_r['exact']['n']}): exact={g('exact'):.3f}, no prefix={g('no prefix'):.3f}")
        print(f"  {'strategy (16x w=0 receiver-blind)':34s}" + "".join(f"{'rho ' + format(x, 'g'):>9s}" for x in [0] + rhos))
        rows = [
            ("decoded L0 | random", "16x w=0 | rho 0", "16x w=0 | random {r}"),
            ("decoded L0 | rankdis", "16x w=0 | rho 0", "16x w=0 | rankdis {r}"),
            ("free exact L0 | random", "16x w=0 | L0-exact rho 0", "16x w=0 | L0-exact+random {r}"),
            ("free exact L0 | L0-probe", "16x w=0 | L0-exact rho 0", "16x w=0 | L0-probe {r}"),
            (f"fast-attach (n={m['nfast']}) | L0-probe", f"16x w=0 (n={m['nfast']}) | L0-exact rho 0", f"16x w=0 (n={m['nfast']}) | L0-probe {{r}}"),
        ]
        for lab, a0, pat in rows:
            vals = [g(a0)] + [g(pat.format(r=format(r, "g"))) for r in rhos]
            print(f"  {lab:34s}" + "".join(f"{v:9.3f}" if v is not None else f"{'':>9s}" for v in vals))

    if d.get("longctx"):
        print("\n-- Long-context scaling & in-VRAM receiver wall-clock (ms) + WikiText-2 ppl")
        print(f"  {'T':>5s} {'exact':>7s} {'L0-0a':>6s} {'probe':>6s} {'rdis':>6s} {'L0p.1':>7s} {'L0p.2':>7s} {'L0p.3':>7s} | "
              f"{'.1/ex':>6s} {'.2/ex':>6s} | {'ppl ex':>7s} {'rnd.2':>7s} {'L0p.2':>7s} {'L0p.3':>7s} | VRAM")
        for T_s, rec in sorted(d["longctx"].items(), key=lambda x: int(x[0])):
            if rec.get("oom"):
                print(f"  {T_s:>5s}  OOM"); continue
            t = rec.get("timing", {}); q = R.get(f"long{T_s}", {})
            gv = lambda a: q.get(a, {}).get("ppl")
            ex_ms = t["exact_prefill_ms"]
            p1, p2, p3 = t["recv_l0_probe_0.1_ms"], t["recv_l0_probe_0.2_ms"], t["recv_l0_probe_0.3_ms"]
            print(f"  {T_s:>5s} {ex_ms:7.1f} {t['l0_zero_attn_ms']:6.2f} {t['l0_probe_score_ms']:6.2f} {t['rankdis_score_ms']:6.2f} "
                  f"{p1:7.1f} {p2:7.1f} {p3:7.1f} | {p1/ex_ms:6.2f} {p2/ex_ms:6.2f} | "
                  f"{gv('exact'):7.3f} {gv('random 0.2'):7.3f} {gv('L0-probe 0.2'):7.3f} {gv('L0-probe 0.3'):7.3f} | "
                  f"{t['packed_bytes']/t['receiver_kv_bytes']:.3f}x")
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        fmt_pair(p)
