"""Summarize the five-idea smoke tests (experiments/ideas_smoke.py). Usage: analyze_ideas_smoke.py ideas_*.json"""
import json
import math
import sys


def agg(recs, task):
    if task == "cnndm":
        return sum(n / k for n, k in recs) / len(recs)
    return math.exp(sum(n for n, _ in recs) / sum(k for _, k in recs))


def interp(xs, ys, x):
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def main(path):
    d = json.load(open(path)); m = d["meta"]
    src, tgt = m["src"].split("/")[-1], m["tgt"].split("/")[-1]
    print(f"== {src} -> {tgt}  ({path}, {m['gpu']}, {m['dtype']}, ncal={m['ncal']}, ideas={','.join(m['ideas'])}, {m.get('seconds', 0):.0f}s)")
    Q = d["quality"]
    for task, label in (("ppl", "WikiText-2 ppl"), ("cnndm", "CNN/DM NLL")):
        if task not in Q:
            continue
        R = {arm: agg(r, task) for arm, r in Q[task][tgt].items()}
        n = len(Q[task][tgt]["exact"])
        print(f"\n-- {label} ({n} prefixes), receiver {tgt}: exact {R['exact']:.3f}, 16x w=1 at rho 0 {R['16x w1 rho 0']:.3f}")
        if any(a.startswith("I1") for a in R):
            print("   Idea 1, receiver-blind store (decoder fitted from n calibration sequences, 16x codes):")
            att = d.get("attach", {})
            for v in ("w1 n_all", "w0 n_all", "w0 n8", "w0 n4"):
                if f"I1 {v} rho 0" in R:
                    t = att.get(v, {}).get("seconds")
                    print(f"     {v:10s} rho 0 {R[f'I1 {v} rho 0']:8.3f}   random 0.2 {R[f'I1 {v} rand 0.2']:8.3f}"
                          + (f"   fit {t:.1f}s" if t else ""))
        if any(a.startswith("I2") for a in R):
            print("   Idea 2, depth-asymmetric recompute (cost = share of a receiver prefill):")
            costs = d["costs"]
            tok = [(0.0, R["16x w1 rho 0"])] + [(costs[a], R[a]) for a in R if a.startswith("I2 tok rand")]
            for a in sorted((a for a in R if a.startswith("I2")), key=lambda a: (costs[a], a)):
                ref = interp([c for c, _ in tok], [v for _, v in tok], costs[a])
                rel = "" if ref is None or a.startswith("I2 tok rand") else f"   vs token-random at equal cost {R[a] - ref:+.3f}"
                print(f"     {a:24s} cost {costs[a]:.3f}  {R[a]:8.3f}{rel}")
        if any(a.startswith("I3") for a in R):
            print("   Idea 3, progressive bit planes (receiver):")
            for a in sorted(a for a in R if a.startswith("I3")):
                print(f"     {a:32s} {R[a]:8.3f}")
        if task in Q and src in Q[task] and any(a.startswith("I3") for a in Q[task][src]):
            RS = {arm: agg(r, task) for arm, r in Q[task][src].items()}
            print(f"   Idea 3, source {src} reading the planes: exact {RS['exact']:.3f}, "
                  + ", ".join(f"{a[3:]} {v:.3f}" for a, v in sorted(RS.items()) if a.startswith("I3")))
    if d.get("longctx"):
        print("\n-- Ideas 4 and 5: receiver path from resident 16x codes (bf16, batch 1, ms) and long-prefix quality")
        print(f"   {'T':>5s} {'exact':>7s} {'decode':>7s} {'rho0':>7s} {'rho.1':>7s} {'rho.3':>7s} | {'rho.1/exact':>11s} {'rho.3/exact':>11s} | "
              f"{'ppl exact':>9s} {'rho0':>7s} {'rho.1':>7s} {'rho.3':>7s} | packed/recv-KV bytes")
        for T, rec in sorted(d["longctx"].items(), key=lambda x: int(x[0])):
            if rec.get("oom"):
                print(f"   {T:>5s}  out of memory"); continue
            t = rec.get("timing", {})
            q = {a: agg(r, "ppl") for a, r in Q.get(f"long{T}", {}).get(tgt, {}).items()}
            if not t or not q:
                continue
            print(f"   {T:>5s} {t['exact_prefill']:7.1f} {t['decode_only']:7.1f} {t['recv rho 0']:7.1f} {t['recv rho 0.1']:7.1f} {t['recv rho 0.3']:7.1f} | "
                  f"{t['recv rho 0.1'] / t['exact_prefill']:11.2f} {t['recv rho 0.3'] / t['exact_prefill']:11.2f} | "
                  f"{q['exact']:9.3f} {q['16x w1 rho 0']:7.3f} {q['16x w1 rho 0.1']:7.3f} {q['16x w1 rho 0.3']:7.3f} | "
                  f"{t['packed_bytes'] / t['receiver_kv_bytes']:.3f}")
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
