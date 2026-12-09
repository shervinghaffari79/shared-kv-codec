"""Receiver latency (T4, fp16) of each step, and latency vs quality for the selective-recompute paths.

Usage: analyze_bench.py bench.json rc_qwen_fwd.json rc_qwen_rev.json rc_llama_fwd.json rc_llama_rev.json
Latency paths (receiver side, batch 1):
  full-width map + recompute rho  = fw_map + build + recompute(rho)       [+ rankdis for rank disagreement]
  16x cache + recompute rho       = code_dec + build + rankdis + recompute(rho)
Quality comes from the recompute runs (prefix ~1024 tokens), so latency is taken at T=1024.
"""
import json, sys

def main(bench_path, rc_paths):
    B = json.load(open(bench_path)); res = B["results"]; meta = B["meta"]
    print(f"GPU {meta['gpu']}, {meta['dtype']}, median of {meta['rep']} runs, torch {meta['torch']}\n")
    print("-- receiver-side steps, ms (share of the receiver's own prefill)")
    for pair, byT in res.items():
        for T, R in byT.items():
            if R.get("oom"):
                print(f"  {pair:28s} T={T:>5s}  skipped: out of GPU memory"); continue
            p = R["prefill"]
            parts = ["fw_map", "fw_gemm", "code_dec", "build", "rankdis"] + [k for k in R if k.startswith("recompute")]
            print(f"  {pair:28s} T={T:>5s}  prefill {p:7.1f}  " + "  ".join(f"{k} {R[k]:.1f} ({R[k] / p:.0%})" for k in parts)
                  + f"  | source-side encode {R['encode']:.1f}")
    rcs = {}
    for path in rc_paths:
        d = json.load(open(path)); m = d["_meta"]
        rcs[f"{m['src'].split('/')[-1]} -> {m['tgt'].split('/')[-1]}"] = d
    for pair, d in rcs.items():
        if pair not in res or "1024" not in res[pair]: continue
        R = res[pair]["1024"]; p = R["prefill"]; tgt = pair.split(" -> ")[1]; m = d["_meta"]
        fw = [b for b in m["rules"] if b.startswith("full-width")][0]; c1 = [b for b in m["rules"] if b.startswith("16x w=1")][0]
        print(f"\n-- {pair}: receiver latency at T=1024 (share of own prefill {p:.1f} ms) vs quality")
        print(f"  {'path':46s} {'latency':>8s} {'ppl':>8s} {'CNN NLL':>8s}")
        q = lambda task, cfg: d[task].get(cfg, {}).get(tgt, {}).get("ppl" if task == "ppl" else "ans_nll")
        print(f"  {'exact (own prefill)':46s} {1:8.0%} {q('ppl', 'exact'):8.3f} {q('cnndm', 'exact'):8.3f}")
        rows = []
        for rho in [0] + m["rhos"]:
            rec = 0 if rho == 0 else R[f"recompute {rho:g}"]
            base_fw = R["fw_map"] + R["build"]; base_c = R["code_dec"] + R["build"]
            if rho == 0:
                rows.append((f"full-width map, rho 0", base_fw, q("ppl", f"{fw} | rho 0"), q("cnndm", f"{fw} | rho 0")))
                rows.append((f"16x shared cache, rho 0", base_c, q("ppl", f"{c1} | rho 0"), q("cnndm", f"{c1} | rho 0")))
                continue
            rows.append((f"full-width map + random {rho:g}", base_fw + rec, q("ppl", f"{fw} | random {rho:g}"), q("cnndm", f"{fw} | random {rho:g}")))
            rows.append((f"full-width map + rank disagreement {rho:g}", base_fw + R["rankdis"] + rec,
                         q("ppl", f"{fw} | rank disagreement {rho:g}"), q("cnndm", f"{fw} | rank disagreement {rho:g}")))
            rows.append((f"16x shared cache + rank disagreement {rho:g}", base_c + R["rankdis"] + rec,
                         q("ppl", f"{c1} | rank disagreement {rho:g}"), q("cnndm", f"{c1} | rank disagreement {rho:g}")))
        for name, lat, a, b in sorted(rows, key=lambda r: r[1]):
            print(f"  {name:46s} {lat / p:8.0%} {a:8.3f} {b:8.3f}")
    print()

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
