"""Batched receiver timing: how the shares of the receiver's own prefill change with batch size.

Usage: analyze_batched.py bench_batched.json [more.json ...]
Paths at budget rho (receiver side, per batch, as a share of the batched prefill):
  full-width map = fw_map + build + recompute(rho)
  16x cache      = code_dec + build + rankdis + recompute(rho)
"""
import json, sys

def main(path):
    d = json.load(open(path)); meta = d["meta"]
    print(f"== {path}: {meta['gpu']}, {meta['dtype']}, T={meta['T']}, median of {meta['rep']}")
    for pair, byB in d["results"].items():
        print(f"\n-- {pair}")
        print(f"  {'B':>3s} {'prefill ms':>10s} {'ms/seq':>7s} {'fw map':>7s} {'16x dec':>7s} {'build':>6s} {'rec .1':>7s} {'rec .3':>7s} {'rec .5':>7s}"
              f" | {'full-width+.3':>13s} {'16x+.3':>7s} {'16x+.5':>7s}")
        for B, R in byB.items():
            if R.get("oom"):
                print(f"  {B:>3s}  out of GPU memory"); continue
            p = R["prefill"]; sh = lambda k: R[k] / p
            fw3 = (R["fw_map"] + R["build"] + R["recompute 0.3"]) / p
            c3 = (R["code_dec"] + R["build"] + R["rankdis"] + R["recompute 0.3"]) / p
            c5 = (R["code_dec"] + R["build"] + R["rankdis"] + R["recompute 0.5"]) / p
            print(f"  {B:>3s} {p:10.1f} {p / int(B):7.1f} {sh('fw_map'):7.0%} {sh('code_dec'):7.0%} {sh('build'):6.0%} "
                  f"{sh('recompute 0.1'):7.0%} {sh('recompute 0.3'):7.0%} {sh('recompute 0.5'):7.0%} | {fw3:13.0%} {c3:7.0%} {c5:7.0%}")
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
