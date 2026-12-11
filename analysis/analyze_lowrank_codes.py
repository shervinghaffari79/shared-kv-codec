"""Projection vs quantization: unquantized low-rank codes against the quantized 16x codes.

Usage: analyze_lowrank_rc.py lr_X.json rc_X.json [lr_Y.json rc_Y.json ...]
All code bases use rank-disagreement recompute; the full-width uncompressed map (best of rank
disagreement / random) comes from the main recompute run on the same items.
"""
import json, sys

def main(lr_path, rc_path):
    L, R = json.load(open(lr_path)), json.load(open(rc_path))
    m = L["_meta"]; tgt = m["tgt"].split("/")[-1]; src = m["src"].split("/")[-1]
    hda = m["models"][src]["HD"]; req, rmax = m["req"], 256
    mac = m["macs_per_token"]; pl = mac["receiver_layers"]
    print(f"== {src} -> {tgt}  ({lr_path} + {rc_path})")
    print(f"   storage vs the source's fp16 cache: 16x codes 16x, rank-{rmax} fp16 {hda / rmax:g}x, rank-{req} fp16 16x;"
          f" receiver decoder cost: rank-{rmax} {mac['code_decoder'] / pl:.0%}, rank-{req} {mac['code_decoder_req'] / pl:.0%},"
          f" full-width map {mac['full_width_map'] / pl:.0%} of its prefill")
    rhos = [0] + m["rhos"]
    for task, key, label in (("ppl", "ppl", "WikiText-2 perplexity"), ("cnndm", "ans_nll", "CNN/DM summary NLL")):
        gl = lambda cfg: L[task].get(cfg, {}).get(tgt, {}).get(key)
        gr = lambda cfg: R[task].get(cfg, {}).get(tgt, {}).get(key)
        print(f"\n-- {label}: exact {gl('exact'):.3f} (main run {gr('exact'):.3f})")
        print(f"  {'cache':40s}" + "".join(f"{'rho ' + format(x, 'g'):>9s}" for x in rhos))
        fw = [b for b in R["_meta"]["rules"] if b.startswith("full-width")][0]
        vals = [gr(f"{fw} | rho 0")] + [min(v for v in (gr(f"{fw} | rank disagreement {x:g}"), gr(f"{fw} | random {x:g}")) if v is not None)
                                        for x in m["rhos"]]
        print(f"  {'uncompressed, full-width map':40s}" + "".join(f"{v:9.3f}" for v in vals))
        for w in m["cw"]:
            for nm, lab in ((f"16x w={w} top-8", f"16x quantized codes, w={w}"), (f"rank-{rmax} fp16 w={w} top-8", f"rank-{rmax} fp16 codes ({hda / rmax:g}x), w={w}"),
                            (f"rank-{req} fp16 w={w} top-8", f"rank-{req} fp16 codes (16x), w={w}")):
                vals = [gl(f"{nm} | rho 0")] + [gl(f"{nm} | rank disagreement {x:g}") for x in m["rhos"]]
                print(f"  {lab + ' | rankdis':48s}" + "".join(f"{v:9.3f}" if v is not None else f"{'':>9s}" for v in vals))
                if any(gl(f"{nm} | random {x:g}") is not None for x in m["rhos"]):
                    rvals = [gl(f"{nm} | rho 0")] + [gl(f"{nm} | random {x:g}") for x in m["rhos"]]
                    print(f"  {lab + ' | random':48s}" + "".join(f"{v:9.3f}" if v is not None else f"{'':>9s}" for v in rvals))
        q = gl(f"16x w=1 top-8 | rho 0"); q0 = gr(f"16x w=1 top-8 | rho 0")
        print(f"  check: 16x w=1 at rho 0 here {q:.4f}, main run {q0:.4f}")
    print()

if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        main(a[i], a[i + 1])
