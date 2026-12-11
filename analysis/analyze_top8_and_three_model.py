"""Format tables for experiments/10_top8_encoder_and_three_model.py."""
import json, sys

def main(path):
    d = json.load(open(path)); m = d["_meta"]
    src = m["src"].split("/")[-1]
    tgts = [t.split("/")[-1] for t in m["tgts"]]
    ksel = m["ksel"]; ra = m["ratio"]; rhos = m["rhos"]
    print(f"== {src} -> {', '.join(tgts)}  ({path}, {m['gpu']}, {m['dtype']}, {m['seconds']:.0f}s)")
    print(f"   legacy dead source slots: {len(m['dead_legacy_slots'])}/{m['models'][src]['L']} {m['dead_legacy_slots']}; "
          f"SEL-aware dead slots: {len(m['dead_sel_slots'])}/{m['models'][src]['L']}")
    print(f"   global water-filling bit share (exact {ra}x total): K={m['gwf_k_share']:.1%}, V={m['gwf_v_share']:.1%}")

    bases = [
        f"full-width top-{ksel} map",
        f"{ra}x w=0 top-{ksel}",
        f"{ra}x w=1 slot-enc top-{ksel}",
        f"{ra}x w=1 sel-enc top-{ksel}",
        f"{ra}x w=1 sel-enc+gwf top-{ksel}",
    ]

    for task, key, label in (("ppl", "ppl", "WikiText-2 perplexity"), ("cnndm", "ans_nll", "CNN/DM summary NLL")):
        if task not in d:
            continue
        r = d[task]
        g = lambda cfg, mod: r.get(cfg, {}).get(mod, {}).get(key)
        print(f"\n-- {label} (lower is better)")
        # Source reader table
        src_str = [f"exact={g('exact', src):.3f}"]
        for b in bases[1:]:
            v = g(f"{b} | rho 0", src)
            if v is not None:
                src_str.append(f"{b.replace(f' top-{ksel}', '')}={v:.3f}")
        print(f"   source {src}: " + ",  ".join(src_str))

        for tgt in tgts:
            print(f"   receiver {tgt}: exact={g('exact', tgt):.3f}, no prefix={g('no prefix', tgt):.3f}")
            print(f"     {'cache | rule':46s}" + "".join(f"{'rho ' + format(x, 'g'):>9s}" for x in [0] + rhos))
            for b in bases:
                v0 = g(f"{b} | rho 0", tgt)
                for rule in ("rank disagreement", "random"):
                    vals = [v0] + [g(f"{b} | {rule} {x:g}", tgt) for x in rhos]
                    if any(x is not None for x in vals[1:]):
                        fmt = lambda v: (f"{'':>9s}" if v is None else (f"{v:9.2e}" if abs(v) >= 1000 else f"{v:9.3f}"))
                        print(f"     {b + ' | ' + rule:46s}" + "".join(fmt(v) for v in vals))
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
