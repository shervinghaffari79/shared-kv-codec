"""Tables for the selective recompute comparison (experiments/07_selective_recompute.py).

Rows: transferred cache ("base") x recompute rule; columns: receiver compute budget rho (fraction of
its own prefill). "gap closed" = share of the distance from the base's rho=0 result to the receiver's
exact cache that recompute recovers.
"""
import json, sys

def main(path):
    d = json.load(open(path)); m = d["_meta"]
    tgt = m["tgt"].split("/")[-1]; src = m["src"].split("/")[-1]; rhos = m["rhos"]
    mac = m["macs_per_token"]; pl = mac["receiver_layers"]
    print(f"== {src} -> {tgt}   ({path}, stage={m['stage']}, rank={m['rank']})")
    print(f"   receiver-side map cost per prefix token, as a share of the receiver's own prefill: "
          f"full-width map {mac['full_width_map'] / pl:.0%}, 16x code decoder {mac['code_decoder'] / pl:.0%}")
    for task, key, label in (("ppl", "ppl", "WikiText-2 perplexity"), ("cnndm", "ans_nll", "CNN/DM summary NLL")):
        if task not in d: continue
        r = d[task]; g = lambda cfg: r.get(cfg, {}).get(tgt, {}).get(key)
        ex, nop = g("exact"), g("no prefix")
        n = r.get("exact", {}).get(tgt, {}).get("n", "")
        print(f"\n-- {label} (lower is better){'' if not n else f', {n} items'}:  exact {ex:.3f}, no prefix {nop:.3f}")
        head = f"  {'base | rule':44s}" + "".join(f"{'rho ' + format(x, 'g'):>9s}" for x in [0] + rhos)
        print(head)
        own = [None] + [g(f"no transfer | own prefill of first 4 + last {x:g}") for x in rhos]
        print(f"  {'no transfer | own prefill of the last rho':44s}" + "".join(f"{'' if v is None else f'{v:9.3f}'}" if v is not None else f"{'':>9s}" for v in own))
        for base, rules in m["rules"].items():
            v0 = g(f"{base} | rho 0")
            for rule in rules:
                vals = [v0] + [g(f"{base} | {rule} {x:g}") for x in rhos]
                print(f"  {base + ' | ' + rule:44s}" + "".join(f"{v:9.3f}" if v is not None else f"{'':>9s}" for v in vals))
            best = {x: min((g(f"{base} | {rule} {x:g}"), rule) for rule in rules if g(f"{base} | {rule} {x:g}") is not None)
                    for x in rhos if any(g(f"{base} | {rule} {x:g}") is not None for rule in rules)}
            if v0 is not None and ex is not None and v0 != ex:
                gaps = "".join(f"{(v0 - best[x][0]) / (v0 - ex):9.0%}" if x in best else f"{'':>9s}" for x in rhos)
                print(f"  {'   gap closed by its best rule':44s}{'':9s}{gaps}")
    if m.get("rankdis_mean_rel_position"):
        print("\n   mean relative position of rank-disagreement selections (0 = start of prefix, 1 = end):",
              ", ".join(f"{k}: {v:.2f}" for k, v in m["rankdis_mean_rel_position"].items()))
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
