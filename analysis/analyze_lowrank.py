import json, sys
R = json.load(open(sys.argv[1]))
meta = R["_meta"]; base = R["exact"]["ppl"]; full = R["exact"]["bytes"]
print(f"{meta['model']}  exp={meta.get('exp','main')}  head_dim={meta.get('head_dim',64)}")
print(f"exact-cache PPL (tokens 256+): {base:.3f}\n")
print(f"{'method':22s} {'bytes':>5s} {'ratio':>6s} {'PPL':>7s} {'dPPL':>7s} {'K err':>7s} {'V err':>7s}")
rows = [(k, v) for k, v in R.items() if not k.startswith("_") and k != "exact"]
if meta.get("exp", "main") == "main":
    groups = sorted({v["bytes"] for _, v in rows})
    order = lambda kv: kv[1]["ppl"]
else:
    groups = [None]
    order = lambda kv: (kv[1]["bytes"], kv[1]["ppl"])
for by in groups:
    sel = [kv for kv in rows if by is None or kv[1]["bytes"] == by]
    for k, v in sorted(sel, key=order):
        print(f"{k.split('@')[0]:22s} {v['bytes']:5d} {full/v['bytes']:5.2f}x {v['ppl']:7.3f} "
              f"{v['ppl']-base:+7.3f} {v['k_relerr']:7.4f} {v['v_relerr']:7.4f}")
    print()
S = R.get("_stats")
if S:
    def avg(t, key, stat="mean"):
        vals = [S[t][li][key][stat] for li in S[t]]
        return sum(vals) / len(vals)
    ranks = sorted({int(k.split("_r")[-1]) for k in S["v"]["0"]})
    print("Page-subspace statistics, averaged over layers (mean over heads/pages/seqs; newdirs = median)")
    for r in ranks:
        print(f"\nrank r={r}")
        print(f"{'tensor':7s} {'own E':>6s} {'par E':>6s} {'root E':>6s} {'par ov':>6s} {'root ov':>7s} {'new|par':>7s} {'new|root':>8s}")
        for t in ("k_pre", "k_post", "v"):
            print(f"{t:7s} {avg(t,f'own_energy_r{r}'):6.3f} {avg(t,f'parent_energy_r{r}'):6.3f} "
                  f"{avg(t,f'root_energy_r{r}'):6.3f} {avg(t,f'parent_overlap_r{r}'):6.3f} "
                  f"{avg(t,f'root_overlap_r{r}'):7.3f} {avg(t,f'parent_newdirs_r{r}','median'):7.2f} "
                  f"{avg(t,f'root_newdirs_r{r}','median'):8.2f}")
print("\nmeta:", meta)
