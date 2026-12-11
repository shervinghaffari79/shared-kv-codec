"""Stdlib-only formatter for experiments/13_paged_in_vram_recall.py outputs."""
import json, sys

def f_num(x, fmt):
    return "     OOM" if x is None else format(x, fmt)

for path in sys.argv[1:]:
    d = json.loads(open(path).read())
    src = d["src"].split("/")[-1]
    tgt = d["tgt"].split("/")[-1]
    sub = d.get("subpages", 1)
    print(f"== {src} -> {tgt}  ({path}, {d['gpu']}, {d['dtype']}, PAGE={d['page_size']}, SUB={sub}, "
          f"WT2={d.get('nwt','?')}, Nd={d.get('nneedle','?')}, {d['elapsed_s']}s)")
    print(f"   bytes/tok: TGT bf16={d['tgt_bpt_bf16']}, TGT 16x={d['tgt_bpt_16x']}, SRC 16x={d['src_bpt']} "
          f"({d['src_bpt']/d['tgt_bpt_bf16']:.3f}x of TGT KV)")
    for T_str in [str(t) for t in d["ts"]]:
        r = d["per_T"][T_str]
        vm = r["vram_mb"]
        tm = r["timing"]
        oom_tag = " [EXACT OOM]" if r.get("exact_oom") else ""
        print(f"\n-- T={T_str} ({r['n_pages']} pages, {r['n_mid']} cold middle pages){oom_tag}")
        c2_str = f" / sub2={vm['cross_16x_sub2_idle']} ({vm['cross_16x_sub2_idle']/vm['exact_kv']:.3f}x)" if "cross_16x_sub2_idle" in vm else ""
        print(f"   Idle VRAM (MB/seq): exact={vm['exact_kv']} | single-16x={vm['single_16x_total_idle']} "
              f"({vm['single_16x_total_idle']/vm['exact_kv']:.3f}x) | "
              f"cross-16x={vm['cross_16x_total_idle']} ({vm['cross_16x_total_idle']/vm['exact_kv']:.3f}x){c2_str}")
        print(f"   Base timing (ms): exact_B_prefill={tm['exact_B_prefill_ms']}, score_bbox={tm['score_bbox_ms']}, "
              f"cent1_proj={tm['cross_cent_proj_ms']}, cent2_proj={tm.get('cross_cent2_proj_ms')}, "
              f"cross_full_decode={tm['cross_full_decode_ms']}")
        print(f"   {'method':28s}  {'WT2 ppl':>8s}  {'Nd NLL':>7s}  {'Nd EM':>7s}  {'PgRec':>7s}  {'Time(ms)':>9s}")
        for m in ["exact", "paged_eviction", "cross_full_decode"]:
            nd = r["needle"].get(m)
            wt = r["wt2"].get(m)
            if m == "exact":
                t_s = f"{tm['exact_B_prefill_ms']:9.2f}" if tm["exact_B_prefill_ms"] is not None else "      OOM"
            elif m == "paged_eviction":
                t_s = f"{0.0:9.2f}"
            else:
                t_s = f"{tm['cross_full_decode_ms']:9.2f}" if tm["cross_full_decode_ms"] is not None else "      OOM"
            if nd is None:
                print(f"   {m:28s}  {f_num(wt, '8.3f')}      OOM      OOM      OOM  {t_s}")
            else:
                print(f"   {m:28s}  {f_num(wt, '8.3f')}  {nd['nll']:7.3f}  {nd['em']:7.2%}  {nd['page_recall']:7.2%}  {t_s}")
        for b in d["budgets"]:
            bk = f"{b:.3f}"
            pb = tm["per_budget"][bk]
            rows = [
                (f"arkvale_cpu@{bk}", None if pb["arkvale_cpu_h2d_ms"] is None else pb["arkvale_cpu_h2d_ms"] + tm["score_bbox_ms"]),
                (f"in_vram_16x@{bk}", None if pb["in_vram_16x_unpack_ms"] is None else pb["in_vram_16x_unpack_ms"] + tm["score_bbox_ms"]),
                (f"cross_16x_recall@{bk}", pb["cross_16x_decode_ms"] + tm["cross_cent_proj_ms"] + tm["score_cent_ms"]),
                (f"cross_16x_recall_rc@{bk}", pb["cross_sparse_rc_ms"] + tm["cross_cent_proj_ms"] + tm["score_cent_ms"]),
            ]
            if f"cross_16x_sub2_rc@{bk}" in r["needle"]:
                rows.append((f"cross_16x_sub2_rc@{bk}", pb["cross_sparse_rc_ms"] + tm["cross_cent2_proj_ms"] + tm["score_cent2_ms"]))
            for m, t_ms in rows:
                nd = r["needle"].get(m)
                wt = r["wt2"].get(m)
                t_s = f"{t_ms:9.2f}" if t_ms is not None else "      OOM"
                if nd is None:
                    print(f"   {m:28s}  {f_num(wt, '8.3f')}      OOM      OOM      OOM  {t_s}")
                else:
                    print(f"   {m:28s}  {f_num(wt, '8.3f')}  {nd['nll']:7.3f}  {nd['em']:7.2%}  {nd['page_recall']:7.2%}  {t_s}")
    print()
