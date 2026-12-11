"""Smoke tests for five follow-up KV-caching ideas.

Run through experiments/07_selective_recompute.py with KV_MODE=ideas and KV_IDEAS (comma list):
  1  receiver-blind store: own-basis (w=0) codes plus a top-8 decoder fitted later from only 4 or 8
     calibration sequences, against w=0 / w=1 decoders fitted on all NCAL sequences
  2  depth-asymmetric recompute: exact first k0 layers for every token, sparse token recompute above;
     plus a receiver-computable "probe" selection rule (decoded vs exact K/V at the last exact layer)
  3  progressive bit planes: a 16x base plane plus an enhancement plane that refines it to 8x total,
     against an independently allocated 8x code (narrow-KV source)
  4  in-VRAM cascade escalation: receiver time from resident 16x codes (decode, RoPE, sink-folded
     recompute) against the receiver's own prefill, and resident bytes per prefix
  5  long prefixes: the same receiver path and quality at T = 1k, 2k, 4k, 8k
Every quality arm is scored on the same prefixes; random selections share seeds across arms.
"""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def run_ideas(S):
    E_ = os.environ.get
    IDEAS = set(x.strip() for x in E_("KV_IDEAS", "1,2,4,5").split(","))
    SRC, TB, M = S["SRC"], S["TB"], S["M"]
    LA, LB, HDA, HDB = S["LA"], S["LB"], S["HDA"], S["HDB"]
    SINK, P, C, RA, RMAX, KSEL = S["SINK"], S["P"], S["C"], S["RA"], S["RMAX"], S["KSEL"]
    dev, DT, log = S["dev"], S["DT"], S["log"]
    codec, DM, SEL = S["codec"], S["DM"], S["SEL"]
    quantize, encode, build, recompute = S["quantize"], S["encode"], S["build"], S["recompute"]
    select, score, prefill, cache_kv, Xmat = S["select"], S["score"], S["prefill"], S["cache_kv"], S["Xmat"]
    QSTEP, QMSE, BUDGET = S["QSTEP"], S["QMSE"], S["BUDGET"]
    ids_train, ids_test, tok = S["ids_train"], S["ids_test"], S["tok"]
    OUT = Path(S["OUT"])
    short = lambda n: n.split("/")[-1]
    torch.set_grad_enabled(False)

    for v in DM.values():
        v["D"] = v["D"].to(dev)
    DMW = {w: {(k, l): DM[(k, l, w)] for k in "kv" for l in range(LB)} for w in S["CW"]}
    Mt = M[TB]["model"].model
    Ms = M[SRC]["model"].model

    out = dict(meta=dict(src=SRC, tgt=TB, dtype=str(DT), gpu=torch.cuda.get_device_name(), ideas=sorted(IDEAS),
                         LA=LA, LB=LB, HDA=HDA, HDB=HDB, ncal=S["NCAL"], ratio=RA),
               quality={}, costs={}, attach={}, timing={}, longctx={})

    def add(task, model, arm, rec):
        out["quality"].setdefault(task, {}).setdefault(short(model), {}).setdefault(arm, []).append(list(rec))

    def save(final=False):
        out["meta"]["seconds"] = time.time() - t0
        (OUT if final else OUT.with_suffix(".partial")).write_text(json.dumps(out))

    def qcodes(Zs, w, ra):
        return {(k, s): quantize(Zs[(k, s, w)], codec[(k, s)]["codecs"][w]["sig"], codec[(k, s)]["codecs"][w]["alloc"][ra])
                for k in "kv" for s in range(LA)}

    def dec_tgt(Zq, maps):
        return {(k, l): torch.cat([Zq[(k, s)] for s in SEL[l]], 1) @ maps[(k, l)]["D"] + maps[(k, l)]["b"]
                for k in "kv" for l in range(LB)}

    def dec_src(Zq, w):
        return {(k, s): Zq[(k, s)] @ codec[(k, s)]["codecs"][w]["DA"] + codec[(k, s)]["muA"]
                for k in "kv" for s in range(LA)}

    def rand_sel(rho, T, seed):
        return select("random", rho, T, None, seed)

    def probe(lay_dec, exact, p):
        """Receiver-computable error signal: decoded vs exact K/V at an exactly computed layer p."""
        kd, vd = lay_dec[p]; ke, ve = exact[p]
        e = ((kd.float() - ke.float()) ** 2).sum((0, 1, 3)) / ke.float().pow(2).mean() \
            + ((vd.float() - ve.float()) ** 2).sum((0, 1, 3)) / ve.float().pow(2).mean()
        return e[SINK:]

    t0 = time.time()

    # ------------------------------------------------------------ idea 1: decoders fitted from few sequences
    def fit_decoders(w, n):
        torch.cuda.synchronize(); t = time.time()
        acc = {}
        E = {(k, s): codec[(k, s)]["codecs"][w]["E"].to(dev) for k in "kv" for s in range(LA)}
        for c in range(n):
            ids = ids_train[c * P:(c + 1) * P]
            kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
            for kind in "kv":
                Z = torch.cat([(Xmat(kvA, kind, s) - codec[(kind, s)]["muX"]) @ E[(kind, s)] for s in range(LA)], 1)
                if kind not in acc:
                    acc[kind] = dict(n=0, sz=torch.zeros(LA * RMAX, device=dev),
                                     zz=torch.zeros(LA * RMAX, LA * RMAX, device=dev),
                                     shB={l: kvB[(kind, l)][SINK:].mean(0) for l in range(LB)},
                                     sb={l: torch.zeros(HDB, device=dev) for l in range(LB)},
                                     zb={l: torch.zeros(KSEL * RMAX, HDB, device=dev) for l in range(LB)})
                a = acc[kind]
                a["n"] += Z.shape[0]; a["sz"] += Z.sum(0); a["zz"] += Z.T @ Z
                for l in range(LB):
                    Y = kvB[(kind, l)][SINK:] - a["shB"][l]
                    Zl = torch.cat([Z[:, s * RMAX:(s + 1) * RMAX] for s in SEL[l]], 1)
                    a["sb"][l] += Y.sum(0); a["zb"][l] += Zl.T @ Y
            del kvA, kvB
        maps = {}
        for kind, a in acc.items():
            n_ = a["n"]; mz = a["sz"] / n_
            Czz = (a["zz"] / n_ - torch.outer(mz, mz)).double()
            for l in range(LB):
                idx = torch.cat([torch.arange(s * RMAX, (s + 1) * RMAX, device=dev) for s in SEL[l]])
                mb = a["sb"][l] / n_
                Czb = (a["zb"][l] / n_ - torch.outer(mz[idx], mb)).double()
                Cs = Czz[idx][:, idx]
                D = torch.linalg.solve(Cs + 1e-6 * Cs.trace() / len(idx) * torch.eye(len(idx), device=dev, dtype=Cs.dtype), Czb)
                b = (mb + a["shB"][l]).double() - mz[idx].double() @ D
                maps[(kind, l)] = dict(D=D.float(), b=b.float())
        del acc, E
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        return maps, time.time() - t

    SMALL = {}
    if "1" in IDEAS:
        for n in (4, 8):
            SMALL[n], secs = fit_decoders(0.0, n)
            out["attach"][f"w0 n{n}"] = dict(seconds=secs, tokens=n * (P - SINK))
            log(f"idea 1: w=0 decoder from {n} sequences fitted in {secs:.1f}s")

    # ------------------------------------------------------------ idea 2 arms
    ARMS2 = []
    for rho in (0.1, 0.2, 0.3):
        ARMS2.append((f"I2 tok rand {rho:g}", 0, "random", rho, rho))
    for rho in (0.1, 0.2, 0.3):
        ARMS2.append((f"I2 tok+L0 rand {rho:g}", 1, "random", rho, rho))
        ARMS2.append((f"I2 tok+L0 probe {rho:g}", 1, "probe", rho, rho))
    for k0 in (2, 4):
        for rho in (0.0, 0.1, 0.2):
            ARMS2.append((f"I2 k0={k0} rand {rho:g}", k0 + 1, "random", rho, k0 / LB + rho * (LB - k0) / LB))
        for rho in (0.1, 0.2):
            ARMS2.append((f"I2 k0={k0} probe {rho:g}", k0 + 1, "probe", rho, k0 / LB + rho * (LB - k0) / LB))
    for name, _, _, _, cost in ARMS2:
        out["costs"][name] = cost

    # ------------------------------------------------------------ idea 3: embedded enhancement plane
    def ext_alloc(kind, s, base_bits, budget):
        cd = codec[(kind, s)]["codecs"][0.0]
        wt = (cd["sig"].double() ** 2 * (cd["DA"].double() ** 2).sum(1)).cpu().numpy()
        b = base_bits.cpu().numpy()
        step2 = np.array([QSTEP.get(int(x), 0.0) ** 2 / 12.0 for x in b])
        gains = np.full((len(b), 8), -np.inf)
        for e in range(1, 9):
            g = np.where(b > 0, wt * step2 * (4.0 ** -(e - 1) - 4.0 ** -e), wt * (QMSE[e - 1] - QMSE[e]))
            gains[:, e - 1] = np.where(b + e <= 8, g, -np.inf)
        flat = gains.ravel()
        k = int(min(budget, np.isfinite(flat).sum()))
        top = np.argpartition(-flat, k - 1)[:k]
        ext = np.zeros(len(b), dtype=np.int64); np.add.at(ext, top // 8, 1)
        return torch.tensor(ext, device=dev)

    def quant_emb(Z, sig, bb, ee):
        outq = torch.zeros_like(Z)
        for b, e in torch.unique(torch.stack([bb, ee]), dim=1).T.tolist():
            if b == 0 and e == 0:
                continue
            m = (bb == b) & (ee == e)
            if b == 0:
                step = QSTEP[e] * sig[m]
                idx = torch.clamp(torch.floor(Z[:, m] / step), -(2 ** (e - 1)), 2 ** (e - 1) - 1)
                outq[:, m] = (idx + 0.5) * step
            else:
                step = QSTEP[b] * sig[m]
                idx = torch.clamp(torch.floor(Z[:, m] / step), -(2 ** (b - 1)), 2 ** (b - 1) - 1)
                lo = idx * step
                if e == 0:
                    outq[:, m] = lo + 0.5 * step
                else:
                    sub = step / 2 ** e
                    j = torch.clamp(torch.floor((Z[:, m] - lo) / sub), 0, 2 ** e - 1)
                    outq[:, m] = lo + (j + 0.5) * sub
        return outq

    EXT = {}
    if "3" in IDEAS:
        ebud = BUDGET[8] - BUDGET[16]
        for k in "kv":
            for s in range(LA):
                EXT[(k, s)] = ext_alloc(k, s, codec[(k, s)]["codecs"][0.0]["alloc"][16], ebud)
        tot = sum(int(codec[(k, s)]["codecs"][0.0]["alloc"][16].sum() + EXT[(k, s)].sum()) for k in "kv" for s in range(LA))
        assert tot == 2 * LA * BUDGET[8], (tot, 2 * LA * BUDGET[8])
        out["meta"]["embedded_bits_per_slot"] = BUDGET[8]

    def qemb(Zs):
        return {(k, s): quant_emb(Zs[(k, s, 0.0)], codec[(k, s)]["codecs"][0.0]["sig"],
                                  codec[(k, s)]["codecs"][0.0]["alloc"][16], EXT[(k, s)])
                for k in "kv" for s in range(LA)}

    # ------------------------------------------------------------ per-prefix quality arms (ideas 1, 2, 3)
    def run_item(task, idx, pre, cont, af):
        T = len(pre)
        seed0 = 1000 * idx + (0 if task == "ppl" else 500000)
        kvA, srcC = prefill(SRC, pre); _, exB = prefill(TB, pre)
        exact = [cache_kv(exB, l) for l in range(LB)]
        Zs = encode(kvA)
        del kvA

        def sc(arm, layers, model=TB):
            add(task, model, arm, score(model, layers, cont, T, af))

        sc("exact", exact)
        Zq1 = qcodes(Zs, 1.0, RA)
        lay1 = build(TB, exB, dec_tgt(Zq1, DMW[1.0]))
        sc("16x w1 rho 0", lay1)

        if "1" in IDEAS:
            Zq0 = qcodes(Zs, 0.0, RA)
            variants = {"w1 n_all": lay1, "w0 n_all": build(TB, exB, dec_tgt(Zq0, DMW[0.0]))}
            for n, maps in SMALL.items():
                variants[f"w0 n{n}"] = build(TB, exB, dec_tgt(Zq0, maps))
            Ssel = rand_sel(0.2, T, seed0 + 20)
            for name, lay in variants.items():
                sc(f"I1 {name} rho 0", lay)
                sc(f"I1 {name} rand 0.2", recompute(lay, pre, Ssel))
            del variants

        if "2" in IDEAS:
            for name, kex, rule, rho, _ in ARMS2:
                base = lay1
                pr = None
                if kex > 0:
                    if rule == "probe":
                        pr = probe(lay1, exact, kex - 1)
                    base = exact[:kex] + lay1[kex:]
                if rho > 0:
                    Ssel = rand_sel(rho, T, seed0 + int(rho * 100)) if rule == "random" else select("rank disagreement", rho, T, pr, 0)
                    lay = recompute(base, pre, Ssel)
                else:
                    lay = base
                sc(name, lay)

        if "3" in IDEAS:
            sc("exact", [cache_kv(srcC, l) for l in range(LA)], SRC)
            codes = {"16x w0": qcodes(Zs, 0.0, 16), "8x w0 indep": qcodes(Zs, 0.0, 8), "8x w0 embedded": qemb(Zs),
                     "16x w1": Zq1, "8x w1 indep": qcodes(Zs, 1.0, 8)}
            Ssel = rand_sel(0.2, T, seed0 + 20)
            for name, Zq in codes.items():
                w = 1.0 if "w1" in name else 0.0
                lay = build(TB, exB, dec_tgt(Zq, DMW[w]))
                sc(f"I3 {name} rho 0", lay)
                if w == 0.0:
                    sc(f"I3 {name} rand 0.2", recompute(lay, pre, Ssel))
                    sc(f"I3 {name}", build(SRC, srcC, dec_src(Zq, 0.0)), SRC)
            del codes
        del Zs, exB, srcC, exact, lay1
        torch.cuda.empty_cache()

    if IDEAS & {"1", "2", "3"}:
        for i in range(S["NEVAL"]):
            ids = ids_test[i * (P + C):(i + 1) * (P + C)]
            run_item("ppl", i, ids[:P], ids[P:], 1)
            if (i + 1) % 4 == 0:
                log("ideas WikiText", i + 1); save()
        cnn = S["load_dataset"]("abisee/cnn_dailymail", "3.0.0", split="test")
        done = 0
        for i in random.Random(3).sample(range(len(cnn)), len(cnn)):
            ex = cnn[i]
            art = tok(ex["article"], add_special_tokens=False).input_ids
            if len(art) < 600:
                continue
            pre = tok("Article:\n" + tok.decode(art[:1000]), return_tensors="pt").input_ids[0]
            q = tok("\n\nSummarize the article above in a few sentences.\nSummary:", add_special_tokens=False, return_tensors="pt").input_ids[0]
            ans = tok(" " + " ".join(ex["highlights"].split()), add_special_tokens=False, return_tensors="pt").input_ids[0]
            run_item("cnndm", done, pre, torch.cat([q, ans]), len(q))
            done += 1
            if done % 10 == 0:
                log("ideas CNN/DM", done); save()
            if done >= S["NTASK"]:
                break
    SMALL.clear(); torch.cuda.empty_cache()

    # ------------------------------------------------------------ ideas 4 and 5: receiver path timing and long prefixes
    def tmed(fn, rep=3):
        fn(); torch.cuda.synchronize()
        ts = []
        for _ in range(rep):
            torch.cuda.synchronize(); t = time.perf_counter()
            fn()
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
        return sorted(ts)[len(ts) // 2]

    def recv_path(Zq, pre, rho, exB):
        dec = dec_tgt(Zq, DMW[1.0])
        if rho == 0:
            sk = Mt(pre[:SINK][None].to(dev), use_cache=True).past_key_values
            return build(TB, sk, dec)
        lay = build(TB, exB, dec)            # sink slots are overwritten by the sink-folded recompute below
        return recompute(lay, pre, list(range(SINK)) + rand_sel(rho, len(pre), 7))

    if IDEAS & {"4", "5"}:
        Ts = [int(x) for x in E_("KV_LONG_T", "1024,2048,4096,8192").split(",")]
        nseq = int(E_("KV_LONG_N", "3"))
        for T in Ts:
            rec = out["longctx"].setdefault(str(T), {})
            try:
                for j in range(nseq):
                    ids = ids_test[j * (T + C):j * (T + C) + T + C]
                    pre, cont = ids[:T], ids[T:]
                    kvA, _ = prefill(SRC, pre)
                    Zs = encode(kvA)
                    Zq = qcodes(Zs, 1.0, RA)
                    del Zs
                    exB = Mt(pre[None].to(dev), use_cache=True).past_key_values
                    exact = [cache_kv(exB, l) for l in range(LB)]
                    add(f"long{T}", TB, "exact", score(TB, exact, cont, T, 1))
                    for rho in (0.0, 0.1, 0.3):
                        add(f"long{T}", TB, f"16x w1 rho {rho:g}", score(TB, recv_path(Zq, pre, rho, exB), cont, T, 1))
                    if j == 0:
                        tim = dict(exact_prefill=tmed(lambda: Mt(pre[None].to(dev), use_cache=True)),
                                   source_prefill=tmed(lambda: Ms(pre[None].to(dev), use_cache=True)),
                                   source_encode_quantize=tmed(lambda: qcodes(encode(kvA), 1.0, RA)),
                                   decode_only=tmed(lambda: dec_tgt(Zq, DMW[1.0])))
                        for rho in (0.0, 0.1, 0.3):
                            tim[f"recv rho {rho:g}"] = tmed(lambda: recv_path(Zq, pre, rho, exB))
                        tim["packed_bytes"] = 2 * LA * (T - SINK) * BUDGET[RA] // 8
                        tim["receiver_kv_bytes"] = 2 * LB * T * HDB * 2
                        tim["source_kv_bytes"] = 2 * LA * T * HDA * 2
                        rec["timing"] = tim
                        log(f"idea 4/5 T={T}: " + ", ".join(f"{k}={v:.1f}" for k, v in tim.items() if "bytes" not in k))
                    del kvA, Zq, exB, exact
                    torch.cuda.empty_cache()
            except torch.OutOfMemoryError:
                rec["oom"] = True
                log(f"idea 4/5 T={T}: out of GPU memory")
                torch.cuda.empty_cache()
            save()

    out["meta"]["complete"] = True
    save(final=True)
    log("IDEAS DONE")
