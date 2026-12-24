"""Screening of three more ideas that reuse precomputed work, one per run (KV_IDEA). All maps are closed-form ridge regressions.

draft  Free draft cache (time and compute, output unchanged). Speculative decoding needs the document in two caches, the large model's and the draft
       model's. The large model reads the document anyway: its cache is mapped to the draft model, which then never reads the document. The large model
       checks every draft, so a bad map costs speed, not quality. own: the draft model's own cache; J: large model's 16x codes + text; J7: also
       the first 7 layers exact; text: from the token embeddings only; S: codes only; win: the last 512 tokens read alone; drop: first and last
       pages of the own cache only. "+r": the last 128 tokens read by the draft model on top of the mapped cache.
       Greedy output of the large model; a draft token counts if it and all earlier ones of its round equal it.
part   Compute-assisted difference storage (storage, one model). A stored cache is restored by running the first m layers exactly (m/L of a prefill)
       and predicting the other layers from the text and that state; only the quantized difference is stored, nothing for the first m layers.
       text{r}: difference from the text alone; p{m}_{r}: from text and the state(s); p{m}: nothing stored. r = nominal compression of layers >= m.
ctx    Context correction by a small model (time, chunk reuse). Caches of 512-token chunks of the large model were computed alone. The small model reads
       the whole prompt; the change that this context makes to ITS cache of each chunk is mapped to the change of the large model's cache.
       mean: fixed shift per position in the chunk; ridge: predicted from the chunk's own cache; ctx: also from the small model's change;
       ctx wrong: the small model's change on another document; re{n}: the first n tokens of every chunk recomputed in context.
Calibration text: two thirds WikiText-2, one third Python code. Scored on held-out WikiText-2 and code.
"""
import json, os
from pathlib import Path
KIND, _smoke = os.environ.get("KV_IDEA", "draft"), os.environ.get("KV_SMOKE") == "1"
assert KIND in ("draft", "part", "ctx")
SMALL, LARGE = os.environ.get("KV_SMALL", "Qwen/Qwen3-0.6B"), os.environ.get("KV_LARGE", "Qwen/Qwen3-4B")
for _k, _v in {"KV_SRCS": LARGE if KIND == "draft" else SMALL, "KV_TGT": SMALL if KIND == "draft" else LARGE, "KV_CALCODE": "8" if _smoke else "100",
               "KV_SPLITS": "0,7" if KIND == "draft" else "0,4,9", "KV_OUT": f"/content/idea2_{KIND}.json", "KV_NWT": "2" if _smoke else "24",
               "KV_NITEM": '{"digits8": 2}' if _smoke else '{"digits8": 24}'}.items(): os.environ.setdefault(_k, _v)
os.environ["KV_IDEA"] = {"draft": "depth", "part": "diff", "ctx": "chunk"}[KIND]
_dir = Path(__file__).resolve().parent
_head20, _mark20, _ = (_dir / "20_new_ideas.py").read_text().partition("# ================================================================ idea 1: depth-parallel prefill")
assert _mark20
exec(compile(_head20, "20_new_ideas.py", "exec"))
DOMAINS["code"] = CODE; PLAIN = {"text": {}, "needle": {}}
bmm = torch.bmm

def recompute(ids, K, V, pos):
    """Tokens at positions pos again, in context: they see all other entries of K, V before them and each other."""
    rest = torch.ones(T, dtype=torch.bool, device=dev); rest[pos] = False; kp = rest.nonzero()[:, 0]
    ok = torch.cat([kp[None] < pos[:, None], pos[None] <= pos[:, None]], 1)
    mask = torch.zeros(ok.shape, dtype=DT, device=dev).masked_fill_(~ok, torch.finfo(DT).min)[None, None]
    out = B.m.model(ids.to(dev)[pos][None], past_key_values=mkcache(K[:, :, kp], V[:, :, kp]), position_ids=pos[None], attention_mask=mask, use_cache=True)
    k, v = (torch.cat(x) for x in zip(*[cache_kv(out.past_key_values, l) for l in range(LB)]))
    K, V = K.clone(), V.clone(); K[:, :, pos], V[:, :, pos] = k[:, :, len(kp):], v[:, :, len(kp):]
    return K, V

# ================================================================ free draft cache
if KIND == "draft":
    BIG = S[0].M; NEW, NEW_ANS = 64, 24; NTASK = NWT
    _t = (_dir / "16_cross_model_drafting.py").read_text(); _a, _b = "# ================================================================ prompts", "# ================================================================ decoding"
    exec(compile(_a + _t.split(_a)[1].split(_b)[0], "16_cross_model_drafting.py", "exec"))
    SETS["code"] = [dict(pre=pre, q=cont[:1]) for pre, cont in CODE]
    EOS = {tok.eos_token_id, BIG.m.config.eos_token_id} | set(np.atleast_1d(BIG.m.generation_config.eos_token_id).tolist())
    C16, MX, WIN = "a16", M1, min(512, T // 4); TAIL = torch.arange(HOT1, T, device=dev)

    def step(m, cache, ids, start):
        return m.m(ids[None].to(dev), past_key_values=cache, position_ids=torch.arange(T + start, T + start + len(ids), device=dev)[None], use_cache=True).logits[0]

    def reference(pre, q, n, short):
        cache = BIG.m.model(pre[None].to(dev), use_cache=True).past_key_values; cur, start, out = q, 0, []
        while len(out) < n:
            cur_ = step(BIG, cache, cur, start)[-1].argmax().item(); start += len(cur); out.append(cur_); cur = torch.tensor([cur_])
            if cur_ in EOS or (short and len(out) > 1 and "\n" in tok.decode([cur_])): break
        return torch.tensor(out)

    def caches(p, ids):
        first = torch.arange(HOT0, device=dev)
        def fix(name, **kw):                                     # only the first page is exact, the last pages come from the map
            HOTsave = globals()["HOT"]; globals()["HOT"] = first; K, V = p.predict(name, **kw); globals()["HOT"] = HOTsave; return K, V
        yield "own", p.Kx, p.Vx, None
        yield "drop", p.Kx[:, :, HOT], p.Vx[:, :, HOT], None
        c = B.m.model(ids[-WIN:][None].to(dev), position_ids=torch.arange(T - WIN, T, device=dev)[None], use_cache=True).past_key_values
        yield ("win", *(torch.cat(x) for x in zip(*[cache_kv(c, l) for l in range(LB)])), None)
        for nm, name, kw in (("text", "own.0", {}), ("S", f"S{C16}.0", {}), ("J", f"{C16}.0", {}), (f"J{MX}", f"{C16}.{MX}", {}), ("J wrong", f"{C16}.0", dict(wrong=True))):
            K, V = fix(name, **kw); yield nm, K, V, None
            if nm in ("text", "J", "J wrong"): yield (nm + "+r", *recompute(ids, K, V, TAIL), None)

    # time of the draft model's prefill against encoding and mapping, weights on the GPU
    def clock(f, n=5):
        ts = []
        for _ in range(n):
            if dev == "cuda": torch.cuda.synchronize()
            t = time.perf_counter(); f()
            if dev == "cuda": torch.cuda.synchronize()
            ts.append(1e3 * (time.perf_counter() - t))
        return round(float(np.median(ts)), 2)
    _ids = WT[0][0]; _kv = BIG.run(_ids)[0]; _G = {(k, l): tuple(x.to(dev) if x is not None else None for x in MAP[(f"{C16}.0", k, l)]) for k in "kv" for l in range(LB)}
    sE = S[0].E.to(DT); sM = S[0].mu.to(DT)[:, None]; mh, sh = SH["h"][:2 * HB], SDh[:2 * HB]
    def mapped():
        z = bmm(_kv - sM, sE); e = B.m.model.embed_tokens(_ids.to(dev)).float(); h = ((torch.cat([e, torch.cat([e[:1], e[:-1]])], 1) - mh) / sh).to(DT); out = []
        for k, zz in (("k", flat(z[:S[0].L]).to(DT)), ("v", flat(z[S[0].L:]).to(DT))):
            Y = [torch.addmm(torch.addmm(_G[(k, l)][2].to(DT), h, _G[(k, l)][1].to(DT)), zz[:, _G[(k, l)][3]], _G[(k, l)][0].to(DT)) for l in range(LB)]
            out.append(B.rope(torch.stack([B.knorm(l, y) for l, y in enumerate(Y)])) if k == "k" else B.heads(torch.stack(Y)))
        return out
    B.m.model(_ids[None].to(dev), use_cache=True); mapped()
    META["ms"] = dict(draft_prefill=clock(lambda: B.m.model(_ids[None].to(dev), use_cache=True)), encode_and_map=clock(mapped),
                      window=clock(lambda: B.m.model(_ids[-WIN:][None].to(dev), use_cache=True)), large_prefill=clock(lambda: BIG.m.model(_ids[None].to(dev), use_cache=True), 3))
    log("milliseconds", META["ms"]); del _kv, _G; free()

    def rounds(ok, k):
        """Tokens per pass of the large model with drafts of k tokens."""
        t = r = 0
        while t < len(ok):
            a = 0
            while a < k and t + a < len(ok) and ok[t + a]: a += 1
            t += a + 1; r += 1
        return len(ok) / r
    ROWS = {}
    for name, items in SETS.items():
        ROWS[name] = rows = []; short = name in SHORT
        for i, it in enumerate(items):
            ids = it["pre"]; ref = reference(ids, it["q"], NEW_ANS if short else NEW, short); p = Prompt(ids, items[(i + len(items) // 2) % len(items)]["pre"]); row = {}
            for nm, K, V, _ in caches(p, ids):
                got = step(B, mkcache(K, V), torch.cat([it["q"], ref[:-1]]), 0)[len(it["q"]) - 1:].argmax(-1).cpu(); ok = (got == ref).tolist()
                row[nm] = dict(agree=float(np.mean(ok)), t4=rounds(ok, 4), t8=rounds(ok, 8))
            rows.append(dict(n=len(ref), cond=row)); del p; free()
            if i % 8 == 7 or i == len(items) - 1: log(f"{name} {i + 1}/{len(items)} tokens per pass (k=4)", " ".join(f"{c}:{np.mean([r['cond'][c]['t4'] for r in rows]):.2f}" for c in row))
    OUT.write_text(json.dumps(dict(meta=dict(META, idea=KIND, src=SRC, tgt=TGT, T=T, ncal=NCAL, ncode=NCODE, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", r2={k: [float(np.mean(v["k"])), float(np.mean(v["v"]))] for k, v in R2.items()}, elapsed_s=round(time.time() - t0, 1)), sets=ROWS)))
    log(f"PASSED, wrote {OUT}")

# ================================================================ compute-assisted difference storage
if KIND == "part":
    for s in S: s.M.m.to("cpu")
    MS = [m for m in SPLITS if m > 0]; free()
    if not tied: B.m.lm_head.to("cpu")
    _s = [B.run(x)[2] for x in cal_ids[:4] + cal_ids[-4:]]
    CS = {m: ((x := torch.cat([q[m][SINK:].float() for q in _s])).mean(0), x.std(0).clamp_min(1e-3)) for m in MS}; del _s
    feat = lambda ids, st: torch.cat([e2(ids)] + [(st[m].float() - CS[m][0]) / CS[m][1] for m in MS], 1)
    GR = {k: Gram([2 * HB] + [HB] * len(MS), LB * B.HD) for k in "kv"}; YYs = {k: Z0(LB, B.HD, B.HD) for k in "kv"}
    for ids in cal_ids:
        kv, kpre, st, _ = B.run(ids); x = feat(ids, st)[SINK:]
        for k, y in (("k", kpre), ("v", kv[LB:])):
            y = y[:, SINK:].float() - SH[k].view(LB, 1, B.HD); GR[k].add(x, flat(y)); YYs[k].baddbmm_(y.transpose(1, 2), y)
    peak("covariances"); B.m.to("cpu"); free(); FIT, YY = {}, {}
    SIDE = {"text": (1, 0)} | {f"p{m}": (i + 2, m) for i, m in enumerate(MS)}
    for k in "kv":
        g = GR.pop(k).close(); my = g.my.view(LB, B.HD); FIT[k] = dict(mx=g.mx.float(), my=g.my.float() + SH[k]); base = YYs.pop(k).double() / g.n - torch.einsum("la,lb->lab", my, my)
        for side, (nb, m) in SIDE.items():
            W, r2, _ = g.solve(nb); nx = len(W); C = base.clone()
            for l in range(LB):
                s_ = slice(l * B.HD, (l + 1) * B.HD); a, c = W[:, s_].double(), g.C[:nx, s_].double(); x = a.T @ c; C[l] += a.T @ (g.G[:nx, :nx].double() @ a) - x - x.T
            ev, U = torch.linalg.eigh((C + C.transpose(1, 2)) / 2); n_ = min(RMAX, B.HD)
            YY[(side, k)] = (ev[:, -n_:].flip(1).clamp_min(0).float(), U[:, :, -n_:].flip(2).float()); FIT[k][side] = W.half() if dev == "cuda" else W
            META.setdefault("left_over", {}).setdefault(side, {})[k] = round((C[m:].diagonal(dim1=1, dim2=2).sum() / base[m:].diagonal(dim1=1, dim2=2).sum()).item(), 4)
        del g, base, C, U; free()
    B.m.to(dev); log("share of the variance of the stored layers that is left over:", META["left_over"])
    RATES = {"text": [32, 64, 128], "p4": [64, 128, 256], "p9": [64, 128, 256, 512]}; RATES = {s_: RATES.get(s_, [64, 128, 256]) for s_ in SIDE}
    if E_("KV_RATES"): RATES = {s_: [int(r) for r in E_("KV_RATES").split(",")] for s_ in SIDE}
    QT = torch.tensor([0.0] + [QSTEP[i] for i in range(1, 9)], device=dev); COD = {}
    for side, rs in RATES.items():
        for r in rs:
            for k in "kv":
                ev = YY[(side, k)][0]; b = torch.from_numpy(np.stack([allocate(v, max(16 * B.HD // r, 1)) for v in ev.cpu().numpy()])).to(dev); b[:SIDE[side][1]] = 0
                COD[(side, r, k)] = (b.float()[:, None], (ev.sqrt() * QT[b]).clamp_min(1e-20)[:, None])
    META["bits_per_token"] = {f"{s_}_{r}": int(sum(COD[(s_, r, k)][0].sum().item() for k in "kv")) for s_, rs in RATES.items() for r in rs}
    def code(x, side, r, k):
        b, st = COD[(side, r, k)]; E = YY[(side, k)][1]; h = 2 ** (b - 1); z = bmm(x, E); q = torch.minimum(torch.maximum(torch.floor(z / st), -h), h - 1)
        return bmm(torch.where(b > 0, (q + .5) * st, torch.zeros_like(z)), E.transpose(1, 2))
    def conditions_(ids, i, docs):
        Kx, Vx, kpre, v, st = exact_kv(ids); X = feat(ids, st); Y = {"k": kpre.float(), "v": v.float()}; del st, kpre, v
        yield "exact", Kx, Vx
        yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
        for side, rs in RATES.items():
            m = SIDE[side][1]; P = {}
            for k in "kv": W = FIT[k][side].float(); P[k] = ((X[:, :len(W)] - FIT[k]["mx"][:len(W)]) @ W + FIT[k]["my"]).view(T, LB, B.HD).transpose(0, 1); del W
            for r in [0] + rs:
                D = [(P[k] if r == 0 else P[k] + code(Y[k] - P[k], side, r, k)).to(DT) for k in "kv"]; K, V = keep_hot(*to_kv(*D), Kx, Vx); K[:m], V[:m] = Kx[:m], Vx[:m]
                yield side + (f"_{r}" if r else ""), K, V

# ================================================================ context correction by a small model
if KIND == "ctx":
    A = M(SMALL); LA = A.L; CH, SK = min(512, T // 4), 4; NREC = [64, 160] if CH == 512 else [CH // 8, CH * 5 // 16]
    seqs = [torch.cat([cal_ids[i], cal_ids[i + 1]]) for i in range(0, NCAL - 1, 2)]; nch = 2 * P_CAL // CH; D2, F2 = 2 * B.HD, 2 * A.HD
    near = [sorted({min(max(math.floor((l + .5) * LA / LB - .5 + 1e-6) + d, 0), LA - 1) for d in (0, 1)}) for l in range(LB)]; near = [n if len(n) == 2 else [n[0], n[0]] for n in near]; NI = torch.tensor(near, device=dev)
    alone = lambda m, ids: torch.cat([(r := m.run(ids))[1], r[0][m.L:]], -1).float()                       # [L, t, 2 HD], K before norm and V
    def change(ids, n):
        """What the preceding context changes in the small model's cache of every chunk but the first: [LA, n - 1, CH, 2 HD]."""
        full = alone(A, ids).view(LA, n, CH, F2)[:, 1:]; return full - torch.stack([alone(A, ids[c * CH:(c + 1) * CH]) for c in range(1, n)], 1)
    pick = lambda d, l: d[NI[l]].transpose(0, 1).transpose(1, 2).flatten(2).flatten(0, 1)                  # [chunks * CH, 4 HD]
    NF = D2 + 2 * F2; G, C = Z0(LB, NF, NF), Z0(LB, NF, D2); mx, my, n_ = Z64(LB, NF), Z64(LB, D2), 0; TAB = Z64(LB, CH, D2); base = None; late = (torch.arange(CH, device=dev) >= SK).repeat(nch - 1)
    xy = lambda q: (torch.stack([alone(B, q[c * CH:(c + 1) * CH]) for c in range(1, nch)], 1), alone(B, q).view(LB, nch, CH, D2)[:, 1:])
    for q in seqs: x, y = xy(q); TAB += (y - x).sum(1).double(); base = x[:, :, SK:].mean((1, 2)) if base is None else base
    TAB = (TAB / (len(seqs) * (nch - 1))).float()
    for q in seqs:
        x, y = xy(q); y = (y - x - TAB[:, None]).flatten(1, 2)[:, late]; d = change(q, nch)
        for l in range(LB):
            f = torch.cat([x[l].flatten(0, 1) - base[l], pick(d, l)], 1)[late]; G[l].addmm_(f.T, f); C[l].addmm_(f.T, y[l]); mx[l] += f.sum(0).double(); my[l] += y[l].sum(0).double()
        n_ += int(late.sum())
    peak("covariances"); mx /= n_; my /= n_; WR = {"ridge": [], "ctx": []}; R2c = {"ridge": [], "ctx": []}
    for l in range(LB):
        g = G[l].double() / n_ - torch.outer(mx[l], mx[l]); c = C[l].double() / n_ - torch.outer(mx[l], my[l]); dg = g.diagonal()
        rg = torch.cat([torch.full((D2,), 10 * LAM * dg[:D2].mean().item(), device=dev, dtype=torch.float64), torch.full((2 * F2,), 10 * LAM * dg[D2:].mean().item(), device=dev, dtype=torch.float64)])
        for nm, k in (("ridge", D2), ("ctx", NF)):
            w = torch.cholesky_solve(c[:k], chol(g[:k, :k], rg[:k])); WR[nm].append(w.half() if dev == "cuda" else w.float()); R2c[nm].append((w * c[:k]).sum().item())
    META["captured"] = {k: round(sum(v), 2) for k, v in R2c.items()}; mx, my = mx.float(), my.float(); del G, C, g, c; free(); peak("fit"); META.update(chunk=CH, near=near[:3])
    log("variance of the change captured (ridge, with the small model):", META["captured"])
    def conditions_(ids, i, docs):
        Kx, Vx, _, _, _ = exact_kv(ids); n = T // CH; x = torch.stack([alone(B, ids[c:c + CH]) for c in range(0, T, CH)], 1); xm = x.clone(); xm[:, 1:] += TAB[:, None]
        kv = lambda y: keep_hot(*to_kv(*y.flatten(1, 2).to(DT).split(B.HD, -1)), Kx, Vx, first=CH)
        def fix(nm, d):
            y = xm.clone()
            for l in range(LB):
                f = x[l, 1:].flatten(0, 1) - base[l]; f = f if d is None else torch.cat([f, pick(d, l)], 1)
                r = ((f - mx[l, :f.shape[1]]) @ WR[nm][l].float() + my[l]).view(n - 1, CH, D2); r[:, :SK] = 0; y[l, 1:] += r
            return y
        yield "exact", Kx, Vx
        yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
        K0, V0 = kv(x); yield "naive", K0, V0
        Km, Vm = kv(xm); yield "mean", Km, Vm
        yield ("ridge", *kv(fix("ridge", None)))
        Kc, Vc = kv(fix("ctx", change(ids, n))); yield "ctx", Kc, Vc
        yield ("ctx wrong", *kv(fix("ctx", change(docs[(i + 1) % len(docs)], n))))
        P = {q: torch.cat([torch.arange(c, c + q, device=dev) for c in range(CH, HOT1, CH)]) for q in NREC}
        P = {q: v[v < HOT1] for q, v in P.items()}
        for q, v in P.items(): yield (f"re{q}", *recompute(ids, K0, V0, v))
        yield (f"mean+re{NREC[0]}", *recompute(ids, Km, Vm, P[NREC[0]]))
        yield (f"ctx+re{NREC[0]}", *recompute(ids, Kc, Vc, P[NREC[0]]))

# ================================================================ evaluation of part and ctx
if KIND != "draft":
    if KIND == "part" and not tied: B.m.lm_head.to(dev)
    RES = {"meta": dict(idea=KIND, src=SMALL if KIND == "ctx" else None, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, ncode=NCODE, layers=LB, smoke=SMOKE, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"), **PLAIN}
    def save(final=False): RES["meta"].update(META, elapsed_s=round(time.time() - t0, 1)); (OUT if final else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))
    for dom, docs in DOMAINS.items():
        RES["text"][dom] = rows = []; pres = [p for p, _ in docs]
        for i, (pre, cont) in enumerate(docs):
            rows.append(dict(cond={n: B.cont_nll(K, V, cont) for n, K, V in conditions_(pre, i, pres)})); free()
            if i == 0: peak(f"first {dom} document"); full = B.m(torch.cat([pre, cont])[None].to(dev), logits_to_keep=len(cont)).logits[0, :-1].float(); d = F.cross_entropy(full, cont[1:].to(dev)).item() - rows[0]["cond"]["exact"]; log(f"sanity: exact cache against a plain run, NLL difference {d:+.4f}"); assert abs(d) < 0.03; del full
            if i % 8 == 7 or i == len(docs) - 1: log(f"{dom} {i + 1}/{len(docs)} ppl", " ".join(f"{c}:{math.exp(np.mean([r['cond'][c] for r in rows])):.2f}" for c in rows[0]["cond"])); save()
    for kind, n_it in NITEM.items():
        RES["needle"][kind] = rows = []; pres = [x["pre"] for x in ITEMS[kind]]
        for i, it in enumerate(ITEMS[kind][:n_it]):
            rows.append(dict(text=it["text"], cond={n: B.choose(K, V, it) for n, K, V in conditions_(it["pre"], i, pres)})); free()
            if i % 8 == 7 or i == n_it - 1: log(f"{kind} {i + 1}/{n_it} (em/nll)", " ".join(f"{c}:{np.mean([r['cond'][c]['em'] for r in rows]):.2f}/{np.mean([r['cond'][c]['nll'] for r in rows]):.2f}" for c in rows[0]["cond"])); save()
    save(final=True); log(f"PASSED, wrote {OUT}")
