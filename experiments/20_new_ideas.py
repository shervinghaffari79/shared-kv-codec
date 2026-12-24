"""Screening of four ideas that reuse precomputed work, one per run (KV_IDEA). All maps are closed-form ridge regressions.

depth  Depth-parallel prefill (time). A transformer's layers wait for each other. Here the receiver's state entering layer c is
       predicted from the small model's 16x cache and the token embeddings, so the layers below and above c can run at the same time
       on two devices. dp2 cuts at half depth, dp4 at each quarter; dp2g rescales the predicted state to its usual variance.
       Same latency on one device: a16.{c} = the lower half computed, the rest mapped from its state and the small cache; low+J = the lower
       layers computed, the rest mapped from text and small cache. top = lower half mapped, upper half run from the predicted state.
depthctl  Control of depth: the upper half run from the state predicted for ANOTHER document (dp2 wrong) or from the mean state (dp2 mean), and
       the same on Python code and German, on which the map was not fitted.
diff   Store the difference (storage). The receiver's own cache is kept for later reuse as its difference from what the small model's stored
       16x cache and the text predict (small{r}), against coding it alone (none{r}) or its difference from the text prediction (text{r}).
adapt  Prompt-adaptive map (quality away from the calibration text). Attention is causal, so the receiver can compute the first n tokens
       exactly at n/T of the cost. A{n} also uses them to correct the map for this prompt: Bayesian linear regression with the calibration
       text as the prior, its strength chosen by leave-one-out error on the n tokens. P{n}: the n exact tokens without correction;
       M{n}: corrects the mean only; J: no exact tokens. Domains: WikiText-2, Python code, German books.
chunk  Chunk reuse (time, one model). Documents are cut in chunks of 512 tokens whose caches were computed alone. A map per layer predicts the
       change that the preceding context would have caused (ridge), against no correction (naive), the mean change per position in the chunk
       (mean) and recomputing the first 64 tokens of every chunk in context (re64).
As in experiments 14-18, the first page and the last two pages are exact in every arm.
"""
import json, os
from pathlib import Path
IDEA, _smoke = os.environ.get("KV_IDEA", "depth"), os.environ.get("KV_SMOKE") == "1"
CTL = IDEA == "depthctl"; IDEA = "depth" if CTL else IDEA
assert IDEA in ("depth", "diff", "adapt", "chunk")
for _k, _v in {"KV_SRCS": "Qwen/Qwen3-0.6B", "KV_PASSES": "16", "KV_SPLITS": "0,18", "KV_OUT": f"/content/idea_{IDEA}.json",
               "KV_NWT": "2" if _smoke else ("24" if IDEA == "adapt" or CTL else "48"), "KV_NITEM": '{"digits8": 2}' if _smoke else '{"digits8": 48}'}.items():
    os.environ.setdefault(_k, _v)
_here = Path(__file__).resolve().parent
_line = "# ================================================================ "
_file, _stop = {"depth": ("18_two_sources_key_length.py", _line + "evaluation"), "chunk": ("15_receiver_side_information.py", "A, B = M(SRC), M(TGT)")}.get(
    IDEA, ("18_two_sources_key_length.py", _line + "receiver maps"))
os.environ["KV_SRC"] = os.environ["KV_SRCS"]
_head, _mark, _ = (_here / _file).read_text().partition(_stop)
assert _mark
exec(compile(_head, _file, "exec"))
if IDEA == "chunk":
    B = M(TGT); LB, HB = B.L, B.m.config.hidden_size
    flat = lambda x: x.transpose(0, 1).flatten(1).float()
    Z0 = lambda *n: torch.zeros(*n, device=dev)
    Z64 = lambda *n: torch.zeros(*n, device=dev, dtype=torch.float64)
    def chol(G, ridge):
        G = G.double(); G.diagonal().add_(ridge); return torch.linalg.cholesky(G)
HOT = torch.cat([torch.arange(HOT0), torch.arange(HOT1, T)]).to(dev)
META, DOMAINS = {}, {"wikitext": WT}
to_kv = lambda K, V: (B.rope(torch.stack([B.knorm(l, K[l]) for l in range(LB)])), B.heads(V).clone())       # [LB, T, HD] before norm and rotation

def exact_kv(ids):
    kv, kpre, st, out = B.run(ids, want_cache=True)
    K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(LB)])
    return torch.cat(K), torch.cat(V), kpre, kv[LB:], st

def keep_hot(K, V, Kx, Vx, first=HOT0):
    K, V = K.clone(), V.clone(); hot = torch.cat([torch.arange(first), torch.arange(HOT1, T)]).to(dev)
    K[:, :, hot], V[:, :, hot] = Kx[:, :, hot], Vx[:, :, hot]
    return K, V

def check(what, K, V, Kx, Vx, tol):
    e = [((a.float() - b.float()).norm() / b.float().norm()).item() for a, b in ((K, Kx), (V, Vx))]
    log(f"check: {what}: relative error K {e[0]:.1e}, V {e[1]:.1e}"); META.setdefault("checks", {})[what] = e; assert max(e) < tol, what

class Gram:
    """Accumulates X'X, X'Y and means of blocks of features X for targets Y; solves with a ridge per block of X."""
    def __init__(self, blocks, ny):
        self.b, nx = np.cumsum([0] + blocks), sum(blocks)
        self.G, self.C, self.mx, self.my, self.yy, self.n = Z0(nx, nx), Z0(nx, ny), Z64(nx), Z64(ny), Z64(ny), 0
    def add(self, x, y):
        self.G.addmm_(x.T, x); self.C.addmm_(x.T, y); self.mx += x.sum(0).double(); self.my += y.sum(0).double(); self.yy += y.pow(2).sum(0).double(); self.n += len(x)
    def close(self):
        self.mx /= self.n; self.my /= self.n; self.G /= self.n; self.C /= self.n; self.yy = self.yy / self.n - self.my ** 2
        self.G -= torch.outer(self.mx, self.mx).float(); self.C -= torch.outer(self.mx, self.my).float()
        d = self.G.diagonal().double(); self.ridge = torch.cat([torch.full((int(b - a),), LAM * d[a:b].mean().item(), device=dev, dtype=torch.float64) for a, b in zip(self.b, self.b[1:])])
        return self
    def solve(self, nb, cols=None, step=1024):
        """Weights using the first nb blocks, and the share of the variance they explain."""
        k = int(self.b[nb]); L = chol(self.G[:k, :k], self.ridge[:k]); W, ev = [], 0.0
        for c in range(0, self.C.shape[1], step):
            w = torch.cholesky_solve(self.C[:k, c:c + step].double(), L); ev += (w * self.C[:k, c:c + step].double()).sum().item(); W.append(w.float())
        return torch.cat(W, 1), ev / self.yy.sum().item(), L.float()

if IDEA in ("depth", "diff", "adapt"):
    A0 = S[0]; LA, R = A0.L, A0.R
    e2 = lambda ids: (torch.cat([(e := B.m.model.embed_tokens(ids.to(dev)).float()), torch.cat([e[:1], e[:-1]])], 1) - SH["h"][:2 * HB]) / SDh[:2 * HB]
    codes = lambda ids: A0.encode(A0.M.run(ids)[0], 16)
    def all_codes(seqs):
        B.m.to("cpu"); free(); A0.M.m.to(dev); c = [codes(x).cpu() for x in seqs]; A0.M.m.to("cpu"); free(); B.m.to(dev); return c

import sysconfig
def other_domains():
    """Adds Python code (standard library) and German books to DOMAINS; returns the code tokens."""
    def cut(text, n):
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]; L_ = T + C_WT; n = min(n, len(ids) // L_)
        return [(ids[i * L_:i * L_ + T], ids[i * L_ + T:(i + 1) * L_]) for i in range(n)], ids
    lib = sorted(p for p in Path(sysconfig.get_paths()["stdlib"]).glob("*.py") if p.stat().st_size > 8000); random.Random(0).shuffle(lib)
    code_text = "\n\n".join(p.read_text(errors="ignore") for p in lib[:20 if SMOKE else 120])
    DOMAINS["code"], ids_code = cut(code_text, NWT)
    de = load_dataset("Helsinki-NLP/opus_books", "de-en", split="train")["translation"]
    DOMAINS["german"], _ = cut("\n".join(x["de"] for x in de[:3000 if SMOKE else 20000]), NWT)
    return ids_code

# ================================================================ idea 1: depth-parallel prefill
if IDEA == "depth":
    CUTS = sorted({round(LB * f) for f in (.25, .5, .75)}); MIDC = round(LB * .5); QC = CUTS[0]
    assert M1 == MIDC, f"set KV_SPLITS=0,{MIDC}"
    SPLITS[:] = sorted(set(SPLITS) | set(CUTS))
    near = {c: [min(max(s, 0), LA - 1) for s in range(round(c / LB * LA) - 4, round(c / LB * LA) + 4)] for c in CUTS}
    near = {c: sorted(set(v)) for c, v in near.items()}
    def feats(c, ids, z): return torch.cat([e2(ids), flat(z[:LA][near[c]]), flat(z[LA:][near[c]])], 1)
    cz = all_codes(cal_ids)
    for s in S: s.M.m.to("cpu")
    GR = {c: Gram([2 * HB, len(near[c]) * R, len(near[c]) * R], HB) for c in CUTS}
    for ids, z in zip(cal_ids, cz):
        st = B.run(ids)[2]; z = A0.decode(z.to(dev), 16)
        for c in CUTS: GR[c].add(feats(c, ids, z)[SINK:], st[c][SINK:].float())
    del cz; WC = {}
    for c in CUTS:
        g = GR.pop(c).close(); W, r2, _ = g.solve(3); WC[c] = (W, g.mx.float(), g.my.float(), r2 ** -0.5); META.setdefault("state_r2", {})[c] = round(r2, 4); del g; free()
    log("share of the variance of the receiver's state predicted at each cut:", META["state_r2"])
    REPL = {}
    def _rep(i):
        def f(mod, args, kw):
            if i not in REPL: return None
            h = (args[0] if args else kw["hidden_states"]).clone(); h[0, HOT0:] = REPL[i][HOT0:].to(h.dtype)
            return ((h,) + args[1:], kw) if args else (args, {**kw, "hidden_states": h})
        return f
    for c in CUTS: B.m.model.layers[c].register_forward_pre_hook(_rep(c), with_kwargs=True)
    def run_from(ids, st):
        REPL.update(st); out = B.m.model(ids[None].to(dev), use_cache=True); REPL.clear()
        return tuple(torch.cat(x) for x in zip(*[cache_kv(out.past_key_values, l) for l in range(LB)]))
    J, JM = "a16.0", f"a16.{MIDC}"; ERR = {}
    def conditions_(ids, other):
        p = Prompt(ids, ids); z = A0.decode(p.src[False][0][16], 16); Kx, Vx = p.Kx, p.Vx
        st = {c: (feats(c, ids, z) - WC[c][1]) @ WC[c][0] + WC[c][2] for c in CUTS}
        stg = {MIDC: WC[MIDC][2] + WC[MIDC][3] * (st[MIDC] - WC[MIDC][2])}
        yield "exact", Kx, Vx
        yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
        KJ, VJ = p.predict(J); yield "J", KJ, VJ
        KM, VM = p.predict(JM); yield JM, KM, VM
        yield f"low{QC}+J", torch.cat([Kx[:QC], KJ[QC:]]), torch.cat([Vx[:QC], VJ[QC:]])
        yield f"low{MIDC}+J", torch.cat([Kx[:MIDC], KJ[MIDC:]]), torch.cat([Vx[:MIDC], VJ[MIDC:]])
        for name, s in (("dp2", {MIDC: st[MIDC]}), ("dp2g", stg), ("dp4", st)):
            K, V = keep_hot(*run_from(ids, s), Kx, Vx); yield name, K, V
            if name == "dp2":
                for k, a, b in (("dp2", V, Vx), (JM, VM, Vx)): ERR.setdefault(k, []).append(((a - b)[MIDC:].float().pow(2).sum((1, 2, 3)) / b[MIDC:].float().pow(2).sum((1, 2, 3))).tolist())
                yield "top", torch.cat([KJ[:MIDC], K[MIDC:]]), torch.cat([VJ[:MIDC], V[MIDC:]])
        META["value_error_by_layer"] = {k: np.mean(v, 0).round(4).tolist() for k, v in ERR.items()}
    if CTL:                                                  # is the WikiText-2 score of dp2 information about this document?
        ids_code = other_domains(); NEXT = {id(p[0]): d[(i + 1) % len(d)][0] for d in DOMAINS.values() for i, p in enumerate(d)}
        def conditions_(ids, other):
            wrong = NEXT.get(id(ids), WT[0][0]); p = Prompt(ids, wrong); Kx, Vx = p.Kx, p.Vx; MU = WC[MIDC][2]
            pred = lambda x, w: (feats(MIDC, x, A0.decode(p.src[w][0][16], 16)) - WC[MIDC][1]) @ WC[MIDC][0] + MU
            sr, sw = pred(ids, False), pred(wrong, True); g = lambda s: MU + WC[MIDC][3] * (s - MU)
            yield "exact", Kx, Vx
            yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
            KJ, VJ = p.predict(J); yield f"low{MIDC}+J", torch.cat([Kx[:MIDC], KJ[MIDC:]]), torch.cat([Vx[:MIDC], VJ[MIDC:]])
            yield (JM, *p.predict(JM))
            for name, s in (("dp2", sr), ("dp2g", g(sr)), ("dp2 wrong", sw), ("dp2g wrong", g(sw)), ("dp2 mean", MU.expand_as(sr))): yield (name, *keep_hot(*run_from(ids, {MIDC: s}), Kx, Vx))
    A0.M.m.to("cpu"); SWAP = True; free(); peak("fit")
    _x = WT[0][0]; _kx, _vx, _, _, _st = exact_kv(_x); _k, _v = run_from(_x, {c: _st[c] for c in CUTS}); check("the true states at the cuts give the exact cache", _k, _v, _kx, _vx, 1e-3)
    META.update(cuts=CUTS, half=MIDC, quarter=QC, r2={k: [float(np.mean(R2[k]["k"])), float(np.mean(R2[k]["v"]))] for k in (J, JM)})

# ================================================================ ideas 2 and 3: one map from text and all layers of the small cache
if IDEA in ("diff", "adapt"):
    feat = lambda ids, z: {"k": torch.cat([(e := e2(ids)), flat(z[:LA])], 1), "v": torch.cat([e, flat(z[LA:])], 1)}
    cz = all_codes(cal_ids); FIT, YY = {}, {}
    if not tied: B.m.lm_head.to("cpu")
    for kind in "kv":                                        # one kind at a time, the covariances are large
        B.m.to(dev); g = Gram([2 * HB, LA * R], LB * B.HD); yy = Z0(LB, B.HD, B.HD)
        for ids, z in zip(cal_ids, cz):
            kv, kpre, _, _ = B.run(ids); y = (kpre if kind == "k" else kv[LB:])[:, SINK:].float()
            g.add(feat(ids, A0.decode(z.to(dev), 16))[kind][SINK:], flat(y) - SH[kind])
            y = y - SH[kind].view(LB, 1, B.HD); yy.baddbmm_(y.transpose(1, 2), y)
        peak(f"covariances {kind}"); B.m.to("cpu"); free(); g.close()
        W, r2, L = g.solve(2); my = g.my.view(LB, B.HD)
        FIT[kind] = dict(W=W.half() if dev == "cuda" else W, mx=g.mx.float(), my=g.my.float() + SH[kind], var=g.yy.view(LB, B.HD).sum(1).float())
        if IDEA == "adapt": FIT[kind]["L"] = L.cpu()
        if IDEA == "diff":
            C = {"none": yy.double() / g.n - torch.einsum("la,lb->lab", my, my)}
            Wt, r2t, _ = g.solve(1); FIT[kind]["Wt"] = Wt.half() if dev == "cuda" else Wt
            for side, w in (("text", Wt), ("small", W)):
                C[side] = C["none"].clone(); nx = len(w)
                for l in range(LB):
                    s = slice(l * B.HD, (l + 1) * B.HD); a, c = w[:, s].double(), g.C[:nx, s].double()
                    x = a.T @ c; C[side][l] += a.T @ (g.G[:nx, :nx].double() @ a) - x - x.T
            RB = min(RMAX, B.HD); META.setdefault("r2", {})[kind] = dict(text=round(r2t, 4), small=round(r2, 4))
            for side, c in C.items():
                ev, U = torch.linalg.eigh((c + c.transpose(1, 2)) / 2); YY[(side, kind)] = (ev[:, -RB:].flip(1).clamp_min(0).float(), U[:, :, -RB:].flip(2).float())
            del C, U
        else: META.setdefault("r2", {})[kind] = round(r2, 4)
        del g, yy, W, L; free()
    del cz; B.m.to(dev)
    log("share of the receiver's variance predicted:", META["r2"])

if IDEA == "diff":
    RATES = {"none": [16, 32, 64, 128], "text": [32, 64, 128], "small": [32, 64, 128, 256]}
    QT = torch.tensor([0.0] + [QSTEP[i] for i in range(1, 9)], device=dev); COD = {}
    for side, rs in RATES.items():
        for r in rs:
            for k in "kv":
                ev, _ = YY[(side, k)]; b = torch.from_numpy(np.stack([allocate(v, 16 * B.HD // r) for v in ev.cpu().numpy()])).to(dev)
                COD[(side, r, k)] = (b.float()[:, None], (ev.sqrt() * QT[b]).clamp_min(1e-20)[:, None])
    META["bits_per_token"] = {f"{s}{r}": int(sum(COD[(s, r, k)][0].sum().item() for k in "kv")) for s, rs in RATES.items() for r in rs}
    META["small_cache_bits_per_token"] = A0.codec(16)[2]
    def code(x, side, r, k):
        b, st = COD[(side, r, k)]; E = YY[(side, k)][1]; h = 2 ** (b - 1); z = torch.bmm(x, E)
        q = torch.minimum(torch.maximum(torch.floor(z / st), -h), h - 1)
        return torch.bmm(torch.where(b > 0, (q + .5) * st, torch.zeros_like(z)), E.transpose(1, 2))
    def conditions_(ids, other):
        A0.M.m.to(dev); z = A0.decode(codes(ids), 16); A0.M.m.to("cpu")
        Kx, Vx, kpre, v, _ = exact_kv(ids); Y = {"k": kpre.float(), "v": v.float()}; X = feat(ids, z); DEC, ex = {}, {}
        for k in "kv":
            f = FIT[k]; x = X[k] - f["mx"]; my = f["my"].view(LB, 1, B.HD)
            P = {"none": my, "text": my + (x[:, :2 * HB] @ f["Wt"].float()).view(T, LB, B.HD).transpose(0, 1), "small": my + (x @ f["W"].float()).view(T, LB, B.HD).transpose(0, 1)}
            for side, rs in RATES.items():
                for r in rs: DEC[(side, r, k)] = (P[side] + code(Y[k] - P[side], side, r, k)).to(DT).cpu()
            DEC[("small", 0, k)] = P["small"].to(DT).cpu(); del P, x, f
        dec = lambda *c: to_kv(*[DEC[(*c, k)].to(dev) for k in "kv"]); del Y, X, kpre, v; free()
        yield "exact", Kx, Vx
        yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
        yield ("map only", *keep_hot(*dec("small", 0), Kx, Vx))
        for side, rs in RATES.items():
            for r in rs: yield (f"{side}{r}", *keep_hot(*dec(side, r), Kx, Vx))

if IDEA == "adapt":
    NS = [n for n in (512, 1024) if n < HOT1 // 2] or [T // 4]; PRIOR = [30, 100, 300, 1000, 3000, 10000, 30000, 100000]; BIAS = 30.0
    ids_code = other_domains()
    _keep, ids_test = ids_test, ids_code                     # the same passkeys inside code
    ITEMS["digits8_code"] = [dict(it, pre=insert(i, enc(FRAMES["digits8"][0].format(it["text"][0])))[0]) for i, it in enumerate(ITEMS["digits8"])]
    ids_test = _keep; NITEM = {"digits8_code": NITEM["digits8"]}; PICK = {}
    META["documents"] = {k: len(v) for k, v in DOMAINS.items()}
    def conditions_(ids, other):
        A0.M.m.to(dev); z = A0.decode(codes(ids), 16); A0.M.m.to("cpu")
        Kx, Vx, kpre, v, _ = exact_kv(ids); X = feat(ids, z); OUT_ = {}
        for k, y in (("k", kpre), ("v", v)):
            f = FIT[k]; x = X[k] - f["mx"]; base = x @ f["W"].float() + f["my"]; OUT_[("J", k)] = base
            xw = torch.linalg.solve_triangular(f["L"].to(dev), x.T, upper=False).T; w = f["var"].clamp_min(1e-9).rsqrt().repeat_interleave(B.HD)
            for n in NS:
                a = slice(SINK, n); Res = flat(y)[a] - base[a]; Kn = (xw[a] @ xw[a].T + BIAS).double(); best = None
                for g in PRIOR:                              # g: how many tokens the calibration text counts for
                    H = torch.linalg.inv(Kn + g * torch.eye(len(Kn), device=dev, dtype=torch.float64)); al = H.float() @ Res
                    e = ((al / H.diagonal().float()[:, None]) * w).pow(2).mean().item()
                    if best is None or e < best[0]: best = (e, g, al)
                PICK.setdefault(f"{n}{k}", []).append(best[1])
                OUT_[(f"A{n}", k)] = base + (xw @ xw[a].T + BIAS) @ best[2]; OUT_[(f"M{n}", k)] = base + Res.mean(0)
            del xw
        kv = lambda c: to_kv(*[OUT_[(c, k)].view(T, LB, B.HD).transpose(0, 1).to(DT) for k in "kv"])
        yield "exact", Kx, Vx
        yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
        yield ("J", *keep_hot(*kv("J"), Kx, Vx))
        for n in NS:
            for c, src_ in ((f"P{n}", "J"), (f"M{n}", f"M{n}"), (f"A{n}", f"A{n}")): yield (c, *keep_hot(*kv(src_), Kx, Vx, first=n))
        META["prior"] = {k: float(np.median(v)) for k, v in PICK.items()}
    META.update(ns=NS)

# ================================================================ idea 4: chunk caches with a linear correction
if IDEA == "chunk":
    CH, FIRST, SK = min(512, T // 4), 64, 4
    seqs = [torch.cat([cal_ids[i], cal_ids[i + 1]]) for i in range(0, NCAL - 1, 2)]; nch = 2 * P_CAL // CH
    pair = lambda kpre, v: torch.cat([kpre, v], -1).float()  # [LB, t, 2 HD]
    D2 = 2 * B.HD; G, C = Z0(LB, D2, D2), Z0(LB, D2, D2); mx, my, n_ = Z64(LB, D2), Z64(LB, D2), 0; TAB = Z64(LB, CH, D2); base = None
    alone = lambda ids: pair(*(lambda r: (r[1], r[0][LB:]))(B.run(ids)))
    for q in seqs:
        full = alone(q)
        for c in range(1, nch):
            x = alone(q[c * CH:(c + 1) * CH]); y = full[:, c * CH:(c + 1) * CH] - x; TAB += y.double()
            if base is None: base = x[:, SK:].mean(1)
            x, y = x[:, SK:] - base[:, None], y[:, SK:]
            G.baddbmm_(x.transpose(1, 2), x); C.baddbmm_(x.transpose(1, 2), y); mx += x.sum(1).double(); my += y.sum(1).double(); n_ += x.shape[1]
    TAB = (TAB / (len(seqs) * (nch - 1))).float(); mx /= n_; my /= n_
    WCH = torch.stack([torch.cholesky_solve(C[l].double() / n_ - torch.outer(mx[l], my[l]), chol(G[l].double() / n_ - torch.outer(mx[l], mx[l]), 10 * LAM * (G[l].diagonal().double() / n_).mean())) for l in range(LB)]).float()
    mx, my = (mx.float() + base)[:, None], my.float()[:, None]; del G, C; free(); peak("fit")
    META.update(chunk=CH, calibration_tokens=n_)
    def recompute(ids, K, V, pos):
        """Tokens at positions pos again, in context: they see all other entries of K, V before them and each other."""
        rest = torch.ones(T, dtype=torch.bool, device=dev); rest[pos] = False; kp = rest.nonzero()[:, 0]
        ok = torch.cat([kp[None] < pos[:, None], pos[None] <= pos[:, None]], 1)
        mask = torch.zeros(ok.shape, dtype=DT, device=dev).masked_fill_(~ok, torch.finfo(DT).min)[None, None]
        out = B.m.model(ids.to(dev)[pos][None], past_key_values=mkcache(K[:, :, kp], V[:, :, kp]), position_ids=pos[None], attention_mask=mask, use_cache=True)
        k, v = (torch.cat(x) for x in zip(*[cache_kv(out.past_key_values, l) for l in range(LB)]))
        K, V = K.clone(), V.clone(); K[:, :, pos], V[:, :, pos] = k[:, :, len(kp):], v[:, :, len(kp):]
        return K, V
    _x = WT[0][0]; _kx, _vx, _, _, _ = exact_kv(_x); _m = torch.arange(HOT0, HOT1, device=dev); _k, _v = _kx.clone(), _vx.clone(); _k[:, :, _m] = 0; _v[:, :, _m] = 0
    check("recomputing all middle tokens gives the exact cache", *recompute(_x, _k, _v, _m), _kx, _vx, .05); del _k, _v, _kx, _vx; free()
    def conditions_(ids, other):
        Kx, Vx, _, _, _ = exact_kv(ids); x = torch.stack([alone(ids[c:c + CH]) for c in range(0, T, CH)], 1)          # [LB, chunks, CH, 2 HD]
        r = x + my[:, None] + torch.einsum("lcta,lab->lctb", x - mx[:, None], WCH); r[:, :, :SK] = x[:, :, :SK] + TAB[:, None, :SK]
        kv = lambda y: keep_hot(*to_kv(*y.flatten(1, 2).to(DT).split(B.HD, -1)), Kx, Vx, first=CH)
        yield "exact", Kx, Vx
        yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
        K0, V0 = kv(x); yield "naive", K0, V0
        yield ("mean", *kv(x + TAB[:, None]))
        K1, V1 = kv(r); yield "ridge", K1, V1
        pos = torch.cat([torch.arange(c, c + FIRST, device=dev) for c in range(CH, HOT1, CH)])
        yield (f"re{FIRST}", *recompute(ids, K0, V0, pos))
        yield (f"ridge+re{FIRST}", *recompute(ids, K1, V1, pos))

# ================================================================ evaluation
if IDEA in ("diff", "adapt") and not tied: B.m.lm_head.to(dev)
RES = {"meta": dict(idea="depthctl" if CTL else IDEA, src=None if IDEA == "chunk" else SRC, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, layers=LB, smoke=SMOKE, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                    torch=torch.__version__, **META), "text": {}, "needle": {}}

def save(final=False):
    RES["meta"].update(META, elapsed_s=round(time.time() - t0, 1)); (OUT if final else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))

for dom, docs in DOMAINS.items():
    RES["text"][dom] = rows = []
    for i, (pre, cont) in enumerate(docs):
        rows.append(dict(cond={n: B.cont_nll(K, V, cont) for n, K, V in conditions_(pre, None)})); free()
        if i == 0:
            peak(f"first {dom} document"); full = B.m(torch.cat([pre, cont])[None].to(dev), logits_to_keep=len(cont)).logits[0, :-1].float()
            d = F.cross_entropy(full, cont[1:].to(dev)).item() - rows[0]["cond"]["exact"]; log(f"sanity: exact cache against a plain run, NLL difference {d:+.4f}"); assert abs(d) < 0.03; del full
        if i % 8 == 7 or i == len(docs) - 1: log(f"{dom} {i + 1}/{len(docs)} ppl", " ".join(f"{c}:{math.exp(np.mean([r['cond'][c] for r in rows])):.2f}" for c in rows[0]["cond"])); save()
for kind, n_it in NITEM.items():
    RES["needle"][kind] = rows = []
    for i, it in enumerate(ITEMS[kind][:n_it]):
        rows.append(dict(text=it["text"], depth=it["depth"], cond={n: B.choose(K, V, it) for n, K, V in conditions_(it["pre"], None)})); free()
        if i % 8 == 7 or i == n_it - 1: log(f"{kind} {i + 1}/{n_it} (em/nll)", " ".join(f"{c}:{np.mean([r['cond'][c]['em'] for r in rows]):.2f}/{np.mean([r['cond'][c]['nll'] for r in rows]):.2f}" for c in rows[0]["cond"])); save()
save(final=True)
log(f"PASSED, wrote {OUT}", {k: v for k, v in META.items() if k != "r2"})
