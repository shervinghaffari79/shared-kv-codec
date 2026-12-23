"""Two source models for one receiver, and a predicted key length.

1. Two sources. The caches of two smaller models that read the same text are combined for a larger receiver. The question
   is asked at equal storage: both caches at a reduced size (EQ, e.g. a32b32) against each single cache at 16x. Because
   the combination reads 16 source layers (8 of each), the single caches are also read with 16 layers (a16w, b16w).
2. Key length. Regression shrinks keys. So far each head's deviations from its mean key are scaled by one constant.
   `_len` predicts the length of every token's key (log length, closed-form ridge from the receiver's embeddings and the
   lengths of the transferred source keys); `_orc` uses the true length, the most any length prediction could give.
   Only for receivers without key normalization (Qwen2.5, Llama): with one (Qwen3) the length is fixed by the model.
3. A pair outside the Qwen family, with one source: KV_SRCS holds one model.

Names: a, b = sources in the order of KV_SRCS; a16 = its cache at 16x; `.m` = m exact receiver layers. All readers also use the
receiver's embeddings of the current and previous token, except Sa16 / Sb16 (cache only) and own.m (receiver only).
`_wrong` = the caches of another document. Prompts, models and scoring come from experiment 15, whose file is executed up to
the point where it loads the models; the codec is `cur` of experiment 17.
"""
import json, os
from pathlib import Path
_smoke = os.environ.get("KV_SMOKE") == "1"
for _k, _v in {"KV_SRCS": "Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B", "KV_SPLITS": "0,4", "KV_OUT": "/content/two_sources.json",
               "KV_NWT": "2" if _smoke else "48",
               "KV_NITEM": '{"digits8": 2, "digits": 2, "name": 2}' if _smoke else '{"digits8": 48, "digits": 24, "name": 24}'}.items():
    os.environ.setdefault(_k, _v)
SRCS = os.environ["KV_SRCS"].split(",")
os.environ["KV_SRC"] = SRCS[0]
_head, _mark, _ = (Path(__file__).resolve().parent / "15_receiver_side_information.py").read_text().partition("A, B = M(SRC), M(TGT)")
assert _mark
exec(compile(_head, "15_receiver_side_information.py", "exec"))
for s in SRCS[1:]: assert AutoTokenizer.from_pretrained(s).get_vocab() == v1, "tokenizers differ"

# one pass over the calibration text per entry; each entry gives the rate of every source, the last one is EQ
PASSES = [[int(r) for r in p.split(",")] for p in E_("KV_PASSES", "16,16;32,32" if len(SRCS) == 2 else "16").split(";")]
SWAP = E_("KV_SWAP") == "1"                              # sources leave the GPU while the receiver reads
flat = lambda x: x.transpose(0, 1).flatten(1).float()    # [L, T, d] -> [T, L * d]
Z0 = lambda *n: torch.zeros(*n, device=dev)
Z64 = lambda *n: torch.zeros(*n, device=dev, dtype=torch.float64)
pin = lambda x: x.half().cpu().pin_memory() if dev == "cuda" else x.half()

def chol(G, ridge=None):
    G = G.double(); G.diagonal().add_(LAM * G.diagonal().mean() if ridge is None else ridge)
    return torch.linalg.cholesky(G)

def allocate(var, budget):
    d = np.array(QMSE); g = (var[:, None] * (d[:-1] - d[1:])[None]).ravel()
    pick = np.argpartition(-g, budget - 1)[:budget]
    b = np.zeros(len(var), dtype=np.int64); np.add.at(b, pick // 8, 1)
    return b

# ================================================================ sources and their codecs
class Source:
    def __init__(self, i, name):
        self.tag, self.M, self.cod = "ab"[i], M(name), {}
        self.L, self.HD, self.NH, self.DH = self.M.L, self.M.HD, self.M.NH, self.M.DH
        self.R = min(RMAX, self.HD)
        S = 2 * self.L; mu, G, n, self.mu = Z64(S, self.HD), Z0(S, self.HD, self.HD), 0, None
        for ids in cal_ids:
            X = self.M.run(ids)[0][:, SINK:].float()
            if self.mu is None: self.mu = X.mean(1)
            X -= self.mu[:, None]; mu += X.sum(1).double(); G.baddbmm_(X.transpose(1, 2), X); n += X.shape[1]
        mu /= n; self.E, self.ev = Z0(S, self.HD, self.R), Z0(S, self.R)
        for s in range(S):
            ev, U = torch.linalg.eigh(G[s].double() / n - torch.outer(mu[s], mu[s]))
            self.ev[s], self.E[s] = ev[-self.R:].flip(0).clamp_min(0).float(), U[:, -self.R:].flip(1).float()
        self.mu += mu.float(); self.M.m.to("cpu"); free()

    def codec(self, rate):
        if rate not in self.cod:
            b = torch.from_numpy(np.stack([allocate(v, 16 * self.HD // rate) for v in self.ev.cpu().numpy()])).to(dev)
            q = torch.tensor([0.0] + [QSTEP[i] for i in range(1, 9)], device=dev)
            self.cod[rate] = (b.float(), (self.ev.sqrt() * q[b]).clamp_min(1e-20), int(b.sum()))
        return self.cod[rate]

    def encode(self, kv, rate):
        bits, step, _ = self.codec(rate); half_ = (2 ** (bits - 1))[:, None]
        i = torch.floor(torch.bmm(kv.float() - self.mu[:, None], self.E) / step[:, None])
        i = torch.minimum(torch.maximum(i, -half_), half_ - 1)
        return torch.where(bits[:, None] > 0, i, torch.zeros_like(i)).to(torch.int8)

    def decode(self, i, rate):
        bits, step, _ = self.codec(rate)
        return torch.where(bits[:, None] > 0, (i.float() + 0.5) * step[:, None], torch.zeros((), device=dev))

    def loglen(self, Z):
        """Log length of every decoded source key, measured from the mean key, per layer and head: [T, L * NH]."""
        K = torch.bmm(Z[:self.L], self.E[:self.L].transpose(1, 2))
        return flat(K.view(self.L, -1, self.NH, self.DH).norm(dim=-1).clamp_min(1e-3).log())

S = [Source(i, s) for i, s in enumerate(SRCS)]
log("sources ready")
B = M(TGT)
LB, HB = B.L, B.m.config.hidden_size
M1 = [m for m in SPLITS if m < LB][-1]
NY, NHF = LB * B.HD, 3 * HB
BLK = {0: slice(0, 2 * HB), M1: slice(0, NHF)}           # embeddings of two tokens, then also the state after M1 layers
yl_ = lambda l: slice(l * B.HD, (l + 1) * B.HD)
tied = B.m.lm_head.weight is B.m.model.embed_tokens.weight
LENGTH = not B.normed

def hfeat(ids, st):
    e = B.m.model.embed_tokens(ids.to(dev)).float()
    return torch.cat([e, torch.cat([e[:1], e[:-1]]), st[M1].float()], 1)

def headlen(k):
    """[T, LB * HD], deviations from the mean key -> log length per layer and head [T, LB * NH]."""
    return k.view(len(k), LB * B.NH, B.DH).norm(dim=-1).clamp_min(1e-3).log()

# centers and scales, from a few sequences; the exact means follow in the first pass
SH, _n = {}, min(32, NCAL)
for ids in cal_ids[:_n]:
    kvB, kpre, st, _ = B.run(ids)
    for x, d in (("h", hfeat(ids, st)[SINK:]), ("k", flat(kpre[:, SINK:])), ("v", flat(kvB[LB:, SINK:]))):
        SH.setdefault(x, []).append(torch.stack([d.mean(0), d.pow(2).mean(0)]) if x == "h" else d.mean(0)[None])
SH = {x: torch.stack(v).mean(0) for x, v in SH.items()}
SDh = (SH["h"][1] - SH["h"][0] ** 2).clamp_min(1e-6).sqrt()
SH = {x: v[0] for x, v in SH.items()}
del kvB, kpre, st, d; free()

# ================================================================ receiver maps
MAP, GAIN, R2, LEN, LENR2, OWN = {}, {}, {}, {}, {}, None
CFG = {}                                                 # name -> (pass, exact layers it is read with)
tagname = lambda streams: "".join(S[i].tag + str(r) for i, r in streams)

def decode_pass(p, codes):
    """codes: one int8 array per source -> regressors for K and V, and the source key lengths."""
    Z = [S[i].decode(c.to(dev), PASSES[p][i]) for i, c in enumerate(codes)]
    return {"k": torch.cat([flat(z[:s.L]) for s, z in zip(S, Z)], 1), "v": torch.cat([flat(z[s.L:]) for s, z in zip(S, Z)], 1),
            "s": torch.cat([s.loglen(z) for s, z in zip(S, Z)], 1) if LENGTH else None}

def fit(p):
    global OWN
    rates, first = PASSES[p], OWN is None
    B.m.to("cpu"); free(); codes = []
    for s, r in zip(S, rates):
        s.M.m.to(dev); codes.append([s.encode(s.M.run(ids)[0], r)[:, SINK:].cpu() for ids in cal_ids]); s.M.m.to("cpu"); free()
    B.m.to(dev)
    if not tied: B.m.lm_head.to("cpu")                   # not needed here, 1 GB on the 7B receiver
    free()
    off = np.cumsum([0] + [s.L * s.R for s in S]); NZ = int(off[-1])
    loff = np.cumsum([0] + [s.L * s.NH for s in S]); NF, NL = 2 * HB + int(loff[-1]), LB * B.NH
    if first:
        OWN = dict(GHH=Z0(NHF, NHF), CH={k: Z0(NHF, NY) for k in "kv"}, MU={"h": Z64(NHF), "k": Z64(NY), "v": Z64(NY)}, YY={k: Z64(NY) for k in "kv"}, n=0)
    GZZ, GZH, CZ = ({k: Z0(NZ, n) for k in "kv"} for n in (NZ, NHF, NY))
    muz = {k: Z64(NZ) for k in "kv"}
    if LENGTH: GFF, CFY, mf, my, yy, sf, sy = Z0(NF, NF), Z0(NF, NL), Z64(NF), Z64(NL), Z64(NL), None, None
    for c, ids in enumerate(cal_ids):
        kvB, kpre, st, _ = B.run(ids)
        D = {"h": hfeat(ids, st)[SINK:], "k": flat(kpre[:, SINK:]), "v": flat(kvB[LB:, SINK:])}
        del kvB, kpre, st
        for x in D: D[x] -= SH[x]
        D["h"] /= SDh
        if first:
            for x, d in D.items(): OWN["MU"][x] += d.sum(0).double()
            for x in "kv": OWN["YY"][x] += D[x].pow(2).sum(0).double(); OWN["CH"][x].addmm_(D["h"].T, D[x])
            OWN["GHH"].addmm_(D["h"].T, D["h"]); OWN["n"] += len(D["h"])
        Z = decode_pass(p, [cs[c] for cs in codes])
        for cs in codes: cs[c] = None
        for k in "kv":
            z = Z[k]; muz[k] += z.sum(0).double(); GZZ[k].addmm_(z.T, z); GZH[k].addmm_(z.T, D["h"]); CZ[k].addmm_(z.T, D[k])
        if LENGTH:
            f, y = torch.cat([D["h"][:, :2 * HB], Z["s"]], 1), headlen(D["k"])
            if sf is None: sf, sy = f.mean(0), y.mean(0)
            f -= sf; y -= sy
            GFF.addmm_(f.T, f); CFY.addmm_(f.T, y); mf += f.sum(0).double(); my += y.sum(0).double(); yy += y.pow(2).sum(0).double()
        del D, Z, z
    peak(f"pass {p}, covariances")
    n = OWN["n"]; B.m.to("cpu"); free()
    if first:
        MU = OWN["MU"]
        for x in MU: MU[x] /= n
        OWN["GHH"] /= n; OWN["GHH"] -= torch.outer(MU["h"], MU["h"]).float()
        for k in "kv": OWN["CH"][k] /= n; OWN["CH"][k] -= torch.outer(MU["h"], MU[k]).float()
        OWN["VAR"] = {k: (OWN["YY"][k] / n - MU[k] ** 2).view(LB, B.HD) for k in "kv"}
    MU, CH = OWN["MU"], OWN["CH"]
    for k in "kv":
        muz[k] /= n
        for G, m in ((GZZ[k], muz[k]), (GZH[k], MU["h"]), (CZ[k], MU[k])): G /= n; G -= torch.outer(muz[k], m).float()

    def store(name, k, l, idx, WS, m, WH):
        yl = yl_(l); b = MU[k][yl] + SH[k][yl]; ev = Z64(B.HD)
        if WS is not None: b = b - muz[k][idx] @ WS; ev += (WS * CZ[k][:, yl][idx].double()).sum(0)
        if WH is not None: b = b - MU["h"][BLK[m]] @ WH; ev += (WH * CH[k][BLK[m], yl].double()).sum(0)
        MAP[(name, k, l)] = (None if WS is None else pin(WS), None if WH is None else pin(WH), b.float(), idx)
        R2.setdefault(name, {}).setdefault(k, []).append(round((ev.sum() / OWN["VAR"][k][l].sum()).item(), 4))
        if k == "k": GAIN[(name, l)] = (OWN["VAR"][k][l].view(B.NH, B.DH).sum(1) / ev.view(B.NH, B.DH).sum(1).clamp_min(1e-9)).sqrt().clamp_max(3.0).float()

    # stored caches read in this pass: every source alone, both together, and alone with twice as many layers
    subs = {tagname([(i, rates[i])]): ([i], KSEL) for i in range(len(S))}
    single = list(subs)
    if len(S) == 2:
        subs[tagname(list(enumerate(rates)))] = ([0, 1], KSEL)
        if p == 0: subs.update({c + "w": ([i], 2 * KSEL) for i, c in enumerate(single)})
    last = p == len(PASSES) - 1
    subs = {c: v for c, v in subs.items() if c not in CFG}
    for c in subs: CFG[c] = (p, [0] + ([M1] if (p == 0 and c in single) or (last and len(subs[c][0]) == len(S)) else []))
    for k in "kv":
        ridge = torch.cat([torch.full((s.L * s.R,), LAM * GZZ[k].diagonal()[off[i]:off[i + 1]].double().mean().item(), device=dev, dtype=torch.float64) for i, s in enumerate(S)])
        order = {}                                       # source layers by explained variance, per source and receiver layer
        for i, s in enumerate(S):
            sl = [slice(off[i] + j * s.R, off[i] + (j + 1) * s.R) for j in range(s.L)]
            fac = [chol(GZZ[k][q, q], ridge[q]) for q in sl]
            for l in range(LB):
                C = CZ[k][:, yl_(l)].double()
                order[(i, l)] = np.argsort([-(C[q] * torch.cholesky_solve(C[q], f)).sum().item() for q, f in zip(sl, fac)])
        def cols_of(c, l):
            src, n_sel = subs[c]
            return torch.cat([torch.arange(off[i] + j * S[i].R, off[i] + (j + 1) * S[i].R) for i in src for j in sorted(order[(i, l)][:n_sel].tolist())]).to(dev)
        for m, cols in BLK.items():
            LH = chol(OWN["GHH"][cols, cols])
            P = torch.cholesky_solve(GZH[k][:, cols].T.double(), LH)
            Sc = GZZ[k].double() - GZH[k][:, cols].double() @ P            # codes given the receiver's own features
            for l in range(m, LB):
                yl = yl_(l); PY = torch.cholesky_solve(CH[k][cols, yl].double(), LH)
                if first: store(f"own.{m}", k, l, None, None, m, PY)
                for c in subs:
                    if m not in CFG[c][1]: continue
                    idx = cols_of(c, l)
                    WS = torch.cholesky_solve(CZ[k][:, yl][idx].double() - P[:, idx].T @ CH[k][cols, yl].double(), chol(Sc[idx][:, idx], ridge[idx]))
                    store(f"{c}.{m}", k, l, idx, WS, m, PY - P[:, idx] @ WS)
                    if m == 0 and p == 0 and c in single:
                        store(f"S{c}.0", k, l, idx, torch.cholesky_solve(CZ[k][:, yl][idx].double(), chol(GZZ[k][idx][:, idx], ridge[idx])), 0, None)
            del P, Sc, LH
    if LENGTH:
        mf, my = mf / n, my / n
        GFF = GFF / n - torch.outer(mf, mf).float(); CFY = CFY / n - torch.outer(mf, my).float(); vy = yy / n - my ** 2
        dg = GFF.diagonal().double()
        for c in subs:
            if c.endswith("w"): continue
            cs = torch.cat([torch.arange(2 * HB)] + [torch.arange(2 * HB + loff[i], 2 * HB + loff[i + 1]) for i in subs[c][0]]).to(dev)
            rg = torch.where(cs < 2 * HB, dg[:2 * HB].mean(), dg[2 * HB:].mean()) * LAM
            W = torch.cholesky_solve(CFY[cs].double(), chol(GFF[cs][:, cs], rg))
            LEN[c] = (W.float(), (my + sy - (mf[cs] + sf[cs]) @ W).float(), cs)
            LENR2[c] = round(((W * CFY[cs].double()).sum(0) / vy).mean().item(), 4)
    log(f"pass {p}: explained variance K / V: " + ", ".join(f"{nm} {np.mean(R2[nm]['k']):.3f} / {np.mean(R2[nm]['v']):.3f}"
        for nm in ([f"own.{m}" for m in BLK] if first else []) + [f"{c}.{m}" for c in subs for m in CFG[c][1]]), "| log key length:", {c: LENR2.get(c) for c in subs})

for p in range(len(PASSES)):
    fit(p); free(); peak(f"pass {p}, solving")
muK = (OWN["MU"]["k"] + SH["k"]).float().view(LB, B.HD)
n_tok = OWN["n"]; OWN = None; free()
B.m.to(dev)
if not SWAP:
    for s in S: s.M.m.to(dev)
BITS = {c: sum(S["ab".index(t[0])].codec(int(t[1:]))[2] for t in __import__("re").findall(r"[ab]\d+", c)) for c in CFG}
EQ = tagname(list(enumerate(PASSES[-1])))
log("stored bits per token:", BITS, "| EQ =", EQ)
assert len(S) == 1 or BITS[EQ] <= max(BITS[c] for c in ("a16", "b16")), "EQ stores more than the largest single cache"

# ================================================================ conditions
HOT = torch.cat([torch.arange(HOT0), torch.arange(HOT1, T)]).to(dev)

class Prompt:
    def __init__(self, ids, wrong):
        self.src = {False: [], True: []}
        for i, s in enumerate(S):
            if SWAP: s.M.m.to(dev)
            for w, x in ((False, ids), (True, wrong)):
                kv = s.M.run(x)[0]; self.src[w].append({r: s.encode(kv, r) for r in {q[i] for q in PASSES}})
            if SWAP: s.M.m.to("cpu")
        if SWAP: free()
        _, self.kpre, st, out = B.run(ids, want_cache=True)
        K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(LB)])
        self.Kx, self.Vx = torch.cat(K), torch.cat(V)
        self.H = (hfeat(ids, st) - SH["h"]) / SDh
        self.key = None

    def z(self, p, wrong):
        if self.key != (p, wrong):
            self.zz = None; self.zz = decode_pass(p, [c[r] for c, r in zip(self.src[wrong], PASSES[p])]); self.key = (p, wrong)
        return self.zz

    def predict(self, name, wrong=False, length="gain"):
        c, m = name.split("."); m = int(m); base = c.removeprefix("S")
        zz = None if c == "own" else self.z(CFG[base][0], wrong)
        if length == "len":
            W, b, cs = LEN[base]; LL = torch.cat([self.H[:, :2 * HB], zz["s"]], 1)[:, cs] @ W + b
        elif length == "orc": LL = headlen(flat(self.kpre) - SH["k"])
        out = {}
        for k in "kv":
            Y = torch.zeros(LB, T, B.HD, device=dev, dtype=DT)
            for l in range(m, LB):
                WS, WH, b, idx = MAP[(name, k, l)]; y = b.expand(T, -1).clone()
                if WH is not None: y += self.H[:, BLK[m]] @ WH.to(dev, non_blocking=True).float()
                if WS is not None: y += zz[k][:, idx] @ WS.to(dev, non_blocking=True).float()
                if k == "k":
                    if length != "gain":
                        mu = SH["k"][yl_(l)]; d = (y - mu).view(T, B.NH, B.DH)
                        y = mu + (F.normalize(d, dim=-1) * LL[:, l * B.NH:(l + 1) * B.NH, None].exp()).reshape(T, B.HD)
                    elif not B.normed: y = muK[l] + GAIN[(name, l)].repeat_interleave(B.DH) * (y - muK[l])
                    y = B.knorm(l, y)
                Y[l] = y
            out[k] = Y
        K, V = B.rope(out["k"]), B.heads(out["v"]).clone()
        K[:, :, HOT], V[:, :, HOT] = self.Kx[:, :, HOT], self.Vx[:, :, HOT]
        K[:m], V[:m] = self.Kx[:m], self.Vx[:m]
        return K, V

MAIN = list(dict.fromkeys([f"{s.tag}16" for s in S] + [EQ]))   # read with the wrong document and with predicted lengths

def conditions(p):
    yield "exact", p.Kx, p.Vx
    yield "drop", p.Kx[:, :, HOT], p.Vx[:, :, HOT]
    for m in BLK: yield (f"own.{m}", *p.predict(f"own.{m}"))
    for s in S: yield (f"S{s.tag}16.0", *p.predict(f"S{s.tag}16.0"))
    for c, (_, ms) in CFG.items():
        for m in ms: yield (f"{c}.{m}", *p.predict(f"{c}.{m}"))
        if LENGTH and c in MAIN:
            for q in ("len", "orc"): yield (f"{c}.0_{q}", *p.predict(f"{c}.0", length=q))
    for c in MAIN: yield (f"{c}.0_wrong", *p.predict(f"{c}.0", wrong=True))

# ================================================================ evaluation
RES = {"meta": dict(srcs=SRCS, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, ncal_tokens=n_tok, splits=[0, M1], layers=LB, smoke=SMOKE, key_norm=B.normed,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__, r2=R2, len_r2=LENR2,
                    bits_per_token=BITS, eq=EQ, passes=PASSES), "needle": {}, "wt2": []}

def save(final=False):
    RES["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    (OUT if final else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))

def show(rows, wt=False):
    f = lambda c: [r["cond"][c] for r in rows]
    if wt: return " ".join(f"{c}:{math.exp(np.mean(f(c))):.2f}" for c in rows[0]["cond"])
    return " ".join(f"{c}:{np.mean([x['em'] for x in f(c)]):.2f}/{np.mean([x['nll'] for x in f(c)]):.2f}" for c in rows[0]["cond"])

for i, (pre, cont) in enumerate(WT):
    p = Prompt(pre, WT[(i + len(WT) // 2) % len(WT)][0])
    RES["wt2"].append(dict(cond={name: B.cont_nll(K, V, cont) for name, K, V in conditions(p)}))
    del p; free()
    if i == 0:
        peak("first WikiText prompt")
        full = B.m(torch.cat([pre, cont])[None].to(dev), logits_to_keep=len(cont)).logits[0, :-1].float()
        d = F.cross_entropy(full, cont[1:].to(dev)).item() - RES["wt2"][0]["cond"]["exact"]
        log(f"sanity: exact cache against a plain run, NLL difference {d:+.4f}"); assert abs(d) < 0.03; del full
    if i % 8 == 7 or i == len(WT) - 1: log(f"WikiText {i + 1}/{len(WT)} ppl", show(RES["wt2"], True)); save()
for kind, n_it in NITEM.items():
    RES["needle"][kind] = rows = []
    for i, it in enumerate(ITEMS[kind][:n_it]):
        other = next(x for x in (ITEMS[kind][(i + 6 * k) % 48] for k in range(1, 8)) if x["text"][0] != it["text"][0])
        p = Prompt(it["pre"], other["pre"])
        rows.append(dict(text=it["text"], depth=it["depth"], cond={name: B.choose(K, V, it) for name, K, V in conditions(p)}))
        del p; free()
        if i % 8 == 7 or i == n_it - 1: log(f"{kind} {i + 1}/{n_it} (em/nll)", show(rows)); save()
save(final=True)
log(f"PASSED, wrote {OUT}")
