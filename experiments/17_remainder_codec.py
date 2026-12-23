"""Store only what the prompt text does not predict.

The receiver has the text, so a stored cache that repeats what the text already says wastes bits. Here the encoder
subtracts from the source's K, V the part that a closed-form ridge map predicts from the source's own embeddings of the
current and the previous token, and codes the rest. The encoder does not know the receiver, so one stored cache still
serves any receiver. The receiver combines the codes with its own embeddings of the same tokens, by ridge regression.

Stored caches, at equal numbers of bits (16x, 32x, 64x):
  cur      the current cache of experiments 13-16: PCA of K, V; the same bits for every layer
  full     as cur, but bits are shared between layers (K and V apart) and source layers are chosen by what they add to the text
  rem      as full, but only the remainder after the text prediction is stored
  remslot  as rem, with the same bits for every layer (32x only)
rem - full isolates the idea; rem - cur is the total gain. Each is read with 0 exact receiver layers (cur16.0) and with
m exact layers (cur16.4), where the receiver uses its state after m layers and still its embeddings, because the remainder
is defined relative to the text (experiment 15 used only the state there). `_wrong` pairs the receiver with the stored cache of another document.
All codecs are fitted on all calibration sequences (experiment 15 used 24 of 300), so cur16.0 is close to, not equal to,
joint0 there. Prompts, models and scoring come from experiment 15, whose file is executed up to its codec part.
"""
import json, os
from pathlib import Path
_smoke = os.environ.get("KV_SMOKE") == "1"
for _k, _v in {"KV_SPLITS": "0,4", "KV_OUT": "/content/remainder.json", "KV_NWT": "2" if _smoke else "48",
               "KV_NITEM": '{"digits8": 2, "digits": 2, "name": 2}' if _smoke else '{"digits8": 48, "digits": 24, "name": 24}'}.items():
    os.environ.setdefault(_k, _v)
_head, _mark, _ = (Path(__file__).resolve().parent / "15_receiver_side_information.py").read_text().partition(
    "# ================================================================ codecs")
assert _mark
exec(compile(_head, "15_receiver_side_information.py", "exec"))

CFGS = E_("KV_CFGS", "cur16,full16,rem16,cur32,full32,rem32,remslot32,cur64,full64,rem64").split(",")
kind_of = lambda c: c.rstrip("0123456789")
rate_of = lambda c: int(c[len(kind_of(c)):])
M1 = SPLITS[-1]                                          # exact layers in the second read-out
HA = A.m.config.hidden_size
R = min(RMAX, A.HD)
flat = lambda x: x.transpose(0, 1).flatten(1).float()    # [L, T, d] -> [T, L * d]
Z0 = lambda *n: torch.zeros(*n, device=dev)

def emb(model, ids):
    e = model.m.model.embed_tokens(ids.to(dev)).float()
    return torch.cat([e, torch.cat([e[:1], e[:-1]])], 1)

def chol(G):
    G = G.double(); G.diagonal().add_(LAM * G.diagonal().mean())
    return torch.linalg.cholesky(G)

# ================================================================ source statistics and codecs
B.m.to("cpu"); free()
SA = 2 * LA
Ghh, Ghx, Gxx, sh, sx, n_src = Z0(2 * HA, 2 * HA), Z0(SA, 2 * HA, A.HD), Z0(SA, A.HD, A.HD), None, None, 0
for ids in cal_ids:
    X = A.run(ids)[0][:, SINK:].float(); h = emb(A, ids)[SINK:]
    if sh is None:
        sh, sdh, sx = h.mean(0), h.std(0).clamp_min(1e-3), X.mean(1)
        mh, mx = torch.zeros(2 * HA, dtype=torch.float64, device=dev), torch.zeros(SA, A.HD, dtype=torch.float64, device=dev)
    h = (h - sh) / sdh; X -= sx[:, None]
    mh += h.sum(0).double(); mx += X.sum(1).double(); n_src += len(h)
    Ghh.addmm_(h.T, h); Ghx += h.T @ X; Gxx.baddbmm_(X.transpose(1, 2), X)
mh /= n_src; mx /= n_src
Ghh = Ghh / n_src - torch.outer(mh, mh).float()
LhA, SRCQ = chol(Ghh), {}
MUX, MUH = sx + mx.float(), mh.float()
E_full, E_rem, WE = Z0(SA, A.HD, R), Z0(SA, A.HD, R), Z0(SA, 2 * HA, R)
ev_full, ev_rem, tot, text_r2 = Z0(SA, R), Z0(SA, R), Z0(SA), []
def top(C):
    ev, U = torch.linalg.eigh(C)
    return ev[-R:].flip(0).clamp_min(0).float(), U[:, -R:].flip(1).float()
for s in range(SA):
    C = Gxx[s].double() / n_src - torch.outer(mx[s], mx[s])
    Chx = Ghx[s].double() / n_src - torch.outer(mh, mx[s])
    W = torch.cholesky_solve(Chx, LhA)
    ev_full[s], E_full[s] = top(C)
    Cr = C - W.T @ Chx - Chx.T @ W + W.T @ Ghh.double() @ W                # covariance of the remainder
    ev_rem[s], E_rem[s] = top((Cr + Cr.T) / 2)
    WE[s] = (W @ E_rem[s].double()).float(); tot[s] = C.diagonal().sum()
    text_r2.append(round(1 - (Cr.diagonal().sum() / C.diagonal().sum()).item(), 4))
del Ghh, Ghx, Gxx, LhA, C, Chx, Cr, W; free()
log("share of the source's variance predicted from its text, K:", text_r2[:LA], "V:", text_r2[LA:])

def allocate(var, budget):
    """Greedy bits for components of variance var [n], at most 8 each, `budget` bits in total."""
    d = np.array(QMSE); g = (var[:, None] * (d[:-1] - d[1:])[None]).ravel()
    pick = np.argpartition(-g, budget - 1)[:budget]
    b = np.zeros(len(var), dtype=np.int64); np.add.at(b, pick // 8, 1)
    return b

class Codec:
    def __init__(self, cfg):
        k = kind_of(cfg); self.rem = k.startswith("rem")
        ev, self.E = (ev_rem, E_rem) if self.rem else (ev_full, E_full)
        per = 16 * A.HD // rate_of(cfg)                  # bits per token and per K or V of one layer
        if k in ("cur", "remslot"): b = np.stack([allocate(v, per) for v in ev.cpu().numpy()])
        else:                                            # shared between layers, separately for K and V, in units of each layer's variance
            v = (ev / tot[:, None]).cpu().numpy()
            b = np.concatenate([allocate(x.ravel(), per * LA).reshape(LA, R) for x in (v[:LA], v[LA:])])
        assert b.sum() == per * SA
        self.nbits, self.per_slot = int(b.sum()), b.sum(1).tolist()
        self.bits = torch.from_numpy(b).to(dev).float()
        q = torch.tensor([0.0] + [QSTEP[i] for i in range(1, 9)], device=dev)
        self.step = (ev.sqrt() * q[torch.from_numpy(b).to(dev)]).clamp_min(1e-20)

    def encode(self, kv, h):
        """kv [2 LA, T, HD], h: standardized source embeddings [T, 2 HA]; returns the stored int8 indices."""
        Z = torch.bmm(kv.float() - MUX[:, None], self.E)
        if self.rem: Z -= (h - MUH)[None] @ WE
        half_ = (2 ** (self.bits - 1))[:, None]
        i = torch.minimum(torch.maximum(torch.floor(Z / self.step[:, None]), -half_), half_ - 1)
        return torch.where(self.bits[:, None] > 0, i, torch.zeros_like(i)).to(torch.int8)

    def decode(self, i):
        return torch.where(self.bits[:, None] > 0, (i.float() + 0.5) * self.step[:, None], torch.zeros((), device=dev))

hsrc = lambda ids: (emb(A, ids) - sh) / sdh
COD = {c: Codec(c) for c in CFGS}

# ================================================================ receiver maps, one pass over the calibration text per stored cache
NZ, NY = LA * R, LB * B.HD
BLK = {0: slice(0, 2 * HB), M1: slice(0, 3 * HB)}   # receiver-side features: embeddings, then also the state after M1 layers
NHF = 3 * HB
MAP, GAIN, R2, OWN = {}, {}, {}, None
src = lambda s: slice(s * R, (s + 1) * R)
yl_ = lambda l: slice(l * B.HD, (l + 1) * B.HD)

def hfeat(ids, st): return torch.cat([emb(B, ids), st[M1].float()], 1)

def fit(cfg):
    global OWN
    cod = COD[cfg]; A.m.to(dev)
    codes = [cod.encode(A.run(ids)[0], hsrc(ids))[:, SINK:].cpu() for ids in cal_ids]
    A.m.to("cpu"); free(); B.m.to(dev)
    first = OWN is None
    if first: OWN = dict(GHH=Z0(NHF, NHF), CH={k: Z0(NHF, NY) for k in "kv"}, n=0)
    GZZ, GZH, CZ = ({k: Z0(NZ, n) for k in "kv"} for n in (NZ, NHF, NY))
    muz = {k: torch.zeros(NZ, dtype=torch.float64, device=dev) for k in "kv"}
    for c, ids in enumerate(cal_ids):
        kvB, kpre, st, _ = B.run(ids)
        D = {"h": hfeat(ids, st)[SINK:], "k": flat(kpre[:, SINK:]), "v": flat(kvB[LB:, SINK:])}
        del kvB, kpre, st
        if first and c == 0:
            OWN["SH"] = {x: d.mean(0) for x, d in D.items()}; OWN["SD"] = D["h"].std(0).clamp_min(1e-3)
            OWN["MU"] = {x: torch.zeros(d.shape[1], dtype=torch.float64, device=dev) for x, d in D.items()}
            OWN["YY"] = {x: torch.zeros(NY, dtype=torch.float64, device=dev) for x in "kv"}
        for x in D: D[x] -= OWN["SH"][x]
        D["h"] /= OWN["SD"]
        if first:
            for x, d in D.items(): OWN["MU"][x] += d.sum(0).double()
            for x in "kv": OWN["YY"][x] += D[x].pow(2).sum(0).double(); OWN["CH"][x].addmm_(D["h"].T, D[x])
            OWN["GHH"].addmm_(D["h"].T, D["h"]); OWN["n"] += len(D["h"])
        Z = cod.decode(codes[c].to(dev)); codes[c] = None
        for k, z in (("k", flat(Z[:LA])), ("v", flat(Z[LA:]))):
            muz[k] += z.sum(0).double(); GZZ[k].addmm_(z.T, z); GZH[k].addmm_(z.T, D["h"]); CZ[k].addmm_(z.T, D[k])
        del D, Z, z
    n = OWN["n"]; B.m.to("cpu"); free()
    if first:
        for x in OWN["MU"]: OWN["MU"][x] /= n
        MU = OWN["MU"]
        OWN["GHH"] /= n; OWN["GHH"] -= torch.outer(MU["h"], MU["h"]).float()
        for k in "kv": OWN["CH"][k] /= n; OWN["CH"][k] -= torch.outer(MU["h"], MU[k]).float()
        OWN["VAR"] = {k: (OWN["YY"][k] / n - MU[k] ** 2).view(LB, B.HD) for k in "kv"}
    MU, CH, SH = OWN["MU"], OWN["CH"], OWN["SH"]
    for k in "kv":
        muz[k] /= n
        for G, m in ((GZZ[k], muz[k]), (GZH[k], MU["h"]), (CZ[k], MU[k])): G /= n; G -= torch.outer(muz[k], m).float()

    def store(name, k, l, m, idx, WS, WH):
        yl = yl_(l); b = MU[k][yl] + SH[k][yl]; ev = torch.zeros(B.HD, dtype=torch.float64, device=dev)
        if WS is not None: b = b - muz[k][idx] @ WS; ev += (WS * CZ[k][:, yl][idx].double()).sum(0)
        b = b - MU["h"][BLK[m]] @ WH; ev += (WH * CH[k][BLK[m], yl].double()).sum(0)
        MAP[(name, k, l)] = (None if WS is None else WS.half().cpu(), WH.half().cpu(), b.float(), idx)
        R2.setdefault(name, {}).setdefault(k, []).append(round((ev.sum() / OWN["VAR"][k][l].sum()).item(), 4))
        if k == "k": GAIN[(name, l)] = (OWN["VAR"][k][l].view(B.NH, B.DH).sum(1) / ev.view(B.NH, B.DH).sum(1).clamp_min(1e-9)).sqrt().clamp_max(3.0).float()

    SEL = {}
    for m, cols in BLK.items():
        LH = chol(OWN["GHH"][cols, cols])
        for k in "kv":
            P = torch.cholesky_solve(GZH[k][:, cols].T.double(), LH)
            Sc = GZZ[k].double() - GZH[k][:, cols].double() @ P            # codes given the receiver's own features
            ridge = LAM * GZZ[k].diagonal().double().mean()
            if m == 0:                                                     # the 8 source layers per receiver layer
                G = GZZ[k].double() if kind_of(cfg) == "cur" else Sc
                fac = []
                for s in range(LA):
                    g = G[src(s), src(s)].clone(); g.diagonal().add_(ridge); fac.append(torch.linalg.cholesky(g))
                for l in range(LB):
                    C = CZ[k][:, yl_(l)].double()
                    if kind_of(cfg) != "cur": C = C - P.T @ CH[k][cols, yl_(l)].double()
                    r2 = [(C[src(s)] * torch.cholesky_solve(C[src(s)], fac[s])).sum().item() for s in range(LA)]
                    SEL[(k, l)] = torch.cat([torch.arange(NZ)[src(s)] for s in sorted(np.argsort(r2)[-min(KSEL, LA):].tolist())]).to(dev)
            for l in range(m, LB):
                yl, idx = yl_(l), SEL[(k, l)]
                PY = torch.cholesky_solve(CH[k][cols, yl].double(), LH)
                if first: store(f"own.{m}", k, l, m, None, None, PY)
                S2 = Sc[idx][:, idx]; S2.diagonal().add_(ridge)
                WS = torch.cholesky_solve(CZ[k][:, yl][idx].double() - P[:, idx].T @ CH[k][cols, yl].double(), torch.linalg.cholesky(S2))
                store(f"{cfg}.{m}", k, l, m, idx, WS, PY - P[:, idx] @ WS)
            del P, Sc
    log(f"{cfg}: explained variance K / V: " + ", ".join(f"{nm} {np.mean(R2[nm]['k']):.3f} / {np.mean(R2[nm]['v']):.3f}"
        for nm in ([f"own.{m}" for m in BLK] if first else []) + [f"{cfg}.{m}" for m in BLK]))

for i, cfg in enumerate(CFGS):
    fit(cfg); free()
    if i == 0: peak("first fit")
SHh, SDh = OWN["SH"]["h"], OWN["SD"]
muK = (OWN["MU"]["k"] + OWN["SH"]["k"]).float().view(LB, B.HD)
n_tok = OWN["n"]; OWN = None; free()
A.m.to(dev); B.m.to(dev)

# ================================================================ conditions
HOT = torch.cat([torch.arange(HOT0), torch.arange(HOT1, T)]).to(dev)

class Prompt:
    def __init__(self, ids, wrong):
        self.src = {w: (A.run(x)[0], hsrc(x)) for w, x in ((False, ids), (True, wrong))}
        _, _, st, out = B.run(ids, want_cache=True)
        K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(LB)])
        self.Kx, self.Vx = torch.cat(K), torch.cat(V)
        self.H = (hfeat(ids, st) - SHh) / SDh

    def predict(self, name, wrong=False):
        cfg, m = name.split("."); m = int(m)
        if cfg != "own":
            Z = COD[cfg].decode(COD[cfg].encode(*self.src[wrong])); zz = {"k": flat(Z[:LA]), "v": flat(Z[LA:])}
        out = {}
        for k in "kv":
            Y = torch.zeros(LB, T, B.HD, device=dev, dtype=DT)
            for l in range(m, LB):
                WS, WH, b, idx = MAP[(name, k, l)]
                y = b + self.H[:, BLK[m]] @ WH.to(dev).float()
                if WS is not None: y += zz[k][:, idx] @ WS.to(dev).float()
                if k == "k":
                    if not B.normed: y = muK[l] + GAIN[(name, l)].repeat_interleave(B.DH) * (y - muK[l])
                    y = B.knorm(l, y)
                Y[l] = y
            out[k] = Y
        K, V = B.rope(out["k"]), B.heads(out["v"]).clone()
        K[:, :, HOT], V[:, :, HOT] = self.Kx[:, :, HOT], self.Vx[:, :, HOT]
        K[:m], V[:m] = self.Kx[:m], self.Vx[:m]
        return K, V

def conditions(p):
    yield "exact", p.Kx, p.Vx
    yield "drop", p.Kx[:, :, HOT], p.Vx[:, :, HOT]
    for m in BLK: yield (f"own.{m}", *p.predict(f"own.{m}"))
    for c in CFGS:
        for m in BLK: yield (f"{c}.{m}", *p.predict(f"{c}.{m}"))
        if kind_of(c) in ("cur", "rem"): yield (f"{c}.0_wrong", *p.predict(f"{c}.0", wrong=True))

# ================================================================ evaluation
RES = {"meta": dict(src=SRC, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, ncal_tokens=n_tok, splits=SPLITS, layers=LB, smoke=SMOKE, key_norm=B.normed,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__, r2=R2, text_r2=text_r2,
                    bits_per_token={c: COD[c].nbits for c in CFGS}, bits_per_slot={c: COD[c].per_slot for c in CFGS}), "needle": {}, "wt2": []}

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
