"""Extended evaluation: one quantized prefix cache, read by a source model and N target models.

Source A prefills the prefix. For each source layer s and tensor (K pre-RoPE, V) we store
Z = (X_s - mu) E, X_s = A's layers s-1, s, s+1. A decodes layer s from Z_s; target B_j decodes its
layer l from Z_{m_j(l)}, m_j(l) = round(l (L_A-1)/(L_Bj-1)). Encoders are closed-form reduced-rank
regressions of [A_s / sA, sqrt(w) B_l / sBl ...]; decoders are least squares; bits by reverse
water-filling with fixed Gaussian-optimal steps (no per-token metadata). Each model computes its
first SINK tokens itself (exact, cheap). Head sizes and layer counts may differ between models.

Evaluations (all real data): WikiText-2 continuation perplexity, HotpotQA distractor-setting
multi-hop QA (EM, F1, answer log-likelihood) and CNN/DailyMail summary log-likelihood.
"""
import json, math, os, random, re, string, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from datasets import load_dataset

E_ = os.environ.get
SMOKE = E_("KV_SMOKE") == "1"
OUT = E_("KV_OUT", "/content/x.json")
SRC = E_("KV_SRC", "Qwen/Qwen3-0.6B")
TGTS = E_("KV_TGTS", "Qwen/Qwen3-1.7B").split(",")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "fp32")]
P, C, SINK = 1024, 256, 4
NCAL = 4 if SMOKE else int(E_("KV_NCAL", "48"))
NEVAL = 2 if SMOKE else int(E_("KV_NEVAL", "24"))
NTASK = 6 if SMOKE else int(E_("KV_NTASK", "100"))
WS = [0.0, 1.0] if SMOKE else [float(x) for x in E_("KV_WS", "0,0.25,1,inf").split(",")]
RATIOS_PPL = [32, 16] if SMOKE else [64, 32, 16, 8]       # compression vs the source's fp16 cache
RATIOS_TASK = [32, 16]
TASK_WS = [0.0, 1.0] if SMOKE else [0.0, 0.25, 1.0]   # weights evaluated on the real-data tasks
NTASK_QA = 6 if SMOKE else int(E_("KV_NTASK_QA", "80"))
RMAX = 256
RIDGE = 1e-3
QSTEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
QMSE = [1.0, 0.3634, 0.1188, 0.03744, 0.01154, 0.003490, 0.001035, 0.000300, 0.0000870]
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
t0 = time.time()
random.seed(0); torch.manual_seed(0)

def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

def wname(w):
    return "inf" if math.isinf(w) else f"{w:g}"

# ---------------------------------------------------------------- models
tok = AutoTokenizer.from_pretrained(SRC)
names = [SRC] + TGTS
M = {}
for n in names:
    m = AutoModelForCausalLM.from_pretrained(n, dtype=DT).to(dev).eval()
    c = m.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    M[n] = dict(model=m, L=c.num_hidden_layers, NH=c.num_key_value_heads, DH=hd, HD=c.num_key_value_heads * hd)
    log(n, {k: v for k, v in M[n].items() if k != "model"}, "dtype", DT)
for n in TGTS:
    assert AutoTokenizer.from_pretrained(n).get_vocab() == tok.get_vocab(), "tokenizers differ"
A = M[SRC]; LA, HDA = A["L"], A["HD"]
DX = 3 * HDA

def lmap(n, l):
    return round(l * (LA - 1) / (M[n]["L"] - 1))

SLOTS = {s: [(n, l) for n in TGTS for l in range(M[n]["L"]) if lmap(n, l) == s] for s in range(LA)}

def src_layers(s):
    if s == 0: return [0, 1, 2], 0
    if s == LA - 1: return [LA - 3, LA - 2, LA - 1], 2
    return [s - 1, s, s + 1], 1

# ---------------------------------------------------------------- capture pre-RoPE K and V
CAP = {}
for n in names:
    for i, layer in enumerate(M[n]["model"].model.layers):
        at = layer.self_attn
        kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
        kmod.register_forward_hook(lambda mod, inp, out, n=n, i=i:
                                   CAP.__setitem__((n, "k", i), out[0].reshape(out.shape[1], -1)) if CAP.get("on") else None)
        at.v_proj.register_forward_hook(lambda mod, inp, out, n=n, i=i:
                                        CAP.__setitem__((n, "v", i), out[0]) if CAP.get("on") else None)

@torch.no_grad()
def prefill(n, ids):
    CAP.clear(); CAP["on"] = True
    out = M[n]["model"].model(ids[None].to(dev), use_cache=True)
    CAP["on"] = False
    kv = {(kind, i): CAP[(n, kind, i)].float() for kind in "kv" for i in range(M[n]["L"])}
    return kv, out.past_key_values

def cache_kv(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]

def Xmat(kvA, kind, s):
    return torch.cat([kvA[(kind, j)][SINK:] for j in src_layers(s)[0]], 1)

# ---------------------------------------------------------------- data
wt_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids_train = tok(wt_train, return_tensors="pt").input_ids[0]
ids_test = tok(wt_test, return_tensors="pt").input_ids[0]

# ---------------------------------------------------------------- calibration statistics
f64 = dict(dtype=torch.float64)
stats = {}
for kind in "kv":
    for s in range(LA):
        st = dict(n=0, sX=torch.zeros(DX, **f64), XX=torch.zeros(DX, DX, **f64), B={})
        for (n, l) in SLOTS[s]:
            h = M[n]["HD"]
            st["B"][(n, l)] = dict(s=torch.zeros(h, **f64), XB=torch.zeros(DX, h, **f64), BB=torch.zeros(h, h, **f64))
        stats[(kind, s)] = st
shift = {}
for c in range(NCAL):
    ids = ids_train[c * P:(c + 1) * P]
    kv = {n: prefill(n, ids)[0] for n in names}
    for kind in "kv":
        for s in range(LA):
            st = stats[(kind, s)]
            X = Xmat(kv[SRC], kind, s)
            if (kind, s) not in shift:
                shift[(kind, s)] = X.mean(0)
            X = X - shift[(kind, s)]
            st["n"] += X.shape[0]; st["sX"] += X.sum(0).double().cpu(); st["XX"] += (X.T @ X).double().cpu()
            for (n, l), b in st["B"].items():
                Y = kv[n][(kind, l)][SINK:]
                if (n, kind, l) not in shift:
                    shift[(n, kind, l)] = Y.mean(0)
                Y = Y - shift[(n, kind, l)]
                b["s"] += Y.sum(0).double().cpu(); b["XB"] += (X.T @ Y).double().cpu(); b["BB"] += (Y.T @ Y).double().cpu()
    del kv
    if c % 8 == 0: log("calib seq", c)

# ---------------------------------------------------------------- fit
def allocate(var_w, budget):
    d = np.array(QMSE)
    gains = var_w[:, None] * (d[:-1] - d[1:])[None, :]
    flat = gains.ravel(); k = min(budget, flat.size)
    top = np.argpartition(-flat, k - 1)[:k]
    bits = np.zeros(var_w.shape[0], dtype=np.int64); np.add.at(bits, top // 8, 1)
    return bits

def quantize(Z, sigma, bits):
    out = torch.zeros_like(Z)
    for b in bits.unique().tolist():
        if b == 0: continue
        m = bits == b
        step = QSTEP[b] * sigma[m]
        idx = torch.clamp(torch.floor(Z[:, m] / step), -(2 ** (b - 1)), 2 ** (b - 1) - 1)
        out[:, m] = (idx + 0.5) * step
    return out

BUDGET = {ra: 16 * HDA // ra for ra in sorted(set(RATIOS_PPL + RATIOS_TASK))}
codec, fit_r2 = {}, {}
for kind in "kv":
    for s in range(LA):
        st = stats.pop((kind, s)); n_ = st["n"]
        muX = st["sX"] / n_
        Cxx = (st["XX"] / n_ - torch.outer(muX, muX)).to(dev)
        ia = src_layers(s)[1]; idxA = slice(ia * HDA, (ia + 1) * HDA)
        CxA = Cxx[:, idxA]; sA2 = Cxx[idxA, idxA].trace()
        lam = RIDGE * Cxx.trace() / DX
        Lc = torch.linalg.cholesky(Cxx + lam * torch.eye(DX, device=dev, dtype=Cxx.dtype))
        solve = lambda Mx: torch.cholesky_solve(Mx, Lc)
        muXf = (muX.to(dev) + shift[(kind, s)].double()).float()
        ent = dict(muX=muXf, muA=muXf[idxA], tg={}, codecs={})
        CxB, wbn = {}, {}
        for (n, l), b in st["B"].items():
            muB = b["s"] / n_
            CxB[(n, l)] = (b["XB"] / n_ - torch.outer(muX, muB)).to(dev)
            Cbb = (b["BB"] / n_ - torch.outer(muB, muB)).to(dev)
            Wf = solve(CxB[(n, l)])
            fit_r2[f"{kind}|{n}|{l}"] = 1 - ((Cbb - CxB[(n, l)].T @ Wf).trace() / Cbb.trace()).item()
            eB, VB = torch.linalg.eigh(Cbb.float())
            eBt = eB[-RMAX:].flip(0).clamp_min(0)
            budB = {ra: 16 * M[n]["HD"] // ra for ra in BUDGET}
            ent["tg"][(n, l)] = dict(muB=(muB.to(dev) + shift[(n, kind, l)].double()).float(), Wfull=Wf.float().cpu(),
                                     VB=VB[:, -RMAX:].flip(1).contiguous(), sigB=eBt.sqrt(),
                                     allocB={ra: torch.tensor(allocate(eBt.double().cpu().numpy(), bb), device=dev)
                                             for ra, bb in budB.items()})
            wbn[(n, l)] = Cbb.trace()
        for w in WS:
            if w == 0 or not CxB:
                eA, VA = torch.linalg.eigh(Cxx[idxA, idxA].float())
                E = torch.zeros(DX, RMAX, device=dev, dtype=torch.float64); E[idxA] = VA[:, -RMAX:].flip(1).double()
            else:
                blocks = [] if math.isinf(w) else [CxA / sA2.sqrt()]
                sc = 1.0 if math.isinf(w) else math.sqrt(w)
                blocks += [sc * CxB[k] / wbn[k].sqrt() for k in CxB]
                W = solve(torch.cat(blocks, 1))
                covY = W.T @ Cxx @ W; covY = 0.5 * (covY + covY.T)
                ev, V = torch.linalg.eigh(covY.float())
                E = W @ V[:, -RMAX:].flip(1).double()
            Cz = E.T @ Cxx @ E
            Czr = Cz + 1e-9 * Cz.trace() / RMAX * torch.eye(RMAX, device=dev, dtype=Cz.dtype)
            DA = torch.linalg.solve(Czr, E.T @ CxA)
            DB = {k: torch.linalg.solve(Czr, E.T @ CxB[k]) for k in CxB}
            sig = Cz.diagonal().clamp_min(0).sqrt()
            wa = (DA ** 2).sum(1) / sA2
            wb = sum(((DB[k] ** 2).sum(1) / wbn[k] for k in DB), torch.zeros_like(wa))
            if w == 0 or not CxB: ow = wa
            elif math.isinf(w): ow = wb
            else: ow = wa + w * wb
            varw = (sig ** 2 * ow).cpu().numpy()
            ent["codecs"][w] = dict(E=E.float().cpu(), DA=DA.float(), DB={k: v.float() for k, v in DB.items()},
                                    sig=sig.float(), alloc={ra: torch.tensor(allocate(varw, bb), device=dev)
                                                            for ra, bb in BUDGET.items()})
        codec[(kind, s)] = ent
        del st, Cxx, CxA, Lc, CxB
    log("fitted", kind)
del stats; torch.cuda.empty_cache()
log("GPU memory after fit: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))

# ---------------------------------------------------------------- cache construction and scoring
def rope(n, Kpre, pos0):
    T = Kpre.shape[0]; mm = M[n]
    k = Kpre.reshape(T, mm["NH"], mm["DH"]).transpose(0, 1)[None]
    cos, sin = mm["model"].model.rotary_emb(k, torch.arange(pos0, pos0 + T, device=dev)[None])
    return apply_rotary_pos_emb(k, k, cos, sin)[1]

def build(n, exact_cache, dec):
    mm = M[n]; layers = []
    for l in range(mm["L"]):
        k_ex, v_ex = cache_kv(exact_cache, l)
        k = torch.cat([k_ex[:, :, :SINK].float(), rope(n, dec[("k", l)], SINK)], 2).to(DT)
        T = dec[("v", l)].shape[0]
        v = torch.cat([v_ex[:, :, :SINK].float(), dec[("v", l)].reshape(T, mm["NH"], mm["DH"]).transpose(0, 1)[None]], 2).to(DT)
        layers.append((k, v))
    return layers

def mkcache(layers):
    cache = DynamicCache()
    for l, (k, v) in enumerate(layers):
        cache.update(k.contiguous(), v.contiguous(), l)
    return cache

@torch.no_grad()
def score(n, layers, cont, Tp, answer_from=1):
    """Sum NLL of cont[answer_from:] given prefix cache (layers) of length Tp; layers=None -> no prefix."""
    m = M[n]["model"]
    if layers is None:
        h = m.model(cont[None].to(dev)).last_hidden_state
    else:
        h = m.model(cont[None].to(dev), past_key_values=mkcache(layers),
                    position_ids=torch.arange(Tp, Tp + len(cont), device=dev)[None]).last_hidden_state
    lg = m.lm_head(h[0, answer_from - 1:-1]).float()
    return F.cross_entropy(lg, cont[answer_from:].to(dev), reduction="sum").item(), len(cont) - answer_from

@torch.no_grad()
def generate(n, layers, query, Tp, max_new=10):
    m = M[n]["model"]
    cache = DynamicCache() if layers is None else mkcache(layers)
    pos = 0 if layers is None else Tp
    out = m(query[None].to(dev), past_key_values=cache, use_cache=True,
            position_ids=torch.arange(pos, pos + len(query), device=dev)[None])
    pos += len(query); toks = []
    nxt = out.logits[0, -1].argmax()
    for _ in range(max_new):
        toks.append(nxt.item())
        if "\n" in tok.decode(toks): break
        out = m(nxt.view(1, 1), past_key_values=cache, use_cache=True, position_ids=torch.tensor([[pos]], device=dev))
        pos += 1
        nxt = out.logits[0, -1].argmax()
    return tok.decode(toks)

def relerr(Yh, Y):
    return ((Yh - Y).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum()).item()

def decode_all(kvA, ws=None):
    """Encode A's prefix once per slot: Z per w, plus uncompressed transfer per target layer."""
    Zs, full = {}, {}
    for kind in "kv":
        for s in range(LA):
            e = codec[(kind, s)]
            Xc = Xmat(kvA, kind, s) - e["muX"]
            for w in (ws or WS):
                Zs[(kind, s, w)] = Xc @ e["codecs"][w]["E"].to(dev)
            for (n, l), t in e["tg"].items():
                full[(n, kind, l)] = Xc @ t["Wfull"].to(dev) + t["muB"]
            del Xc
    return Zs, full

def configs_for(Zs, ratios, ws=None):
    """Yield (name, decode) where decode(model) returns that model's decoded pre-RoPE K/V."""
    for ra in ratios:
        for w in (ws or WS):
            Zq = {}
            for kind in "kv":
                for s_ in range(LA):
                    cd = codec[(kind, s_)]["codecs"][w]
                    Zq[(kind, s_)] = quantize(Zs[(kind, s_, w)], cd["sig"], cd["alloc"][ra])
            def decode(n, Zq=Zq, w=w):
                dec = {}
                for kind in "kv":
                    for s_ in range(LA):
                        e = codec[(kind, s_)]; cd = e["codecs"][w]
                        if n == SRC:
                            dec[(kind, s_)] = Zq[(kind, s_)] @ cd["DA"] + e["muA"]
                        for (nn, l) in SLOTS[s_]:
                            if nn == n:
                                dec[(kind, l)] = Zq[(kind, s_)] @ cd["DB"][(nn, l)] + e["tg"][(nn, l)]["muB"]
                return dec
            yield f"{ra}x w={wname(w)}", decode
            del Zq

def oracle_for(n, kvB, ra):
    dec = {}
    for kind in "kv":
        for l in range(M[n]["L"]):
            s = lmap(n, l); t = codec[(kind, s)]["tg"][(n, l)]
            Y = kvB[(kind, l)][SINK:]
            Zb = quantize((Y - t["muB"]) @ t["VB"], t["sigB"], t["allocB"][ra])
            dec[(kind, l)] = Zb @ t["VB"].T + t["muB"]
    return dec

RES = {}
def add(task, cfg, model, **vals):
    d = RES.setdefault(task, {}).setdefault(cfg, {}).setdefault(model, {})
    for k, v in vals.items():
        d.setdefault(k, []).append(v)

def short(n):
    return n.split("/")[-1]

# ---------------------------------------------------------------- sanity
ids = ids_test[:P]
for n in names:
    kv, cache = prefill(n, ids)
    own = {(kind, l): kv[(kind, l)][SINK:] for kind in "kv" for l in range(M[n]["L"])}
    lay = build(n, cache, own)
    dk = max(((lay[l][0].float() - cache_kv(cache, l)[0].float()).abs().max() /
              cache_kv(cache, l)[0].float().abs().max()).item() for l in range(M[n]["L"]))
    log("sanity", short(n), "max relative |rebuilt - exact| key =", dk)
    assert dk < (1e-5 if DT == torch.float32 else 2e-2), dk

# ================================================================ strongest closed-form mappers
# (1) CacheBridge-style transfer: target head h reads source head h from the top-k source layers,
#     chosen per target layer by single-layer fit (Heo et al. 2608.03893; CacheBridge 2609.00891).
# (2) Multi-slot decoders: the receiver decodes layer l from the stored codes of the same top-k source
#     layers, so compressed caches get the same strong decoder. Compared for the reader's own basis (w=0)
#     and shared bases (w>0) at equal bits.
assert len(TGTS) == 1, "mapper comparison uses one target"
TB = TGTS[0]; LB = M[TB]["L"]; NHB = M[TB]["NH"]; dA = A["DH"]; dB = M[TB]["DH"]; HDB = M[TB]["HD"]
assert A["NH"] == NHB, "per-head maps need equal KV-head counts"
KSEL = min(int(E_("KV_KSEL", "8")), LA)
MAP_WS = [0.0, 1.0] if SMOKE else [0.0, 0.25, 1.0]
RAT = [32, 16]

def headcat(kv, n, kind, h):
    d = M[n]["DH"]
    return torch.cat([kv[(kind, l)][SINK:, h * d:(h + 1) * d] for l in range(M[n]["L"])], 1)

# ---- pass 2: per-head covariances over all source and target layers
PH = {}
for c in range(NCAL):
    ids = ids_train[c * P:(c + 1) * P]
    kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
    for kind in "kv":
        for h in range(NHB):
            X = headcat(kvA, SRC, kind, h); Y = headcat(kvB, TB, kind, h)
            if (kind, h) not in PH:
                PH[(kind, h)] = dict(n=0, shx=X.mean(0), shy=Y.mean(0), sx=torch.zeros(X.shape[1], device=dev),
                                     sy=torch.zeros(Y.shape[1], device=dev), xx=torch.zeros(X.shape[1], X.shape[1], device=dev),
                                     xy=torch.zeros(X.shape[1], Y.shape[1], device=dev), yy=torch.zeros(Y.shape[1], device=dev))
            st = PH[(kind, h)]; X = X - st["shx"]; Y = Y - st["shy"]
            st["n"] += X.shape[0]; st["sx"] += X.sum(0); st["sy"] += Y.sum(0)
            st["xx"] += X.T @ X; st["xy"] += X.T @ Y; st["yy"] += (Y * Y).sum(0)
    del kvA, kvB
log("pass 2 done")

COV = {}
selscore = torch.zeros(LA, LB, device=dev)
for key in list(PH):
    kind, h = key; st = PH.pop(key)
    n_ = st["n"]; mx = st["sx"] / n_; my = st["sy"] / n_
    Cxx = st["xx"].div_(n_).sub_(torch.outer(mx, mx)); Cxy = st["xy"].div_(n_).sub_(torch.outer(mx, my))
    vy = (st["yy"] / n_ - my * my).double()
    COV[(kind, h)] = dict(Cxx=Cxx, Cxy=Cxy, mx=(mx + st["shx"]).double(), my=(my + st["shy"]).double())
    del st
    for j in range(LA):
        bj = slice(j * dA, (j + 1) * dA)
        Cj = Cxx[bj, bj].double(); Cj = Cj + 1e-3 * Cj.trace() / dA * torch.eye(dA, device=dev, dtype=Cj.dtype)
        Cb = Cxy[bj].double()
        S = torch.linalg.solve(Cj, Cb)
        num = (Cb * S).sum(0).view(LB, dB).sum(1)
        selscore[j] += (num / vy.view(LB, dB).sum(1)).float() / (2 * NHB)
del PH; torch.cuda.empty_cache()
SEL = {l: sorted(selscore[:, l].topk(KSEL).indices.tolist()) for l in range(LB)}
log("selected source layers (target layer: sources):", {l: SEL[l] for l in range(0, LB, max(1, LB // 6))})

CB = {}; fit_cb = {}
for kind in "kv":
    for l in range(LB):
        for h in range(NHB):
            cv = COV[(kind, h)]
            idx = torch.cat([torch.arange(j * dA, (j + 1) * dA, device=dev) for j in SEL[l]])
            bl = slice(l * dB, (l + 1) * dB)
            Cs = cv["Cxx"][idx][:, idx].double(); Cs = Cs + 1e-3 * Cs.trace() / len(idx) * torch.eye(len(idx), device=dev, dtype=Cs.dtype)
            W = torch.linalg.solve(Cs, cv["Cxy"][idx, bl].double())
            b = cv["my"][bl] - cv["mx"][idx] @ W
            CB[(kind, l, h)] = (W.float(), b.float())
del COV; torch.cuda.empty_cache()
log("CacheBridge-style maps fitted, GPU %.2f GB" % (torch.cuda.memory_allocated() / 1e9))

def cb_transfer(kvA):
    dec = {}
    for kind in "kv":
        for l in range(LB):
            parts = []
            for h in range(NHB):
                Xh = torch.cat([kvA[(kind, j)][SINK:, h * dA:(h + 1) * dA] for j in SEL[l]], 1)
                W, b = CB[(kind, l, h)]
                parts.append(Xh @ W + b)
            dec[(kind, l)] = torch.cat(parts, 1)
    return dec

# ---- pass 3: statistics of stored codes for multi-slot decoders (one tensor kind at a time)
DM = {}
for kind in "kv":
    Eg = {(s, w): codec[(kind, s)]["codecs"][w]["E"].to(dev) for s in range(LA) for w in MAP_WS}
    acc = {w: dict(n=0, sz=torch.zeros(LA * RMAX, device=dev), zz=torch.zeros(LA * RMAX, LA * RMAX, device=dev),
                   sb={l: torch.zeros(HDB, device=dev) for l in range(LB)},
                   zb={l: torch.zeros(KSEL * RMAX, HDB, device=dev) for l in range(LB)}) for w in MAP_WS}
    shB = {}
    for c in range(NCAL):
        ids = ids_train[c * P:(c + 1) * P]
        kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
        Xc = {s: Xmat(kvA, kind, s) - codec[(kind, s)]["muX"] for s in range(LA)}
        for l in range(LB):
            if l not in shB: shB[l] = kvB[(kind, l)][SINK:].mean(0)
        for w in MAP_WS:
            Z = torch.cat([Xc[s] @ Eg[(s, w)] for s in range(LA)], 1)
            a = acc[w]; a["n"] += Z.shape[0]; a["sz"] += Z.sum(0); a["zz"] += Z.T @ Z
            for l in range(LB):
                Yl = kvB[(kind, l)][SINK:] - shB[l]
                Zs = torch.cat([Z[:, s * RMAX:(s + 1) * RMAX] for s in SEL[l]], 1)
                a["sb"][l] += Yl.sum(0); a["zb"][l] += Zs.T @ Yl
        del kvA, kvB, Xc
    for w in MAP_WS:
        a = acc[w]; n_ = a["n"]; mz = a["sz"] / n_
        Czz = (a["zz"] / n_ - torch.outer(mz, mz)).double()
        for l in range(LB):
            idx = torch.cat([torch.arange(s * RMAX, (s + 1) * RMAX, device=dev) for s in SEL[l]])
            mb = a["sb"][l] / n_
            Czb = (a["zb"][l] / n_ - torch.outer(mz[idx], mb)).double()
            Cs = Czz[idx][:, idx]; Cs = Cs + 1e-6 * Cs.trace() / len(idx) * torch.eye(len(idx), device=dev, dtype=Cs.dtype)
            D = torch.linalg.solve(Cs, Czb)
            bias = (mb + shB[l]).double() - mz[idx].double() @ D
            DM[(kind, l, w)] = (D.float().cpu(), bias.float())
    del Eg, acc; torch.cuda.empty_cache()
    log("pass 3 done for", kind)

def quantize_all(Zs, w, ra):
    return {(kind, s): quantize(Zs[(kind, s, w)], codec[(kind, s)]["codecs"][w]["sig"], codec[(kind, s)]["codecs"][w]["alloc"][ra])
            for kind in "kv" for s in range(LA)}

def dec_slot(Zq, w, n):
    dec = {}
    for kind in "kv":
        for s in range(LA):
            e = codec[(kind, s)]; cd = e["codecs"][w]
            if n == SRC:
                dec[(kind, s)] = Zq[(kind, s)] @ cd["DA"] + e["muA"]
            else:
                for (nn, l) in SLOTS[s]:
                    dec[(kind, l)] = Zq[(kind, s)] @ cd["DB"][(nn, l)] + e["tg"][(nn, l)]["muB"]
    return dec

def dec_multi(Zq, w):
    dec = {}
    for kind in "kv":
        for l in range(LB):
            D, b = DM[(kind, l, w)]
            dec[(kind, l)] = torch.cat([Zq[(kind, s)] for s in SEL[l]], 1) @ D.to(dev) + b
    return dec

for _v in ("decode", "dec", "lay", "own", "cache", "kv", "ex", "Zs", "full", "d"):
    globals().pop(_v, None)
torch.cuda.empty_cache()
log("GPU memory before evaluation: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))

def save(stage):
    out = {}
    for task, cfgs in RES.items():
        for cfg, models in cfgs.items():
            for mname, vals in models.items():
                if task == "ppl":
                    nll = sum(x[0] for x in vals["nll"]); k = sum(x[1] for x in vals["nll"])
                    r = dict(ppl=math.exp(nll / k))
                else:
                    r = dict(ans_nll=float(np.mean(vals["ans_nll"])), n=len(vals["ans_nll"]))
                out.setdefault(task, {}).setdefault(cfg, {})[mname] = r
    out["_meta"] = dict(stage=stage, src=SRC, tgt=TB, dtype=str(DT), ksel=KSEL, sel={str(l): SEL[l] for l in SEL},
                        map_ws=[wname(w) for w in MAP_WS], ratios=RAT, ncal=NCAL, neval=NEVAL, ntask=NTASK,
                        models={short(n): {k: v for k, v in M[n].items() if k != "model"} for n in names},
                        seconds=time.time() - t0)
    json.dump(out, open(OUT + ".partial", "w"))
    return out

def evaluate(task, Tp, cont, answer_from, kvd, ex):
    def sc(n, dec, cfg):
        lay = None if dec is None else (dec if isinstance(dec, list) else build(n, ex[n], dec))
        nll, k = score(n, lay, cont, Tp, answer_from=answer_from)
        if task == "ppl": add(task, cfg, short(n), nll=(nll, k))
        else: add(task, cfg, short(n), ans_nll=nll / k)
    for n in names:
        sc(n, [cache_kv(ex[n], l) for l in range(M[n]["L"])], "exact")
    sc(TB, None, "no prefix")
    Zs, full = decode_all(kvd[SRC], MAP_WS)
    sc(TB, {(kind, l): full[(TB, kind, l)] for kind in "kv" for l in range(LB)}, "transfer 3-neighbour")
    sc(TB, cb_transfer(kvd[SRC]), f"transfer per-head top-{KSEL}")
    del full
    for ra in RAT:
        for w in MAP_WS:
            Zq = quantize_all(Zs, w, ra)
            sc(SRC, dec_slot(Zq, w, SRC), f"{ra}x w={wname(w)} slot")
            sc(TB, dec_slot(Zq, w, TB), f"{ra}x w={wname(w)} slot")
            sc(TB, dec_multi(Zq, w), f"{ra}x w={wname(w)} top-{KSEL}")
            del Zq; torch.cuda.empty_cache()
    del Zs

for sq in range(NEVAL):
    ids = ids_test[sq * (P + C):(sq + 1) * (P + C)]
    pre, cont = ids[:P], ids[P:]
    kvd, ex = {}, {}
    for n in names:
        kvd[n], ex[n] = prefill(n, pre)
    evaluate("ppl", P, cont, 1, kvd, ex)
    del kvd, ex; torch.cuda.empty_cache()
    if sq % 8 == 0: log("ppl seq", sq)
save("ppl")

cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
rng = random.Random(3); done = 0
for i in rng.sample(range(len(cnn)), len(cnn)):
    ex_ = cnn[i]
    art = tok(ex_["article"], add_special_tokens=False).input_ids
    if len(art) < 600: continue
    pre = tok("Article:\n" + tok.decode(art[:1000]), return_tensors="pt").input_ids[0]
    q = tok("\n\nSummarize the article above in a few sentences.\nSummary:", add_special_tokens=False, return_tensors="pt").input_ids[0]
    ans = tok(" " + " ".join(ex_["highlights"].split()), add_special_tokens=False, return_tensors="pt").input_ids[0]
    kvd, ex = {}, {}
    for n in names:
        kvd[n], ex[n] = prefill(n, pre)
    evaluate("cnndm", len(pre), torch.cat([q, ans]), len(q), kvd, ex)
    del kvd, ex; torch.cuda.empty_cache()
    done += 1
    if done % 20 == 0: log("cnndm item", done)
    if done >= NTASK: break
out = save("done")
json.dump(out, open(OUT, "w"))
for task in ("ppl", "cnndm"):
    for cfg, models in out.get(task, {}).items():
        print(task, f"{cfg:28s}", " | ".join(f"{m}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n")
                                             for m, r in models.items()))
log("DONE")
