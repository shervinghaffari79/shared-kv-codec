"""Selective recompute: quality against the receiver's compute budget.

A source model A prefilled the prefix; receiver B either prefills it itself (exact, cost 1) or starts
from a transferred cache and recomputes part of it. Transferred caches ("bases"):
  - full-width top-k map on A's uncompressed cache (Heo et al. 2608.03893; the RaReCache base),
  - the 16x shared compressed cache (w=1) and the 16x own-basis cache (w=0), read with the top-k code
    decoder of experiments/05.
Recompute rules at budget rho (fraction of B's prefill):
  - rank disagreement (RaReCache 2610.11358, r=128): recompute the top rho of positions by energy of the
    centred prediction outside the r leading directions of the map's calibration outputs; B recomputes
    those positions through all layers, attending to the transferred cache elsewhere (CacheBlend-style),
  - random positions, the last rho of positions (suffix), and a layer prefix (B's first rho*L layers
    exact; DroidSpeak adapted to different model sizes, as in RaReCache),
  - no transfer: B prefills only the first 4 and the last rho of positions.
SEL (top-k source layers per target layer) comes from the mapper comparison (KV_SEL). Same evaluation
items as experiments/05 and 06 (WikiText-2 continuation perplexity, CNN/DailyMail summary NLL).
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
ATTENTION_ABLATION = E_("KV_MODE") == "attention_ablation"
if ATTENTION_ABLATION:
    from attention_ablation import AttentionMetrics, run_ablation

    WS = [1.0, 2.0]  # internal basis IDs: unweighted and attention-weighted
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
    m = AutoModelForCausalLM.from_pretrained(n, dtype=DT, device_map=dev).eval()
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
metrics = AttentionMetrics(M) if ATTENTION_ABLATION else None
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
    if metrics is None:
        kv = {n: prefill(n, ids)[0] for n in names}
    else:
        with metrics.capture():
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

if metrics is not None:
    metrics.finish()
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
        weighted_blocks, target_metrics = [], {}
        if metrics is not None:
            ga, na = metrics.factor(kind, SRC, s, Cxx[idxA, idxA])
            weighted_blocks.append(CxA @ ga / na.sqrt())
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
            if metrics is not None:
                gb, nb = metrics.factor(kind, n, l, Cbb)
                weighted_blocks.append(CxB[(n, l)] @ gb / nb.sqrt())
                target_metrics[(n, l)] = gb, nb
        for w in WS:
            if ATTENTION_ABLATION and w == 2.0:
                W = solve(torch.cat(weighted_blocks, 1))
                covY = W.T @ Cxx @ W
                _, V = torch.linalg.eigh((0.5 * (covY + covY.T)).float())
                E = W @ V[:, -RMAX:].flip(1).double()
            elif w == 0 or not CxB:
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
            else: ow = wa + (1.0 if ATTENTION_ABLATION else w) * wb
            varw = (sig ** 2 * ow).cpu().numpy()
            ent["codecs"][w] = dict(E=E.float().cpu(), DA=DA.float(), DB={k: v.float() for k, v in DB.items()},
                                    sig=sig.float(), alloc={ra: torch.tensor(allocate(varw, bb), device=dev)
                                                            for ra, bb in BUDGET.items()})
            if metrics is not None:
                attention = (DA @ ga).square().sum(1) / na
                for target, (gb, nb) in target_metrics.items():
                    attention += (DB[target] @ gb).square().sum(1) / nb
                ent["codecs"][w]["attention_bits"] = torch.tensor(
                    allocate((sig.square() * attention).cpu().numpy(), BUDGET[16]), device=dev
                )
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

for _v in ("kv", "cache", "own", "lay"):
    globals().pop(_v, None)
torch.cuda.empty_cache()

# ================================================================ selective recompute
assert len(TGTS) == 1
TB = TGTS[0]; LB = M[TB]["L"]; HDB = M[TB]["HD"]
KSEL = int(E_("KV_KSEL", "8"))

def select_layers():
    """Top-KSEL source layers per target layer by single-layer fit, summed over heads (as experiments/05)."""
    dA, dB, NHB = A["DH"], M[TB]["DH"], M[TB]["NH"]
    assert A["NH"] == NHB, "per-head selection needs equal KV-head counts"
    def headcat(kv, n, kind, h):
        d = M[n]["DH"]
        return torch.cat([kv[(kind, l)][SINK:, h * d:(h + 1) * d] for l in range(M[n]["L"])], 1)
    score_ = torch.zeros(LA, LB, device=dev)
    for kind in "kv":
        PH = {}
        for c in range(NCAL):
            ids = ids_train[c * P:(c + 1) * P]
            kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
            for h in range(NHB):
                X = headcat(kvA, SRC, kind, h); Y = headcat(kvB, TB, kind, h)
                if h not in PH:
                    PH[h] = dict(n=0, shx=X.mean(0), shy=Y.mean(0), sx=torch.zeros(X.shape[1], device=dev),
                                 sy=torch.zeros(Y.shape[1], device=dev), xx=torch.zeros(X.shape[1], X.shape[1], device=dev),
                                 xy=torch.zeros(X.shape[1], Y.shape[1], device=dev), yy=torch.zeros(Y.shape[1], device=dev))
                st = PH[h]; X = X - st["shx"]; Y = Y - st["shy"]
                st["n"] += X.shape[0]; st["sx"] += X.sum(0); st["sy"] += Y.sum(0)
                st["xx"] += X.T @ X; st["xy"] += X.T @ Y; st["yy"] += (Y * Y).sum(0)
            del kvA, kvB
        for h in list(PH):
            st = PH.pop(h); n_ = st["n"]; mx = st["sx"] / n_; my = st["sy"] / n_
            Cxx = st["xx"] / n_ - torch.outer(mx, mx); Cxy = st["xy"] / n_ - torch.outer(mx, my)
            vy = (st["yy"] / n_ - my * my).double()
            for j in range(LA):
                bj = slice(j * dA, (j + 1) * dA)
                Cj = Cxx[bj, bj].double(); Cj = Cj + 1e-3 * Cj.trace() / dA * torch.eye(dA, device=dev, dtype=Cj.dtype)
                Cb = Cxy[bj].double(); S_ = torch.linalg.solve(Cj, Cb)
                score_[j] += ((Cb * S_).sum(0).view(LB, dB).sum(1) / vy.view(LB, dB).sum(1)).float() / (2 * NHB)
            del st, Cxx, Cxy
        torch.cuda.empty_cache()
    return {l: sorted(score_[:, l].topk(KSEL).indices.tolist()) for l in range(LB)}

if E_("KV_SEL"):
    SEL = {int(l): v for l, v in json.loads(E_("KV_SEL")).items()}
    KSEL = len(SEL[0])
else:
    SEL = select_layers()
    log("selected source layers:", {l: SEL[l] for l in range(0, LB, max(1, LB // 6))})
assert sorted(SEL) == list(range(LB))
RA = 16
CW = WS if ATTENTION_ABLATION else [w for w in WS if w in (0.0, 1.0)]
RANK = 128                                    # rank-disagreement probe rank, as in RaReCache
RHOS = [0.2] if SMOKE else [0.1, 0.2, 0.3, 0.5]
RIDGE_FW = 1e-3
FWNAME = f"full-width top-{KSEL} map"
RULES = {FWNAME: ["rank disagreement", "random", "suffix", "layer prefix"],
         f"16x w=1 top-{KSEL}": ["rank disagreement", "suffix", "layer prefix"],
         f"16x w=0 top-{KSEL}": ["rank disagreement"]}
# KV_MODE=lowrank: separate projection from quantization. Same stored codes, unquantized (fp16): all
# RMAX coefficients (4x for a 1024-wide source cache), or the leading REQ coefficients per slot, which
# take the same bytes as the 16x quantized codes. No full-width map (its results are in the main runs).
LOWRANK = E_("KV_MODE") == "lowrank"
REQ = 16 * HDA // RA // 16                    # fp16 coefficients per slot at the 16x byte budget
if LOWRANK:
    RULES = {}
    for w in CW:
        RULES[f"16x w={wname(w)} top-{KSEL}"] = ["rank disagreement", "random"]
        RULES[f"rank-{RMAX} fp16 w={wname(w)} top-{KSEL}"] = ["rank disagreement"]
        RULES[f"rank-{REQ} fp16 w={wname(w)} top-{KSEL}"] = ["rank disagreement", "random"]

def trim():
    import ctypes, gc
    gc.collect()
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError: pass
    rss = [l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]
    log("host RSS %.2f GB, GPU %.2f GB" % (int(rss) / 1e6, torch.cuda.memory_allocated() / 1e9))

def gather(blocks, S, d):
    k = len(S); C = torch.empty(k * d, k * d, dtype=torch.float64, device=dev)
    for a, i in enumerate(S):
        for b, j in enumerate(S):
            Bk = blocks[(i, j)] if i <= j else blocks[(j, i)].T
            C[a * d:(a + 1) * d, b * d:(b + 1) * d] = Bk.to(dev, torch.float64)
    return C

def ridge(C, Cxy, lam):
    d = C.shape[0]
    L = torch.linalg.cholesky(C + lam * C.trace() / d * torch.eye(d, device=dev, dtype=C.dtype))
    return torch.cholesky_solve(Cxy, L)

def subspace(Sig):
    """Leading RANK eigenvectors of the map's output covariance on calibration data."""
    Sig = 0.5 * (Sig + Sig.T)
    ev, V = torch.linalg.eigh(Sig)
    return V[:, -RANK:].float().contiguous()

trim()
# ---- (1) full-width top-k map with fixed ridge (all calibration sequences)
FW = {}
if not LOWRANK and not ATTENTION_ABLATION and E_("KV_MODE") != "ideas":
    USED = sorted({j for S in SEL.values() for j in S})
    PAIRS = sorted({(min(i, j), max(i, j)) for S in SEL.values() for i in S for j in S})
    CROSS = sorted({(j, l) for l, S in SEL.items() for j in S})
    FW = {}
    for kind in "kv":
        XX = {p: torch.zeros(HDA, HDA, device=dev) for p in PAIRS}
        XY = {c: torch.zeros(HDA, HDB, device=dev) for c in CROSS}
        sx = {j: torch.zeros(HDA, device=dev) for j in USED}; sy = {l: torch.zeros(HDB, device=dev) for l in range(LB)}
        n_ = 0
        for c in range(NCAL):
            ids = ids_train[c * P:(c + 1) * P]
            kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
            if c == 0:
                shA = {j: kvA[(kind, j)][SINK:].mean(0) for j in USED}
                shB = {l: kvB[(kind, l)][SINK:].mean(0) for l in range(LB)}
            Xs = {j: kvA[(kind, j)][SINK:] - shA[j] for j in USED}
            Ys = {l: kvB[(kind, l)][SINK:] - shB[l] for l in range(LB)}
            n_ += Xs[USED[0]].shape[0]
            for (i, j) in PAIRS: XX[(i, j)] += Xs[i].T @ Xs[j]
            for (j, l) in CROSS: XY[(j, l)] += Xs[j].T @ Ys[l]
            for j in USED: sx[j] += Xs[j].sum(0)
            for l in range(LB): sy[l] += Ys[l].sum(0)
            del kvA, kvB, Xs, Ys
        XX = {p: v.cpu() for p, v in XX.items()}; XY = {c: v.cpu() for c, v in XY.items()}
        torch.cuda.empty_cache()
        for l in range(LB):
            S = SEL[l]
            mx = torch.cat([sx[j] for j in S]).double() / n_; my = sy[l].double() / n_
            Cm = gather(XX, S, HDA) / n_ - torch.outer(mx, mx)
            Cxy = torch.cat([XY[(j, l)].to(dev, torch.float64) for j in S]) / n_ - torch.outer(mx, my)
            W = ridge(Cm, Cxy, RIDGE_FW)
            Vr = subspace(W.T @ Cm @ W)
            shx = torch.cat([shA[j] for j in S]).double(); muy = (my + shB[l].double())
            b = muy - (mx + shx) @ W                      # raw coordinates: y = x W + b; mean prediction = muy
            FW[(kind, l)] = dict(W=W.to(torch.float16 if W.numel() > 4e6 else torch.float32).cpu(), b=b.float(),
                                 Vr=Vr, mu=muy.float())
            del Cm, Cxy, W
        del XX, XY; torch.cuda.empty_cache()
        log("full-width map fitted for", kind); trim()
    for key in FW:
        FW[key]["W"] = FW[key]["W"].to(dev)

def fw_decode(kvA):
    dec = {}
    for kind in "kv":
        for l in range(LB):
            f = FW[(kind, l)]
            X = torch.cat([kvA[(kind, j)][SINK:] for j in SEL[l]], 1)
            dec[(kind, l)] = (X.to(f["W"].dtype) @ f["W"]).float() + f["b"]
    return dec

# ---- (2) top-k code decoders on the stored codes (as experiments/05 pass 3) and their output subspaces
DM = {}
for kind in "kv":
    Eg = {(s, w): codec[(kind, s)]["codecs"][w]["E"].to(dev) for s in range(LA) for w in CW}
    acc = {w: dict(n=0, sz=torch.zeros(LA * RMAX, device=dev), zz=torch.zeros(LA * RMAX, LA * RMAX, device=dev),
                   sb={l: torch.zeros(HDB, device=dev) for l in range(LB)},
                   zb={l: torch.zeros(KSEL * RMAX, HDB, device=dev) for l in range(LB)}) for w in CW}
    shB = {}
    for c in range(NCAL):
        ids = ids_train[c * P:(c + 1) * P]
        kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
        Xc = {s: Xmat(kvA, kind, s) - codec[(kind, s)]["muX"] for s in range(LA)}
        for l in range(LB):
            if l not in shB: shB[l] = kvB[(kind, l)][SINK:].mean(0)
        for w in CW:
            Z = torch.cat([Xc[s] @ Eg[(s, w)] for s in range(LA)], 1)
            a = acc[w]; a["n"] += Z.shape[0]; a["sz"] += Z.sum(0); a["zz"] += Z.T @ Z
            for l in range(LB):
                Yl = kvB[(kind, l)][SINK:] - shB[l]
                Zs = torch.cat([Z[:, s * RMAX:(s + 1) * RMAX] for s in SEL[l]], 1)
                a["sb"][l] += Yl.sum(0); a["zb"][l] += Zs.T @ Yl
        del kvA, kvB, Xc
    for w in CW:
        a = acc[w]; n_ = a["n"]; mz = a["sz"] / n_
        Czz = (a["zz"] / n_ - torch.outer(mz, mz)).double()
        for l in range(LB):
            idx = torch.cat([torch.arange(s * RMAX, (s + 1) * RMAX, device=dev) for s in SEL[l]])
            mb = a["sb"][l] / n_
            Czb = (a["zb"][l] / n_ - torch.outer(mz[idx], mb)).double()
            Cs = Czz[idx][:, idx]
            D = torch.linalg.solve(Cs + 1e-6 * Cs.trace() / len(idx) * torch.eye(len(idx), device=dev, dtype=Cs.dtype), Czb)
            Vr = None if ATTENTION_ABLATION else subspace(D.T @ Cs @ D)
            bias = (mb + shB[l]).double() - mz[idx].double() @ D
            DM[(kind, l, w)] = dict(D=D.float().cpu(), b=bias.float(), Vr=Vr, mu=(mb + shB[l]).float())
            if LOWRANK:   # decoder from the leading REQ coefficients of each selected slot
                sub_ = torch.cat([torch.arange(k * RMAX, k * RMAX + REQ, device=dev) for k in range(len(SEL[l]))])
                idr = idx[sub_]; Cr = Czz[idr][:, idr]
                Dr = torch.linalg.solve(Cr + 1e-6 * Cr.trace() / len(idr) * torch.eye(len(idr), device=dev, dtype=Cr.dtype), Czb[sub_])
                DM[(kind, l, w, "r")] = dict(D=Dr.float().cpu(), b=((mb + shB[l]).double() - mz[idr].double() @ Dr).float(),
                                             Vr=subspace(Dr.T @ Cr @ Dr), mu=(mb + shB[l]).float())
    del Eg, acc; torch.cuda.empty_cache()
    log("code decoders fitted for", kind); trim()

def encode(kvA):
    Zs = {}
    for kind in "kv":
        for s in range(LA):
            e = codec[(kind, s)]
            Xc = Xmat(kvA, kind, s) - e["muX"]
            for w in CW:
                Zs[(kind, s, w)] = Xc @ e["codecs"][w]["E"].to(dev)
    return Zs

def code_decode(Zs, w, mode="q16"):
    """q16: quantized 16x codes; full: all RMAX codes stored in fp16; r: leading REQ codes in fp16."""
    if mode == "q16":
        Zq = {(kind, s): quantize(Zs[(kind, s, w)], codec[(kind, s)]["codecs"][w]["sig"], codec[(kind, s)]["codecs"][w]["alloc"][RA])
              for kind in "kv" for s in range(LA)}
    elif mode == "full":
        Zq = {(kind, s): Zs[(kind, s, w)].half().float() for kind in "kv" for s in range(LA)}
    else:
        Zq = {(kind, s): Zs[(kind, s, w)][:, :REQ].half().float() for kind in "kv" for s in range(LA)}
    dec = {}
    for kind in "kv":
        for l in range(LB):
            d = DM[(kind, l, w, "r")] if mode == "r" else DM[(kind, l, w)]
            dec[(kind, l)] = torch.cat([Zq[(kind, s)] for s in SEL[l]], 1) @ d["D"].to(dev) + d["b"]
    return dec

def rank_disagreement(dec, sub):
    """RaReCache score per prefix position (after the sink): energy of the centred prediction outside
    the leading RANK directions of the map's calibration outputs, summed over layers and K/V."""
    s = 0
    for key, y in dec.items():
        z = y - sub[key]["mu"]
        s = s + (z * z).sum(1) - ((z @ sub[key]["Vr"]) ** 2).sum(1)
    return s

# ---- recompute machinery
@torch.no_grad()
def recompute(layers, pre, S):
    """B recomputes positions S (sorted) through all layers: each attends to the given cache at
    unselected earlier positions and to recomputed entries at selected ones (CacheBlend-style)."""
    if len(S) == 0:
        return layers
    T = len(pre); St = torch.tensor(S, device=dev)
    sel = torch.zeros(T, dtype=torch.bool, device=dev); sel[St] = True
    neg = torch.finfo(DT).min
    past_ok = (torch.arange(T, device=dev)[None, :] < St[:, None]) & ~sel[None, :]
    new_ok = torch.ones(len(S), len(S), dtype=torch.bool, device=dev).tril()
    mask = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(DT)[None, None]
    cache = mkcache(layers)
    M[TB]["model"].model(pre[St.cpu()][None].to(dev), past_key_values=cache, use_cache=True,
                         position_ids=St[None], attention_mask=mask)
    out = []
    for l in range(LB):
        k, v = cache_kv(cache, l)
        kb, vb = layers[l][0].clone(), layers[l][1].clone()
        kb[:, :, St] = k[:, :, T:]; vb[:, :, St] = v[:, :, T:]
        out.append((kb, vb))
    return out

def n_rec(rho, T):
    return math.ceil(rho * (T - SINK))

def select(rule, rho, T, score, seed):
    cand = torch.arange(SINK, T); k = n_rec(rho, T)
    if rule == "suffix": S = cand[len(cand) - k:]
    elif rule == "random":
        g = torch.Generator().manual_seed(seed); S = cand[torch.randperm(len(cand), generator=g)[:k]]
    elif rule == "rank disagreement": S = cand[score.topk(k).indices.cpu()]
    else: raise ValueError(rule)
    return sorted(S.tolist())

@torch.no_grad()
def own_prefill_tail(pre, rho):
    """No transfer: B prefills the first SINK positions and the last rho of the prefix (true positions)."""
    T = len(pre); k = n_rec(rho, T)
    keep = list(range(SINK)) + list(range(T - k, T))
    out = M[TB]["model"].model(pre[keep][None].to(dev), use_cache=True, position_ids=torch.tensor([keep], device=dev))
    return [cache_kv(out.past_key_values, l) for l in range(LB)]

# ---- sanity: recomputing every position from a transferred cache must give B's exact cache
if ATTENTION_ABLATION:
    run_ablation(globals())
    raise SystemExit(0)

if E_("KV_MODE") == "ideas":
    from ideas_smoke import run_ideas

    run_ideas(globals())
    raise SystemExit(0)

if E_("KV_MODE") == "bitpacked":
    from bitpacked_benchmark import run_benchmark

    run_benchmark(globals())
    raise SystemExit(0)

# In low precision two mathematically equal prefills differ (different attention kernels, rounding
# compounding over layers), so the tolerance is set from that noise floor: B's exact prefill run again
# with an explicit additive causal mask.
def kv_err(a, b):
    """worst layer: (max-abs relative, Frobenius relative) over K and V"""
    mx = fr = 0.0
    for l in range(LB):
        for i in (0, 1):
            x, y = a[l][i].float(), b[l][i].float()
            mx = max(mx, ((x - y).abs().max() / y.abs().max()).item()); fr = max(fr, ((x - y).norm() / y.norm()).item())
    return mx, fr

ids = ids_test[:P]
kvA, _ = prefill(SRC, ids); _, exB = prefill(TB, ids)
ex_l = [cache_kv(exB, l) for l in range(LB)]
with torch.no_grad():
    cm = torch.full((P, P), torch.finfo(DT).min, device=dev, dtype=DT).triu(1)[None, None]
    alt = M[TB]["model"].model(ids[None].to(dev), use_cache=True, attention_mask=cm).past_key_values
noise = kv_err([cache_kv(alt, l) for l in range(LB)], ex_l)
del alt, cm
lay0 = build(TB, exB, code_decode(encode(kvA), CW[0]) if LOWRANK else fw_decode(kvA))
lay = recompute(lay0, ids, list(range(SINK, P)))
full = kv_err(lay, ex_l)
log(f"sanity: noise floor (exact prefill with explicit mask vs default): max-abs {noise[0]:.2e}, Frobenius {noise[1]:.2e}")
log(f"sanity: full recompute from transferred cache vs exact:            max-abs {full[0]:.2e}, Frobenius {full[1]:.2e}")
TOL = {torch.float32: 2e-3, torch.float16: 1.2e-1, torch.bfloat16: 1.2e-1}[DT]
assert full[1] < max(TOL, 3 * noise[1]) and full[0] < max(TOL, 3 * noise[0]), (full, noise)
lay = recompute(lay0, ids, list(range(P - 100, P)))                    # suffix via mask == plain continuation
c2 = mkcache([(k[:, :, :P - 100], v[:, :, :P - 100]) for k, v in lay0])
M[TB]["model"].model(ids[P - 100:][None].to(dev), past_key_values=c2, use_cache=True,
                     position_ids=torch.arange(P - 100, P, device=dev)[None])
suf = kv_err(lay, [cache_kv(c2, l) for l in range(LB)])
log(f"sanity: masked suffix recompute vs plain continuation:            max-abs {suf[0]:.2e}, Frobenius {suf[1]:.2e}")
assert suf[1] < max(TOL, 3 * noise[1]) and suf[0] < max(TOL, 3 * noise[0]), (suf, noise)
SANITY = dict(noise=noise, full_recompute=full, suffix=suf)
del kvA, exB, ex_l, lay0, lay, c2; torch.cuda.empty_cache(); trim()

# ---- evaluation
SUBS = {} if LOWRANK else {FWNAME: FW}
for w in CW:
    SUBS[f"16x w={wname(w)} top-{KSEL}"] = {(kind, l): DM[(kind, l, w)] for kind in "kv" for l in range(LB)}
    if LOWRANK:
        SUBS[f"rank-{RMAX} fp16 w={wname(w)} top-{KSEL}"] = SUBS[f"16x w={wname(w)} top-{KSEL}"]
        SUBS[f"rank-{REQ} fp16 w={wname(w)} top-{KSEL}"] = {(kind, l): DM[(kind, l, w, "r")] for kind in "kv" for l in range(LB)}
SELSTATS = {}

def evaluate(task, Tp, cont, answer_from, kvd, ex, pre, item):
    def sc(layers, cfg):
        nll, k = score(TB, layers, cont, Tp, answer_from=answer_from)
        if task == "ppl": add(task, cfg, short(TB), nll=(nll, k))
        else: add(task, cfg, short(TB), ans_nll=nll / k)
    T = len(pre)
    exact = [cache_kv(ex[TB], l) for l in range(LB)]
    sc(exact, "exact")
    sc(None, "no prefix")
    for rho in RHOS:
        sc(own_prefill_tail(pre, rho), f"no transfer | own prefill of first {SINK} + last {rho:g}")
    bases = {} if LOWRANK else {FWNAME: fw_decode(kvd[SRC])}
    Zs = encode(kvd[SRC])
    for w in CW:
        bases[f"16x w={wname(w)} top-{KSEL}"] = code_decode(Zs, w)
        if LOWRANK:
            bases[f"rank-{RMAX} fp16 w={wname(w)} top-{KSEL}"] = code_decode(Zs, w, "full")
            bases[f"rank-{REQ} fp16 w={wname(w)} top-{KSEL}"] = code_decode(Zs, w, "r")
    del Zs
    for bname, dec in bases.items():
        lay0 = build(TB, ex[TB], dec)
        sc(lay0, f"{bname} | rho 0")
        rd = rank_disagreement(dec, SUBS[bname])
        for rule in RULES[bname]:
            for rho in RHOS:
                if rule == "layer prefix":
                    kl = round(rho * LB)
                    lay = exact[:kl] + lay0[kl:]
                else:
                    S = select(rule, rho, T, rd, seed=1000 * item + int(rho * 100))
                    if rule == "rank disagreement":   # where do the selected positions sit in the prefix?
                        SELSTATS.setdefault((bname, rho), []).append(float(np.mean(S)) / T)
                    lay = recompute(lay0, pre, S)
                sc(lay, f"{bname} | {rule} {rho:g}")
                del lay
        del lay0
    del bases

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
    pB = sum(p.numel() for p in M[TB]["model"].model.layers.parameters())
    out["_meta"] = dict(stage=stage, src=SRC, tgt=TB, dtype=str(DT), ksel=KSEL, sel={str(l): SEL[l] for l in SEL},
                        rhos=RHOS, rank=RANK, ridge_fw=RIDGE_FW, ratio=RA, cw=[wname(w) for w in CW], rules=RULES,
                        # multiply-adds per prefix token: B's transformer layers vs the receiver-side maps
                        macs_per_token=dict(receiver_layers=pB,
                                            full_width_map=2 * LB * KSEL * HDA * HDB,
                                            code_decoder=2 * LB * KSEL * RMAX * HDB,
                                            code_decoder_req=2 * LB * KSEL * REQ * HDB),
                        mode="lowrank" if LOWRANK else "main", req=REQ,
                        rankdis_mean_rel_position={f"{b}|{r:g}": float(np.mean(v)) for (b, r), v in SELSTATS.items()},
                        sanity=SANITY,
                        ncal=NCAL, neval=NEVAL, ntask=NTASK,
                        models={short(n): {k: v for k, v in M[n].items() if k != "model"} for n in names},
                        seconds=time.time() - t0)
    json.dump(out, open(OUT + ".partial", "w"))
    return out

for sq in range(NEVAL):
    ids = ids_test[sq * (P + C):(sq + 1) * (P + C)]
    pre, cont = ids[:P], ids[P:]
    kvd, ex = {}, {}
    for n in names:
        kvd[n], ex[n] = prefill(n, pre)
    evaluate("ppl", P, cont, 1, kvd, ex, pre, sq)
    del kvd, ex; torch.cuda.empty_cache()
    if sq % 4 == 0: log("ppl seq", sq)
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
    evaluate("cnndm", len(pre), torch.cat([q, ans]), len(q), kvd, ex, pre, 10000 + done)
    del kvd, ex; torch.cuda.empty_cache()
    done += 1
    if done % 10 == 0: log("cnndm item", done); save("cnndm")
    if done >= NTASK: break
out = save("done")
json.dump(out, open(OUT, "w"))
for task in ("ppl", "cnndm"):
    for cfg, models in out.get(task, {}).items():
        print(task, f"{cfg:52s}", " | ".join(f"{m}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n")
                                             for m, r in models.items()))
log("DONE")
