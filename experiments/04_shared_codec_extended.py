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

# ---------------------------------------------------------------- summarize (called after every stage)
def save(stage):
    out = {}
    for task, cfgs in RES.items():
        for cfg, models in cfgs.items():
            for mname, vals in models.items():
                r = {}
                if task == "ppl":
                    nll = sum(x[0] for x in vals["nll"]); k = sum(x[1] for x in vals["nll"])
                    r["ppl"] = math.exp(nll / k)
                    for kk in ("err_k", "err_v"):
                        if kk in vals: r[kk] = float(np.mean(vals[kk]))
                else:
                    for kk in ("ans_nll", "em", "acc", "f1"):
                        if kk in vals: r[kk] = float(np.mean(vals[kk]))
                    r["n"] = len(vals["ans_nll"])
                out.setdefault(task, {}).setdefault(cfg, {})[mname] = r
    out["_fit_r2"] = fit_r2
    out["_meta"] = dict(stage=stage, task_ws=[wname(w) for w in TASK_WS], ntask_qa=NTASK_QA, src=SRC, tgts=TGTS,
                        dtype=str(DT), ws=[wname(w) for w in WS], ratios_ppl=RATIOS_PPL, ratios_task=RATIOS_TASK,
                        ncal=NCAL, neval=NEVAL, ntask=NTASK,
                        models={short(n): {k: v for k, v in M[n].items() if k != "model"} for n in names},
                        seconds=time.time() - t0)
    json.dump(out, open(OUT + ".partial", "w"))
    return out

# ---------------------------------------------------------------- task 1: perplexity
for sq in range(NEVAL):
    ids = ids_test[sq * (P + C):(sq + 1) * (P + C)]
    pre, cont = ids[:P], ids[P:]
    kv, ex = {}, {}
    for n in names:
        kv[n], cch = prefill(n, pre); ex[n] = cch
        add("ppl", "exact", short(n), nll=score(n, [cache_kv(cch, l) for l in range(M[n]["L"])], cont, P))
    for n in TGTS:
        add("ppl", "no prefix", short(n), nll=score(n, None, cont, P))
    Zs, full = decode_all(kv[SRC])
    for n in TGTS:
        dec = {(kind, l): full[(n, kind, l)] for kind in "kv" for l in range(M[n]["L"])}
        add("ppl", "transfer uncompressed", short(n), nll=score(n, build(n, ex[n], dec), cont, P))
        for ra in RATIOS_PPL:
            add("ppl", f"{ra}x oracle own PCA", short(n), nll=score(n, build(n, ex[n], oracle_for(n, kv[n], ra)), cont, P))
    for cfg, decode in configs_for(Zs, RATIOS_PPL):
        for n in names:
            d = decode(n)
            e_k = np.mean([relerr(d[("k", l)], kv[n][("k", l)][SINK:]) for l in range(M[n]["L"])])
            e_v = np.mean([relerr(d[("v", l)], kv[n][("v", l)][SINK:]) for l in range(M[n]["L"])])
            add("ppl", cfg, short(n), nll=score(n, build(n, ex[n], d), cont, P), err_k=e_k, err_v=e_v)
            del d
    del kv, ex, Zs, full; torch.cuda.empty_cache()
    log("ppl seq", sq)
save("ppl")

# ---------------------------------------------------------------- real-data tasks
for _v in ("decode", "dec", "lay", "own", "cache", "kv", "ex", "Zs", "full", "d"):
    globals().pop(_v, None)
torch.cuda.empty_cache()
log("GPU memory before tasks: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))
def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))

def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = sum(min(p.count(t), g.count(t)) for t in set(p))
    if not p or not g or common == 0: return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)

def run_task(task, items, gen):
    """items: (prefix, query, gold answer). Answer NLL per token always; generation metrics if gen."""
    for it, (prefix, query, gold) in enumerate(items):
        pre = tok(prefix, return_tensors="pt").input_ids[0]
        q = tok(query, add_special_tokens=False, return_tensors="pt").input_ids[0]
        ans = tok(" " + gold, add_special_tokens=False, return_tensors="pt").input_ids[0]
        qa = torch.cat([q, ans]); Tp = len(pre)
        kv, ex = {}, {}
        def evals(n, layers, cfg):
            nll, k = score(n, layers, qa, Tp, answer_from=len(q))
            vals = dict(ans_nll=nll / k)
            if gen:
                g = generate(n, layers, q, Tp, max_new=12)
                vals.update(em=float(norm(g) == norm(gold)), acc=float(norm(gold) in norm(g)), f1=f1(g, gold))
            add(task, cfg, short(n), **vals)
            del layers
        for n in names:
            kv[n], ex[n] = prefill(n, pre)
            evals(n, [cache_kv(ex[n], l) for l in range(M[n]["L"])], "exact")
        Zs, full = decode_all(kv[SRC], TASK_WS)
        for n in TGTS:
            evals(n, None, "no prefix")
            dec = {(kind, l): full[(n, kind, l)] for kind in "kv" for l in range(M[n]["L"])}
            evals(n, build(n, ex[n], dec), "transfer uncompressed")
            evals(n, build(n, ex[n], oracle_for(n, kv[n], 16)), "16x oracle own PCA")
        for cfg, decode in configs_for(Zs, RATIOS_TASK, TASK_WS):
            for n in names:
                evals(n, build(n, ex[n], decode(n)), cfg)
            torch.cuda.empty_cache()
        del kv, ex, Zs, full; torch.cuda.empty_cache()
        if it % 20 == 0: log(task, "item", it, "prefix tokens", Tp)

INSTR = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
def load_hotpot():
    for name, cfg in (("hotpotqa/hotpot_qa", "distractor"), ("hotpot_qa", "distractor")):
        try:
            return load_dataset(name, cfg, split="validation")
        except Exception as e:
            log("hotpot load failed for", name, repr(e)[:200])
    raise RuntimeError("could not load HotpotQA")

# HotpotQA, distractor setting: 10 real Wikipedia paragraphs per question (2 gold + 8 distractors)
hp = load_hotpot()
rng = random.Random(2)
hp_items = []
for i in rng.sample(range(len(hp)), len(hp)):
    ex_ = hp[i]
    passages = [f"Passage {j + 1}:\n{t}\n{''.join(sents)}"
                for j, (t, sents) in enumerate(zip(ex_["context"]["title"], ex_["context"]["sentences"]))]
    prefix = INSTR + "\n\nThe following are given passages.\n" + "\n\n".join(passages)
    ntok = len(tok(prefix).input_ids)
    if not (600 <= ntok <= 1400): continue
    gold = ex_["answer"]; gold = gold[:1].upper() + gold[1:]   # both models answer capitalized
    hp_items.append((prefix, f"\n\n{INSTR}\n\nQuestion: {ex_['question']}\nAnswer:", gold))
    if len(hp_items) >= NTASK_QA: break
run_task("hotpotqa", hp_items, gen=True)
save("hotpotqa")

# CNN/DailyMail: real news article as the shared prefix, likelihood of the human-written highlights
cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
rng = random.Random(3)
cnn_items = []
for i in rng.sample(range(len(cnn)), len(cnn)):
    ex_ = cnn[i]
    art = tok(ex_["article"], add_special_tokens=False).input_ids
    if len(art) < 600: continue
    prefix = "Article:\n" + tok.decode(art[:1000])
    summ = " ".join(ex_["highlights"].split())
    cnn_items.append((prefix, "\n\nSummarize the article above in a few sentences.\nSummary:", summ))
    if len(cnn_items) >= NTASK: break
run_task("cnndm", cnn_items, gen=False)
out = save("done")
json.dump(out, open(OUT, "w"))


for task in ("ppl", "hotpotqa", "cnndm"):
    for cfg, models in out.get(task, {}).items():
        print(task, f"{cfg:24s}", " | ".join(f"{m}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n")
                                             for m, r in models.items()))
log("DONE")
