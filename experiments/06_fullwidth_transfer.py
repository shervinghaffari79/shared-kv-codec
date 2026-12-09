"""Full-width top-k closed-form transfer: the strongest uncompressed linear baseline.

Target layer l (all heads, K pre-RoPE and V separately) is a ridge regression on the full-width K (or V)
of the top-k source layers SEL[l] (all heads), so heads need not be aligned across models. SEL is the
same per-target-layer selection the mapper comparison used (passed in KV_SEL), so this is the
uncompressed counterpart of the "top-8" code decoder. The ridge is chosen per target layer and tensor
on held-out calibration sequences, then the map is refitted on all calibration data. Also refits the
3-neighbour map (must reproduce "transfer 3-neighbour" in the mapper results: consistency check).
Same evaluation items as experiments/05 (WikiText-2 continuation perplexity, CNN/DailyMail summary NLL).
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
    m = AutoModelForCausalLM.from_pretrained(n, dtype=DT, device_map=dev).eval()   # straight to GPU: less host RAM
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

# ================================================================ full-width top-k transfer
assert len(TGTS) == 1
TB = TGTS[0]; LB = M[TB]["L"]; HDB = M[TB]["HD"]
SEL = {int(l): v for l, v in json.loads(E_("KV_SEL")).items()}
assert sorted(SEL) == list(range(LB)), "KV_SEL must give source layers for every target layer"
KSEL = len(SEL[0])
NHOLD = 1 if SMOKE else int(E_("KV_NHOLD", "8"))
NTR = NCAL - NHOLD
LAMS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]   # relative ridge: lam * tr(C) / dim
MAPS = {"top": SEL, "nbr3": {l: src_layers(lmap(TB, l))[0] for l in range(LB)}}
USED = sorted({j for mp in MAPS.values() for S in mp.values() for j in S})
PAIRS = sorted({(min(i, j), max(i, j)) for mp in MAPS.values() for S in mp.values() for i in S for j in S})
CROSS = sorted({(j, l) for mp in MAPS.values() for l, S in mp.items() for j in S})
log(f"top-{KSEL} full width: {len(PAIRS)} source blocks, {len(CROSS)} cross blocks, hold-out {NHOLD} of {NCAL} seqs")

def trim():
    import ctypes, gc
    gc.collect()
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError: pass
    rss = [l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]
    log("host RSS %.2f GB" % (int(rss) / 1e6))

def gather(blocks, S, d):
    k = len(S); C = torch.empty(k * d, k * d, dtype=torch.float64, device=dev)
    for a, i in enumerate(S):
        for b, j in enumerate(S):
            Bk = blocks[(i, j)] if i <= j else blocks[(j, i)].T
            C[a * d:(a + 1) * d, b * d:(b + 1) * d] = Bk.to(dev, torch.float64)
    return C

def ridge(C, Cxy, lam):
    d = C.shape[0]
    L, info = torch.linalg.cholesky_ex(C + lam * C.trace() / d * torch.eye(d, device=dev, dtype=C.dtype))
    if info.item() != 0:
        return None
    return torch.cholesky_solve(Cxy, L)

W = {}; CHOSEN = {}; HOLD_ERR = {}
for kind in "kv":
    XX = {p: torch.zeros(HDA, HDA, device=dev) for p in PAIRS}
    XY = {c: torch.zeros(HDA, HDB, device=dev) for c in CROSS}
    sx = {j: torch.zeros(HDA, device=dev) for j in USED}; sy = {l: torch.zeros(HDB, device=dev) for l in range(LB)}
    NH_TOK = NHOLD * (P - SINK)   # held-out activations, fp16 on the CPU (the T4 runtime has 12 GB of RAM)
    HA = {j: torch.empty(NH_TOK, HDA, dtype=torch.float16) for j in USED}
    HB = {l: torch.empty(NH_TOK, HDB, dtype=torch.float16) for l in range(LB)}
    shA, shB, n_tr = {}, {}, 0
    for c in range(NCAL):
        ids = ids_train[c * P:(c + 1) * P]
        kvA, _ = prefill(SRC, ids); kvB, _ = prefill(TB, ids)
        if c == 0:
            shA = {j: kvA[(kind, j)][SINK:].mean(0) for j in USED}
            shB = {l: kvB[(kind, l)][SINK:].mean(0) for l in range(LB)}
        Xs = {j: kvA[(kind, j)][SINK:] - shA[j] for j in USED}
        Ys = {l: kvB[(kind, l)][SINK:] - shB[l] for l in range(LB)}
        if c < NTR:
            n_tr += Xs[USED[0]].shape[0]
            for (i, j) in PAIRS: XX[(i, j)] += Xs[i].T @ Xs[j]
            for (j, l) in CROSS: XY[(j, l)] += Xs[j].T @ Ys[l]
            for j in USED: sx[j] += Xs[j].sum(0)
            for l in range(LB): sy[l] += Ys[l].sum(0)
        else:
            r0 = (c - NTR) * (P - SINK)
            for j in USED: HA[j][r0:r0 + P - SINK] = Xs[j].half().cpu()
            for l in range(LB): HB[l][r0:r0 + P - SINK] = Ys[l].half().cpu()
        del kvA, kvB, Xs, Ys
        if c % 8 == 0: log(kind, "calib seq", c)
    XX = {p: v.cpu() for p, v in XX.items()}; XY = {c: v.cpu() for c, v in XY.items()}
    torch.cuda.empty_cache(); trim()
    for l in range(LB):
        for mname, mp in MAPS.items():
            S = mp[l]
            mx = torch.cat([sx[j] for j in S]).double(); my = sy[l].double()
            Sxx = gather(XX, S, HDA); Sxy = torch.cat([XY[(j, l)].to(dev, torch.float64) for j in S])
            Xh = torch.cat([HA[j] for j in S], 1).to(dev, torch.float64); Yh = HB[l].to(dev, torch.float64)
            if mname == "top":   # choose the ridge on held-out sequences (fit on the first NTR)
                Cm = Sxx / n_tr - torch.outer(mx / n_tr, mx / n_tr); Cxy = Sxy / n_tr - torch.outer(mx / n_tr, my / n_tr)
                Xh32, Yh32 = Xh.float(), Yh.float(); den = ((Yh32 - Yh32.mean(0)) ** 2).sum().item()
                errs = []; Cm32, Cxy32 = Cm.float(), Cxy.float()   # selection solves in fp32 (fast on T4)
                mx32, my32 = (mx / n_tr).float(), (my / n_tr).float()
                for lam in LAMS:
                    Wl = ridge(Cm32, Cxy32, lam)
                    if Wl is None: errs.append(float("inf")); continue
                    b = my32 - mx32 @ Wl
                    errs.append(((Xh32 @ Wl + b - Yh32) ** 2).sum().item() / den)
                del Cm32, Cxy32
                CHOSEN[(kind, l)] = LAMS[int(np.argmin(errs))]; HOLD_ERR[(kind, l)] = errs
                del Cm, Cxy, Xh32, Yh32
            # refit on all calibration sequences (train + held-out), shifted coordinates
            n_all = n_tr + Xh.shape[0]
            mxa = (mx + Xh.sum(0)) / n_all; mya = (my + Yh.sum(0)) / n_all
            Cm = (Sxx + Xh.T @ Xh) / n_all - torch.outer(mxa, mxa)
            Cxy = (Sxy + Xh.T @ Yh) / n_all - torch.outer(mxa, mya)
            shx = torch.cat([shA[j] for j in S]).double(); shy = shB[l].double()
            lams = {"nbr3": [RIDGE], "top": sorted({RIDGE, CHOSEN[(kind, l)]})}[mname]
            for lam in lams:
                Wl = ridge(Cm, Cxy, lam)
                b = (mya + shy) - (mxa + shx) @ Wl            # back to raw coordinates: y = x W + b
                tag = mname if mname == "nbr3" else ("top fixed" if lam == RIDGE else "top tuned")
                W[(tag, kind, l)] = (Wl.to(torch.float16 if HDA * len(S) * HDB > 4e6 else torch.float32).cpu(), b.float())
                if mname == "top" and lam == RIDGE and CHOSEN[(kind, l)] == RIDGE:
                    W[("top tuned", kind, l)] = W[(tag, kind, l)]
            del Sxx, Sxy, Xh, Yh, Cm, Cxy
    del XX, XY, HA, HB; torch.cuda.empty_cache(); trim()
    log("fitted", kind, "chosen ridge per target layer:", [CHOSEN[(kind, l)] for l in range(LB)])

_up = {}
for key in list(W):   # aliased entries (tuned ridge == fixed ridge) share one GPU copy
    Wc, b = W[key]
    if id(Wc) not in _up: _up[id(Wc)] = Wc.to(dev)
    W[key] = (_up[id(Wc)], b)
del _up
torch.cuda.empty_cache()
log("GPU memory before evaluation: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))
CFG = {"nbr3": "transfer 3-neighbour (refit)", "top fixed": f"transfer full-width top-{KSEL} ridge 1e-3",
       "top tuned": f"transfer full-width top-{KSEL} ridge tuned"}

def transfer(kvA, tag):
    dec = {}
    for kind in "kv":
        for l in range(LB):
            Wl, b = W[(tag, kind, l)]
            X = torch.cat([kvA[(kind, j)][SINK:] for j in MAPS["nbr3" if tag == "nbr3" else "top"][l]], 1)
            dec[(kind, l)] = (X.to(Wl.dtype) @ Wl).float() + b
    return dec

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
                        lams=LAMS, chosen={f"{k}|{l}": v for (k, l), v in CHOSEN.items()},
                        hold_err={f"{k}|{l}": v for (k, l), v in HOLD_ERR.items()},
                        ncal=NCAL, nhold=NHOLD, neval=NEVAL, ntask=NTASK,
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
    sc(TB, [cache_kv(ex[TB], l) for l in range(LB)], "exact")
    sc(TB, None, "no prefix")
    for tag, cfg in CFG.items():
        sc(TB, transfer(kvd[SRC], tag), cfg)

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
        print(task, f"{cfg:40s}", " | ".join(f"{m}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n")
                                             for m, r in models.items()))
log("DONE")
