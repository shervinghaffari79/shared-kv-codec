"""Candidate 1: one compressed prefix cache readable by two models of a family.

Source A (Qwen3-0.6B) prefills the prefix once. Per layer and per K/V we store
r coefficients per token, Z = (X - mu) E, where X concatenates A's layers
l-1, l, l+1 (pre-RoPE keys after k_norm, or values). Each model decodes its own
layer-l cache with a least-squares linear decoder, Y_m = Z D_m + mu_m, and
re-applies its own RoPE. The first SINK tokens are prefilled exactly by each
model (causal, so this is cheap and exact).

The encoder E is a closed-form reduced-rank regression of the weighted target
[A_l / sA, sqrt(w) B_l / sB] on X:
    w = 0    -> E = PCA of A's own cache   (A codec + best linear map to B)
    w > 0    -> basis shared between A and B (candidate 1)
    w = inf  -> basis fitted for B only
References: exact caches, uncompressed ridge transfer A->B (Heo et al. style,
3 source layers), B's own PCA at rank r (oracle: needs B's prefill), and B
with no prefix at all.
"""
import json, math, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from datasets import load_dataset

SMOKE = os.environ.get("KV_SMOKE") == "1"
OUT = os.environ.get("KV_OUT", "/content/shared_codec.json")
SRC = os.environ.get("KV_SRC", "Qwen/Qwen3-0.6B")
TGT = os.environ.get("KV_TGT", "Qwen/Qwen3-1.7B")
P, C, SINK = 1024, 256, 4               # prefix length, continuation, exact sink tokens
NCAL = 4 if SMOKE else 48               # calibration sequences (train split)
NEVAL = 2 if SMOKE else 24              # evaluation sequences (test split)
RANKS = [32, 64, 128, 256]
WS = [0.0, 1.0] if SMOKE else [0.0, 0.25, 1.0, float("inf")]
RMAX = max(RANKS)
RIDGE = 1e-3
# Fixed-step quantizers, Max (1960) optimal uniform quantizer for a unit Gaussian:
# step size and MSE per bit width. Steps are set from calibration std per coefficient,
# so a stored token costs exactly sum(bits) and carries no scale metadata.
QSTEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
QMSE = [1.0, 0.3634, 0.1188, 0.03744, 0.01154, 0.003490, 0.001035, 0.000300, 0.0000870]
BUDGETS = [512, 1024] if SMOKE else [256, 512, 1024, 2048]   # bits per token per layer per tensor
UNIFORM = {256: [(256, 1), (128, 2), (64, 4), (32, 8)], 512: [(256, 2), (128, 4), (64, 8), (32, 16)],
           1024: [(256, 4), (128, 8), (64, 16)], 2048: [(256, 8), (128, 16)]}
if SMOKE:
    UNIFORM = {512: [(128, 4)], 1024: [(64, 16)]}

def allocate(var_w, budget):
    """Greedy reverse water-filling: integer bits 0..8 per coefficient, sum = budget.
    var_w: weighted variance per coefficient (numpy). Gains decrease with b, so taking the
    largest `budget` marginal gains is optimal for this separable model."""
    import numpy as np
    d = np.array(QMSE)
    gains = var_w[:, None] * (d[:-1] - d[1:])[None, :]          # (n, 8)
    flat = gains.ravel()
    k = min(budget, flat.size)
    top = np.argpartition(-flat, k - 1)[:k]
    bits = np.zeros(var_w.shape[0], dtype=np.int64)
    np.add.at(bits, top // 8, 1)
    return bits

def quantize(Z, sigma, bits):
    """Z: (T, n) coefficients; sigma, bits: (n,) tensors. b=0 -> 0, b=16 -> fp16."""
    out = torch.zeros_like(Z)
    for b in bits.unique().tolist():
        m = bits == b
        if b == 0:
            continue
        if b >= 16:
            out[:, m] = Z[:, m].half().float(); continue
        step = QSTEP[b] * sigma[m]
        lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
        idx = torch.clamp(torch.floor(Z[:, m] / step), lo, hi)
        out[:, m] = (idx + 0.5) * step
    return out
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
t0 = time.time()

def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

tok = AutoTokenizer.from_pretrained(SRC)
models = {n: AutoModelForCausalLM.from_pretrained(n, torch_dtype=torch.float32).to(dev).eval()
          for n in (SRC, TGT)}
for n, m in models.items():
    c = m.config
    log(n, dict(layers=c.num_hidden_layers, hidden=c.hidden_size, kv_heads=c.num_key_value_heads,
               head_dim=getattr(c, "head_dim", None), rope_theta=getattr(c, "rope_theta", None)))
A, B = models[SRC], models[TGT]
L = A.config.num_hidden_layers
assert L == B.config.num_hidden_layers
HD = A.config.num_key_value_heads * A.config.head_dim
assert HD == B.config.num_key_value_heads * B.config.head_dim
NH, DH = B.config.num_key_value_heads, B.config.head_dim

# ---------------------------------------------------------------- capture pre-RoPE K and V
CAP = {}
def add_hooks(model, tag):
    for i, layer in enumerate(model.model.layers):
        at = layer.self_attn
        at.k_norm.register_forward_hook(
            lambda mod, inp, out, i=i: CAP.__setitem__((tag, "k", i), out[0].reshape(out.shape[1], -1)) if CAP.get("on") else None)
        at.v_proj.register_forward_hook(
            lambda mod, inp, out, i=i: CAP.__setitem__((tag, "v", i), out[0]) if CAP.get("on") else None)
add_hooks(A, "A"); add_hooks(B, "B")

@torch.no_grad()
def prefill(model, tag, ids):
    CAP.clear(); CAP["on"] = True
    out = model(ids[None].to(dev), use_cache=True)
    CAP["on"] = False
    kv = {(kind, i): CAP[(tag, kind, i)].float() for kind in "kv" for i in range(L)}
    return kv, out.past_key_values

def cache_kv(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]

def src_layers(l):
    if l == 0: return [0, 1, 2], 0
    if l == L - 1: return [L - 3, L - 2, L - 1], 2
    return [l - 1, l, l + 1], 1

def Xmat(kvA, kind, l, sl=slice(SINK, None)):
    ls, _ = src_layers(l)
    return torch.cat([kvA[(kind, j)][sl] for j in ls], dim=1)

text_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
text_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids_train = tok(text_train, return_tensors="pt").input_ids[0]
ids_test = tok(text_test, return_tensors="pt").input_ids[0]

# ---------------------------------------------------------------- calibration statistics
DX = 3 * HD
stats = {(kind, l): dict(n=0, sX=torch.zeros(DX, dtype=torch.float64), sB=torch.zeros(HD, dtype=torch.float64),
                         XX=torch.zeros(DX, DX, dtype=torch.float64), XB=torch.zeros(DX, HD, dtype=torch.float64),
                         BB=torch.zeros(HD, HD, dtype=torch.float64))
         for kind in "kv" for l in range(L)}
shift = {}
for s in range(NCAL):
    ids = ids_train[s * P:(s + 1) * P]
    kvA, _ = prefill(A, "A", ids)
    kvB, _ = prefill(B, "B", ids)
    for kind in "kv":
        for l in range(L):
            X = Xmat(kvA, kind, l); Y = kvB[(kind, l)][SINK:]
            if (kind, l) not in shift:          # shift by a first-batch mean to limit cancellation
                shift[(kind, l)] = (X.mean(0), Y.mean(0))
            X = X - shift[(kind, l)][0]; Y = Y - shift[(kind, l)][1]
            st = stats[(kind, l)]
            st["n"] += X.shape[0]
            st["sX"] += X.sum(0).double().cpu(); st["sB"] += Y.sum(0).double().cpu()
            st["XX"] += (X.T @ X).double().cpu(); st["XB"] += (X.T @ Y).double().cpu()
            st["BB"] += (Y.T @ Y).double().cpu()
    del kvA, kvB
    if s % 8 == 0: log("calib seq", s)

# ---------------------------------------------------------------- closed-form codecs
codec = {}
fitinfo = {}
for kind in "kv":
    for l in range(L):
        st = stats.pop((kind, l))
        n = st["n"]; muX = st["sX"] / n; muB = st["sB"] / n
        Cxx = (st["XX"] / n - torch.outer(muX, muX)).to(dev)
        CxB = (st["XB"] / n - torch.outer(muX, muB)).to(dev)
        Cbb = (st["BB"] / n - torch.outer(muB, muB)).to(dev)
        _, ia = src_layers(l)
        idxA = slice(ia * HD, (ia + 1) * HD)
        CxA = Cxx[:, idxA]
        sA = Cxx[idxA, idxA].trace().sqrt(); sB = Cbb.trace().sqrt()
        lam = RIDGE * Cxx.trace() / DX
        Lc = torch.linalg.cholesky(Cxx + lam * torch.eye(DX, device=dev, dtype=Cxx.dtype))
        solve = lambda M: torch.cholesky_solve(M, Lc)
        Wfull = solve(CxB)                                   # uncompressed ridge transfer
        r2_full = 1 - ((Cbb - CxB.T @ Wfull).trace() / Cbb.trace()).item()
        ent = dict(muX=(muX.to(dev) + shift[(kind, l)][0].double()).float(),
                   muB=(muB.to(dev) + shift[(kind, l)][1].double()).float(),
                   Wfull=Wfull.float().cpu(), codecs={})
        ent["muA"] = ent["muX"][idxA]
        eB, VB = torch.linalg.eigh(Cbb.float())
        ent["VB"] = VB[:, -RMAX:].flip(1).contiguous()       # B's own PCA (oracle)
        eBt = eB[-RMAX:].flip(0).clamp_min(0)
        ent["sigB"] = eBt.sqrt()
        ent["allocB"] = {bud: torch.tensor(allocate(eBt.double().cpu().numpy(), bud), device=dev) for bud in BUDGETS}
        for w in WS:
            if w == 0:
                eA, VA = torch.linalg.eigh(Cxx[idxA, idxA].float())
                E = torch.zeros(DX, RMAX, device=dev, dtype=torch.float64)
                E[idxA] = VA[:, -RMAX:].flip(1).double()
            else:
                CxY = CxB / sB if math.isinf(w) else torch.cat([CxA / sA, math.sqrt(w) * CxB / sB], 1)
                W = solve(CxY)
                covY = W.T @ Cxx @ W
                covY = 0.5 * (covY + covY.T)
                ev, V = torch.linalg.eigh(covY.float())
                E = W @ V[:, -RMAX:].flip(1).double()
            Cz = E.T @ Cxx @ E
            GA = E.T @ CxA; GB = E.T @ CxB
            dec = {}
            for r in RANKS:
                Czr = Cz[:r, :r] + 1e-9 * Cz[:r, :r].trace() / r * torch.eye(r, device=dev, dtype=Cz.dtype)
                DA = torch.linalg.solve(Czr, GA[:r]); DB = torch.linalg.solve(Czr, GB[:r])
                # calibration-set fraction of variance explained for A_l and B_l
                r2A = (GA[:r] * DA).sum() / Cxx[idxA, idxA].trace()
                r2B = (GB[:r] * DB).sum() / Cbb.trace()
                dec[r] = (DA.float(), DB.float())
                fitinfo[(kind, l, w, r)] = (r2A.item(), r2B.item())
            sig = Cz.diagonal().clamp_min(0).sqrt()
            DA256, DB256 = dec[RMAX]
            wa = (DA256.double() ** 2).sum(1) / sA ** 2
            wb = (DB256.double() ** 2).sum(1) / sB ** 2
            ow = wa if w == 0 else (wb if math.isinf(w) else wa + w * wb)
            varw = (sig ** 2 * ow).cpu().numpy()
            alloc = {bud: torch.tensor(allocate(varw, bud), device=dev) for bud in BUDGETS}
            ent["codecs"][w] = (E.float().cpu(), dec, sig.float(), alloc)
        fitinfo[(kind, l, "full")] = r2_full
        codec[(kind, l)] = ent
        del st
    log("fitted", kind)
del stats, Cxx, CxB, Cbb, CxA, Lc, Wfull, E, Cz, GA, GB
torch.cuda.empty_cache()
log("GPU memory after fit: %.2f GB" % (torch.cuda.memory_allocated() / 1e9))

# ---------------------------------------------------------------- evaluation
def rope(model, Kpre, pos0):
    T = Kpre.shape[0]
    k = Kpre.reshape(T, NH, DH).transpose(0, 1)[None]          # (1,H,T,d)
    pos = torch.arange(pos0, pos0 + T, device=dev)[None]
    cos, sin = model.model.rotary_emb(k, pos)
    _, kr = apply_rotary_pos_emb(k, k, cos, sin)
    return kr

def as_cache_v(V):
    T = V.shape[0]
    return V.reshape(T, NH, DH).transpose(0, 1)[None]

@torch.no_grad()
def cont_nll(model, layers, cont):
    """layers: list over l of (key_postRoPE (1,H,P,d), value (1,H,P,d)) or None for no prefix."""
    if layers is None:
        out = model(cont[None].to(dev))
    else:
        cache = DynamicCache()
        for l, (k, v) in enumerate(layers):
            cache.update(k.contiguous(), v.contiguous(), l)
        pos = torch.arange(P, P + len(cont), device=dev)[None]
        out = model(cont[None].to(dev), past_key_values=cache, position_ids=pos)
    lg = out.logits[0, :-1].float()
    return F.cross_entropy(lg, cont[1:].to(dev), reduction="sum").item(), len(cont) - 1

def build(model, exact_cache, decoded):
    """decoded[(kind,l)] = pre-RoPE K or V for positions SINK..P-1; sinks taken from exact cache."""
    layers = []
    for l in range(L):
        k_ex, v_ex = cache_kv(exact_cache, l)
        k = torch.cat([k_ex[:, :, :SINK], rope(model, decoded[("k", l)], SINK)], 2)
        v = torch.cat([v_ex[:, :, :SINK], as_cache_v(decoded[("v", l)])], 2)
        layers.append((k, v))
    return layers

res = {}
def add(name, nll, n, extra=None):
    d = res.setdefault(name, dict(nll=0.0, n=0, err={}))
    d["nll"] += nll; d["n"] += n
    for kk, vv in (extra or {}).items():
        d["err"].setdefault(kk, []).append(vv)

def relerr(Yhat, Y):
    return ((Yhat - Y).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum()).item()

for s in range(NEVAL):
    ids = ids_test[s * (P + C):(s + 1) * (P + C)]
    pre, cont = ids[:P], ids[P:]
    kvA, cacheA = prefill(A, "A", pre)
    kvB, cacheB = prefill(B, "B", pre)
    exA = [cache_kv(cacheA, l) for l in range(L)]
    exB = [cache_kv(cacheB, l) for l in range(L)]
    add("A exact", *cont_nll(A, exA, cont))
    add("B exact", *cont_nll(B, exB, cont))
    add("B no prefix", *cont_nll(B, None, cont))
    if s == 0:   # sanity: rebuilding B's cache from its own pre-RoPE K/V must be exact
        own = {(kind, l): kvB[(kind, l)][SINK:] for kind in "kv" for l in range(L)}
        lay = build(B, cacheB, own)
        dk = max((lay[l][0] - exB[l][0]).abs().max().item() for l in range(L))
        log("sanity: max |rebuilt - exact| key =", dk)
        assert dk < 1e-3, dk
    Zs, dec = {}, {}; errs = {"k": [], "v": []}
    for kind in "kv":
        for l in range(L):
            e = codec[(kind, l)]
            Xc = Xmat(kvA, kind, l) - e["muX"]
            for w in WS:
                Zs[(kind, l, w)] = Xc @ e["codecs"][w][0].to(dev, non_blocking=True)
            dec[(kind, l)] = Xc @ e["Wfull"].to(dev, non_blocking=True) + e["muB"]
            errs[kind].append(relerr(dec[(kind, l)], kvB[(kind, l)][SINK:]))
            del Xc
    add("B transfer, uncompressed", *cont_nll(B, build(B, cacheB, dec), cont),
        {"B_k": sum(errs["k"]) / L, "B_v": sum(errs["v"]) / L})
    for bud in BUDGETS:
        # oracle: B's own PCA with water-filling at the same budget (requires B's prefill)
        dec = {}; errs = {"k": [], "v": []}
        for kind in "kv":
            for l in range(L):
                e = codec[(kind, l)]; Y = kvB[(kind, l)][SINK:]
                Zb = quantize((Y - e["muB"]) @ e["VB"], e["sigB"], e["allocB"][bud])
                dec[(kind, l)] = Zb @ e["VB"].T + e["muB"]
                errs[kind].append(relerr(dec[(kind, l)], Y))
        add(f"oracle B-own PCA bits={bud} wf", *cont_nll(B, build(B, cacheB, dec), cont),
            {"B_k": sum(errs["k"]) / L, "B_v": sum(errs["v"]) / L})
        cfgs = [("wf", None, None)] + [("u", r, b) for r, b in UNIFORM[bud]]
        for w in WS:
            wn = "inf" if math.isinf(w) else f"{w:g}"
            for mode, r, b in cfgs:
                decA, decB = {}, {}; errs = {"A_k": [], "A_v": [], "B_k": [], "B_v": []}
                for kind in "kv":
                    for l in range(L):
                        e = codec[(kind, l)]
                        _, dd, sig, alloc = e["codecs"][w]
                        if mode == "wf":
                            Zq = quantize(Zs[(kind, l, w)], sig, alloc[bud]); DA, DB = dd[RMAX]
                        else:
                            bits = torch.full((r,), b, device=dev, dtype=torch.long)
                            Zq = quantize(Zs[(kind, l, w)][:, :r], sig[:r], bits); DA, DB = dd[r]
                        decA[(kind, l)] = Zq @ DA + e["muA"]
                        decB[(kind, l)] = Zq @ DB + e["muB"]
                        errs["A_" + kind].append(relerr(decA[(kind, l)], kvA[(kind, l)][SINK:]))
                        errs["B_" + kind].append(relerr(decB[(kind, l)], kvB[(kind, l)][SINK:]))
                ex = {kk: sum(vv) / L for kk, vv in errs.items()}
                tag = "wf" if mode == "wf" else f"r{r}x{b}b"
                add(f"bits={bud} w={wn} {tag} | A", *cont_nll(A, build(A, cacheA, decA), cont), ex)
                add(f"bits={bud} w={wn} {tag} | B", *cont_nll(B, build(B, cacheB, decB), cont), ex)
    del kvA, kvB, Zs, dec, cacheA, cacheB, exA, exB
    torch.cuda.empty_cache()
    log("eval seq", s)

out = {}
for name, d in res.items():
    out[name] = dict(ppl=math.exp(d["nll"] / d["n"]), tokens=d["n"],
                     **{kk: sum(vv) / len(vv) for kk, vv in d["err"].items()})
out["_fit"] = {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}" if len(k) == 4 else f"{k[0]}|{k[1]}|full": v
               for k, v in fitinfo.items()}
out["_alloc_example"] = {f"{w}|{bud}": codec[("k", L // 2)]["codecs"][w][3][bud].tolist() for w in WS for bud in BUDGETS}
out["_meta"] = dict(budgets=BUDGETS, uniform={str(k): v for k, v in UNIFORM.items()}, src=SRC, tgt=TGT, P=P, C=C, sink=SINK, ncal=NCAL, neval=NEVAL, ranks=RANKS,
                    ws=[str(w) for w in WS], hd=HD, layers=L, seconds=time.time() - t0)
json.dump(out, open(OUT, "w"))
for name, d in out.items():
    if not name.startswith("_"):
        print(f"{name:34s} ppl={d['ppl']:.3f} " + " ".join(f"{k}={v:.3f}" for k, v in d.items() if k not in ("ppl", "tokens")))
log("DONE")
