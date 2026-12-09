"""KV-cache page compression at equal bytes: page SVD vs shared-basis SVD vs quantization.

Model: Qwen2.5-0.5B (24 layers, 2 KV heads, head_dim 64). Pages of 64 tokens.
The first ROOT tokens (4 pages) stay exact for every method: they act as the
shared prefix ("ancestor") whose basis the shared-basis method reuses.

Within a forward pass, each query attends to the exact K/V of its own page and
to the compressed K/V of every earlier page (as in decoding with a page cache).
"""
import json, math, os, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
from datasets import load_dataset

SMOKE = os.environ.get("KV_SMOKE") == "1"
MODEL = os.environ.get("KV_MODEL", "Qwen/Qwen2.5-0.5B")
EXP = os.environ.get("KV_EXP", "main")      # main | hybrid
OUT = os.environ.get("KV_OUT", "kv_results.json")
P = 64                      # page size (tokens)
ROOT = 256                  # exact shared prefix (4 pages)
SEQ = 1024 if SMOKE else 2048
NSEQ = 1 if SMOKE else 8
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False

# ---------------------------------------------------------------- compressors
# All operate on X of shape (H, N, P, d) float32 (heads, pages, tokens, dims).
def f16(x):
    return x.half().float()

def quant(X, bits, axis, g=64):
    """Asymmetric min/max quantization, fp16 scale+zero per group of g.
    axis=-2: groups run along tokens within one channel (KIVI keys).
    axis=-1: groups run along channels within one token (KIVI values)."""
    if axis == -2:
        return quant(X.transpose(-1, -2), bits, -1, g).transpose(-1, -2)
    sh = X.shape
    X = X.reshape(*sh[:-1], sh[-1] // g, g); axis = -1
    lo = X.amin(axis, keepdim=True); hi = X.amax(axis, keepdim=True)
    q = 2 ** bits - 1
    scale = f16((hi - lo).clamp_min(1e-8) / q); zero = f16(lo)
    return (torch.round((X - zero) / scale).clamp(0, q) * scale + zero).reshape(sh)

def sym8(A, dim):
    s = f16(A.abs().amax(dim, keepdim=True).clamp_min(1e-8) / 127)
    return torch.round(A / s).clamp(-127, 127) * s

def page_svd(X, r, int8=False):
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    A = U[..., :r] * S[..., None, :r]; B = Vh[..., :r, :]
    if int8:
        A, B = sym8(A, -2), sym8(B, -1)       # per-column / per-row scales
    else:
        A, B = f16(A), f16(B)
    return A @ B

def shared_svd(X, basis, rs, k):
    """basis: (H, d, d) rows = root right-singular vectors. Per page: fp16
    coefficients on the top-rs root directions + k new page-own directions."""
    B = f16(basis[:, None, :rs, :])           # (H,1,rs,d)
    C = f16(X @ B.transpose(-1, -2))
    Y = C @ B
    if k > 0:
        Y = Y + page_svd(X - Y, k)
    return Y

# Bytes per page per head per tensor (P tokens, head size d), all fp16 metadata:
#   quant b bits, group g:  P*d*b/8 + 4*P*d/g
#   page SVD fp16 rank r:   2r(P+d);   int8 factors: r(P+d) + 4r
#   shared basis:           2*P*rs + 2k(P+d)   (root basis stored once, excluded)
def qbytes(b, d, g=64): return P * d * b // 8 + 4 * P * d // g
def lr8(r, d): return r * (P + d) + 4 * r

def methods(d):
    out = [("exact", None)]
    if EXP == "main":
        for b in (2, 3, 4):
            by = qbytes(b, d)
            out.append((f"quant{b}b@{by}", dict(kind="quant", bits=b, bytes=by)))
            r = by // (2 * (P + d))
            out.append((f"pagesvd_post@{by}", dict(kind="svd", r=r, pre=False, bytes=by)))
            out.append((f"pagesvd@{by}", dict(kind="svd", r=r, pre=True, bytes=by)))
            out.append((f"pagesvd_int8@{by}", dict(kind="svd8", r=by // lr8(1, d), pre=True, bytes=by)))
            for k in (0, 2, 4):
                rs = (by - 2 * k * (P + d)) // (2 * P)
                out.append((f"shared_k{k}@{by}", dict(kind="shared", rs=rs, k=k, pre=True, bytes=by)))
    else:   # low-rank on top of 2-bit quantization, vs spending the bytes on quantization
        for b, g in ((2, 64), (2, 32), (2, 16), (3, 64), (3, 32), (4, 64)):
            by = qbytes(b, d, g)
            out.append((f"quant{b}b_g{g}@{by}", dict(kind="quant", bits=b, g=g, bytes=by)))
        for r in (1, 2, 4, 8):
            by = qbytes(2, d) + lr8(r, d)
            out.append((f"q2+lr{r}@{by}", dict(kind="q_lr", bits=2, r=r, bytes=by)))
            out.append((f"lr{r}+q2@{by}", dict(kind="lr_q", bits=2, r=r, bytes=by)))
    return out

# ---------------------------------------------------------------- statistics
def energy_top(s2, r):
    return s2[..., :r].sum(-1) / s2.sum(-1)

def page_stats(X, root_basis):
    """X: (H, N, P, d) all pages incl. root pages. Returns dict of tensors."""
    out = {}
    _, S, Vh = torch.linalg.svd(X, full_matrices=False)
    s2 = S ** 2
    tot = s2.sum(-1)
    for r in ((8, 16, 32) if X.shape[-1] >= 128 else (8, 16)):
        own_err = tot - s2[..., :r].sum(-1)                         # (H,N)
        out[f"own_energy_r{r}"] = energy_top(s2, r)
        for name, Bas in (("parent", Vh[:, :-1, :r, :]),          # page j-1 basis
                          ("root", root_basis[:, None, :r, :].expand(-1, X.shape[1] - 1, -1, -1))):
            Xc = X[:, 1:]
            proj = Xc @ Bas.transpose(-1, -2) @ Bas
            capt = (proj ** 2).sum((-1, -2)) / tot[:, 1:]
            out[f"{name}_energy_r{r}"] = capt
            # subspace overlap (mean cos^2 of principal angles) with own top-r
            ov = (Vh[:, 1:, :r, :] @ Bas.transpose(-1, -2)).pow(2).sum((-1, -2)) / r
            out[f"{name}_overlap_r{r}"] = ov
            # new directions k needed on top of Bas to match own rank-r error
            R = Xc - proj
            sr = torch.linalg.svdvals(R) ** 2
            err_k = (R ** 2).sum((-1, -2))[..., None] - torch.cat(
                [torch.zeros_like(sr[..., :1]), sr.cumsum(-1)], -1)   # err with k=0..d
            ok = err_k <= own_err[:, 1:, None] * (1 + 1e-4)
            out[f"{name}_newdirs_r{r}"] = ok.float().argmax(-1).float()
    first = ROOT // P - 1          # root metrics only on pages after the root
    for kk in list(out):
        if kk.startswith("root_"):
            out[kk] = out[kk][:, first:]
    return out

# ---------------------------------------------------------------- attention hook
CFG = {"method": None, "stats": None, "recon": None, "cos_sin": None}

def to_pages(X):            # (H,T,d) -> (H,N,P,d) for the compressed region
    H, T, d = X.shape
    return X[:, ROOT:].reshape(H, (T - ROOT) // P, P, d)

def from_pages(X, Xp):
    Y = X.clone(); H, T, d = X.shape
    Y[:, ROOT:] = Xp.reshape(H, T - ROOT, d)
    return Y

def compress(X, m, is_key):
    Xp = to_pages(X)
    kind = m["kind"]
    ax = -2 if is_key else -1
    if kind == "quant":
        Yp = quant(Xp, m["bits"], ax, m.get("g", 64))
    elif kind == "q_lr":       # quantize, then int8 low-rank fix of the residual (GEAR-like)
        Q = quant(Xp, m["bits"], ax)
        Yp = Q + page_svd(Xp - Q, m["r"], int8=True)
    elif kind == "lr_q":       # int8 low-rank first, then quantize the residual
        L = page_svd(Xp, m["r"], int8=True)
        Yp = L + quant(Xp - L, m["bits"], ax)
    elif kind == "svd":
        Yp = page_svd(Xp, m["r"])
    elif kind == "svd8":
        Yp = page_svd(Xp, m["r"], int8=True)
    elif kind == "shared":
        basis = torch.linalg.svd(X[:, :ROOT], full_matrices=False).Vh   # (H,d,d)
        Yp = shared_svd(Xp, basis, m["rs"], m["k"])
    return from_pages(X, Yp)

def kv_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    B, Hq, T, d = query.shape
    assert B == 1
    li = module.layer_idx
    m = CFG["method"]
    k_post, v = key[0].float(), value[0].float()                    # (Hkv,T,d)
    kpre = module._kpre[0].float().view(T, -1, d).transpose(0, 1)  # (Hkv,T,d)
    cos, sin = CFG["cos_sin"]
    if CFG.get("check_rope"):
        kr, _ = apply_rotary_pos_emb(kpre[None], kpre[None], cos, sin)
        err = (kr[0] - k_post).abs().max().item()
        assert err < 1e-3 * k_post.abs().max().item(), f"RoPE mismatch {err}"
    if CFG["stats"] is not None:
        rb_kpre = torch.linalg.svd(kpre[:, :ROOT], full_matrices=False).Vh
        rb_kpost = torch.linalg.svd(k_post[:, :ROOT], full_matrices=False).Vh
        rb_v = torch.linalg.svd(v[:, :ROOT], full_matrices=False).Vh
        allp = lambda X: X.reshape(X.shape[0], T // P, P, d)
        for name, X, rb in (("k_pre", kpre, rb_kpre), ("k_post", k_post, rb_kpost), ("v", v, rb_v)):
            CFG["stats"].setdefault((li, name), []).append(
                {kk: vv.cpu() for kk, vv in page_stats(allp(X), rb).items()})
    if m is None:
        kc, vc = k_post, v
    else:
        if m.get("pre", False) and m["kind"] != "quant":
            kc_pre = compress(kpre, m, True)
            kc, _ = apply_rotary_pos_emb(kc_pre[None], kc_pre[None], cos, sin)
            kc = kc[0]
        else:
            kc = compress(k_post, m, True)
        vc = compress(v, m, False)
        rec = CFG["recon"]
        sl = slice(ROOT, T)
        rec["k"].append(((kc[:, sl] - k_post[:, sl]).pow(2).sum() / k_post[:, sl].pow(2).sum()).item())
        rec["v"].append(((vc[:, sl] - v[:, sl]).pow(2).sum() / v[:, sl].pow(2).sum()).item())
    n_rep = Hq // k_post.shape[0]
    K, V = repeat_kv(k_post[None], n_rep)[0], repeat_kv(v[None], n_rep)[0]
    Kc, Vc = repeat_kv(kc[None], n_rep)[0], repeat_kv(vc[None], n_rep)[0]
    q = query[0].float()
    pos = torch.arange(T, device=q.device)
    page = torch.where(pos < ROOT, -1, (pos - ROOT) // P)
    same = (page[:, None] == page[None, :]) | (pos[None, :] < ROOT)   # exact keys
    causal = pos[None, :] <= pos[:, None]
    se = (q @ K.transpose(-1, -2)) * scaling
    sc = (q @ Kc.transpose(-1, -2)) * scaling
    s = torch.where(same, se, sc).masked_fill(~causal, float("-inf"))
    p = torch.softmax(s, -1)
    out = (p * same) @ V + (p * ~same) @ Vc
    return out.transpose(0, 1)[None].to(query.dtype).contiguous(), None

AttentionInterface.register("kvc", kv_attention)

# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32,
                                                 attn_implementation="kvc").to(dev).eval()
    cfg = model.config
    print(f"layers={cfg.num_hidden_layers} kv_heads={cfg.num_key_value_heads} "
          f"head_dim={cfg.hidden_size // cfg.num_attention_heads}", flush=True)
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.k_proj.register_forward_hook(lambda mod, i, o, a=attn: setattr(a, "_kpre", o))
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    seqs = [ids[i * SEQ:(i + 1) * SEQ] for i in range(NSEQ)]
    pos_ids = torch.arange(SEQ, device=dev)[None]
    CFG["cos_sin"] = model.model.rotary_emb(torch.zeros(1, device=dev), pos_ids)

    results = {}
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    for i, (name, m) in enumerate(methods(d)):
        if SMOKE and i > 4:
            continue
        CFG["method"] = m
        CFG["recon"] = {"k": [], "v": []}
        CFG["stats"] = {} if (name == "exact" and EXP == "main") else None
        CFG["check_rope"] = name == "exact"
        nll, ntok = 0.0, 0
        with torch.no_grad():
            for s in seqs:
                x = s[None].to(dev)
                logits = model(x).logits[0, :-1].float()
                tgt = x[0, 1:]
                l = F.cross_entropy(logits, tgt, reduction="none")
                nll += l[ROOT - 1:].sum().item(); ntok += l[ROOT - 1:].numel()
        r = {"ppl": math.exp(nll / ntok), "bytes": m["bytes"] if m else 2 * P * d}
        if m:
            r["k_relerr"] = sum(CFG["recon"]["k"]) / len(CFG["recon"]["k"])
            r["v_relerr"] = sum(CFG["recon"]["v"]) / len(CFG["recon"]["v"])
            r.update({kk: vv for kk, vv in m.items() if kk not in ("kind",)})
        results[name] = r
        print(f"{name:24s} " + " ".join(f"{kk}={vv:.4g}" if isinstance(vv, float) else f"{kk}={vv}"
                                         for kk, vv in r.items()), flush=True)
        if name == "exact" and EXP == "main":
            stats = {}
            for (li, t), lst in CFG["stats"].items():
                keys = lst[0].keys()
                stats.setdefault(t, {})[li] = {
                    kk: {"mean": torch.cat([e[kk].flatten() for e in lst]).mean().item(),
                         "median": torch.cat([e[kk].flatten() for e in lst]).median().item()}
                    for kk in keys}
            results["_stats"] = stats
            CFG["stats"] = None
    results["_meta"] = dict(model=MODEL, exp=EXP, head_dim=d, page=P, root=ROOT, seq=SEQ, nseq=NSEQ,
                            torch=torch.__version__, seconds=time.time() - t0)
    with open(OUT, "w") as f:
        json.dump(results, f)
    print("DONE", time.time() - t0, flush=True)

main()
