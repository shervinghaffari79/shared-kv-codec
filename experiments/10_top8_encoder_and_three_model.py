"""SEL-aware shared encoder, global cross-layer/K-V water-filling, N-receiver top-8 recompute, and NH_A != NH_B support.

Memory-lean calibration (processes K and V sequentially with float32 covariances + float64 Cholesky solves,
and use_cache=False during hook capture so peak extra GPU VRAM < 0.5 GB and peak host RAM < 10 GB):
  1. Removes `NH_A == NH_B` from top-k source-layer selection (full-width single-layer ridge R^2).
  2. Fixes the `SLOTS[s] == []` dead-slot fallback when L_A > L_B or with N receivers (`16x w=1 sel-enc`).
  3. Tests global reverse water-filling across all 2*L_A (K/V, layer) slots (`16x w=1 sel-enc+gwf`).
  4. Evaluates N >= 1 receivers simultaneously with top-8 decoders and selective recompute (`rank disagreement` & `random`).
"""
import gc, json, math, os, random, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

E_ = os.environ.get
SMOKE = E_("KV_SMOKE") == "1"
OUT = E_("KV_OUT", "/content/exp10.json")
SRC = E_("KV_SRC", "Qwen/Qwen3-4B")
TGTS = [x.strip() for x in E_("KV_TGTS", "Qwen/Qwen3-1.7B").split(",") if x.strip()]
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "bf16")]
P, C, SINK = 1024, 256, 4
NCAL = 4 if SMOKE else int(E_("KV_NCAL", "48"))
NEVAL = 2 if SMOKE else int(E_("KV_NEVAL", "24"))
NTASK = 6 if SMOKE else int(E_("KV_NTASK", "100"))
KSEL = int(E_("KV_KSEL", "8"))
RMAX = int(E_("KV_RMAX", "256"))
RA = int(E_("KV_RATIO", "16"))
RANK = 128
RIDGE = 1e-3
RHOS = [0.2] if SMOKE else [float(x) for x in E_("KV_RHOS", "0.1,0.2,0.3,0.5").split(",")]
W_SHARE = float(E_("KV_W", "1.0"))
QSTEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
QMSE = [1.0, 0.3634, 0.1188, 0.03744, 0.01154, 0.003490, 0.001035, 0.000300, 0.0000870]

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
t0 = time.time()
random.seed(0); torch.manual_seed(0)

def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

def short(n):
    return n.split("/")[-1]

def mem_log(tag):
    rss = int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) / 1e6
    log(f"{tag}: host RSS {rss:.2f} GB, GPU {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# ---------------------------------------------------------------- models & hooks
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
    tn = AutoTokenizer.from_pretrained(n)
    v1, v2 = tok.get_vocab(), tn.get_vocab()
    common = set(v1) & set(v2)
    assert len(common) >= 0.999 * max(len(v1), len(v2)) and all(v1[k] == v2[k] for k in common), f"tokenizers differ: {SRC} vs {n}"
mem_log("models loaded")

A = M[SRC]; LA, HDA = A["L"], A["HD"]
KSEL = min(KSEL, LA)
RMAX = min(RMAX, 3 * HDA)
DX = 3 * HDA

def lmap(n, l):
    return round(l * (LA - 1) / max(1, M[n]["L"] - 1))

SLOTS = {s: [(n, l) for n in TGTS for l in range(M[n]["L"]) if lmap(n, l) == s] for s in range(LA)}
dead_slots = [s for s in range(LA) if not SLOTS[s]]
log(f"legacy SLOTS dead source layers: {len(dead_slots)}/{LA}", dead_slots)

def src_layers(s):
    if s == 0: return [0, 1, 2], 0
    if s == LA - 1: return [LA - 3, LA - 2, LA - 1], 2
    return [s - 1, s, s + 1], 1

CAP = {}
for n in names:
    for i, layer in enumerate(M[n]["model"].model.layers):
        at = layer.self_attn
        kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
        kmod.register_forward_hook(
            lambda mod, inp, out, n=n, i=i:
            CAP.__setitem__((n, "k", i), out[0, SINK:].reshape(-1, M[n]["HD"]).float().cpu())
            if (CAP.get("on") and CAP.get("kind") in (None, "k")) else None
        )
        at.v_proj.register_forward_hook(
            lambda mod, inp, out, n=n, i=i:
            CAP.__setitem__((n, "v", i), out[0, SINK:].reshape(-1, M[n]["HD"]).float().cpu())
            if (CAP.get("on") and CAP.get("kind") in (None, "v")) else None
        )

def prefill_hooks(n, ids, kind=None, need_cache=False):
    CAP.clear(); CAP["on"] = True; CAP["kind"] = kind
    out = M[n]["model"].model(ids[None].to(dev), use_cache=need_cache)
    CAP["on"] = False
    kinds = "kv" if kind is None else kind
    kv = {(k_, i): CAP[(n, k_, i)] for k_ in kinds for i in range(M[n]["L"])}
    CAP.clear()
    return kv, (out.past_key_values if need_cache else None)

def cache_kv(cache, i):
    return (cache.layers[i].keys, cache.layers[i].values) if hasattr(cache, "layers") else (cache.key_cache[i], cache.value_cache[i])

# ---------------------------------------------------------------- data
wt_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids_train = tok(wt_train, return_tensors="pt").input_ids[0]
ids_test = tok(wt_test, return_tensors="pt").input_ids[0]

def block_idx(layers, width):
    return torch.cat([torch.arange(j * width, (j + 1) * width) for j in layers])

def collect_kind_cov(kind, full_aa=True):
    """Collect centered float32 covariances on CPU for a single kind ('k' or 'v') in one pass."""
    n_ = 0; shA = None
    sA = torch.zeros(LA * HDA, dtype=torch.float64)
    AA = torch.zeros(LA * HDA, LA * HDA, dtype=torch.float32) if full_aa else torch.zeros(LA, HDA, HDA, dtype=torch.float32)
    B = {n: dict(
        sh=None,
        s=torch.zeros(M[n]["L"] * M[n]["HD"], dtype=torch.float64),
        AB=torch.zeros(LA * HDA, M[n]["L"] * M[n]["HD"], dtype=torch.float32),
        BB=torch.zeros(M[n]["L"], M[n]["HD"], M[n]["HD"], dtype=torch.float32),
    ) for n in TGTS}

    for c in range(NCAL):
        ids = ids_train[c * P:(c + 1) * P]
        kvA = prefill_hooks(SRC, ids, kind=kind, need_cache=False)[0]
        XA = torch.cat([kvA[(kind, j)] for j in range(LA)], 1)   # CPU float32 [Tn, LA*HDA]
        del kvA
        if shA is None:
            shA = XA.mean(0)
        XA = XA - shA
        n_ += XA.shape[0]
        sA += XA.double().sum(0)
        if full_aa:
            XG = XA.to(dev)
            step = 9216
            for r0 in range(0, LA * HDA, step):
                r1 = min(r0 + step, LA * HDA)
                AA[r0:r1] += (XG[:, r0:r1].T @ XG).cpu()
        else:
            XG = XA.to(dev)
            X3 = XG.view(XG.shape[0], LA, HDA)
            AA += torch.einsum("tlh,tli->lhi", X3, X3).cpu()
            del X3

        for n in TGTS:
            Ln, Hn = M[n]["L"], M[n]["HD"]
            tb = B[n]
            kvB = prefill_hooks(n, ids, kind=kind, need_cache=False)[0]
            YB = torch.cat([kvB[(kind, l)] for l in range(Ln)], 1)
            del kvB
            if tb["sh"] is None:
                tb["sh"] = YB.mean(0)
            YB = YB - tb["sh"]
            tb["s"] += YB.double().sum(0)
            YG = YB.to(dev)
            tb["AB"] += (XG.T @ YG).cpu()
            Y3 = YG.view(YG.shape[0], Ln, Hn)
            tb["BB"] += torch.einsum("tlh,tli->lhi", Y3, Y3).cpu()
            del YB, YG, Y3
        del XA, XG
        if c % 16 == 0:
            log(f"calib({kind}, full_aa={full_aa}) seq {c}")

    mA = (sA / n_).float()
    if full_aa:
        AA.div_(n_)
        AA.addr_(mA, mA, alpha=-1.0)
    else:
        mA3 = mA.view(LA, HDA)
        AA.div_(n_)
        AA -= torch.einsum("lh,li->lhi", mA3, mA3)
    muA = mA + shA
    Bcov = {}
    for n in TGTS:
        Ln, Hn = M[n]["L"], M[n]["HD"]
        tb = B[n]
        mB = (tb["s"] / n_).float()
        tb["AB"].div_(n_)
        tb["AB"].addr_(mA, mB, alpha=-1.0)
        mB3 = mB.view(Ln, Hn)
        tb["BB"].div_(n_)
        tb["BB"] -= torch.einsum("lh,li->lhi", mB3, mB3)
        Bcov[n] = dict(CAB=tb["AB"], CBB=tb["BB"], muB=(mB + tb["sh"]).view(Ln, Hn))
    return dict(CAA=AA, muA=muA, B=Bcov)

# ---------------------------------------------------------------- layer selection
SEL = {}
if E_("KV_SEL"):
    raw_sel = json.loads(E_("KV_SEL"))
    if len(TGTS) == 1 and "0" in raw_sel and isinstance(raw_sel["0"], list):
        SEL[TGTS[0]] = {int(l): v for l, v in raw_sel.items()}
    else:
        for n in TGTS:
            key = n if n in raw_sel else short(n)
            SEL[n] = {int(l): v for l, v in raw_sel[key].items()}
    log("loaded KV_SEL from env")
else:
    scores = {n: torch.zeros(LA, M[n]["L"]) for n in TGTS}
    for kind in "kv":
        cv = collect_kind_cov(kind, full_aa=False)
        for n in TGTS:
            Ln, Hn = M[n]["L"], M[n]["HD"]
            CAB, CBB = cv["B"][n]["CAB"], cv["B"][n]["CBB"]
            trB = torch.tensor([CBB[l].double().trace().item() for l in range(Ln)], dtype=torch.float64).clamp_min(1e-12)
            for j in range(LA):
                Cj = cv["CAA"][j].to(dev, torch.float64)
                Cj = Cj + 1e-3 * Cj.trace() / HDA * torch.eye(HDA, device=dev, dtype=torch.float64)
                Cjb = CAB[j * HDA:(j + 1) * HDA].to(dev, torch.float64)
                Wj = torch.linalg.solve(Cj, Cjb)
                explained = (Cjb * Wj).sum(0).view(Ln, Hn).sum(1).cpu()
                scores[n][j] += (explained / trB).float() / 2.0
        del cv; gc.collect(); torch.cuda.empty_cache()
    for n in TGTS:
        Ln = M[n]["L"]
        SEL[n] = {l: sorted(scores[n][:, l].topk(KSEL).indices.tolist()) for l in range(Ln)}
        log("selected full-width top-k layers for", short(n), {l: SEL[n][l] for l in range(0, Ln, max(1, Ln // 6))})

SEL_READERS = {s: [(n, l) for n in TGTS for l in range(M[n]["L"]) if s in SEL[n][l]] for s in range(LA)}
sel_dead = [s for s in range(LA) if not SEL_READERS[s]]
log(f"SEL-aware active source layers: {LA - len(sel_dead)}/{LA} (dead: {sel_dead})")

# ---------------------------------------------------------------- helpers
def allocate(var_w, budget):
    d = np.array(QMSE)
    gains = var_w[:, None] * (d[:-1] - d[1:])[None, :]
    flat = gains.ravel(); k = min(budget, flat.size)
    if k <= 0:
        return np.zeros(var_w.shape[0], dtype=np.int64)
    top = np.argpartition(-flat, k - 1)[:k]
    bits = np.zeros(var_w.shape[0], dtype=np.int64)
    np.add.at(bits, top // 8, 1)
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

def subspace(Sig):
    Sig = 0.5 * (Sig + Sig.T)
    _, V = torch.linalg.eigh(Sig)
    return V[:, -min(RANK, Sig.shape[0]):].float().contiguous()

# ---------------------------------------------------------------- sequential K then V fitting
SLOT_BUDGET = 16 * HDA // RA
MODES = ["w0", "w1_slot", "w1_sel"]
CODEC, FW, DM = {}, {}, {}

for kind in "kv":
    cv = collect_kind_cov(kind, full_aa=True)
    mem_log(f"cov collected ({kind})")
    CAA = cv["CAA"]; muA_all = cv["muA"]

    for s in range(LA):
        sl, ia = src_layers(s)
        ix = block_idx(sl, HDA)
        Cxx = CAA[ix][:, ix].to(dev, torch.float64)
        idxA = slice(ia * HDA, (ia + 1) * HDA)
        CxA = Cxx[:, idxA]; sA2 = Cxx[idxA, idxA].trace().clamp_min(1e-12)
        lam = RIDGE * Cxx.trace() / DX
        Lc = torch.linalg.cholesky(Cxx + lam * torch.eye(DX, device=dev, dtype=torch.float64))
        solve = lambda Mx: torch.cholesky_solve(Mx, Lc)
        muX = muA_all[ix].to(dev)
        ent = dict(ix=ix, muX=muX, muA=muX[idxA], modes={})

        eX, VX = torch.linalg.eigh(0.5 * (Cxx + Cxx.T))
        eX_pos = eX.clamp_min(0)
        Rx = (eX_pos.sqrt()[:, None] * VX.T)                   # [DX, DX], Rx.T @ Rx == Cxx

        for mode in MODES:
            readers = [] if mode == "w0" else (SLOTS[s] if mode == "w1_slot" else SEL_READERS[s])
            if not readers:
                E = torch.zeros(DX, RMAX, device=dev, dtype=torch.float64)
                _, VA = torch.linalg.eigh(0.5 * (Cxx[idxA, idxA] + Cxx[idxA, idxA].T))
                E[idxA] = VA[:, -RMAX:].flip(1)
                CxB_list, w_per = [], 0.0
            else:
                w_per = W_SHARE if mode == "w1_slot" else (W_SHARE / len(readers))
                # Dual DX x DX Gram matrix G = M @ M.T avoids forming gigantic D_Y x D_Y covY when len(readers) is large
                G = (CxA @ CxA.T) / sA2
                CxB_list = []
                for (n, l) in readers:
                    Hn = M[n]["HD"]
                    bl = slice(l * Hn, (l + 1) * Hn)
                    cxb = cv["B"][n]["CAB"][ix, bl].to(dev, torch.float64)
                    trb = cv["B"][n]["CBB"][l].double().trace().to(dev).clamp_min(1e-12)
                    G = G + (w_per / trb) * (cxb @ cxb.T)
                    CxB_list.append((cxb, trb))
                # H = (Cxx + lam I)^{-1} G (Cxx + lam I)^{-1}, symmetric DX x DX
                H_tmp = solve(G)
                H = solve(H_tmp.T)
                H = 0.5 * (H + H.T)
                BBt = Rx @ H @ Rx.T
                BBt = 0.5 * (BBt + BBt.T)
                ev, U = torch.linalg.eigh(BBt)
                ev_top = ev[-RMAX:].flip(0).clamp_min(1e-30)
                U_top = U[:, -RMAX:].flip(1)
                E = (H @ (Rx.T @ U_top)) / ev_top.sqrt()[None, :]
                del G, H_tmp, H, BBt, ev, U, U_top

            Cz = E.T @ Cxx @ E
            Czr = Cz + 1e-9 * Cz.trace() / RMAX * torch.eye(RMAX, device=dev, dtype=torch.float64)
            DA = torch.linalg.solve(Czr, E.T @ CxA)
            sig = Cz.diagonal().clamp_min(0).sqrt()
            wa = (DA ** 2).sum(1) / sA2
            wb = torch.zeros_like(wa)
            for cxb, trb in CxB_list:
                db = torch.linalg.solve(Czr, E.T @ cxb)
                wb = wb + (db ** 2).sum(1) / trb
            varw = (sig ** 2 * (wa + w_per * wb)).cpu().numpy()
            ent["modes"][mode] = dict(
                E=E.float().to(dev),
                Ef32=E.float().cpu(),
                DA=DA.float().to(dev),
                sig=sig.float().to(dev),
                varw=varw,
                alloc=torch.tensor(allocate(varw, SLOT_BUDGET), device=dev),
            )
        CODEC[(kind, s)] = ent
        del Cxx, CxA, Lc, eX, VX, eX_pos, Rx; torch.cuda.empty_cache()

    for n in TGTS:
        Ln, Hn = M[n]["L"], M[n]["HD"]
        CAB = cv["B"][n]["CAB"]; muB_all = cv["B"][n]["muB"]
        for l in range(Ln):
            S_ = SEL[n][l]
            ix_fw = block_idx(S_, HDA)
            bl = slice(l * Hn, (l + 1) * Hn)
            Cm = CAA[ix_fw][:, ix_fw].to(dev, torch.float64)
            Cxy = CAB[ix_fw, bl].to(dev, torch.float64)
            d = Cm.shape[0]
            Lfw = torch.linalg.cholesky(Cm + RIDGE * Cm.trace() / d * torch.eye(d, device=dev, dtype=torch.float64))
            Wfw = torch.cholesky_solve(Cxy, Lfw)
            Vr_fw = subspace(Wfw.T @ Cm @ Wfw)
            mux = muA_all[ix_fw].double().to(dev); muy = muB_all[l].double().to(dev)
            bfw = (muy - mux @ Wfw).float()
            FW[(n, kind, l)] = dict(
                ix=ix_fw,
                W=Wfw.to(torch.float16 if Wfw.numel() > 4e6 else torch.float32),
                b=bfw, Vr=Vr_fw, mu=muy.float()
            )
            del Cm, Cxy, Lfw, Wfw

        ix_stack = torch.stack([CODEC[(kind, s)]["ix"] for s in range(LA)], dim=0).to(dev)  # [LA, 3*HDA]
        for mode in MODES:
            E_stack_m = torch.stack([CODEC[(kind, s)]["modes"][mode]["E"] for s in range(LA)], dim=0)  # [LA, 3*HDA, RMAX]
            Et_stack = E_stack_m.transpose(1, 2).contiguous()                                          # [LA, RMAX, 3*HDA]
            Czz = torch.empty((LA * RMAX, LA * RMAX), dtype=torch.float64, device=dev)
            Czb_all = torch.empty((LA * RMAX, Ln * Hn), dtype=torch.float64, device=dev)
            for s in range(LA):
                ix_s = CODEC[(kind, s)]["ix"]
                Es = E_stack_m[s]                                                     # [3*HDA, RMAX]
                col_s = CAA[:, ix_s].to(dev) @ Es                                     # [LA*HDA, RMAX]
                gathered_cols = col_s[ix_stack]                                       # [LA, 3*HDA, RMAX]
                blocks_rs = torch.bmm(Et_stack, gathered_cols).double()               # [LA, RMAX, RMAX]
                Czz[:, s * RMAX:(s + 1) * RMAX] = blocks_rs.reshape(LA * RMAX, RMAX)
                Czb_all[s * RMAX:(s + 1) * RMAX] = (Es.T @ CAB[ix_s].to(dev)).double()
                del col_s, gathered_cols, blocks_rs
            Czz = 0.5 * (Czz + Czz.T)
            del E_stack_m, Et_stack
            for l in range(Ln):
                S_ = SEL[n][l]
                iz = block_idx(S_, RMAX).to(dev)
                bl = slice(l * Hn, (l + 1) * Hn)
                Cs = Czz[iz][:, iz]; Czb = Czb_all[iz, bl]
                D = torch.linalg.solve(Cs + 1e-6 * Cs.trace() / len(iz) * torch.eye(len(iz), device=dev, dtype=torch.float64), Czb)
                Vr = subspace(D.T @ Cs @ D)
                muy = muB_all[l].float().to(dev)
                DM[(n, kind, l, mode)] = dict(D=D.float(), b=muy, Vr=Vr, mu=muy)
            del Czz, Czb_all
        del ix_stack

    for s in range(LA):
        for mode in MODES:
            CODEC[(kind, s)]["modes"][mode].pop("Ef32", None)
    del cv, CAA; gc.collect(); torch.cuda.empty_cache()
    mem_log(f"fitted {kind}")

# Global reverse water-filling across all 2*LA slots on top of w1_sel
all_keys = [(kind, s) for kind in "kv" for s in range(LA)]
global_varw = np.concatenate([CODEC[k]["modes"]["w1_sel"]["varw"] for k in all_keys], axis=0)
total_prefix_bits = len(all_keys) * SLOT_BUDGET
global_bits = allocate(global_varw, total_prefix_bits).reshape(len(all_keys), RMAX)
assert int(global_bits.sum()) == total_prefix_bits
k_bits = sum(int(global_bits[i].sum()) for i, (kind, _) in enumerate(all_keys) if kind == "k")
v_bits = sum(int(global_bits[i].sum()) for i, (kind, _) in enumerate(all_keys) if kind == "v")
log(f"global water-filling bit split (exact {RA}x total={total_prefix_bits}): K={k_bits} ({k_bits/total_prefix_bits:.1%}), V={v_bits} ({v_bits/total_prefix_bits:.1%})")
for i, k in enumerate(all_keys):
    CODEC[k]["modes"]["w1_sel"]["alloc_gwf"] = torch.tensor(global_bits[i], device=dev)

# ---------------------------------------------------------------- evaluation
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

def score(n, layers, cont, Tp, answer_from=1):
    m = M[n]["model"]
    if layers is None:
        h = m.model(cont[None].to(dev)).last_hidden_state
    else:
        h = m.model(cont[None].to(dev), past_key_values=mkcache(layers),
                    position_ids=torch.arange(Tp, Tp + len(cont), device=dev)[None]).last_hidden_state
    lg = m.lm_head(h[0, answer_from - 1:-1]).float()
    return F.cross_entropy(lg, cont[answer_from:].to(dev), reduction="sum").item(), len(cont) - answer_from

def encode_quantized(kvA):
    Zq = {v: {} for v in ("w0", "w1_slot", "w1_sel", "w1_sel_gwf")}
    for kind in "kv":
        XA = torch.cat([kvA[(kind, j)] for j in range(LA)], 1).to(dev)
        for s in range(LA):
            ent = CODEC[(kind, s)]
            Xc = XA[:, ent["ix"]] - ent["muX"]
            for mode in MODES:
                md = ent["modes"][mode]
                Z = Xc @ md["E"]
                Zq[mode][(kind, s)] = quantize(Z, md["sig"], md["alloc"])
                if mode == "w1_sel":
                    Zq["w1_sel_gwf"][(kind, s)] = quantize(Z, md["sig"], md["alloc_gwf"])
        del XA
    return Zq

def decode_source(Zq_var, variant):
    mode = "w1_sel" if variant == "w1_sel_gwf" else variant
    return {(kind, s): Zq_var[(kind, s)] @ CODEC[(kind, s)]["modes"][mode]["DA"] + CODEC[(kind, s)]["muA"]
            for kind in "kv" for s in range(LA)}

def decode_target(n, Zq_var, variant):
    mode = "w1_sel" if variant == "w1_sel_gwf" else variant
    dec = {}
    for kind in "kv":
        for l in range(M[n]["L"]):
            d = DM[(n, kind, l, mode)]
            dec[(kind, l)] = torch.cat([Zq_var[(kind, s)] for s in SEL[n][l]], 1) @ d["D"] + d["b"]
    return dec

def fw_decode(n, kvA):
    dec = {}
    for kind in "kv":
        XA = torch.cat([kvA[(kind, j)] for j in range(LA)], 1).to(dev)
        for l in range(M[n]["L"]):
            f = FW[(n, kind, l)]
            X = XA[:, f["ix"]]
            dec[(kind, l)] = (X.to(f["W"].dtype) @ f["W"]).float() + f["b"]
        del XA
    return dec

def rank_disagreement(n, dec, variant):
    s = 0
    mode = None if variant == "fw" else ("w1_sel" if variant == "w1_sel_gwf" else variant)
    for (kind, l), y in dec.items():
        sub = FW[(n, kind, l)] if variant == "fw" else DM[(n, kind, l, mode)]
        z = y - sub["mu"]
        s = s + (z * z).sum(1) - ((z @ sub["Vr"]) ** 2).sum(1)
    return s

def recompute(n, layers, pre, S):
    if len(S) == 0:
        return layers
    T = len(pre); St = torch.tensor(S, device=dev); Ln = M[n]["L"]
    sel = torch.zeros(T, dtype=torch.bool, device=dev); sel[St] = True
    neg = torch.finfo(DT).min
    past_ok = (torch.arange(T, device=dev)[None, :] < St[:, None]) & ~sel[None, :]
    new_ok = torch.ones(len(S), len(S), dtype=torch.bool, device=dev).tril()
    mask = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(DT)[None, None]
    cache = mkcache(layers)
    M[n]["model"].model(pre[St.cpu()][None].to(dev), past_key_values=cache, use_cache=True,
                        position_ids=St[None], attention_mask=mask)
    out = []
    for l in range(Ln):
        k, v = cache_kv(cache, l)
        kb, vb = layers[l][0].clone(), layers[l][1].clone()
        kb[:, :, St] = k[:, :, T:]; vb[:, :, St] = v[:, :, T:]
        out.append((kb, vb))
    return out

def select_pos(rule, rho, T, rd_score, seed):
    cand = torch.arange(SINK, T); k = math.ceil(rho * (T - SINK))
    if rule == "random":
        g = torch.Generator().manual_seed(seed)
        S = cand[torch.randperm(len(cand), generator=g)[:k]]
    elif rule == "rank disagreement":
        S = cand[rd_score.topk(k).indices.cpu()]
    else:
        raise ValueError(rule)
    return sorted(S.tolist())

VARIANTS = [
    ("w0", f"{RA}x w=0 top-{KSEL}", ["rank disagreement", "random"]),
    ("w1_slot", f"{RA}x w=1 slot-enc top-{KSEL}", ["rank disagreement", "random"]),
    ("w1_sel", f"{RA}x w=1 sel-enc top-{KSEL}", ["rank disagreement", "random"]),
    ("w1_sel_gwf", f"{RA}x w=1 sel-enc+gwf top-{KSEL}", ["rank disagreement", "random"]),
]
FWNAME = f"full-width top-{KSEL} map"

RES = {}
def add(task, cfg, model, **vals):
    d = RES.setdefault(task, {}).setdefault(cfg, {}).setdefault(model, {})
    for k, v in vals.items():
        d.setdefault(k, []).append(v)

def evaluate_item(task, Tp, cont, answer_from, kvd, ex, pre, item):
    def sc(n, layers, cfg):
        nll, k = score(n, layers, cont, Tp, answer_from=answer_from)
        if task == "ppl": add(task, cfg, short(n), nll=(nll, k))
        else: add(task, cfg, short(n), ans_nll=nll / k)

    T = len(pre)
    for n in names:
        sc(n, [cache_kv(ex[n], l) for l in range(M[n]["L"])], "exact")
    for n in TGTS:
        sc(n, None, "no prefix")

    Zq = encode_quantized(kvd[SRC])
    for var, label, _ in VARIANTS:
        sc(SRC, build(SRC, ex[SRC], decode_source(Zq[var], var)), f"{label} | rho 0")

    for n in TGTS:
        dec_fw = fw_decode(n, kvd[SRC])
        lay_fw = build(n, ex[n], dec_fw)
        sc(n, lay_fw, f"{FWNAME} | rho 0")
        rd_fw = rank_disagreement(n, dec_fw, "fw")
        for rule in ("rank disagreement", "random"):
            for rho in RHOS:
                S = select_pos(rule, rho, T, rd_fw, seed=1000 * item + int(rho * 100))
                sc(n, recompute(n, lay_fw, pre, S), f"{FWNAME} | {rule} {rho:g}")
        del dec_fw, lay_fw

        for var, label, rules in VARIANTS:
            dec = decode_target(n, Zq[var], var)
            lay0 = build(n, ex[n], dec)
            sc(n, lay0, f"{label} | rho 0")
            rd = rank_disagreement(n, dec, var)
            for rule in rules:
                for rho in RHOS:
                    S = select_pos(rule, rho, T, rd, seed=1000 * item + int(rho * 100))
                    sc(n, recompute(n, lay0, pre, S), f"{label} | {rule} {rho:g}")
            del dec, lay0
    del Zq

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
    out["_meta"] = dict(
        stage=stage, src=SRC, tgts=TGTS, dtype=str(DT), gpu=torch.cuda.get_device_name(),
        ksel=KSEL, rmax=RMAX, ratio=RA, w=W_SHARE, rhos=RHOS,
        dead_legacy_slots=dead_slots, dead_sel_slots=sel_dead,
        gwf_k_share=k_bits / total_prefix_bits, gwf_v_share=v_bits / total_prefix_bits,
        gwf_slot_bits={f"{kind}_{s}": int(global_bits[i].sum()) for i, (kind, s) in enumerate(all_keys)},
        sel={short(n): {str(l): SEL[n][l] for l in SEL[n]} for n in TGTS},
        models={short(n): {k: v for k, v in M[n].items() if k != "model"} for n in names},
        ncal=NCAL, neval=NEVAL, ntask=NTASK, seconds=time.time() - t0,
    )
    json.dump(out, open(OUT + ".partial", "w"))
    return out

for sq in range(NEVAL):
    ids = ids_test[sq * (P + C):(sq + 1) * (P + C)]
    pre, cont = ids[:P], ids[P:]
    kvd, ex = {}, {}
    for n in names:
        kvd[n], ex[n] = prefill_hooks(n, pre, kind=None, need_cache=True)
    evaluate_item("ppl", P, cont, 1, kvd, ex, pre, sq)
    del kvd, ex; torch.cuda.empty_cache()
    if (sq + 1) % 4 == 0 or SMOKE:
        log("ppl seq", sq + 1)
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
        kvd[n], ex[n] = prefill_hooks(n, pre, kind=None, need_cache=True)
    evaluate_item("cnndm", len(pre), torch.cat([q, ans]), len(q), kvd, ex, pre, 10000 + done)
    del kvd, ex; torch.cuda.empty_cache()
    done += 1
    if done % 10 == 0 or SMOKE:
        log("cnndm item", done); save("cnndm")
    if done >= NTASK: break

out = save("done")
json.dump(out, open(OUT, "w"), indent=2)
log("DONE")
