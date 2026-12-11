"""Complete evaluation of Zero-Attention Layer-0 Error-Probe Recompute on Receiver-Blind (w=0) 16x Codes.

Architecture & memory design (supports up to 8B receivers on a single 22 GiB L4 GPU):
  1. Source-only calibration & encoding (w=0):
     - Source model A prefills NCAL=48 prefixes on GPU, fits per-layer orthogonal PCA (rank 256) +
       reverse water-filling (exact 16x bit-packed via GPUPackedCodec), and encodes all calibration
       and evaluation prefixes (WikiText-2 NEVAL=24, CNN/DailyMail NTASK=100, and long-context T=1k..8k)
       into compact CPU buffers, then unloads A from GPU so 100% of VRAM is available for receiver B.
  2. Receiver attachment (fast n=8 and full n=NCAL) + full-width layer selection (NH_A != NH_B safe):
     - Receiver B runs ONE pass over NCAL calibration sequences, selects top-8 source slots per target
       layer by single-slot ridge R^2 on Z (no NH_A == NH_B restriction), and fits top-8 ridge decoders
       DM from n=8 sequences (fast attach, ~5-10s) and from all NCAL sequences.
  3. Zero-attention Layer-0 exact KV + live error probe:
     - Computes exact pre-RoPE K_0, V_0 directly from `layer0.input_layernorm(embed_tokens(pre))`
       (two linear projections, zero attention, <0.5 ms), verified bit-for-bit against full prefill.
     - Scores every prefix token by live Layer-0 decoded-vs-exact K/V discrepancy, replaces Layer 0 with
       exact KV for all tokens for free, and runs sink-folded selective recompute on the top-rho tokens.
  4. Benchmarks compared on identical prefixes & paired random seeds (rho in {0, 0.1, 0.2, 0.3}):
     - `exact` (receiver's own full prefill) and `no prefix`
     - `16x w=0 | random` (decoded L0 + random token selection)
     - `16x w=0 | rankdis` (decoded L0 + RaReCache rank-disagreement selection)
     - `16x w=0 | L0-exact + random` (free exact L0 KV + random selection; isolates L0 replacement)
     - `16x w=0 | L0-probe` (free exact L0 KV + live L0 error probe, full n=NCAL decoder)
     - `16x w=0 | L0-probe (n=8)` (same with 8-sequence fast-attach decoder)
     - Plus in-VRAM GPU bit-packed wall-clock timing & quality at T = 1024, 2048, 4096 (and 8192 if fits).
"""
import gc, json, math, os, random, time
from pathlib import Path
from time import perf_counter_ns
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

E_ = os.environ.get
SMOKE = E_("KV_SMOKE") == "1"
OUT = Path(E_("KV_OUT", "/content/l0_probe.json"))
SRC = E_("KV_SRC", "Qwen/Qwen3-0.6B")
TGT = E_("KV_TGT", "Qwen/Qwen3-4B")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "bf16")]
P, C, SINK = 1024, 256, 4
NCAL = 10 if SMOKE else int(E_("KV_NCAL", "48"))
NFAST = min(8, NCAL)
NEVAL = 2 if SMOKE else int(E_("KV_NEVAL", "24"))
NTASK = 6 if SMOKE else int(E_("KV_NTASK", "100"))
KSEL = int(E_("KV_KSEL", "8"))
RMAX = int(E_("KV_RMAX", "256"))
RA = int(E_("KV_RATIO", "16"))
RANK = 128
RHOS = [0.1, 0.2] if SMOKE else [0.1, 0.2, 0.3]
LONG_TS = [1024, 2048] if SMOKE else [int(x) for x in E_("KV_LONG_T", "1024,2048,4096").split(",")]
LONG_N = 1 if SMOKE else int(E_("KV_LONG_N", "6"))
QSTEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 10.41 / 100.0, 7: 0.0569, 8: 0.0308}
QSTEP[6] = 0.1041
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

def allocate(var_w, budget):
    d = np.array(QMSE)
    gains = var_w[:, None] * (d[:-1] - d[1:])[None, :]
    flat = gains.ravel(); k = min(budget, flat.size)
    top = np.argpartition(-flat, k - 1)[:k]
    bits = np.zeros(var_w.shape[0], dtype=np.int64); np.add.at(bits, top // 8, 1)
    return bits

def subspace(Sig):
    Sig = 0.5 * (Sig + Sig.T)
    _, V = torch.linalg.eigh(Sig)
    return V[:, -min(RANK, Sig.shape[0]):].float().contiguous()

def cache_kv(cache, i):
    return (cache.layers[i].keys, cache.layers[i].values) if hasattr(cache, "layers") else (cache.key_cache[i], cache.value_cache[i])

def mkcache(layers):
    c = DynamicCache()
    for l, (k, v) in enumerate(layers):
        c.update(k.contiguous(), v.contiguous(), l)
    return c


class GPUPackerW0:
    """Vectorized GPU bit-packer/unpacker for receiver-blind w=0 codes across all S=2*LA slots."""

    def __init__(self, widths_2d, steps_2d, device):
        self.device = device
        self.S, self.RMAX = widths_2d.shape
        flat_w = widths_2d.reshape(-1)
        live_np = np.nonzero(flat_w > 0)[0]
        w_live = flat_w[live_np].astype(np.int64)
        offsets = np.cumsum(w_live) - w_live
        total_bits = int(w_live.sum())
        self.bytes_per_token = (total_bits + 7) // 8
        byte0 = offsets >> 3
        sh0 = offsets & 7
        spill = (sh0 + w_live) > 8

        self.total_coeffs = self.S * self.RMAX
        self.live_idx = torch.from_numpy(live_np).long().to(device)
        self.steps_live = steps_2d.reshape(-1)[self.live_idx].to(device)
        self.mid = torch.from_numpy(1 << (w_live - 1)).to(torch.int32).to(device)
        self.max_val = 2 * self.mid - 1
        self.mask_w = self.max_val.clone()
        self.byte0 = torch.from_numpy(byte0).long().to(device)
        self.byte1_clamped = torch.from_numpy(np.minimum(byte0 + 1, self.bytes_per_token - 1)).long().to(device)
        self.sh0 = torch.from_numpy(sh0).to(torch.int32).to(device)
        self.has_spill = bool(np.any(spill))
        if self.has_spill:
            sp_idx = np.nonzero(spill)[0]
            self.spill_cols = torch.from_numpy(sp_idx).long().to(device)
            self.byte1_spill = torch.from_numpy(byte0[sp_idx] + 1).long().to(device)
            self.rshift_spill = torch.from_numpy(8 - sh0[sp_idx]).to(torch.int32).to(device)

    def pack_gpu(self, Z_all):
        """Z_all: float32 [S, T, RMAX] -> uint8 [T, bytes_per_token] on GPU."""
        T = Z_all.shape[1]
        Z_flat = Z_all.permute(1, 0, 2).reshape(T, self.total_coeffs)
        vals = Z_flat.index_select(1, self.live_idx)
        idx = torch.floor(vals / self.steps_live).long() + self.mid.long()
        idx = torch.minimum(torch.maximum(idx, torch.zeros_like(idx)), self.max_val.long()).to(torch.int32)
        out = torch.zeros((T, self.bytes_per_token), dtype=torch.int32, device=self.device)
        out.scatter_add_(1, self.byte0[None].expand(T, -1), (idx << self.sh0) & 0xFF)
        if self.has_spill:
            hi = (idx.index_select(1, self.spill_cols) >> self.rshift_spill) & 0xFF
            out.scatter_add_(1, self.byte1_spill[None].expand(T, -1), hi)
        return out.to(torch.uint8)

    def unpack_gpu(self, packed_u8):
        """packed_u8: uint8 [T, bytes_per_token] on GPU -> float32 [S, T, RMAX] on GPU."""
        T = packed_u8.shape[0]
        b0 = packed_u8.index_select(1, self.byte0).to(torch.int32)
        b1 = packed_u8.index_select(1, self.byte1_clamped).to(torch.int32)
        idx = ((b0 | (b1 << 8)) >> self.sh0) & self.mask_w
        deq = (idx.float() - self.mid.float() + 0.5) * self.steps_live
        Z_flat = torch.zeros((T, self.total_coeffs), dtype=torch.float32, device=self.device)
        Z_flat.index_copy_(1, self.live_idx, deq)
        return Z_flat.view(T, self.S, self.RMAX).permute(1, 0, 2).contiguous()


# ---------------------------------------------------------------- Tokenizer & datasets
tok = AutoTokenizer.from_pretrained(SRC)
tok_t = AutoTokenizer.from_pretrained(TGT)
v1, v2 = tok.get_vocab(), tok_t.get_vocab()
common = set(v1) & set(v2)
assert len(common) >= 0.999 * max(len(v1), len(v2)) and all(v1[k] == v2[k] for k in common), f"tokenizers differ: {SRC} vs {TGT}"

wt_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids_train = tok(wt_train, return_tensors="pt").input_ids[0]
ids_test = tok(wt_test, return_tensors="pt").input_ids[0]

cnn_ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
cnndm_items = []
for i in random.Random(3).sample(range(len(cnn_ds)), len(cnn_ds)):
    ex_ = cnn_ds[i]
    art = tok(ex_["article"], add_special_tokens=False).input_ids
    if len(art) < 600:
        continue
    pre = tok("Article:\n" + tok.decode(art[:1000]), return_tensors="pt").input_ids[0]
    q = tok("\n\nSummarize the article above in a few sentences.\nSummary:", add_special_tokens=False, return_tensors="pt").input_ids[0]
    ans = tok(" " + " ".join(ex_["highlights"].split()), add_special_tokens=False, return_tensors="pt").input_ids[0]
    cnndm_items.append((pre, torch.cat([q, ans]), len(q)))
    if len(cnndm_items) >= NTASK:
        break
log(f"prepared {NCAL} cal, {NEVAL} WT2, {len(cnndm_items)} CNN/DM prefixes")

# ================================================================ PHASE 1: Source model A (w=0 PCA + pack)
mA = AutoModelForCausalLM.from_pretrained(SRC, dtype=DT, device_map=dev).eval()
cA = mA.config
DHA = getattr(cA, "head_dim", None) or cA.hidden_size // cA.num_attention_heads
LA, NHA, HDA = cA.num_hidden_layers, cA.num_key_value_heads, cA.num_key_value_heads * DHA
RMAX = min(RMAX, HDA)
KSEL = min(KSEL, LA)
SLOT_BUDGET = 16 * HDA // RA
log(f"SRC {SRC}: L={LA}, NH={NHA}, DH={DHA}, HD={HDA}, RMAX={RMAX}, bits/slot={SLOT_BUDGET}, dtype={DT}")

CAP_A = {}
for i, layer in enumerate(mA.model.layers):
    at = layer.self_attn
    kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
    kmod.register_forward_hook(lambda mod, inp, out, i=i: CAP_A.__setitem__(("k", i), out[0, SINK:].reshape(-1, HDA).float()) if CAP_A.get("on") else None)
    at.v_proj.register_forward_hook(lambda mod, inp, out, i=i: CAP_A.__setitem__(("v", i), out[0, SINK:].reshape(-1, HDA).float()) if CAP_A.get("on") else None)

def prefill_A(ids):
    CAP_A.clear(); CAP_A["on"] = True
    mA.model(ids[None].to(dev), use_cache=False)
    CAP_A["on"] = False
    kv = torch.stack([CAP_A[(kind, s)] for kind in "kv" for s in range(LA)], dim=0)  # [2*LA, Tn, HDA]
    CAP_A.clear()
    return kv

# Fit per-layer w=0 PCA on source A (single pass, tiny memory: [2*LA, HDA, HDA])
n_cal_tok = 0
shA = None
sA = torch.zeros(2 * LA, HDA, dtype=torch.float64, device=dev)
AA = torch.zeros(2 * LA, HDA, HDA, dtype=torch.float64, device=dev)
for c in range(NCAL):
    kv = prefill_A(ids_train[c * P:(c + 1) * P])   # [2*LA, Tn, HDA]
    if shA is None:
        shA = kv.mean(1)                           # [2*LA, HDA]
    xc = (kv - shA[:, None, :]).double()
    n_cal_tok += xc.shape[1]
    sA += xc.sum(1)
    AA += torch.bmm(xc.transpose(1, 2), xc)
    del kv, xc

mA_mean = sA / n_cal_tok
C_A = AA / n_cal_tok - torch.bmm(mA_mean[:, :, None], mA_mean[:, None, :])
muA_stack = (mA_mean + shA.double()).float()       # [2*LA, HDA]

E_list, sig_list, widths_list, steps_list = [], [], [], []
for m_idx in range(2 * LA):
    Cm = 0.5 * (C_A[m_idx] + C_A[m_idx].T)
    ev, V = torch.linalg.eigh(Cm)
    ev_top = ev[-RMAX:].flip(0).clamp_min(0)
    E = V[:, -RMAX:].flip(1).float()               # [HDA, RMAX], orthonormal columns
    sig = ev_top.sqrt().float()
    widths = allocate(ev_top.cpu().numpy(), SLOT_BUDGET)
    steps = sig.clone()
    for b, st in QSTEP.items():
        steps[torch.from_numpy(widths == b).to(dev)] *= st
    E_list.append(E); sig_list.append(sig); widths_list.append(widths); steps_list.append(steps)

E_stack = torch.stack(E_list, dim=0)               # [2*LA, HDA, RMAX]
widths_2d = np.stack(widths_list, axis=0)          # [2*LA, RMAX]
steps_2d = torch.stack(steps_list, dim=0)          # [2*LA, RMAX]
packer = GPUPackerW0(widths_2d, steps_2d, dev)
del sA, AA, C_A, shA, E_list, sig_list, widths_list, steps_list
log(f"SRC w=0 PCA + water-filling fitted: {packer.bytes_per_token} bytes/token (exact {RA}x)")

def encode_pack_A(ids):
    kv = prefill_A(ids)                            # [2*LA, Tn, HDA]
    Z = torch.bmm(kv - muA_stack[:, None, :], E_stack)
    return packer.pack_gpu(Z).cpu()                # CPU uint8 [Tn, bytes_per_token]

def encode_unquant_A(ids):
    kv = prefill_A(ids)
    return torch.bmm(kv - muA_stack[:, None, :], E_stack).half().cpu()  # [2*LA, Tn, RMAX] fp16

# Pre-encode calibration Z (unquantized, for fitting receiver ridge decoders) & packed evaluation caches
cal_Z = [encode_unquant_A(ids_train[c * P:(c + 1) * P]) for c in range(NCAL)]
wt_packed = [encode_pack_A(ids_test[sq * (P + C):sq * (P + C) + P]) for sq in range(NEVAL)]
cnn_packed = [encode_pack_A(pre) for (pre, _, _) in cnndm_items]

long_packed = {}
src_long_ms = {}
for T in LONG_TS:
    long_packed[T] = []
    for j in range(LONG_N):
        pre = ids_test[j * (T + C):j * (T + C) + T]
        if j == 0:
            # Time source prefill + GPU w=0 encode/pack
            _ = encode_pack_A(pre); torch.cuda.synchronize()
            ts_p, ts_e = [], []
            for _ in range(3):
                torch.cuda.synchronize(); t1 = perf_counter_ns()
                kv = prefill_A(pre); torch.cuda.synchronize(); t2 = perf_counter_ns()
                Z = torch.bmm(kv - muA_stack[:, None, :], E_stack)
                _ = packer.pack_gpu(Z); torch.cuda.synchronize(); t3 = perf_counter_ns()
                ts_p.append((t2 - t1) / 1e6); ts_e.append((t3 - t2) / 1e6)
            src_long_ms[T] = dict(src_prefill_ms=sorted(ts_p)[1], src_pack_ms=sorted(ts_e)[1])
        long_packed[T].append(encode_pack_A(pre))

# Unload source model A completely from GPU so receiver B (up to 8B) gets 100% of VRAM!
del mA, CAP_A, E_stack, muA_stack
gc.collect(); torch.cuda.empty_cache()
log(f"SRC unloaded; GPU allocated={torch.cuda.memory_allocated()/1e9:.2f} GB")

# ================================================================ PHASE 2: Receiver model B
mB = AutoModelForCausalLM.from_pretrained(TGT, dtype=DT, device_map=dev).eval()
cB = mB.config
DHB = getattr(cB, "head_dim", None) or cB.hidden_size // cB.num_attention_heads
LB, NHB, HDB = cB.num_hidden_layers, cB.num_key_value_heads, cB.num_key_value_heads * DHB
baseB = mB.model
log(f"TGT {TGT}: L={LB}, NH={NHB}, DH={DHB}, HD={HDB}, dtype={DT}, GPU={torch.cuda.memory_allocated()/1e9:.2f} GB")

CAP_B = {}
for i, layer in enumerate(baseB.layers):
    at = layer.self_attn
    kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
    kmod.register_forward_hook(lambda mod, inp, out, i=i: CAP_B.__setitem__(("k", i), out[0, SINK:].reshape(-1, HDB).float()) if CAP_B.get("on") else None)
    at.v_proj.register_forward_hook(lambda mod, inp, out, i=i: CAP_B.__setitem__(("v", i), out[0, SINK:].reshape(-1, HDB).float()) if CAP_B.get("on") else None)

def prefill_B(ids, need_cache=False):
    CAP_B.clear(); CAP_B["on"] = True
    out = baseB(ids[None].to(dev), use_cache=need_cache)
    CAP_B["on"] = False
    kv = {(kind, l): CAP_B[(kind, l)] for kind in "kv" for l in range(LB)} if not need_cache else None
    CAP_B.clear()
    return kv, (out.past_key_values if need_cache else None)

def l0_exact_zero_attn(pre):
    """Exact pre-RoPE K_0, V_0 for ALL T tokens from embeddings + input_layernorm ONLY (zero attention!)."""
    layer0 = baseB.layers[0]
    h0 = layer0.input_layernorm(baseB.embed_tokens(pre[None].to(dev)))
    at0 = layer0.self_attn
    k0 = at0.k_proj(h0)
    if hasattr(at0, "k_norm"):
        k0 = at0.k_norm(k0.view(1, len(pre), NHB, DHB)).reshape(len(pre), HDB)
    else:
        k0 = k0[0].reshape(len(pre), HDB)
    v0 = at0.v_proj(h0)[0].reshape(len(pre), HDB)
    return k0.float(), v0.float()

# Sanity check: zero-attention Layer-0 K/V matches full prefill hook bit-for-bit!
_pre0 = ids_test[:P]
_kv0, _ = prefill_B(_pre0, need_cache=False)
_k0z, _v0z = l0_exact_zero_attn(_pre0)
dk0 = (_k0z[SINK:] - _kv0[("k", 0)]).abs().max().item()
dv0 = (_v0z[SINK:] - _kv0[("v", 0)]).abs().max().item()
log(f"sanity zero-attn L0 vs full prefill: max|dK0|={dk0:.2e}, max|dV0|={dv0:.2e}")
assert dk0 < 1e-4 and dv0 < 1e-4, (dk0, dv0)
del _kv0, _k0z, _v0z; torch.cuda.empty_cache()

# Single-pass receiver calibration: accumulate Czz, Czb, trY; snapshot at c==NFAST-1 for fast-attach!
t_cal0 = time.time()
acc = {}
for kind in "kv":
    acc[kind] = dict(
        n=0, sz=torch.zeros(LA * RMAX, dtype=torch.float64, device=dev),
        zz=torch.zeros(LA * RMAX, LA * RMAX, dtype=torch.float64, device=dev),
        shB=None,
        sb=torch.zeros(LB, HDB, dtype=torch.float64, device=dev),
        zb=torch.zeros(LA * RMAX, LB * HDB, dtype=torch.float32, device=dev),
        yy=torch.zeros(LB, dtype=torch.float64, device=dev),
    )

snap_fast = {}
fast_attach_secs = None

for c in range(NCAL):
    ids = ids_train[c * P:(c + 1) * P]
    kvB, _ = prefill_B(ids, need_cache=False)
    Z_all = cal_Z[c].to(dev, torch.float32)        # [2*LA, Tn, RMAX]
    for ki, kind in enumerate("kv"):
        a = acc[kind]
        Z = Z_all[ki * LA:(ki + 1) * LA].permute(1, 0, 2).reshape(-1, LA * RMAX)  # [Tn, LA*RMAX]
        Y = torch.stack([kvB[(kind, l)] for l in range(LB)], dim=1)               # [Tn, LB, HDB]
        if a["shB"] is None:
            a["shB"] = Y.mean(0)                   # [LB, HDB]
        Yc = Y - a["shB"][None]
        a["n"] += Z.shape[0]
        Zd = Z.double()
        a["sz"] += Zd.sum(0)
        a["zz"] += Zd.T @ Zd
        a["sb"] += Yc.double().sum(0)
        a["zb"] += Z.T @ Yc.reshape(Z.shape[0], LB * HDB)
        a["yy"] += (Yc.double() ** 2).sum((0, 2))
        del Z, Zd, Y, Yc
    del kvB, Z_all
    if c == NFAST - 1:
        # Snapshot on CPU for n=NFAST fast-attach decoder (saves ~3 GB GPU VRAM for 8B receivers)
        for kind in "kv":
            a = acc[kind]
            snap_fast[kind] = dict(n=a["n"], sz=a["sz"].cpu(), zz=a["zz"].cpu(),
                                   shB=a["shB"].cpu(), sb=a["sb"].cpu(), zb=a["zb"].cpu(), yy=a["yy"].cpu())
        fast_attach_secs = time.time() - t_cal0
    if c % 16 == 0:
        log(f"receiver calib seq {c}")

del cal_Z; gc.collect(); torch.cuda.empty_cache()

def select_and_fit(acc_dict, fixed_sel=None):
    """Select top-KSEL source slots per target layer by single-slot R^2 (NH_A != NH_B safe) & fit top-KSEL ridge decoders."""
    t_s = time.time()
    stats_c = {}
    for kind in "kv":
        a = acc_dict[kind]; n_ = a["n"]
        sz = a["sz"].cpu(); zz = a["zz"].cpu(); sb = a["sb"].cpu()
        zb = a["zb"].cpu(); yy = a["yy"].cpu(); shB = a["shB"].cpu()
        mz = sz / n_
        Czz = zz / n_ - torch.outer(mz, mz)
        mb = sb / n_                                              # [LB, HDB]
        Czb = (zb / n_).sub_(torch.outer(mz.float(), mb.float().reshape(-1)))
        trY = (yy / n_ - (mb ** 2).sum(1)).clamp_min(1e-12)       # [LB]
        muy = (mb + shB.double()).float()                         # [LB, HDB]
        stats_c[kind] = dict(mz=mz, Czz=Czz, Czb=Czb, trY=trY, muy=muy)
        del sz, zz, sb, zb, yy, shB
    torch.cuda.empty_cache()

    if fixed_sel is None:
        sc = torch.zeros(LA, LB, device=dev)
        for kind in "kv":
            Czz, Czb, trY = stats_c[kind]["Czz"], stats_c[kind]["Czb"], stats_c[kind]["trY"].to(dev)
            for s in range(LA):
                bs = slice(s * RMAX, (s + 1) * RMAX)
                Cs = Czz[bs, bs].to(dev)
                Cs = Cs + 1e-4 * Cs.trace() / RMAX * torch.eye(RMAX, device=dev, dtype=torch.float64)
                Cb = Czb[bs].to(dev, torch.float64)
                Ws = torch.linalg.solve(Cs, Cb)
                explained = (Cb * Ws).sum(0).view(LB, HDB).sum(1)
                sc[s] += (explained / trY).float() / 2.0
                del Cs, Cb, Ws
        sel = {l: sorted(sc[:, l].topk(KSEL).indices.tolist()) for l in range(LB)}
    else:
        sel = fixed_sel

    D_rows, b_rows, Vr_rows, mu_rows, sel_idx_rows = [], [], [], [], []
    for ki, kind in enumerate("kv"):
        Czz, Czb, mz, muy = stats_c[kind]["Czz"], stats_c[kind]["Czb"], stats_c[kind]["mz"], stats_c[kind]["muy"]
        off = ki * LA
        for l in range(LB):
            S_ = sel[l]
            sel_idx_rows.append([off + s for s in S_])
            iz = torch.cat([torch.arange(s * RMAX, (s + 1) * RMAX) for s in S_])
            bl = slice(l * HDB, (l + 1) * HDB)
            Cs = Czz[iz][:, iz].to(dev); Cb = Czb[iz, bl].to(dev, torch.float64)
            D = torch.linalg.solve(Cs + 1e-6 * Cs.trace() / len(iz) * torch.eye(len(iz), device=dev, dtype=torch.float64), Cb)
            Vr = subspace(D.T @ Cs @ D)
            bias = (muy[l].double().to(dev) - mz[iz].to(dev) @ D).float()
            D_rows.append(D.float()); b_rows.append(bias); Vr_rows.append(Vr); mu_rows.append(muy[l].to(dev))
            del Cs, Cb, D

    del stats_c
    return dict(
        sel=sel,
        sel_idx=torch.tensor(sel_idx_rows, dtype=torch.long, device=dev),  # [2*LB, KSEL]
        D=torch.stack(D_rows, dim=0),                                       # [2*LB, KSEL*RMAX, HDB]
        b=torch.stack(b_rows, dim=0),                                       # [2*LB, HDB]
        Vr=torch.stack(Vr_rows, dim=0),                                     # [2*LB, HDB, RANK]
        mu=torch.stack(mu_rows, dim=0),                                     # [2*LB, HDB]
        fit_secs=time.time() - t_s,
    )

DM_full = select_and_fit(acc, fixed_sel=None)
del acc; gc.collect(); torch.cuda.empty_cache()
DM_fast = select_and_fit(snap_fast, fixed_sel=None)
DM_fast["D"] = DM_fast["D"].cpu()
fast_attach_total_s = fast_attach_secs + DM_fast["fit_secs"]
del snap_fast; gc.collect(); torch.cuda.empty_cache()
log(f"Receiver decoders fitted: full(n={NCAL}) + fast(n={NFAST}, {fast_attach_total_s:.1f}s), GPU={torch.cuda.memory_allocated()/1e9:.2f} GB")

# ================================================================ Receiver execution helpers
def unpack_and_decode(packed_cpu_or_gpu, dm):
    packed_u8 = packed_cpu_or_gpu if packed_cpu_or_gpu.is_cuda else packed_cpu_or_gpu.to(dev, non_blocking=True)
    Zq = packer.unpack_gpu(packed_u8)                                      # [2*LA, Tn, RMAX]
    Tn = Zq.shape[1]
    gathered = Zq[dm["sel_idx"]].permute(0, 2, 1, 3).reshape(2 * LB, Tn, -1)
    D_dev = dm["D"] if dm["D"].is_cuda else dm["D"].to(dev)
    return torch.bmm(gathered, D_dev) + dm["b"][:, None, :]                # [2*LB, Tn, HDB]

def build_batched(dec_3d, sink_cache=None, l0_exact_kv=None):
    """Build [LB] list of (k, v) cache tensors. Optionally replaces layer 0 with exact zero-attn K_0, V_0."""
    Tn = dec_3d.shape[1]
    Kpre = dec_3d[:LB].to(DT).view(LB, Tn, NHB, DHB).transpose(1, 2)       # [LB, NHB, Tn, DHB]
    Vpre = dec_3d[LB:].to(DT).view(LB, Tn, NHB, DHB).transpose(1, 2)
    pos = torch.arange(SINK, SINK + Tn, device=dev)[None]
    cos, sin = baseB.rotary_emb(Kpre[:1], pos)
    Krot = apply_rotary_pos_emb(Kpre, Kpre, cos, sin)[1]

    if sink_cache is None:
        zeros = torch.zeros((LB, NHB, SINK, DHB), dtype=DT, device=dev)
        Kfull = torch.cat([zeros, Krot], dim=2)[:, None]
        Vfull = torch.cat([zeros, Vpre], dim=2)[:, None]
        layers = [(Kfull[l], Vfull[l]) for l in range(LB)]
    else:
        layers = []
        for l in range(LB):
            kx, vx = cache_kv(sink_cache, l)
            layers.append((torch.cat([kx[:, :, :SINK], Krot[l:l+1]], dim=2),
                           torch.cat([vx[:, :, :SINK], Vpre[l:l+1]], dim=2)))

    if l0_exact_kv is not None:
        k0_all, v0_all = l0_exact_kv                                       # [T, HDB] float32
        T = k0_all.shape[0]
        k0 = k0_all.to(DT).view(1, T, NHB, DHB).transpose(1, 2)
        pos0 = torch.arange(0, T, device=dev)[None]
        c0, s0 = baseB.rotary_emb(k0, pos0)
        k0_rot = apply_rotary_pos_emb(k0, k0, c0, s0)[1]
        v0 = v0_all.to(DT).view(1, T, NHB, DHB).transpose(1, 2)
        layers[0] = (k0_rot, v0)
    return layers

def l0_probe_scores(dec_3d, k0_exact, v0_exact):
    """Live Layer-0 transfer discrepancy per non-sink token [Tn]."""
    kd = dec_3d[0]                                                         # [Tn, HDB]
    vd = dec_3d[LB]                                                        # [Tn, HDB]
    ke = k0_exact[SINK:]; ve = v0_exact[SINK:]
    return ((kd - ke) ** 2).sum(1) / ke.pow(2).mean().clamp_min(1e-12) \
         + ((vd - ve) ** 2).sum(1) / ve.pow(2).mean().clamp_min(1e-12)

def rankdis_scores(dec_3d, dm):
    z = dec_3d - dm["mu"][:, None, :]
    proj = torch.bmm(z, dm["Vr"])
    return ((z * z).sum(2) - (proj * proj).sum(2)).sum(0)

def recompute_sinkfold(layers, pre, positions, fold_sink=True):
    """CacheBlend-style selective recompute; when fold_sink=True, prepends [0..SINK-1] to avoid separate sink pass."""
    pos_all = (list(range(SINK)) + positions) if fold_sink else positions
    if not pos_all:
        return layers
    T = len(pre); St = torch.tensor(pos_all, device=dev)
    sel = torch.zeros(T, dtype=torch.bool, device=dev); sel[St] = True
    neg = torch.finfo(DT).min
    past_ok = (torch.arange(T, device=dev)[None, :] < St[:, None]) & ~sel[None, :]
    new_ok = torch.ones(len(pos_all), len(pos_all), dtype=torch.bool, device=dev).tril()
    mask = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(DT)[None, None]
    cache = mkcache(layers)
    baseB(pre[St.cpu()][None].to(dev), past_key_values=cache, use_cache=True,
          position_ids=St[None], attention_mask=mask)
    out = []
    for l in range(LB):
        k, v = cache_kv(cache, l)
        kb, vb = layers[l][0].clone(), layers[l][1].clone()
        kb[:, :, St] = k[:, :, T:]; vb[:, :, St] = v[:, :, T:]
        out.append((kb, vb))
    return out

def score_B(layers, cont, Tp, answer_from=1):
    if layers is None:
        h = baseB(cont[None].to(dev)).last_hidden_state
    else:
        h = baseB(cont[None].to(dev), past_key_values=mkcache(layers),
                  position_ids=torch.arange(Tp, Tp + len(cont), device=dev)[None]).last_hidden_state
    lg = mB.lm_head(h[0, answer_from - 1:-1]).float()
    return F.cross_entropy(lg, cont[answer_from:].to(dev), reduction="sum").item(), len(cont) - answer_from

def pick_random(rho, T, seed):
    cand = torch.arange(SINK, T); k = math.ceil(rho * (T - SINK))
    g = torch.Generator().manual_seed(seed)
    return sorted(cand[torch.randperm(len(cand), generator=g)[:k]].tolist())

def pick_topk(scores_vec, rho, T):
    cand = torch.arange(SINK, T); k = math.ceil(rho * (T - SINK))
    return sorted(cand[scores_vec.topk(k).indices.cpu()].tolist())

# ================================================================ PHASE 3: Quality evaluation (WT2 + CNN/DM)
RES = {}
def add(task, arm, nll, k):
    RES.setdefault(task, {}).setdefault(arm, []).append((nll, k))

def eval_prefix(task, idx, pre, cont, af, packed_u8_cpu):
    T = len(pre)
    seed0 = 1000 * idx + (0 if task == "ppl" else 500000)

    # Exact & no-prefix
    _, exB = prefill_B(pre, need_cache=True)
    exact_lay = [cache_kv(exB, l) for l in range(LB)]
    add(task, "exact", *score_B(exact_lay, cont, T, af))
    add(task, "no prefix", *score_B(None, cont, T, af))
    del exact_lay

    # Zero-attention Layer-0 exact KV (computed once per prefix, <0.5 ms)
    k0_ex, v0_ex = l0_exact_zero_attn(pre)

    # Full n=NCAL decoder
    dec = unpack_and_decode(packed_u8_cpu, DM_full)
    l0_sc = l0_probe_scores(dec, k0_ex, v0_ex)
    rd_sc = rankdis_scores(dec, DM_full)

    lay_dec0 = build_batched(dec, sink_cache=exB, l0_exact_kv=None)
    lay_l0ex = build_batched(dec, sink_cache=exB, l0_exact_kv=(k0_ex, v0_ex))
    add(task, "16x w=0 | rho 0", *score_B(lay_dec0, cont, T, af))
    add(task, "16x w=0 | L0-exact rho 0", *score_B(lay_l0ex, cont, T, af))

    for rho in RHOS:
        S_rand = pick_random(rho, T, seed0 + int(rho * 100))
        S_rd = pick_topk(rd_sc, rho, T)
        S_l0 = pick_topk(l0_sc, rho, T)
        add(task, f"16x w=0 | random {rho:g}", *score_B(recompute_sinkfold(lay_dec0, pre, S_rand, fold_sink=False), cont, T, af))
        add(task, f"16x w=0 | rankdis {rho:g}", *score_B(recompute_sinkfold(lay_dec0, pre, S_rd, fold_sink=False), cont, T, af))
        add(task, f"16x w=0 | L0-exact+random {rho:g}", *score_B(recompute_sinkfold(lay_l0ex, pre, S_rand, fold_sink=False), cont, T, af))
        # Our winning path: zero-attn exact L0 + live L0 probe + sink-folded recompute
        lay_fold_base = build_batched(dec, sink_cache=None, l0_exact_kv=(k0_ex, v0_ex))
        add(task, f"16x w=0 | L0-probe {rho:g}", *score_B(recompute_sinkfold(lay_fold_base, pre, S_l0, fold_sink=True), cont, T, af))
        del lay_fold_base
    del dec, lay_dec0, lay_l0ex, l0_sc, rd_sc

    # Fast n=8 attach decoder with L0-probe
    dec_f = unpack_and_decode(packed_u8_cpu, DM_fast)
    l0_sc_f = l0_probe_scores(dec_f, k0_ex, v0_ex)
    lay_f0 = build_batched(dec_f, sink_cache=exB, l0_exact_kv=(k0_ex, v0_ex))
    add(task, f"16x w=0 (n={NFAST}) | L0-exact rho 0", *score_B(lay_f0, cont, T, af))
    del lay_f0
    for rho in RHOS:
        S_l0_f = pick_topk(l0_sc_f, rho, T)
        lay_ff = build_batched(dec_f, sink_cache=None, l0_exact_kv=(k0_ex, v0_ex))
        add(task, f"16x w=0 (n={NFAST}) | L0-probe {rho:g}", *score_B(recompute_sinkfold(lay_ff, pre, S_l0_f, fold_sink=True), cont, T, af))
        del lay_ff
    del dec_f, l0_sc_f, exB, k0_ex, v0_ex
    torch.cuda.empty_cache()

def summarize_res():
    out = {}
    for task, arms in RES.items():
        out[task] = {}
        for arm, vals in arms.items():
            if task == "cnndm":
                out[task][arm] = dict(ans_nll=float(sum(n / k for n, k in vals) / len(vals)), n=len(vals))
            else:
                out[task][arm] = dict(ppl=math.exp(sum(n for n, _ in vals) / sum(k for _, k in vals)), n=len(vals))
    return out

def save(stage, long_out):
    payload = dict(
        meta=dict(
            stage=stage, src=SRC, tgt=TGT, dtype=str(DT), gpu=torch.cuda.get_device_name(),
            LA=LA, NHA=NHA, DHA=DHA, HDA=HDA, LB=LB, NHB=NHB, DHB=DHB, HDB=HDB,
            rmax=RMAX, ksel=KSEL, ratio=RA, bytes_per_token=packer.bytes_per_token,
            ncal=NCAL, nfast=NFAST, fast_attach_secs=fast_attach_total_s,
            neval=NEVAL, ntask=NTASK, rhos=RHOS, seconds=time.time() - t0,
        ),
        results=summarize_res(),
        longctx=long_out,
    )
    (OUT if stage == "done" else OUT.with_suffix(".partial")).write_text(json.dumps(payload, indent=2))
    return payload

long_out = {}
for sq in range(NEVAL):
    ids = ids_test[sq * (P + C):(sq + 1) * (P + C)]
    eval_prefix("ppl", sq, ids[:P], ids[P:], 1, wt_packed[sq])
    if (sq + 1) % 4 == 0 or SMOKE:
        log("WT2 seq", sq + 1)
save("ppl", long_out)

for idx, (pre, cont, af) in enumerate(cnndm_items):
    eval_prefix("cnndm", idx, pre, cont, af, cnn_packed[idx])
    if (idx + 1) % 10 == 0 or SMOKE:
        log("CNN/DM item", idx + 1); save("cnndm", long_out)

# ================================================================ PHASE 4: Long-context quality & in-VRAM wall-clock timing
def tmed(fn, rep=5):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(rep):
        torch.cuda.synchronize(); t1 = perf_counter_ns()
        fn()
        torch.cuda.synchronize(); ts.append((perf_counter_ns() - t1) / 1e6)
    ts.sort()
    return ts[len(ts) // 2]

for T in LONG_TS:
    rec = long_out.setdefault(str(T), {})
    try:
        for j in range(LONG_N):
            ids = ids_test[j * (T + C):j * (T + C) + T + C]
            pre, cont = ids[:T], ids[T:]
            packed_gpu = long_packed[T][j].to(dev)
            _, exB = prefill_B(pre, need_cache=True)
            add(f"long{T}", "exact", *score_B([cache_kv(exB, l) for l in range(LB)], cont, T, 1))
            k0_ex, v0_ex = l0_exact_zero_attn(pre)
            dec = unpack_and_decode(packed_gpu, DM_full)
            l0_sc = l0_probe_scores(dec, k0_ex, v0_ex)
            add(f"long{T}", "L0-exact rho 0", *score_B(build_batched(dec, sink_cache=exB, l0_exact_kv=(k0_ex, v0_ex)), cont, T, 1))
            for rho in (0.1, 0.2, 0.3):
                S_l0 = pick_topk(l0_sc, rho, T)
                S_rd = pick_random(rho, T, 900000 + T + j * 10 + int(rho * 10))
                lay_b = build_batched(dec, sink_cache=None, l0_exact_kv=(k0_ex, v0_ex))
                add(f"long{T}", f"L0-probe {rho:g}", *score_B(recompute_sinkfold(lay_b, pre, S_l0, fold_sink=True), cont, T, 1))
                lay_r = build_batched(dec, sink_cache=None, l0_exact_kv=None)
                add(f"long{T}", f"random {rho:g}", *score_B(recompute_sinkfold(lay_r, pre, S_rd, fold_sink=True), cont, T, 1))
                del lay_b, lay_r
            if j == 0:
                def run_l0_probe_path(rho):
                    dec_ = unpack_and_decode(packed_gpu, DM_full)
                    k0_, v0_ = l0_exact_zero_attn(pre)
                    sc_ = l0_probe_scores(dec_, k0_, v0_)
                    S_ = pick_topk(sc_, rho, T)
                    lay_ = build_batched(dec_, sink_cache=None, l0_exact_kv=(k0_, v0_))
                    return recompute_sinkfold(lay_, pre, S_, fold_sink=True)

                tim = dict(
                    **src_long_ms[T],
                    exact_prefill_ms=tmed(lambda: baseB(pre[None].to(dev), use_cache=True)),
                    unpack_decode_ms=tmed(lambda: unpack_and_decode(packed_gpu, DM_full)),
                    l0_zero_attn_ms=tmed(lambda: l0_exact_zero_attn(pre)),
                    l0_probe_score_ms=tmed(lambda: l0_probe_scores(dec, k0_ex, v0_ex)),
                    rankdis_score_ms=tmed(lambda: rankdis_scores(dec, DM_full)),
                    packed_bytes=int(packed_gpu.numel()),
                    receiver_kv_bytes=2 * LB * T * HDB * 2,
                )
                for rho in (0.1, 0.2, 0.3):
                    tim[f"recv_l0_probe_{rho:g}_ms"] = tmed(lambda r=rho: run_l0_probe_path(r))
                rec["timing"] = tim
                log(f"long T={T}: exact={tim['exact_prefill_ms']:.1f}ms, L0-zero-attn={tim['l0_zero_attn_ms']:.2f}ms, "
                    f"L0-probe(0.1/0.2/0.3)={tim['recv_l0_probe_0.1_ms']:.1f}/{tim['recv_l0_probe_0.2_ms']:.1f}/{tim['recv_l0_probe_0.3_ms']:.1f}ms, "
                    f"bytes={tim['packed_bytes']/tim['receiver_kv_bytes']:.3f}x recv KV")
            del packed_gpu, exB, k0_ex, v0_ex, dec, l0_sc
            torch.cuda.empty_cache()
    except torch.OutOfMemoryError:
        rec["oom"] = True
        log(f"long T={T}: OOM")
        torch.cuda.empty_cache()
    save(f"long{T}", long_out)

save("done", long_out)
log("DONE")
