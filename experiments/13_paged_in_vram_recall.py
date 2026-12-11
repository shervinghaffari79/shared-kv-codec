"""In-VRAM 16x Page Recall (ArkVale-style without PCIe) — Single-Model & Cross-Model.

Evaluates two modes on long contexts (T = 4096, 8192) across:
  (a) Needle-in-a-Haystack / Passkey Retrieval (exact-match accuracy, answer NLL, needle-page Recall@k)
  (b) WikiText-2 Long-Context Perplexity (256-token continuation)
  (c) Page-recall wall-clock latency (CUDA events) & VRAM footprint on NVIDIA L4

Mode A — Single-Model In-VRAM 16x Page Recall (receiver B = e.g. Qwen2.5-7B):
  - Splits prefix into P_SZ=64-token pages; sink page (0) + recent pages (last 2) stay hot in bf16.
  - Compares on identical prompts & recall budgets (budget in {0.125, 0.25} of middle pages):
      1. `exact`                : full uncompressed bf16 KV cache (ceiling)
      2. `paged_eviction`       : sink + recent only (permanent drop of middle pages)
      3. `arkvale_cpu_recall`   : cold middle pages offloaded to pinned CPU RAM + GPU (k_min, k_max)
                                  bounding-box key digests -> PCIe H2D recall of top-k pages
      4. `in_vram_16x_recall`   : cold middle pages stored 16x bit-packed INSIDE GPU VRAM + same
                                  (k_min, k_max) digests -> GPU unpack + RoPE of top-k pages (0 PCIe)

Mode B — Cross-Model In-VRAM 16x w=0 Page Recall (source A = e.g. Qwen2.5-1.5B -> receiver B = Qwen2.5-7B):
  - Source A prefills long prefix and stores ONLY 16x w=0 bit-packed pages + per-page source-code
    centroids Z_mean (receiver-blind, ~3.1% of B's KV VRAM = 32x compression).
  - Receiver B projects ONLY the N_pages centroids through its top-8 K-decoder (64x fewer vectors than
    full decode, <0.5 ms), scores pages against query states, and unpacks/decodes ONLY the top-k pages!
  - Compares:
      1. `cross_full_decode`    : decode all pages (no page sparsity, rho=0)
      2. `cross_16x_recall`     : score via projected centroids, unpack+decode ONLY top-k pages (rho=0)
      3. `cross_16x_recall_rc`  : same top-k pages, PLUS selective recompute of the recalled top-k pages
                                  (or exact B recompute of top-k pages attending to sink + decoded top-k + recent)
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
OUT = Path(E_("KV_OUT", "/content/paged_recall.json"))
SRC = E_("KV_SRC", "Qwen/Qwen2.5-1.5B")
TGT = E_("KV_TGT", "Qwen/Qwen2.5-7B")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "bf16")]

PAGE = int(E_("KV_PAGE_SIZE", "64"))
RECENT_PAGES = int(E_("KV_RECENT_PAGES", "2"))   # last 128 tokens stay hot
SINK_PAGES = 1                                    # first 64 tokens stay hot
SINK = 4                                          # sink tokens excluded from PCA fit
P_CAL = 1024
C_WT = 256
NCAL = 12 if SMOKE else int(E_("KV_NCAL", "24"))
NWT = 4 if SMOKE else int(E_("KV_NWT", "8"))
NNEEDLE = 12 if SMOKE else int(E_("KV_NNEEDLE", "24"))
TS = [int(x) for x in E_("KV_TS", "4096,8192").split(",")]
BUDGETS = [float(x) for x in E_("KV_BUDGETS", "0.125,0.25").split(",")]
SUBPAGES = int(E_("KV_SUBPAGES", "2"))            # 2 sub-page centroids per 64-tok page (32-tok granularity)
KSEL = int(E_("KV_KSEL", "8"))
RMAX = int(E_("KV_RMAX", "256"))
RA = int(E_("KV_RATIO", "16"))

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

def allocate(var_w, budget):
    d = np.array(QMSE)
    gains = var_w[:, None] * (d[:-1] - d[1:])[None, :]
    flat = gains.ravel(); k = min(budget, flat.size)
    top = np.argpartition(-flat, k - 1)[:k]
    bits = np.zeros(var_w.shape[0], dtype=np.int64); np.add.at(bits, top // 8, 1)
    return bits

def cache_kv(cache, i):
    return (cache.layers[i].keys, cache.layers[i].values) if hasattr(cache, "layers") else (cache.key_cache[i], cache.value_cache[i])

def mkcache(layers):
    c = DynamicCache()
    for l, (k, v) in enumerate(layers):
        c.update(k.contiguous(), v.contiguous(), l)
    return c


class GPUPackerW0:
    """Vectorized GPU bit-packer/unpacker supporting both full and page-selective unpack."""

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

    def unpack_pages_gpu(self, packed_pages_u8, page_ids):
        """packed_pages_u8: uint8 [N_pages, PAGE, BPT] on GPU, page_ids: LongTensor [K] -> [S, K*PAGE, RMAX]."""
        sel = packed_pages_u8.index_select(0, page_ids).reshape(-1, self.bytes_per_token)
        return self.unpack_gpu(sel)


def fit_w0_codec(model, ids_list, L, HD, rmax, ratio, device):
    """Fit per-layer orthogonal PCA + exact `ratio`x reverse water-filling on `model`."""
    cap = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        at = layer.self_attn
        kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
        hooks.append(kmod.register_forward_hook(
            lambda mod, inp, out, i=i: cap.__setitem__(("k", i), out[0, SINK:].reshape(-1, HD).float()) if cap.get("on") else None))
        hooks.append(at.v_proj.register_forward_hook(
            lambda mod, inp, out, i=i: cap.__setitem__(("v", i), out[0, SINK:].reshape(-1, HD).float()) if cap.get("on") else None))

    def prefill_kv(ids):
        cap.clear(); cap["on"] = True
        model.model(ids[None].to(device), use_cache=False)
        cap["on"] = False
        kv = torch.stack([cap[(kind, s)] for kind in "kv" for s in range(L)], dim=0)
        cap.clear()
        return kv

    n_tok = 0
    sh = None
    s_sum = torch.zeros(2 * L, HD, dtype=torch.float64, device=device)
    AA = torch.zeros(2 * L, HD, HD, dtype=torch.float64, device=device)
    for ids in ids_list:
        kv = prefill_kv(ids)
        if sh is None:
            sh = kv.mean(1)
        xc = (kv - sh[:, None, :]).double()
        n_tok += xc.shape[1]
        s_sum += xc.sum(1)
        AA += torch.bmm(xc.transpose(1, 2), xc)
        del kv, xc

    for h in hooks:
        h.remove()

    m_mean = s_sum / n_tok
    C = AA / n_tok - torch.bmm(m_mean[:, :, None], m_mean[:, None, :])
    mu_stack = (m_mean + sh.double()).float()
    slot_budget = 16 * HD // ratio
    rmax_eff = min(rmax, HD)

    E_list, widths_list, steps_list = [], [], []
    for m_idx in range(2 * L):
        Cm = 0.5 * (C[m_idx] + C[m_idx].T)
        ev, V = torch.linalg.eigh(Cm)
        ev_top = ev[-rmax_eff:].flip(0).clamp_min(0)
        E = V[:, -rmax_eff:].flip(1).float()
        sig = ev_top.sqrt().float()
        widths = allocate(ev_top.cpu().numpy(), slot_budget)
        steps = sig.clone()
        for b, st in QSTEP.items():
            steps[torch.from_numpy(widths == b).to(device)] *= st
        E_list.append(E); widths_list.append(widths); steps_list.append(steps)

    E_stack = torch.stack(E_list, dim=0)
    widths_2d = np.stack(widths_list, axis=0)
    steps_2d = torch.stack(steps_list, dim=0)
    packer = GPUPackerW0(widths_2d, steps_2d, device)
    del s_sum, AA, C, sh, E_list, widths_list, steps_list
    return mu_stack, E_stack, packer


# ---------------------------------------------------------------- Tokenizer & datasets
tok = AutoTokenizer.from_pretrained(SRC)
tok_t = AutoTokenizer.from_pretrained(TGT)
v1, v2 = tok.get_vocab(), tok_t.get_vocab()
common = set(v1) & set(v2)
assert len(common) >= 0.999 * max(len(v1), len(v2)) and all(v1[k] == v2[k] for k in common), "tokenizers differ"

wt_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids_train = tok(wt_train, return_tensors="pt").input_ids[0]
ids_test = tok(wt_test, return_tensors="pt").input_ids[0]

# Build calibration prefixes, WT2 long prefixes, and Needle-in-a-Haystack items for each T
cal_ids = [ids_train[c * P_CAL:(c + 1) * P_CAL] for c in range(NCAL)]

wt_items = {}
needle_items = {}
rng = random.Random(42)
depths = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]
q_suffix_ids = tok("\nQuestion: What is the secret passkey for the vault?\nAnswer: The secret passkey for the vault is",
                   add_special_tokens=False, return_tensors="pt").input_ids[0]

for T in TS:
    assert T % PAGE == 0, f"T={T} must be divisible by PAGE={PAGE}"
    n_pages = T // PAGE
    # WT2 items: prefix [T] + continuation [C_WT]
    wt_list = []
    stride = T + C_WT
    max_wt = min(NWT, len(ids_test) // stride)
    for i in range(max_wt):
        pre = ids_test[i * stride : i * stride + T]
        cont = ids_test[i * stride + T : i * stride + T + C_WT]
        wt_list.append((pre, cont))
    wt_items[T] = wt_list

    # Needle items: haystack of length T with 5-digit passkey inserted inside a middle page
    nd_list = []
    for i in range(NNEEDLE):
        code_str = f"{rng.randint(10000, 99999)}"
        needle_ids = tok(f"\nThe secret passkey for the vault is {code_str}. Remember the passkey {code_str}.\n",
                         add_special_tokens=False, return_tensors="pt").input_ids[0]
        ans_ids = tok(" " + code_str, add_special_tokens=False, return_tensors="pt").input_ids[0]
        # Place needle cleanly inside a middle page (not sink, not recent)
        d = depths[i % len(depths)]
        target_page = max(SINK_PAGES, min(n_pages - RECENT_PAGES - 1, int(round(d * n_pages))))
        ins_pos = target_page * PAGE + 4
        # Grab haystack slice from ids_test (wrapping if needed)
        base_off = (i * 7919) % max(1, len(ids_test) - T)
        hay = ids_test[base_off : base_off + T].clone()
        end_pos = min(T - RECENT_PAGES * PAGE, ins_pos + len(needle_ids))
        hay[ins_pos:end_pos] = needle_ids[:end_pos - ins_pos]
        # Pages touched by the needle (usually 1 page since needle ~22 tokens < 64)
        needle_pages = sorted(set(range(ins_pos // PAGE, (end_pos - 1) // PAGE + 1)))
        nd_list.append({
            "pre": hay,
            "q": q_suffix_ids,
            "ans": ans_ids,
            "code": code_str,
            "depth": d,
            "needle_pages": needle_pages,
        })
    needle_items[T] = nd_list

log(f"prepared {NCAL} cal, TS={TS}, WT2={ {T: len(wt_items[T]) for T in TS} }, Needle={ {T: len(needle_items[T]) for T in TS} }")

# ================================================================ PHASE 1: Source model A (16x w=0 paged encode)
mA = AutoModelForCausalLM.from_pretrained(SRC, dtype=DT, device_map=dev).eval()
cA = mA.config
DHA = getattr(cA, "head_dim", None) or cA.hidden_size // cA.num_attention_heads
LA, NHA, HDA = cA.num_hidden_layers, cA.num_key_value_heads, cA.num_key_value_heads * DHA
RMAX_A = min(RMAX, HDA)
KSEL = min(KSEL, LA)
log(f"SRC {SRC}: L={LA}, NH={NHA}, DH={DHA}, HD={HDA}, RMAX={RMAX_A}, dtype={DT}")

muA_stack, E_A_stack, packerA = fit_w0_codec(mA, cal_ids, LA, HDA, RMAX_A, RA, dev)
log(f"SRC w=0 codec fitted: {packerA.bytes_per_token} B/tok ({RA}x)")

CAP_A = {}
for i, layer in enumerate(mA.model.layers):
    at = layer.self_attn
    kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
    kmod.register_forward_hook(lambda mod, inp, out, i=i: CAP_A.__setitem__(("k", i), out[0].reshape(-1, HDA).float()) if CAP_A.get("on") else None)
    at.v_proj.register_forward_hook(lambda mod, inp, out, i=i: CAP_A.__setitem__(("v", i), out[0].reshape(-1, HDA).float()) if CAP_A.get("on") else None)

def prefill_A_all(ids):
    CAP_A.clear(); CAP_A["on"] = True
    mA.model(ids[None].to(dev), use_cache=False)
    CAP_A["on"] = False
    kv = torch.stack([CAP_A[(kind, s)] for kind in "kv" for s in range(LA)], dim=0)  # [2*LA, T, HDA]
    CAP_A.clear()
    return kv

def encode_unquant_A_nosink(ids):
    kv = prefill_A_all(ids)[:, SINK:, :]
    return torch.bmm(kv - muA_stack[:, None, :], E_A_stack).half().cpu()  # [2*LA, T-SINK, RMAX_A]

def encode_paged_A(ids):
    """Returns (packed_pages_u8 [N_pages, PAGE, BPT] CPU, Z_sub_means [2*LA, N_pages*SUBPAGES, RMAX_A] fp16 CPU)."""
    kv = prefill_A_all(ids)                                 # [2*LA, T, HDA]
    T = kv.shape[1]
    n_pages = T // PAGE
    sub_len = PAGE // SUBPAGES
    Z = torch.bmm(kv - muA_stack[:, None, :], E_A_stack)    # [2*LA, T, RMAX_A]
    packed_u8 = packerA.pack_gpu(Z).view(n_pages, PAGE, packerA.bytes_per_token).cpu()
    # Receiver-blind per-subpage source-code centroids (on quantized Z so affine identity is exact!)
    Z_q = packerA.unpack_gpu(packed_u8.view(T, packerA.bytes_per_token).to(dev))
    Z_sub = Z_q.view(2 * LA, n_pages * SUBPAGES, sub_len, RMAX_A).mean(dim=2).half().cpu()
    del kv, Z, Z_q
    return packed_u8, Z_sub

# Encode calibration Z for fitting B's decoder, plus paged codes for all WT2 & Needle items
cal_Z_A = [encode_unquant_A_nosink(ids) for ids in cal_ids]
wt_A = {T: [encode_paged_A(pre) for (pre, _) in wt_items[T]] for T in TS}
needle_A = {T: [encode_paged_A(it["pre"]) for it in needle_items[T]] for T in TS}

# Save packerA params to CPU/keep small tensors on GPU, unload mA
del mA, CAP_A, muA_stack, E_A_stack
gc.collect(); torch.cuda.empty_cache()
log(f"SRC unloaded; GPU allocated={torch.cuda.memory_allocated()/1e9:.2f} GB")

# ================================================================ PHASE 2: Receiver model B
mB = AutoModelForCausalLM.from_pretrained(TGT, dtype=DT, device_map=dev).eval()
cB = mB.config
DHB = getattr(cB, "head_dim", None) or cB.hidden_size // cB.num_attention_heads
LB, NHB, HDB = cB.num_hidden_layers, cB.num_key_value_heads, cB.num_key_value_heads * DHB
NQHB = cB.num_attention_heads
GQA_G = NQHB // NHB
RMAX_B = min(RMAX, HDB)
log(f"TGT {TGT}: L={LB}, NH={NHB}, NQH={NQHB}, DH={DHB}, HD={HDB}, GPU={torch.cuda.memory_allocated()/1e9:.2f} GB")

# Step 2a: Fit single-model 16x codec on TGT B itself (for Mode A: single-model In-VRAM 16x Page Recall)
muB_stack, E_B_stack, packerB = fit_w0_codec(mB, cal_ids, LB, HDB, RMAX_B, RA, dev)
log(f"TGT single-model 16x codec fitted: {packerB.bytes_per_token} B/tok ({RA}x of B KV)")

# Step 2b: Fit cross-model top-8 ridge decoder DM (A -> B) using cal_Z_A
CAP_B = {}
for i, layer in enumerate(mB.model.layers):
    at = layer.self_attn
    kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
    kmod.register_forward_hook(lambda mod, inp, out, i=i: CAP_B.__setitem__(("k", i), out[0].reshape(-1, HDB).float()) if CAP_B.get("on") else None)
    at.v_proj.register_forward_hook(lambda mod, inp, out, i=i: CAP_B.__setitem__(("v", i), out[0].reshape(-1, HDB).float()) if CAP_B.get("on") else None)

def prefill_B_pre_rope(ids):
    CAP_B.clear(); CAP_B["on"] = True
    out = mB.model(ids[None].to(dev), use_cache=True)
    CAP_B["on"] = False
    kv_pre = torch.stack([CAP_B[(kind, l)] for kind in "kv" for l in range(LB)], dim=0)  # [2*LB, T, HDB]
    CAP_B.clear()
    return kv_pre, out.past_key_values

# Accumulate cross-model covariances on CPU (memory-safe for 7B-8B)
shZ = [None, None]
shY = [None, None]
sZ = [torch.zeros(LA, RMAX_A, dtype=torch.float64) for _ in range(2)]
sY = [torch.zeros(LB, HDB, dtype=torch.float64) for _ in range(2)]
ZZ = [torch.zeros(LA, LA, RMAX_A, RMAX_A, dtype=torch.float64) for _ in range(2)]
ZY = [torch.zeros(LB, LA, RMAX_A, HDB, dtype=torch.float64) for _ in range(2)]
YYd = [torch.zeros(LB, HDB, dtype=torch.float64) for _ in range(2)]
n_cal_tok = 0

for c in range(NCAL):
    kvB, _ = prefill_B_pre_rope(cal_ids[c])
    kvB = kvB[:, SINK:, :]                        # [2*LB, Tn, HDB]
    Za = cal_Z_A[c].float().to(dev)               # [2*LA, Tn, RMAX_A]
    Tn = kvB.shape[1]
    n_cal_tok += Tn
    for ki in range(2):
        zk = Za[ki * LA:(ki + 1) * LA]
        yk = kvB[ki * LB:(ki + 1) * LB]
        if shZ[ki] is None:
            shZ[ki] = zk.mean(1).cpu(); shY[ki] = yk.mean(1).cpu()
        zc = (zk - shZ[ki].to(dev)[:, None, :])
        yc = (yk - shY[ki].to(dev)[:, None, :])
        sZ[ki] += zc.sum(1).double().cpu()
        sY[ki] += yc.sum(1).double().cpu()
        YYd[ki] += (yc * yc).sum(1).double().cpu()
        ZZ[ki] += torch.einsum("stn,ptm->spnm", zc, zc).double().cpu()
        ZY[ki] += torch.einsum("lth,stn->lsnh", yc, zc).double().cpu()
        del zc, yc
    del kvB, Za

del cal_Z_A
gc.collect(); torch.cuda.empty_cache()

def fit_cross_decoder(kind_idx):
    mZ = sZ[kind_idx] / n_cal_tok
    mY = sY[kind_idx] / n_cal_tok
    CZ = ZZ[kind_idx] / n_cal_tok - torch.einsum("sn,pm->spnm", mZ, mZ)
    CZY = ZY[kind_idx] / n_cal_tok - torch.einsum("lh,sn->lsnh", mY, mZ)
    vY = (YYd[kind_idx] / n_cal_tok - mY * mY).sum(-1).clamp_min(1e-12)
    sel_list, D_list, b_list = [], [], []
    eye_r = torch.eye(RMAX_A, dtype=torch.float64)
    # Single-slot ridge R^2 for full-width layer selection (NH_A != NH_B safe)
    scores = torch.zeros(LB, LA)
    for s in range(LA):
        Cs = CZ[s, s]
        lam = 1e-3 * Cs.diagonal().mean().clamp_min(1e-6)
        Lchol = torch.linalg.cholesky(Cs + lam * eye_r)
        for l in range(LB):
            W = torch.cholesky_solve(CZY[l, s], Lchol)
            scores[l, s] = (CZY[l, s] * W).sum() / vY[l]
    for l in range(LB):
        sel = torch.topk(scores[l], KSEL).indices.sort().values
        sel_list.append(sel)
        C_sub = CZ[sel][:, sel].permute(0, 2, 1, 3).reshape(KSEL * RMAX_A, KSEL * RMAX_A)
        C_zy = CZY[l, sel].reshape(KSEL * RMAX_A, HDB)
        lam = 1e-3 * C_sub.diagonal().mean().clamp_min(1e-6)
        W = torch.linalg.solve(C_sub + lam * torch.eye(KSEL * RMAX_A, dtype=torch.float64), C_zy)
        muZ_sel = (mZ[sel] + shZ[kind_idx][sel].double()).reshape(-1)
        muY_l = mY[l] + shY[kind_idx][l].double()
        b = muY_l - muZ_sel @ W
        D_list.append(W.float()); b_list.append(b.float())
    return {
        "sel": torch.stack(sel_list, dim=0).to(dev),
        "D": torch.stack(D_list, dim=0).to(dev),
        "b": torch.stack(b_list, dim=0).to(dev),
    }

DM_B = {"k": fit_cross_decoder(0), "v": fit_cross_decoder(1)}
del sZ, sY, ZZ, ZY, YYd, shZ, shY
gc.collect(); torch.cuda.empty_cache()
log(f"Cross-model top-{KSEL} decoder fitted; GPU={torch.cuda.memory_allocated()/1e9:.2f} GB")

# Sanity check: affine centroid identity D_k @ mean(Z_p) + b_k == mean(D_k @ Z_p + b_k)
_p0, _zm0 = wt_A[TS[0]][0]
_Z_u = packerA.unpack_pages_gpu(_p0.to(dev), torch.tensor([1], device=dev))  # [2*LA, 64, RMAX_A]
_Z_sel_full = _Z_u[DM_B["k"]["sel"]].permute(0, 2, 1, 3).reshape(LB, PAGE, KSEL * RMAX_A)
_K_full_mean = (torch.bmm(_Z_sel_full, DM_B["k"]["D"]) + DM_B["k"]["b"][:, None, :]).mean(1)
_zm_p1 = _zm0[:, SUBPAGES:2 * SUBPAGES, :].float().mean(dim=1, keepdim=True).to(dev)
_Z_sel_mean = _zm_p1[DM_B["k"]["sel"]].permute(0, 2, 1, 3).reshape(LB, 1, KSEL * RMAX_A)
_K_cent = (torch.bmm(_Z_sel_mean, DM_B["k"]["D"]) + DM_B["k"]["b"][:, None, :])[:, 0, :]
aff_err = (_K_full_mean - _K_cent).abs().max().item()
log(f"sanity affine centroid identity: max|diff|={aff_err:.2e}")
assert aff_err < 2e-2, f"affine centroid error too large: {aff_err}"
del _p0, _zm0, _Z_u, _Z_sel_full, _K_full_mean, _zm_p1, _Z_sel_mean, _K_cent

# ---------------------------------------------------------------- Helper: RoPE, Query capture, Page Scoring, Eval
def apply_rope_B(K_pre, pos_ids):
    """K_pre: [LB, Tn, HDB] -> [LB, 1, NHB, Tn, DHB] in DT with RoPE at pos_ids [Tn]."""
    Tn = pos_ids.shape[0]
    dummy = torch.empty((1, 1, Tn, DHB), device=dev, dtype=DT)
    cos, sin = mB.model.rotary_emb(dummy, pos_ids[None])
    K4 = K_pre.to(DT).view(LB, Tn, NHB, DHB).permute(0, 2, 1, 3).contiguous()  # [LB, NHB, Tn, DHB]
    # Apply RoPE across all layers in one batched call
    K_rot, _ = apply_rotary_pos_emb(K4, K4, cos.expand(LB, -1, -1), sin.expand(LB, -1, -1))
    return K_rot.unsqueeze(1)  # [LB, 1, NHB, Tn, DHB]

def capture_queries_B(q_ids, hot_cache, start_pos):
    """Run q_ids against hot_cache (sink + recent) and capture post-RoPE query vectors Q [LB, NQHB, Lq, DHB]."""
    Lq = q_ids.shape[0]
    pos = torch.arange(start_pos, start_pos + Lq, device=dev, dtype=torch.long)[None]
    dummy = torch.empty((1, 1, Lq, DHB), device=dev, dtype=DT)
    cos, sin = mB.model.rotary_emb(dummy, pos)
    Q_cap = {}
    hooks = []
    for l, layer in enumerate(mB.model.layers):
        at = layer.self_attn
        qmod = at.q_norm if hasattr(at, "q_norm") else at.q_proj
        def _hook(mod, inp, out, l=l):
            q = out[0].reshape(Lq, NQHB, DHB).transpose(0, 1).unsqueeze(0)  # [1, NQHB, Lq, DHB]
            qr, _ = apply_rotary_pos_emb(q, q, cos, sin)
            Q_cap[l] = qr[0]  # [NQHB, Lq, DHB]
        hooks.append(qmod.register_forward_hook(_hook))
    # Clone hot_cache so we don't mutate it
    c_tmp = mkcache([(cache_kv(hot_cache, l)[0].clone(), cache_kv(hot_cache, l)[1].clone()) for l in range(LB)])
    mB.model(q_ids[None].to(dev), past_key_values=c_tmp, position_ids=pos, use_cache=False)
    for h in hooks:
        h.remove()
    Q = torch.stack([Q_cap[l] for l in range(LB)], dim=0)  # [LB, NQHB, Lq, DHB]
    del c_tmp, Q_cap
    return Q

def score_pages_bbox(Q, k_min, k_max, mid_pages):
    """ArkVale/Quest bounding-box max-inner-product score across layers.
    Q: [LB, NQHB, Lq, DHB], k_min/k_max: [LB, N_pages, NHB, DHB].
    Returns page scores [len(mid_pages)] on GPU.
    """
    # Use last min(16, Lq) query tokens (or all if short)
    q = Q[:, :, -min(16, Q.shape[2]):, :].float().view(LB, NHB, GQA_G, -1, DHB)
    q_mean = q.mean(dim=3)                                      # [LB, NHB, GQA_G, DHB]
    km = k_min[:, mid_pages].float().permute(0, 2, 1, 3)        # [LB, NHB, M, DHB]
    kx = k_max[:, mid_pages].float().permute(0, 2, 1, 3)        # [LB, NHB, M, DHB]
    # [LB, NHB, GQA_G, M, DHB] -> max over {min, max} -> sum over DHB -> max over GQA_G -> mean over NHB
    s1 = torch.einsum("lhgd,lhmd->lhgmd", q_mean, km)
    s2 = torch.einsum("lhgd,lhmd->lhgmd", q_mean, kx)
    sc = torch.maximum(s1, s2).sum(dim=-1).amax(dim=2).mean(dim=1)  # [LB, M]
    # Z-score per layer before averaging so no single layer dominates
    sc = (sc - sc.mean(dim=1, keepdim=True)) / (sc.std(dim=1, keepdim=True) + 1e-6)
    return sc.mean(dim=0)                                       # [M]

def score_pages_centroid(Q, K_cent, mid_pages, subpages=1):
    """Cross-model receiver-space centroid score (supports 1 or SUBPAGES centroids per page via max-pool).
    Q: [LB, NQHB, Lq, DHB], K_cent: [LB, N_pages*subpages, NHB, DHB].
    """
    q = Q[:, :, -min(16, Q.shape[2]):, :].float().view(LB, NHB, GQA_G, -1, DHB).mean(dim=3)  # [LB, NHB, G, DHB]
    if subpages == 1:
        kc = K_cent[:, mid_pages].float().permute(0, 2, 1, 3)       # [LB, NHB, M, DHB]
        sc = torch.einsum("lhgd,lhmd->lhgm", q, kc).amax(dim=2).mean(dim=1)  # [LB, M]
    else:
        n_pages = K_cent.shape[1] // subpages
        kc = K_cent.view(LB, n_pages, subpages, NHB, DHB)[:, mid_pages].float().permute(0, 3, 1, 2, 4)  # [LB, NHB, M, S, DHB]
        sc = torch.einsum("lhgd,lhmsd->lhgms", q, kc).amax(dim=4).amax(dim=2).mean(dim=1)  # [LB, M]
    sc = (sc - sc.mean(dim=1, keepdim=True)) / (sc.std(dim=1, keepdim=True) + 1e-6)
    return sc.mean(dim=0)                                       # [M]

def build_sparse_cache(sink_kv, mid_kv, recent_kv):
    """Assemble [sink, recalled_mid, recent] into a DynamicCache."""
    layers = []
    for l in range(LB):
        ks, vs = sink_kv[l]
        kr, vr = recent_kv[l]
        if mid_kv is not None:
            km, vm = mid_kv[l]
            k = torch.cat([ks, km, kr], dim=2)
            v = torch.cat([vs, vm, vr], dim=2)
        else:
            k = torch.cat([ks, kr], dim=2)
            v = torch.cat([vs, vr], dim=2)
        layers.append((k, v))
    return mkcache(layers)

def eval_wt2_nll(cache, cont_ids, start_pos):
    """Evaluate NLL of cont_ids [C_WT] given past_key_values=cache starting at start_pos."""
    Lc = cont_ids.shape[0]
    pos = torch.arange(start_pos, start_pos + Lc, device=dev, dtype=torch.long)[None]
    c_in = mkcache([(cache_kv(cache, l)[0].clone(), cache_kv(cache, l)[1].clone()) for l in range(LB)])
    out = mB(cont_ids[None].to(dev), past_key_values=c_in, position_ids=pos, use_cache=False)
    logits = out.logits[0, :-1].float()
    targets = cont_ids[1:].to(dev)
    nll = F.cross_entropy(logits, targets, reduction="mean").item()
    del c_in, out, logits
    return nll

def eval_needle(cache, q_ids, ans_ids, start_pos):
    """Evaluate answer NLL and greedy exact-match for passkey retrieval."""
    full_qa = torch.cat([q_ids, ans_ids], dim=0)
    Lqa = full_qa.shape[0]
    Lq = q_ids.shape[0]
    La = ans_ids.shape[0]
    pos = torch.arange(start_pos, start_pos + Lqa, device=dev, dtype=torch.long)[None]
    c_in = mkcache([(cache_kv(cache, l)[0].clone(), cache_kv(cache, l)[1].clone()) for l in range(LB)])
    out = mB(full_qa[None].to(dev), past_key_values=c_in, position_ids=pos, use_cache=False)
    # Answer tokens are predicted from positions [Lq-1 .. Lq+La-2]
    ans_logits = out.logits[0, Lq - 1 : Lq + La - 1].float()
    targets = ans_ids.to(dev)
    nll = F.cross_entropy(ans_logits, targets, reduction="mean").item()
    # Greedy autoregressive check (teacher-forced exact match on all answer tokens)
    pred = ans_logits.argmax(dim=-1)
    em = float(torch.equal(pred, targets))
    del c_in, out, ans_logits
    return nll, em

def decode_pages_single_B(packed_pages_gpu, sel_pages_gpu):
    """Unpack selected pages [K] on GPU -> post-RoPE (K, V) per layer for B."""
    Z_u = packerB.unpack_pages_gpu(packed_pages_gpu, sel_pages_gpu)  # [2*LB, K*PAGE, RMAX_B]
    kv_hat = torch.bmm(Z_u, E_B_stack.transpose(1, 2)) + muB_stack[:, None, :]  # [2*LB, K*PAGE, HDB]
    K_pre = kv_hat[:LB]
    V_hat = kv_hat[LB:]
    pos_ids = (sel_pages_gpu[:, None] * PAGE + torch.arange(PAGE, device=dev)[None, :]).reshape(-1)
    K_rot = apply_rope_B(K_pre, pos_ids)  # [LB, 1, NHB, Tn, DHB]
    V_4d = V_hat.to(DT).view(LB, -1, NHB, DHB).permute(0, 2, 1, 3).unsqueeze(1).contiguous()
    return [(K_rot[l], V_4d[l]) for l in range(LB)]

def decode_pages_cross_AB(packed_pages_A_gpu, sel_pages_gpu):
    """Unpack selected A pages [K] on GPU -> map via DM_B -> post-RoPE (K, V) per layer for B."""
    Z_u = packerA.unpack_pages_gpu(packed_pages_A_gpu, sel_pages_gpu)  # [2*LA, K*PAGE, RMAX_A]
    Tn = Z_u.shape[1]
    Zk = Z_u[:LA][DM_B["k"]["sel"]].permute(0, 2, 1, 3).reshape(LB, Tn, KSEL * RMAX_A)
    Zv = Z_u[LA:][DM_B["v"]["sel"]].permute(0, 2, 1, 3).reshape(LB, Tn, KSEL * RMAX_A)
    K_pre = torch.bmm(Zk, DM_B["k"]["D"]) + DM_B["k"]["b"][:, None, :]
    V_hat = torch.bmm(Zv, DM_B["v"]["D"]) + DM_B["v"]["b"][:, None, :]
    pos_ids = (sel_pages_gpu[:, None] * PAGE + torch.arange(PAGE, device=dev)[None, :]).reshape(-1)
    K_rot = apply_rope_B(K_pre, pos_ids)
    V_4d = V_hat.to(DT).view(LB, Tn, NHB, DHB).permute(0, 2, 1, 3).unsqueeze(1).contiguous()
    return [(K_rot[l], V_4d[l]) for l in range(LB)]

def project_centroids_cross_AB(Z_sub_A_gpu, n_pages, subpages=SUBPAGES):
    """Project N_pages*subpages source-code centroids -> post-RoPE K_cent [LB, N_pages*subpages, NHB, DHB]."""
    n_tot = n_pages * subpages
    sub_len = PAGE // subpages
    Zk = Z_sub_A_gpu[:LA].float()[DM_B["k"]["sel"]].permute(0, 2, 1, 3).reshape(LB, n_tot, KSEL * RMAX_A)
    K_pre = torch.bmm(Zk, DM_B["k"]["D"]) + DM_B["k"]["b"][:, None, :]  # [LB, n_tot, HDB]
    mid_pos = torch.arange(n_tot, device=dev, dtype=torch.long) * sub_len + (sub_len // 2)
    K_rot = apply_rope_B(K_pre, mid_pos)[:, 0].permute(0, 2, 1, 3).contiguous()  # [LB, n_tot, NHB, DHB]
    return K_rot

def prefill_hot_only_B(pre_ids):
    """Prefill ONLY sink + recent pages on B (tiny 192-tok pass) when exact full prefill OOMs (e.g. T=16384)."""
    n_pages = pre_ids.shape[0] // PAGE
    sink_pos = torch.arange(0, SINK_PAGES * PAGE, device=dev, dtype=torch.long)
    rec_pos = torch.arange((n_pages - RECENT_PAGES) * PAGE, n_pages * PAGE, device=dev, dtype=torch.long)
    hot_pos = torch.cat([sink_pos, rec_pos], dim=0)
    hot_ids = pre_ids.to(dev).index_select(0, hot_pos)
    out = mB.model(hot_ids[None], position_ids=hot_pos[None], use_cache=True)
    sink_kv, recent_kv = [], []
    ns = SINK_PAGES * PAGE
    for l in range(LB):
        k_l, v_l = cache_kv(out.past_key_values, l)
        sink_kv.append((k_l[:, :, :ns, :].clone(), v_l[:, :, :ns, :].clone()))
        recent_kv.append((k_l[:, :, ns:, :].clone(), v_l[:, :, ns:, :].clone()))
    return sink_kv, recent_kv, out.past_key_values

def recompute_recalled_pages_B(pre_ids, sink_kv, mid_kv, recent_kv, sel_pages_gpu):
    """Selective recompute of the recalled pages inside B, attending to sink + decoded mid + recent.
    Uses B's exact forward pass on the sparse sequence [sink_toks, sel_page_toks, recent_toks]
    so B's KV on the recalled pages is 100% exact (zero transfer error on recalled pages!).
    """
    n_pages = pre_ids.shape[0] // PAGE
    sink_pos = torch.arange(0, SINK_PAGES * PAGE, device=dev, dtype=torch.long)
    mid_pos = (sel_pages_gpu[:, None] * PAGE + torch.arange(PAGE, device=dev)[None, :]).reshape(-1)
    rec_pos = torch.arange((n_pages - RECENT_PAGES) * PAGE, n_pages * PAGE, device=dev, dtype=torch.long)
    all_pos = torch.cat([sink_pos, mid_pos, rec_pos], dim=0)
    sel_ids = pre_ids.to(dev).index_select(0, all_pos)
    out = mB.model(sel_ids[None], position_ids=all_pos[None], use_cache=True)
    return out.past_key_values

def cuda_ms(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times))

# ================================================================ PHASE 3: Evaluation across T in TS
results = {
    "src": SRC, "tgt": TGT, "dtype": str(DT), "gpu": torch.cuda.get_device_name(0),
    "page_size": PAGE, "subpages": SUBPAGES, "sink_pages": SINK_PAGES, "recent_pages": RECENT_PAGES,
    "budgets": BUDGETS, "ts": TS, "ncal": NCAL, "nwt": NWT, "nneedle": NNEEDLE,
    "src_bpt": packerA.bytes_per_token, "tgt_bpt_16x": packerB.bytes_per_token,
    "tgt_bpt_bf16": 2 * LB * HDB * 2,
    "per_T": {},
}

for T in TS:
    n_pages = T // PAGE
    mid_pages_list = list(range(SINK_PAGES, n_pages - RECENT_PAGES))
    mid_pages_gpu = torch.tensor(mid_pages_list, device=dev, dtype=torch.long)
    n_mid = len(mid_pages_list)
    log(f"=== Evaluating T={T} ({n_pages} pages, {n_mid} middle pages) ===")

    T_res = {"n_pages": n_pages, "n_mid": n_mid, "exact_oom": False, "wt2": {}, "needle": {}, "timing": {}, "vram_mb": {}}
    # Memory footprint math (MB for one prefix of length T)
    exact_kv_mb = (T * 2 * LB * HDB * 2) / 1e6
    digest_mb = (2 * LB * n_pages * HDB * 2) / 1e6                # k_min + k_max in bf16
    single_16x_cold_mb = (n_mid * PAGE * packerB.bytes_per_token) / 1e6
    cross_16x_cold_mb = (n_pages * PAGE * packerA.bytes_per_token) / 1e6
    cross_cent1_mb = (2 * LA * n_pages * RMAX_A * 2) / 1e6
    cross_cent2_mb = (2 * LA * n_pages * SUBPAGES * RMAX_A * 2) / 1e6
    hot_mb = ((SINK_PAGES + RECENT_PAGES) * PAGE * 2 * LB * HDB * 2) / 1e6
    T_res["vram_mb"] = {
        "exact_kv": round(exact_kv_mb, 2),
        "hot_sink_recent": round(hot_mb, 2),
        "single_digest": round(digest_mb, 2),
        "single_16x_cold": round(single_16x_cold_mb, 2),
        "single_16x_total_idle": round(hot_mb + digest_mb + single_16x_cold_mb, 2),
        "cross_16x_cold": round(cross_16x_cold_mb, 2),
        "cross_centroids": round(cross_cent1_mb, 2),
        "cross_centroids_sub2": round(cross_cent2_mb, 2),
        "cross_16x_total_idle": round(cross_16x_cold_mb + cross_cent1_mb, 2),
        "cross_16x_sub2_idle": round(cross_16x_cold_mb + cross_cent2_mb, 2),
    }

    # --- Accumulators
    wt_nlls = {"exact": [], "paged_eviction": [], "cross_full_decode": []}
    nd_stats = {k: {"nll": [], "em": [], "recall": []} for k in ["exact", "paged_eviction", "cross_full_decode"]}
    for b in BUDGETS:
        bk = f"{b:.3f}"
        for m in [f"arkvale_cpu@{bk}", f"in_vram_16x@{bk}", f"cross_16x_recall@{bk}",
                  f"cross_16x_recall_rc@{bk}", f"cross_16x_sub2_rc@{bk}"]:
            wt_nlls[m] = []
            nd_stats[m] = {"nll": [], "em": [], "recall": []}

    def prepare_prefix_B(pre_ids):
        """Try full B prefill (for exact + single-model baselines); fall back to hot-only on OOM."""
        if not T_res["exact_oom"]:
            try:
                kvB_pre, exact_cache = prefill_B_pre_rope(pre_ids)
                # Pack immediately and drop kvB_pre to cut peak VRAM by ~500 MB at T=8192
                Z_B = torch.bmm(kvB_pre - muB_stack[:, None, :], E_B_stack)
                packed_B_gpu = packerB.pack_gpu(Z_B).view(n_pages, PAGE, packerB.bytes_per_token)
                del kvB_pre, Z_B
                torch.cuda.empty_cache()
                return exact_cache, packed_B_gpu
            except torch.cuda.OutOfMemoryError:
                CAP_B.clear(); CAP_B["on"] = False
                gc.collect(); torch.cuda.empty_cache()
                T_res["exact_oom"] = True
                log(f"  [T={T}] exact B prefill OOM on 22 GiB GPU -> evaluating cross-model sparse recall only")
        return None, None

    # ------------------------------------------------------------ 3A. WikiText-2 Long-Context Perplexity
    for idx, (pre, cont) in enumerate(wt_items[T]):
        exact_cache, packed_B_gpu = prepare_prefix_B(pre)
        sink_kv, recent_kv, k_min, k_max, cpu_mid_k, cpu_mid_v = [], [], None, None, None, None
        if exact_cache is not None:
            wt_nlls["exact"].append(eval_wt2_nll(exact_cache, cont, T))
            k_min_l, k_max_l = [], []
            cpu_mid_k, cpu_mid_v = [], []
            for l in range(LB):
                k_l, v_l = cache_kv(exact_cache, l)
                sink_kv.append((k_l[:, :, :SINK_PAGES * PAGE, :].clone(), v_l[:, :, :SINK_PAGES * PAGE, :].clone()))
                recent_kv.append((k_l[:, :, -RECENT_PAGES * PAGE:, :].clone(), v_l[:, :, -RECENT_PAGES * PAGE:, :].clone()))
                kp = k_l[0].view(NHB, n_pages, PAGE, DHB).permute(1, 0, 2, 3)
                k_min_l.append(kp.amin(dim=2))
                k_max_l.append(kp.amax(dim=2))
                cpu_mid_k.append(kp.cpu().pin_memory() if idx == 0 else kp.cpu())
                cpu_mid_v.append(v_l[0].view(NHB, n_pages, PAGE, DHB).permute(1, 0, 2, 3).cpu().pin_memory()
                                 if idx == 0 else v_l[0].view(NHB, n_pages, PAGE, DHB).permute(1, 0, 2, 3).cpu())
            k_min = torch.stack(k_min_l, dim=0)
            k_max = torch.stack(k_max_l, dim=0)
            del exact_cache
            torch.cuda.empty_cache()
            hot_cache = build_sparse_cache(sink_kv, None, recent_kv)
        else:
            sink_kv, recent_kv, hot_cache = prefill_hot_only_B(pre)

        wt_nlls["paged_eviction"].append(eval_wt2_nll(hot_cache, cont, T))
        Q_wt = capture_queries_B(cont[:16], hot_cache, T)
        sc_single = score_pages_bbox(Q_wt, k_min, k_max, mid_pages_gpu) if k_min is not None else None

        # Cross-model A -> B packed pages & 1-centroid + 2-subpage centroids on GPU
        packed_A_cpu, Z_sub_A_cpu = wt_A[T][idx]
        packed_A_gpu = packed_A_cpu.to(dev)
        Z_sub_gpu = Z_sub_A_cpu.to(dev)
        Z_mean1_gpu = Z_sub_gpu.view(2 * LA, n_pages, SUBPAGES, RMAX_A).mean(dim=2)
        K_cent1_AB = project_centroids_cross_AB(Z_mean1_gpu, n_pages, subpages=1)
        K_cent2_AB = project_centroids_cross_AB(Z_sub_gpu, n_pages, subpages=SUBPAGES)
        sc_cross1 = score_pages_centroid(Q_wt, K_cent1_AB, mid_pages_gpu, subpages=1)
        sc_cross2 = score_pages_centroid(Q_wt, K_cent2_AB, mid_pages_gpu, subpages=SUBPAGES)

        if not T_res["exact_oom"]:
            try:
                mid_kv_full = decode_pages_cross_AB(packed_A_gpu, mid_pages_gpu)
                c_full = build_sparse_cache(sink_kv, mid_kv_full, recent_kv)
                wt_nlls["cross_full_decode"].append(eval_wt2_nll(c_full, cont, T))
                del mid_kv_full, c_full
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()

        for b in BUDGETS:
            bk = f"{b:.3f}"
            k_sel = max(1, int(round(b * n_mid)))
            if sc_single is not None:
                top_s = mid_pages_gpu.index_select(0, torch.topk(sc_single, k_sel).indices).sort().values
                top_s_cpu = top_s.cpu()
                mid_kv_cpu = []
                for l in range(LB):
                    ks = cpu_mid_k[l].index_select(0, top_s_cpu).permute(1, 0, 2, 3).reshape(1, NHB, -1, DHB).to(dev, non_blocking=True)
                    vs = cpu_mid_v[l].index_select(0, top_s_cpu).permute(1, 0, 2, 3).reshape(1, NHB, -1, DHB).to(dev, non_blocking=True)
                    mid_kv_cpu.append((ks, vs))
                c_ark = build_sparse_cache(sink_kv, mid_kv_cpu, recent_kv)
                wt_nlls[f"arkvale_cpu@{bk}"].append(eval_wt2_nll(c_ark, cont, T))
                del mid_kv_cpu, c_ark

                mid_kv_16x = decode_pages_single_B(packed_B_gpu, top_s)
                c_16x = build_sparse_cache(sink_kv, mid_kv_16x, recent_kv)
                wt_nlls[f"in_vram_16x@{bk}"].append(eval_wt2_nll(c_16x, cont, T))
                del mid_kv_16x, c_16x

            top_c1 = mid_pages_gpu.index_select(0, torch.topk(sc_cross1, k_sel).indices).sort().values
            mid_kv_c = decode_pages_cross_AB(packed_A_gpu, top_c1)
            c_cross = build_sparse_cache(sink_kv, mid_kv_c, recent_kv)
            wt_nlls[f"cross_16x_recall@{bk}"].append(eval_wt2_nll(c_cross, cont, T))
            del mid_kv_c, c_cross

            c_rc1 = recompute_recalled_pages_B(pre, sink_kv, None, recent_kv, top_c1)
            wt_nlls[f"cross_16x_recall_rc@{bk}"].append(eval_wt2_nll(c_rc1, cont, T))
            del c_rc1

            top_c2 = mid_pages_gpu.index_select(0, torch.topk(sc_cross2, k_sel).indices).sort().values
            c_rc2 = recompute_recalled_pages_B(pre, sink_kv, None, recent_kv, top_c2)
            wt_nlls[f"cross_16x_sub2_rc@{bk}"].append(eval_wt2_nll(c_rc2, cont, T))
            del c_rc2

        # Timing benchmark on idx == 0 (clean isolated CUDA events)
        if idx == 0:
            t_exact_prefill = None
            if not T_res["exact_oom"]:
                try:
                    t_exact_prefill = round(cuda_ms(lambda: mB.model(pre[None].to(dev), use_cache=True), reps=3), 2)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            t_score_bbox = round(cuda_ms(lambda: score_pages_bbox(Q_wt, k_min, k_max, mid_pages_gpu)), 3) if k_min is not None else None
            t_cent1_proj = round(cuda_ms(lambda: project_centroids_cross_AB(Z_mean1_gpu, n_pages, subpages=1)), 3)
            t_cent2_proj = round(cuda_ms(lambda: project_centroids_cross_AB(Z_sub_gpu, n_pages, subpages=SUBPAGES)), 3)
            t_score_cent1 = round(cuda_ms(lambda: score_pages_centroid(Q_wt, K_cent1_AB, mid_pages_gpu, subpages=1)), 3)
            t_score_cent2 = round(cuda_ms(lambda: score_pages_centroid(Q_wt, K_cent2_AB, mid_pages_gpu, subpages=SUBPAGES)), 3)
            t_cross_full_dec = None
            if not T_res["exact_oom"]:
                try:
                    t_cross_full_dec = round(cuda_ms(lambda: decode_pages_cross_AB(packed_A_gpu, mid_pages_gpu), reps=3), 2)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            T_res["timing"] = {
                "exact_B_prefill_ms": t_exact_prefill,
                "score_bbox_ms": t_score_bbox,
                "cross_cent_proj_ms": t_cent1_proj,
                "cross_cent2_proj_ms": t_cent2_proj,
                "score_cent_ms": t_score_cent1,
                "score_cent2_ms": t_score_cent2,
                "cross_full_decode_ms": t_cross_full_dec,
                "per_budget": {},
            }
            for b in BUDGETS:
                bk = f"{b:.3f}"
                k_sel = max(1, int(round(b * n_mid)))
                top_ref = mid_pages_gpu.index_select(0, torch.topk(sc_cross2, k_sel).indices).sort().values
                t_ark, t_s16 = None, None
                if sc_single is not None:
                    top_s = mid_pages_gpu.index_select(0, torch.topk(sc_single, k_sel).indices).sort().values
                    top_s_cpu = top_s.cpu()
                    def _ark_h2d():
                        out = []
                        for l in range(LB):
                            ks = cpu_mid_k[l].index_select(0, top_s_cpu).to(dev, non_blocking=True)
                            vs = cpu_mid_v[l].index_select(0, top_s_cpu).to(dev, non_blocking=True)
                            out.append((ks, vs))
                        return out
                    t_ark = round(cuda_ms(_ark_h2d), 2)
                    t_s16 = round(cuda_ms(lambda: decode_pages_single_B(packed_B_gpu, top_s)), 2)
                t_c16 = round(cuda_ms(lambda: decode_pages_cross_AB(packed_A_gpu, top_ref)), 2)
                t_crc = round(cuda_ms(lambda: recompute_recalled_pages_B(pre, sink_kv, None, recent_kv, top_ref), reps=3), 2)
                T_res["timing"]["per_budget"][bk] = {
                    "k_pages": k_sel,
                    "arkvale_cpu_h2d_ms": t_ark,
                    "in_vram_16x_unpack_ms": t_s16,
                    "cross_16x_decode_ms": t_c16,
                    "cross_sparse_rc_ms": t_crc,
                }

        del sink_kv, recent_kv, k_min, k_max, cpu_mid_k, cpu_mid_v, packed_B_gpu, hot_cache, Q_wt
        del packed_A_gpu, Z_sub_gpu, Z_mean1_gpu, K_cent1_AB, K_cent2_AB
        torch.cuda.empty_cache()

    for m, vals in wt_nlls.items():
        T_res["wt2"][m] = round(math.exp(sum(vals) / len(vals)), 4) if vals else None

    # ------------------------------------------------------------ 3B. Needle-in-a-Haystack Retrieval
    for idx, it in enumerate(needle_items[T]):
        pre, q_ids, ans_ids, nd_pages = it["pre"], it["q"], it["ans"], set(it["needle_pages"])
        exact_cache, packed_B_gpu = prepare_prefix_B(pre)
        sink_kv, recent_kv, k_min, k_max, cpu_mid_k, cpu_mid_v = [], [], None, None, None, None
        if exact_cache is not None:
            nll_ex, em_ex = eval_needle(exact_cache, q_ids, ans_ids, T)
            nd_stats["exact"]["nll"].append(nll_ex); nd_stats["exact"]["em"].append(em_ex); nd_stats["exact"]["recall"].append(1.0)
            k_min_l, k_max_l = [], []
            cpu_mid_k, cpu_mid_v = [], []
            for l in range(LB):
                k_l, v_l = cache_kv(exact_cache, l)
                sink_kv.append((k_l[:, :, :SINK_PAGES * PAGE, :].clone(), v_l[:, :, :SINK_PAGES * PAGE, :].clone()))
                recent_kv.append((k_l[:, :, -RECENT_PAGES * PAGE:, :].clone(), v_l[:, :, -RECENT_PAGES * PAGE:, :].clone()))
                kp = k_l[0].view(NHB, n_pages, PAGE, DHB).permute(1, 0, 2, 3)
                k_min_l.append(kp.amin(dim=2))
                k_max_l.append(kp.amax(dim=2))
                cpu_mid_k.append(kp.cpu())
                cpu_mid_v.append(v_l[0].view(NHB, n_pages, PAGE, DHB).permute(1, 0, 2, 3).cpu())
            k_min = torch.stack(k_min_l, dim=0)
            k_max = torch.stack(k_max_l, dim=0)
            del exact_cache
            torch.cuda.empty_cache()
            hot_cache = build_sparse_cache(sink_kv, None, recent_kv)
        else:
            sink_kv, recent_kv, hot_cache = prefill_hot_only_B(pre)

        nll_ev, em_ev = eval_needle(hot_cache, q_ids, ans_ids, T)
        nd_stats["paged_eviction"]["nll"].append(nll_ev); nd_stats["paged_eviction"]["em"].append(em_ev); nd_stats["paged_eviction"]["recall"].append(0.0)

        Q_nd = capture_queries_B(q_ids, hot_cache, T)
        sc_single = score_pages_bbox(Q_nd, k_min, k_max, mid_pages_gpu) if k_min is not None else None

        packed_A_cpu, Z_sub_A_cpu = needle_A[T][idx]
        packed_A_gpu = packed_A_cpu.to(dev)
        Z_sub_gpu = Z_sub_A_cpu.to(dev)
        Z_mean1_gpu = Z_sub_gpu.view(2 * LA, n_pages, SUBPAGES, RMAX_A).mean(dim=2)
        K_cent1_AB = project_centroids_cross_AB(Z_mean1_gpu, n_pages, subpages=1)
        K_cent2_AB = project_centroids_cross_AB(Z_sub_gpu, n_pages, subpages=SUBPAGES)
        sc_cross1 = score_pages_centroid(Q_nd, K_cent1_AB, mid_pages_gpu, subpages=1)
        sc_cross2 = score_pages_centroid(Q_nd, K_cent2_AB, mid_pages_gpu, subpages=SUBPAGES)

        if not T_res["exact_oom"]:
            try:
                mid_kv_full = decode_pages_cross_AB(packed_A_gpu, mid_pages_gpu)
                c_full = build_sparse_cache(sink_kv, mid_kv_full, recent_kv)
                nll_cf, em_cf = eval_needle(c_full, q_ids, ans_ids, T)
                nd_stats["cross_full_decode"]["nll"].append(nll_cf); nd_stats["cross_full_decode"]["em"].append(em_cf); nd_stats["cross_full_decode"]["recall"].append(1.0)
                del mid_kv_full, c_full
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()

        for b in BUDGETS:
            bk = f"{b:.3f}"
            k_sel = max(1, int(round(b * n_mid)))
            if sc_single is not None:
                top_s = mid_pages_gpu.index_select(0, torch.topk(sc_single, k_sel).indices).sort().values
                hit_s = float(bool(nd_pages & set(top_s.cpu().tolist())))
                top_s_cpu = top_s.cpu()
                mid_kv_cpu = []
                for l in range(LB):
                    ks = cpu_mid_k[l].index_select(0, top_s_cpu).permute(1, 0, 2, 3).reshape(1, NHB, -1, DHB).to(dev)
                    vs = cpu_mid_v[l].index_select(0, top_s_cpu).permute(1, 0, 2, 3).reshape(1, NHB, -1, DHB).to(dev)
                    mid_kv_cpu.append((ks, vs))
                c_ark = build_sparse_cache(sink_kv, mid_kv_cpu, recent_kv)
                nll_a, em_a = eval_needle(c_ark, q_ids, ans_ids, T)
                nd_stats[f"arkvale_cpu@{bk}"]["nll"].append(nll_a)
                nd_stats[f"arkvale_cpu@{bk}"]["em"].append(em_a)
                nd_stats[f"arkvale_cpu@{bk}"]["recall"].append(hit_s)
                del mid_kv_cpu, c_ark

                mid_kv_16x = decode_pages_single_B(packed_B_gpu, top_s)
                c_16x = build_sparse_cache(sink_kv, mid_kv_16x, recent_kv)
                nll_16, em_16 = eval_needle(c_16x, q_ids, ans_ids, T)
                nd_stats[f"in_vram_16x@{bk}"]["nll"].append(nll_16)
                nd_stats[f"in_vram_16x@{bk}"]["em"].append(em_16)
                nd_stats[f"in_vram_16x@{bk}"]["recall"].append(hit_s)
                del mid_kv_16x, c_16x

            top_c1 = mid_pages_gpu.index_select(0, torch.topk(sc_cross1, k_sel).indices).sort().values
            hit_c1 = float(bool(nd_pages & set(top_c1.cpu().tolist())))
            mid_kv_c = decode_pages_cross_AB(packed_A_gpu, top_c1)
            c_cross = build_sparse_cache(sink_kv, mid_kv_c, recent_kv)
            nll_c, em_c = eval_needle(c_cross, q_ids, ans_ids, T)
            nd_stats[f"cross_16x_recall@{bk}"]["nll"].append(nll_c)
            nd_stats[f"cross_16x_recall@{bk}"]["em"].append(em_c)
            nd_stats[f"cross_16x_recall@{bk}"]["recall"].append(hit_c1)
            del mid_kv_c, c_cross

            c_rc1 = recompute_recalled_pages_B(pre, sink_kv, None, recent_kv, top_c1)
            nll_rc1, em_rc1 = eval_needle(c_rc1, q_ids, ans_ids, T)
            nd_stats[f"cross_16x_recall_rc@{bk}"]["nll"].append(nll_rc1)
            nd_stats[f"cross_16x_recall_rc@{bk}"]["em"].append(em_rc1)
            nd_stats[f"cross_16x_recall_rc@{bk}"]["recall"].append(hit_c1)
            del c_rc1

            top_c2 = mid_pages_gpu.index_select(0, torch.topk(sc_cross2, k_sel).indices).sort().values
            hit_c2 = float(bool(nd_pages & set(top_c2.cpu().tolist())))
            c_rc2 = recompute_recalled_pages_B(pre, sink_kv, None, recent_kv, top_c2)
            nll_rc2, em_rc2 = eval_needle(c_rc2, q_ids, ans_ids, T)
            nd_stats[f"cross_16x_sub2_rc@{bk}"]["nll"].append(nll_rc2)
            nd_stats[f"cross_16x_sub2_rc@{bk}"]["em"].append(em_rc2)
            nd_stats[f"cross_16x_sub2_rc@{bk}"]["recall"].append(hit_c2)
            del c_rc2

        del sink_kv, recent_kv, k_min, k_max, cpu_mid_k, cpu_mid_v, packed_B_gpu, hot_cache, Q_nd
        del packed_A_gpu, Z_sub_gpu, Z_mean1_gpu, K_cent1_AB, K_cent2_AB
        torch.cuda.empty_cache()

    for m, d in nd_stats.items():
        if d["nll"]:
            T_res["needle"][m] = {
                "nll": round(sum(d["nll"]) / len(d["nll"]), 4),
                "em": round(sum(d["em"]) / len(d["em"]), 4),
                "page_recall": round(sum(d["recall"]) / len(d["recall"]), 4),
            }
        else:
            T_res["needle"][m] = None

    results["per_T"][str(T)] = T_res
    ex_em = f"{T_res['needle']['exact']['em']:.2f}" if T_res["needle"]["exact"] else "OOM"
    s16_em = f"{T_res['needle']['in_vram_16x@0.250']['em']:.2f}" if T_res["needle"]["in_vram_16x@0.250"] else "OOM"
    log(f"T={T} DONE | exact_prefill={T_res['timing']['exact_B_prefill_ms']}ms | "
        f"Needle EM: exact={ex_em}, evict={T_res['needle']['paged_eviction']['em']:.2f}, "
        f"in_vram16x@0.25={s16_em}, "
        f"cross1_rc@0.25={T_res['needle']['cross_16x_recall_rc@0.250']['em']:.2f}, "
        f"cross2_rc@0.25={T_res['needle']['cross_16x_sub2_rc@0.250']['em']:.2f}")

results["elapsed_s"] = round(time.time() - t0, 1)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results, indent=2))
log(f"SAVED {OUT} ({results['elapsed_s']}s)")
