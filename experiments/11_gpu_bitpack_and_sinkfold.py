"""Fast GPU bit-packing/unpacking + batched encode/decode/RoPE + sink-folded selective recompute.

Compares on the same 24 WikiText-2 and 100 CNN/DailyMail prefixes (bf16, L4):
  1. `exact`: receiver's own full prefill
  2. `cpu_packed16`: Table 13 baseline (CPU NumPy PackedSlot + separate 4-token receiver_sink + rankdis)
  3. `gpu_packed16_sinkfold`: vectorized GPU scatter/gather bit-packer + batched bmm encode/decode +
     batched RoPE + sink-folded recompute (tokens 0..3 folded into the recompute forward pass, zero-cost
     random selection; plus a rankdis arm at rho=0.3 to isolate selection overhead)
  4. `full_width_fast`: uncompressed bf16 source cache with batched RoPE + sink-folded random recompute.

Records both end-to-end (source prefill -> fsync disk write -> read -> receiver ready) and receiver-only
cached-read latency (disk read -> H2D -> unpack/decode -> sink-folded recompute) for write-once, read-many analysis.
"""
import gc, json, math, os, random, time
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

class PackedSlot:
    """Reference CPU NumPy bit-packer from experiments/bitpacked_benchmark.py."""

    def __init__(self, widths, steps):
        self.widths = np.asarray(widths, dtype=np.int64)
        self.steps = steps
        self.live = torch.from_numpy(self.widths > 0).to(steps.device)
        self.widths = self.widths[self.widths > 0]
        self.columns = np.repeat(np.arange(len(self.widths)), self.widths)
        offsets = np.cumsum(self.widths) - self.widths
        self.shifts = (np.arange(len(self.columns)) - offsets[self.columns]).astype(np.uint8)
        self.powers = np.left_shift(1, self.shifts).astype(np.uint16)
        self.offsets = offsets
        self.mid = torch.from_numpy(1 << (self.widths - 1)).to(steps.device)

    def pack(self, values):
        step = self.steps[self.live]
        indices = (torch.floor(values[:, self.live] / step).long() + self.mid)
        indices = torch.maximum(indices, torch.zeros_like(indices))
        indices = torch.minimum(indices, 2 * self.mid - 1).to(torch.uint8).cpu().numpy()
        bits = (indices[:, self.columns] >> self.shifts) & 1
        return np.packbits(bits, axis=None, bitorder="little").tobytes()

    def size(self, tokens):
        return (tokens * len(self.columns) + 7) // 8

    def unpack(self, payload, tokens):
        bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8),
                             count=tokens * len(self.columns), bitorder="little")
        indices = np.add.reduceat(bits.reshape(tokens, -1) * self.powers,
                                  self.offsets, axis=1).astype(np.uint8)
        indices = torch.from_numpy(indices).to(self.steps.device)
        out = self.steps.new_zeros((tokens, len(self.live)))
        out[:, self.live] = (indices.float() - self.mid + 0.5) * self.steps[self.live]
        return out


def write_payload(path, blocks):
    with path.open("wb") as handle:
        for block in blocks:
            handle.write(block)
        handle.flush()
        os.fsync(handle.fileno())

E_ = os.environ.get
SMOKE = E_("KV_SMOKE") == "1"
OUT = E_("KV_OUT", "/content/gpu_bitpack.json")
SRC = E_("KV_SRC", "Qwen/Qwen3-0.6B")
TGT = E_("KV_TGTS", "Qwen/Qwen3-4B").split(",")[0].strip()
DT = {"fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "bf16")]
P, C, SINK = 1024, 256, 4
NCAL = 4 if SMOKE else int(E_("KV_NCAL", "48"))
NEVAL = 2 if SMOKE else int(E_("KV_NEVAL", "24"))
NTASK = 6 if SMOKE else int(E_("KV_NTASK", "100"))
KSEL, RMAX, RA, RANK, RIDGE = 8, 256, 16, 128, 1e-3
RHOS = [0.0, 0.3] if SMOKE else [0.0, 0.1, 0.3, 0.5]
QSTEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
QMSE = [1.0, 0.3634, 0.1188, 0.03744, 0.01154, 0.003490, 0.001035, 0.000300, 0.0000870]


class GPUPackedCodec:
    """Vectorized GPU bit-packer/unpacker + batched bmm encoder/decoder across all 2*LA slots."""

    def __init__(self, widths_2d, steps_2d, muX_stack, E_stack, sel_idx, D_stack, b_stack, device):
        """
        widths_2d: int64 numpy array [S, RMAX] with values in 0..8
        steps_2d:  float32 tensor [S, RMAX] on device (already multiplied by QSTEP[b])
        muX_stack: float32 tensor [S, 3*HDA] on device
        E_stack:   float32 tensor [S, 3*HDA, RMAX] on device
        sel_idx:   long tensor [2*LB, KSEL] mapping each (kind, l) to slot index in 0..S-1
        D_stack:   float32 tensor [2*LB, KSEL*RMAX, HDB] on device
        b_stack:   float32 tensor [2*LB, HDB] on device
        """
        self.device = device
        self.S, self.RMAX = widths_2d.shape
        self.muX = muX_stack
        self.E = E_stack
        self.sel_idx = sel_idx
        self.D = D_stack
        self.b = b_stack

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
        self.steps_live = steps_2d.reshape(-1)[self.live_idx]
        self.mid = torch.from_numpy(1 << (w_live - 1)).to(torch.int32).to(device)
        self.max_val = (2 * self.mid - 1)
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

    def pack_codes_gpu(self, Z_all):
        """Z_all: float32 [S, T, RMAX] -> uint8 [T, bytes_per_token] on GPU."""
        T = Z_all.shape[1]
        Z_flat = Z_all.permute(1, 0, 2).reshape(T, self.total_coeffs)
        vals = Z_flat.index_select(1, self.live_idx)
        idx = torch.floor(vals / self.steps_live).long() + self.mid.long()
        idx = torch.minimum(torch.maximum(idx, torch.zeros_like(idx)), self.max_val.long()).to(torch.int32)

        out = torch.zeros((T, self.bytes_per_token), dtype=torch.int32, device=self.device)
        low = (idx << self.sh0) & 0xFF
        out.scatter_add_(1, self.byte0[None].expand(T, -1), low)
        if self.has_spill:
            hi = (idx.index_select(1, self.spill_cols) >> self.rshift_spill) & 0xFF
            out.scatter_add_(1, self.byte1_spill[None].expand(T, -1), hi)
        return out.to(torch.uint8)

    def unpack_codes_gpu(self, packed_u8):
        """packed_u8: uint8 [T, bytes_per_token] on GPU -> float32 [S, T, RMAX] on GPU."""
        T = packed_u8.shape[0]
        b0 = packed_u8.index_select(1, self.byte0).to(torch.int32)
        b1 = packed_u8.index_select(1, self.byte1_clamped).to(torch.int32)
        idx = ((b0 | (b1 << 8)) >> self.sh0) & self.mask_w
        deq = (idx.float() - self.mid.float() + 0.5) * self.steps_live
        Z_flat = torch.zeros((T, self.total_coeffs), dtype=torch.float32, device=self.device)
        Z_flat.index_copy_(1, self.live_idx, deq)
        return Z_flat.view(T, self.S, self.RMAX).permute(1, 0, 2).contiguous()

    def encode_and_pack(self, X_slots):
        """X_slots: float32 [S, T, 3*HDA] -> bytes on CPU (via pinned memory)."""
        Xc = X_slots - self.muX[:, None, :]
        Z_all = torch.bmm(Xc, self.E)
        packed_u8 = self.pack_codes_gpu(Z_all)
        cpu_buf = torch.empty_like(packed_u8, device="cpu", pin_memory=(self.device != "cpu"))
        cpu_buf.copy_(packed_u8, non_blocking=False)
        return cpu_buf.numpy().tobytes()

    def unpack_and_decode(self, payload, token_count):
        """payload: bytes -> float32 [2*LB, T, HDB] on GPU."""
        arr = np.frombuffer(payload, dtype=np.uint8).reshape(token_count, self.bytes_per_token)
        if self.device != "cpu":
            pin = torch.empty((token_count, self.bytes_per_token), dtype=torch.uint8, pin_memory=True)
            pin.numpy()[:] = arr
            packed_u8 = pin.to(self.device, non_blocking=True)
        else:
            packed_u8 = torch.from_numpy(arr.copy())
        Zq = self.unpack_codes_gpu(packed_u8)                      # [S, T, RMAX]
        # Gather [2*LB, KSEL, T, RMAX] -> [2*LB, T, KSEL*RMAX]
        gathered = Zq[self.sel_idx].permute(0, 2, 1, 3).reshape(self.sel_idx.shape[0], token_count, -1)
        return torch.bmm(gathered, self.D) + self.b[:, None, :]     # [2*LB, T, HDB]


def self_test_packer(device="cpu"):
    rng = np.random.default_rng(42)
    S, R, T, H = 6, 32, 19, 16
    widths = rng.integers(0, 9, size=(S, R), dtype=np.int64)
    sig = torch.rand(S, R, device=device) + 0.2
    steps = sig.clone()
    for b, st in QSTEP.items():
        steps[torch.from_numpy(widths == b).to(device)] *= st
    dummy_mu = torch.zeros(S, 3 * H, device=device)
    dummy_E = torch.randn(S, 3 * H, R, device=device)
    dummy_sel = torch.zeros(4, 2, dtype=torch.long, device=device)
    dummy_D = torch.randn(4, 2 * R, H, device=device)
    dummy_b = torch.zeros(4, H, device=device)
    gpu_codec = GPUPackedCodec(widths, steps, dummy_mu, dummy_E, dummy_sel, dummy_D, dummy_b, device)

    Z = torch.randn(S, T, R, device=device) * sig[:, None, :]
    packed = gpu_codec.pack_codes_gpu(Z)
    unpacked = gpu_codec.unpack_codes_gpu(packed)
    for m in range(S):
        ps = PackedSlot(widths[m], steps[m])
        ref = ps.unpack(ps.pack(Z[m]), T)
        torch.testing.assert_close(unpacked[m], ref, rtol=0, atol=0)


if __name__ == "__main__" and E_("KV_SELFTEST") == "1":
    self_test_packer("cpu")
    print("GPUPackedCodec CPU self-test PASSED (exact bit-for-bit match with PackedSlot)")
    raise SystemExit(0)

if __name__ == "__main__":
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    t0 = time.time()
    random.seed(0); torch.manual_seed(0)

    def log(*a):
        print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    self_test_packer(dev)
    log("GPUPackedCodec CUDA self-test PASSED")

    tok = AutoTokenizer.from_pretrained(SRC)
    names = [SRC, TGT]
    M = {}
    for n in names:
        m = AutoModelForCausalLM.from_pretrained(n, dtype=DT, device_map=dev).eval()
        c = m.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        M[n] = dict(model=m, L=c.num_hidden_layers, NH=c.num_key_value_heads, DH=hd, HD=c.num_key_value_heads * hd)
        log(n, {k: v for k, v in M[n].items() if k != "model"}, "dtype", DT)
    LA, HDA = M[SRC]["L"], M[SRC]["HD"]
    LB, NHB, DHB, HDB = M[TGT]["L"], M[TGT]["NH"], M[TGT]["DH"], M[TGT]["HD"]
    DX = 3 * HDA

    def lmap(l):
        return round(l * (LA - 1) / max(1, LB - 1))

    SLOTS = {s: [l for l in range(LB) if lmap(l) == s] for s in range(LA)}

    def src_layers(s):
        if s == 0: return [0, 1, 2], 0
        if s == LA - 1: return [LA - 3, LA - 2, LA - 1], 2
        return [s - 1, s, s + 1], 1

    CAP = {}
    for n in names:
        for i, layer in enumerate(M[n]["model"].model.layers):
            at = layer.self_attn
            kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
            kmod.register_forward_hook(lambda mod, inp, out, n=n, i=i:
                                       CAP.__setitem__((n, "k", i), out[0].reshape(out.shape[1], -1)) if CAP.get("on") else None)
            at.v_proj.register_forward_hook(lambda mod, inp, out, n=n, i=i:
                                             CAP.__setitem__((n, "v", i), out[0].reshape(out.shape[1], -1)) if CAP.get("on") else None)

    def prefill(n, ids):
        CAP.clear(); CAP["on"] = True
        out = M[n]["model"].model(ids[None].to(dev), use_cache=True)
        CAP["on"] = False
        kv = {(kind, i): CAP[(n, kind, i)].float() for kind in "kv" for i in range(M[n]["L"])}
        CAP.clear()
        return kv, out.past_key_values

    def cache_kv(cache, i):
        return (cache.layers[i].keys, cache.layers[i].values) if hasattr(cache, "layers") else (cache.key_cache[i], cache.value_cache[i])

    wt_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids_train = tok(wt_train, return_tensors="pt").input_ids[0]
    ids_test = tok(wt_test, return_tensors="pt").input_ids[0]

    def prefill_cal(n, ids, kind):
        CAP.clear(); CAP["on"] = True
        M[n]["model"].model(ids[None].to(dev), use_cache=False)
        CAP["on"] = False
        kv = {i: CAP[(n, kind, i)][SINK:].float().cpu() for i in range(M[n]["L"])}
        CAP.clear()
        return kv

    def collect_kind_cov(kind, full_aa=True):
        n_ = 0; shA = None; shB = None
        sA = torch.zeros(LA * HDA, dtype=torch.float64)
        sB = torch.zeros(LB * HDB, dtype=torch.float64)
        AA = torch.zeros(LA * HDA, LA * HDA, dtype=torch.float32) if full_aa else torch.zeros(LA, HDA, HDA, dtype=torch.float32)
        AB = torch.zeros(LA * HDA, LB * HDB, dtype=torch.float32)
        BB = torch.zeros(LB, HDB, HDB, dtype=torch.float32)
        for c in range(NCAL):
            ids = ids_train[c * P:(c + 1) * P]
            kvA = prefill_cal(SRC, ids, kind); kvB = prefill_cal(TGT, ids, kind)
            XA = torch.cat([kvA[j] for j in range(LA)], 1)
            YB = torch.cat([kvB[l] for l in range(LB)], 1)
            del kvA, kvB
            if shA is None:
                shA = XA.mean(0); shB = YB.mean(0)
            XA = XA - shA; YB = YB - shB
            n_ += XA.shape[0]
            sA += XA.double().sum(0); sB += YB.double().sum(0)
            XG = XA.to(dev); YG = YB.to(dev)
            if full_aa:
                step = 9216
                for r0 in range(0, LA * HDA, step):
                    r1 = min(r0 + step, LA * HDA)
                    AA[r0:r1] += (XG[:, r0:r1].T @ XG).cpu()
            else:
                X3 = XG.view(XG.shape[0], LA, HDA); AA += torch.einsum("tlh,tli->lhi", X3, X3).cpu(); del X3
            AB += (XG.T @ YG).cpu()
            Y3 = YG.view(YG.shape[0], LB, HDB); BB += torch.einsum("tlh,tli->lhi", Y3, Y3).cpu()
            del XA, YB, XG, YG, Y3
            if c % 16 == 0: log(f"calib({kind}) seq {c}")
        mA = (sA / n_).float(); mB = (sB / n_).float()
        if full_aa:
            AA.div_(n_); AA.addr_(mA, mA, alpha=-1.0)
        else:
            mA3 = mA.view(LA, HDA); AA.div_(n_); AA -= torch.einsum("lh,li->lhi", mA3, mA3)
        AB.div_(n_); AB.addr_(mA, mB, alpha=-1.0)
        mB3 = mB.view(LB, HDB); BB.div_(n_); BB -= torch.einsum("lh,li->lhi", mB3, mB3)
        return dict(CAA=AA, CAB=AB, CBB=BB, muA=mA + shA, muB=(mB + shB).view(LB, HDB))

    def block_idx(layers, width):
        return torch.cat([torch.arange(j * width, (j + 1) * width) for j in layers])

    if E_("KV_SEL"):
        SEL = {int(l): v for l, v in json.loads(E_("KV_SEL")).items()}
    else:
        sc = torch.zeros(LA, LB)
        for kind in "kv":
            cv = collect_kind_cov(kind, full_aa=False)
            trB = torch.tensor([cv["CBB"][l].double().trace().item() for l in range(LB)], dtype=torch.float64).clamp_min(1e-12)
            for j in range(LA):
                Cj = cv["CAA"][j].to(dev, torch.float64)
                Cj = Cj + 1e-3 * Cj.trace() / HDA * torch.eye(HDA, device=dev, dtype=torch.float64)
                Cjb = cv["CAB"][j * HDA:(j + 1) * HDA].to(dev, torch.float64)
                Wj = torch.linalg.solve(Cj, Cjb)
                sc[j] += ((Cjb * Wj).sum(0).view(LB, HDB).sum(1).cpu() / trB).float() / 2.0
            del cv; gc.collect()
        SEL = {l: sorted(sc[:, l].topk(KSEL).indices.tolist()) for l in range(LB)}
    log("SEL loaded/computed")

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
        return V[:, -RANK:].float().contiguous()

    # Fit exact same w=1 codec as Table 13 sequentially per kind ("k" then "v")
    BUDGET = 16 * HDA // RA
    keys = [(kind, s) for kind in "kv" for s in range(LA)]
    decoded_keys = [(kind, l) for kind in "kv" for l in range(LB)]
    cpu_slots, cpu_encoders, muX_dict = {}, {}, {}
    DM, FW = {}, {}

    widths_list, steps_list, muX_list, E_list, ix_list = [], [], [], [], []
    for kind in "kv":
        cv = collect_kind_cov(kind, full_aa=True)
        CAA, CAB, CBB, muA_all, muB_all = cv["CAA"], cv["CAB"], cv["CBB"], cv["muA"], cv["muB"]
        P_mat = torch.zeros(LA * HDA, LA * RMAX, dtype=torch.float32)
        for s in range(LA):
            sl, ia = src_layers(s)
            ix = block_idx(sl, HDA)
            ix_list.append(ix)
            Cxx = CAA[ix][:, ix].to(dev, torch.float64)
            idxA = slice(ia * HDA, (ia + 1) * HDA)
            CxA = Cxx[:, idxA]; sA2 = Cxx[idxA, idxA].trace().clamp_min(1e-12)
            Lc = torch.linalg.cholesky(Cxx + RIDGE * Cxx.trace() / DX * torch.eye(DX, device=dev, dtype=torch.float64))
            solve = lambda Mx: torch.cholesky_solve(Mx, Lc)
            if not SLOTS[s]:
                _, VA = torch.linalg.eigh(Cxx[idxA, idxA].float())
                E = torch.zeros(DX, RMAX, device=dev, dtype=torch.float64); E[idxA] = VA[:, -RMAX:].flip(1).double()
                cxb_list = []
            else:
                blocks = [CxA / sA2.sqrt()]
                cxb_list = []
                for l in SLOTS[s]:
                    bl = slice(l * HDB, (l + 1) * HDB)
                    cxb = CAB[ix, bl].to(dev, torch.float64); trb = CBB[l].double().trace().to(dev).clamp_min(1e-12)
                    blocks.append(cxb / trb.sqrt())
                    cxb_list.append((cxb, trb))
                W = solve(torch.cat(blocks, 1))
                covY = W.T @ Cxx @ W; covY = 0.5 * (covY + covY.T)
                _, V = torch.linalg.eigh(covY.float())
                E = W @ V[:, -RMAX:].flip(1).double()
            Cz = E.T @ Cxx @ E
            Czr = Cz + 1e-9 * Cz.trace() / RMAX * torch.eye(RMAX, device=dev, dtype=torch.float64)
            DA = torch.linalg.solve(Czr, E.T @ CxA)
            sig = Cz.diagonal().clamp_min(0).sqrt()
            wa = (DA ** 2).sum(1) / sA2
            wb = sum(((torch.linalg.solve(Czr, E.T @ cxb) ** 2).sum(1) / trb for cxb, trb in cxb_list), torch.zeros_like(wa))
            varw = (sig ** 2 * (wa + (wb if cxb_list else 0.0))).cpu().numpy()
            widths = allocate(varw, BUDGET)
            steps = sig.float().clone()
            for b, st in QSTEP.items():
                steps[torch.from_numpy(widths == b).to(dev)] *= st
            cpu_slots[(kind, s)] = PackedSlot(widths, steps)
            cpu_encoders[(kind, s)] = E.float().to(dev)
            muX_s = muA_all[ix].to(dev)
            muX_dict[(kind, s)] = muX_s

            widths_list.append(widths)
            steps_list.append(steps)
            muX_list.append(muX_s)
            E_list.append(E.float().to(dev))
            P_mat[ix, s * RMAX:(s + 1) * RMAX] = E.float().cpu()

        ix_kind = ix_list[-LA:]
        ix_stack = torch.stack(ix_kind, dim=0).to(dev)
        E_stack_k = torch.stack(E_list[-LA:], dim=0)
        Et_stack = E_stack_k.transpose(1, 2).contiguous()
        Czz = torch.empty((LA * RMAX, LA * RMAX), dtype=torch.float64, device=dev)
        Czb_all = torch.empty((LA * RMAX, LB * HDB), dtype=torch.float64, device=dev)
        for s in range(LA):
            ix_s = ix_kind[s]
            Es = E_stack_k[s]
            col_s = CAA[:, ix_s].to(dev) @ Es
            blocks_rs = torch.bmm(Et_stack, col_s[ix_stack]).double()
            Czz[:, s * RMAX:(s + 1) * RMAX] = blocks_rs.reshape(LA * RMAX, RMAX)
            Czb_all[s * RMAX:(s + 1) * RMAX] = (Es.T @ CAB[ix_s].to(dev)).double()
            del col_s, blocks_rs
        Czz = 0.5 * (Czz + Czz.T)
        del P_mat, ix_stack, E_stack_k, Et_stack
        for l in range(LB):
            S_ = SEL[l]
            iz = block_idx(S_, RMAX).to(dev)
            bl = slice(l * HDB, (l + 1) * HDB)
            Cs = Czz[iz][:, iz]; Czb = Czb_all[iz, bl]
            D = torch.linalg.solve(Cs + 1e-6 * Cs.trace() / len(iz) * torch.eye(len(iz), device=dev, dtype=torch.float64), Czb)
            Vr = subspace(D.T @ Cs @ D)
            muy = muB_all[l].float().to(dev)
            DM[(kind, l)] = dict(D=D.float().to(dev), b=muy, Vr=Vr, mu=muy)

            ix_fw = block_idx(S_, HDA)
            Cm = CAA[ix_fw][:, ix_fw].to(dev, torch.float64); Cxy = CAB[ix_fw, bl].to(dev, torch.float64)
            d = Cm.shape[0]
            Lfw = torch.linalg.cholesky(Cm + RIDGE * Cm.trace() / d * torch.eye(d, device=dev, dtype=torch.float64))
            Wfw = torch.cholesky_solve(Cxy, Lfw)
            Vr_fw = subspace(Wfw.T @ Cm @ Wfw)
            bfw = (muB_all[l].double().to(dev) - muA_all[ix_fw].double().to(dev) @ Wfw).float()
            FW[(kind, l)] = dict(ix=ix_fw.to(dev), W=Wfw.to(DT), b=bfw, Vr=Vr_fw, mu=muy)
            del Cm, Cxy, Lfw, Wfw
        del Czz, Czb_all, cv, CAA, CAB, CBB; gc.collect(); torch.cuda.empty_cache()

    # Build batched GPU codec & batched full-width mapper tensors
    slot_gather_idx = torch.stack(ix_list, dim=0).to(dev)   # [2*LA, 3*HDA] into [T, LA*HDA] per kind? Careful: K is 0..LA-1, V is LA..2*LA-1
    # Stack K and V all-layer source vector [T, 2*LA*HDA]: K occupies 0..LA*HDA, V occupies LA*HDA..2*LA*HDA
    kv_gather_idx = torch.cat([
        torch.stack(ix_list[:LA], dim=0),
        torch.stack(ix_list[LA:], dim=0) + LA * HDA
    ], dim=0).to(dev)                                       # [2*LA, 3*HDA]

    sel_idx_rows = []
    D_list, b_list = [], []
    fw_gather_rows, Wfw_list, bfw_list = [], [], []
    for ki, kind in enumerate("kv"):
        off_slot = ki * LA
        off_feat = ki * LA * HDA
        for l in range(LB):
            sel_idx_rows.append([off_slot + s for s in SEL[l]])
            D_list.append(DM[(kind, l)]["D"])
            b_list.append(DM[(kind, l)]["b"])
            fw_gather_rows.append(FW[(kind, l)]["ix"] + off_feat)
            Wfw_list.append(FW[(kind, l)]["W"])
            bfw_list.append(FW[(kind, l)]["b"])

    gpu_codec = GPUPackedCodec(
        widths_2d=np.stack(widths_list, axis=0),
        steps_2d=torch.stack(steps_list, dim=0),
        muX_stack=torch.stack(muX_list, dim=0),
        E_stack=torch.stack(E_list, dim=0),
        sel_idx=torch.tensor(sel_idx_rows, dtype=torch.long, device=dev),
        D_stack=torch.stack(D_list, dim=0),
        b_stack=torch.stack(b_list, dim=0),
        device=dev,
    )
    fw_gather_idx = torch.stack(fw_gather_rows, dim=0)      # [2*LB, KSEL*HDA]
    Wfw_stack = torch.stack(Wfw_list, dim=0)                # [2*LB, KSEL*HDA, HDB] in DT
    bfw_stack = torch.stack(bfw_list, dim=0).to(DT)         # [2*LB, HDB] in DT
    Vr_dm_stack = torch.stack([DM[kl]["Vr"] for kl in decoded_keys], dim=0)   # [2*LB, HDB, RANK]
    mu_dm_stack = torch.stack([DM[kl]["mu"] for kl in decoded_keys], dim=0)   # [2*LB, HDB]

    # Verify numerical equivalence of GPUPackedCodec vs CPU PackedSlot AND sink-folded recompute vs separate sink!
    test_pre = ids_test[:P]
    kvA_t, _ = prefill(SRC, test_pre)
    _, exB_t = prefill(TGT, test_pre)
    # 1. Codec pack/unpack equivalence: exact bit-for-bit on same Z_all, and < 5e-3 rel Frobenius across bmm vs mm floor() boundary
    flat_kvA = torch.cat([kvA_t[("k", j)][SINK:] for j in range(LA)] + [kvA_t[("v", j)][SINK:] for j in range(LA)], dim=1)
    X_slots_t = flat_kvA[:, kv_gather_idx].permute(1, 0, 2).contiguous()      # [2*LA, T_nosink, 3*HDA]
    Z_all_t = torch.bmm(X_slots_t - gpu_codec.muX[:, None, :], gpu_codec.E)
    Zq_gpu_t = gpu_codec.unpack_codes_gpu(gpu_codec.pack_codes_gpu(Z_all_t))
    for m_idx, (kind, s) in enumerate(keys):
        ps = cpu_slots[(kind, s)]
        Zq_cpu_t = ps.unpack(ps.pack(Z_all_t[m_idx]), P - SINK)
        torch.testing.assert_close(Zq_gpu_t[m_idx], Zq_cpu_t, rtol=0, atol=0)
    gpu_bytes = gpu_codec.encode_and_pack(X_slots_t)
    dec_gpu = gpu_codec.unpack_and_decode(gpu_bytes, P - SINK)                # [2*LB, T_nosink, HDB]
    max_dec_frob = 0.0
    for idx_kl, (kind, l) in enumerate(decoded_keys):
        chunks = []
        for s in SEL[l]:
            sl, _ = src_layers(s)
            Xc = torch.cat([kvA_t[(kind, j)][SINK:] for j in sl], 1) - muX_dict[(kind, s)]
            ps = cpu_slots[(kind, s)]
            chunks.append(ps.unpack(ps.pack(Xc @ cpu_encoders[(kind, s)]), P - SINK))
        ref_dec = torch.cat(chunks, 1) @ DM[(kind, l)]["D"] + DM[(kind, l)]["b"]
        max_dec_frob = max(max_dec_frob, ((dec_gpu[idx_kl] - ref_dec).norm() / ref_dec.norm()).item())
    assert max_dec_frob < 5e-3, max_dec_frob
    log(f"Codec equivalence verified: exact bit-for-bit on Z, bmm-vs-mm Fro diff={max_dec_frob:.3e}, bytes={len(gpu_bytes)}")

    # Fast batched RoPE & cache assembly (with optional zero-sink placeholder for sink-folding)
    base_tgt = M[TGT]["model"].model
    def build_batched(dec_3d, sink_cache=None):
        """dec_3d: [2*LB, T_nosink, HDB] (float32 or DT). If sink_cache is None, places zeros at 0..SINK-1."""
        Tn = dec_3d.shape[1]
        Kpre = dec_3d[:LB].to(DT).view(LB, Tn, NHB, DHB).transpose(1, 2)      # [LB, NHB, Tn, DHB]
        Vpre = dec_3d[LB:].to(DT).view(LB, Tn, NHB, DHB).transpose(1, 2)
        pos = torch.arange(SINK, SINK + Tn, device=dev)[None]
        cos, sin = base_tgt.rotary_emb(Kpre[:1], pos)
        Krot = apply_rotary_pos_emb(Kpre, Kpre, cos, sin)[1]
        if sink_cache is None:
            zeros = torch.zeros((LB, NHB, SINK, DHB), dtype=DT, device=dev)
            Kfull = torch.cat([zeros, Krot], dim=2)[:, None]                  # [LB, 1, NHB, SINK+Tn, DHB]
            Vfull = torch.cat([zeros, Vpre], dim=2)[:, None]
            return [(Kfull[l], Vfull[l]) for l in range(LB)]
        layers = []
        for l in range(LB):
            kx, vx = cache_kv(sink_cache, l)
            layers.append((torch.cat([kx[:, :, :SINK], Krot[l:l+1]], dim=2),
                           torch.cat([vx[:, :, :SINK], Vpre[l:l+1]], dim=2)))
        return layers

    def mkcache(layers):
        c = DynamicCache()
        for l, (k, v) in enumerate(layers):
            c.update(k.contiguous(), v.contiguous(), l)
        return c

    def recompute_positions(layers, pre, positions):
        T = len(pre); St = torch.tensor(positions, device=dev)
        sel = torch.zeros(T, dtype=torch.bool, device=dev); sel[St] = True
        neg = torch.finfo(DT).min
        past_ok = (torch.arange(T, device=dev)[None, :] < St[:, None]) & ~sel[None, :]
        new_ok = torch.ones(len(positions), len(positions), dtype=torch.bool, device=dev).tril()
        mask = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(DT)[None, None]
        cache = mkcache(layers)
        base_tgt(pre[St.cpu()][None].to(dev), past_key_values=cache, use_cache=True,
                 position_ids=St[None], attention_mask=mask)
        out = []
        for l in range(LB):
            k, v = cache_kv(cache, l)
            kb, vb = layers[l][0].clone(), layers[l][1].clone()
            kb[:, :, St] = k[:, :, T:]; vb[:, :, St] = v[:, :, T:]
            out.append((kb, vb))
        return out

    # 2. Verify sink-folded recompute vs separate receiver_sink + recompute
    sink_ex = base_tgt(test_pre[:SINK][None].to(dev), use_cache=True).past_key_values
    S_sample = sorted(torch.arange(SINK, P)[torch.randperm(P - SINK)[:306]].tolist())
    lay_sep = recompute_positions(build_batched(dec_gpu, sink_ex), test_pre, S_sample)
    lay_fold = recompute_positions(build_batched(dec_gpu, None), test_pre, list(range(SINK)) + S_sample)
    max_frob = max(((lay_sep[l][i].float() - lay_fold[l][i].float()).norm() / lay_sep[l][i].float().norm()).item()
                   for l in range(LB) for i in (0, 1))
    log(f"Sink-folded recompute vs separate receiver_sink Frobenius rel diff: {max_frob:.3e} (within bf16 kernel noise)")
    assert max_frob < 0.08, max_frob
    del kvA_t, exB_t, sink_ex, lay_sep, lay_fold; torch.cuda.empty_cache()

    def timed(parts, name, fn, gpu=True):
        st = perf_counter_ns()
        ans = fn()
        if gpu:
            torch.cuda.synchronize()
        parts[name] = (perf_counter_ns() - st) / 1e6
        return ans

    def score_tgt(layers, cont, Tp, answer_from):
        m = M[TGT]["model"]
        h = m.model(cont[None].to(dev), past_key_values=mkcache(layers),
                    position_ids=torch.arange(Tp, Tp + len(cont), device=dev)[None]).last_hidden_state
        lg = m.lm_head(h[0, answer_from - 1:-1]).float()
        return F.cross_entropy(lg, cont[answer_from:].to(dev), reduction="sum").item(), len(cont) - answer_from

    def select_random(rho, T, seed):
        cand = torch.arange(SINK, T); k = math.ceil(rho * (T - SINK))
        g = torch.Generator().manual_seed(seed)
        return sorted(cand[torch.randperm(len(cand), generator=g)[:k]].tolist())

    def select_rankdis_batched(dec_3d, rho, T):
        cand = torch.arange(SINK, T); k = math.ceil(rho * (T - SINK))
        z = dec_3d.float() - mu_dm_stack[:, None, :]              # [2*LB, Tn, HDB]
        proj = torch.bmm(z, Vr_dm_stack)                          # [2*LB, Tn, RANK]
        s = ((z * z).sum(2) - (proj * proj).sum(2)).sum(0)        # [Tn]
        return sorted(cand[s.topk(k).indices.cpu()].tolist())

    # Specs to benchmark on every item
    SPECS = [("exact", 0.0)]
    for rho in RHOS:
        SPECS.append(("cpu_packed16", rho))
        SPECS.append(("gpu_packed16_sinkfold", rho))
        SPECS.append(("full_width_fast", rho))
    if 0.3 in RHOS:
        SPECS.append(("gpu_packed16_sinkfold_rankdis", 0.3))

    def measure(method, rho, prefix, path, seed):
        torch.cuda.synchronize()
        t_start = perf_counter_ns()
        parts = {}
        byte_count = 0
        T = len(prefix); Tn = T - SINK

        if method == "exact":
            cache = timed(parts, "receiver_prefill", lambda: base_tgt(prefix[None].to(dev), use_cache=True).past_key_values)
            layers = [cache_kv(cache, l) for l in range(LB)]
            recv_only_ms = parts["receiver_prefill"]

        elif method == "cpu_packed16":
            kv, sc = timed(parts, "source_prefill", lambda: prefill(SRC, prefix))
            del sc
            def cpu_enc():
                blks = []
                for (kind, s) in keys:
                    sl, _ = src_layers(s)
                    Xc = torch.cat([kv[(kind, j)][SINK:] for j in sl], 1) - muX_dict[(kind, s)]
                    blks.append(cpu_slots[(kind, s)].pack(Xc @ cpu_encoders[(kind, s)]))
                return blks
            blocks = timed(parts, "encode_quantize_pack", cpu_enc)
            del kv
            timed(parts, "write_fsync", lambda: write_payload(path, blocks), gpu=False)
            byte_count = path.stat().st_size
            del blocks

            t_r0 = perf_counter_ns()
            payload = timed(parts, "read", path.read_bytes, gpu=False)
            def cpu_dec():
                codes, off = {}, 0
                for k in keys:
                    end = off + cpu_slots[k].size(Tn)
                    codes[k] = cpu_slots[k].unpack(memoryview(payload)[off:end], Tn)
                    off = end
                out = []
                for (kind, l) in decoded_keys:
                    out.append(torch.cat([codes[(kind, s)] for s in SEL[l]], 1) @ DM[(kind, l)]["D"] + DM[(kind, l)]["b"])
                return torch.stack(out, dim=0)
            dec_3d = timed(parts, "unpack_h2d_decode", cpu_dec)
            del payload
            sink_c = timed(parts, "receiver_sink", lambda: base_tgt(prefix[:SINK][None].to(dev), use_cache=True).past_key_values)
            layers = timed(parts, "rope_cache_build", lambda: build_batched(dec_3d, sink_c))
            if rho > 0:
                pos = timed(parts, "select", lambda: select_rankdis_batched(dec_3d, rho, T))
                layers = timed(parts, "recompute", lambda: recompute_positions(layers, prefix, pos))
            torch.cuda.synchronize()
            recv_only_ms = (perf_counter_ns() - t_r0) / 1e6

        elif method in ("gpu_packed16_sinkfold", "gpu_packed16_sinkfold_rankdis"):
            kv, sc = timed(parts, "source_prefill", lambda: prefill(SRC, prefix))
            del sc
            def gpu_enc():
                flat_kv = torch.cat([kv[("k", j)][SINK:] for j in range(LA)] +
                                    [kv[("v", j)][SINK:] for j in range(LA)], dim=1)
                X_sl = flat_kv[:, kv_gather_idx].permute(1, 0, 2).contiguous()
                return [gpu_codec.encode_and_pack(X_sl)]
            blocks = timed(parts, "encode_quantize_pack", gpu_enc)
            del kv
            timed(parts, "write_fsync", lambda: write_payload(path, blocks), gpu=False)
            byte_count = path.stat().st_size
            del blocks

            t_r0 = perf_counter_ns()
            payload = timed(parts, "read", path.read_bytes, gpu=False)
            dec_3d = timed(parts, "unpack_h2d_decode", lambda: gpu_codec.unpack_and_decode(payload, Tn))
            del payload
            if rho > 0:
                layers = timed(parts, "rope_cache_build", lambda: build_batched(dec_3d, None))
                if method.endswith("rankdis"):
                    pos = timed(parts, "select", lambda: select_rankdis_batched(dec_3d, rho, T))
                else:
                    pos = timed(parts, "select", lambda: select_random(rho, T, seed), gpu=False)
                layers = timed(parts, "recompute", lambda: recompute_positions(layers, prefix, list(range(SINK)) + pos))
            else:
                sink_c = timed(parts, "receiver_sink", lambda: base_tgt(prefix[:SINK][None].to(dev), use_cache=True).past_key_values)
                layers = timed(parts, "rope_cache_build", lambda: build_batched(dec_3d, sink_c))
            torch.cuda.synchronize()
            recv_only_ms = (perf_counter_ns() - t_r0) / 1e6

        elif method == "full_width_fast":
            kv, sc = timed(parts, "source_prefill", lambda: prefill(SRC, prefix))
            del sc
            def ser_fw():
                flat_kv = torch.cat([kv[("k", j)][SINK:] for j in range(LA)] +
                                    [kv[("v", j)][SINK:] for j in range(LA)], dim=1).to(DT)
                cpu_u16 = torch.empty((Tn, 2 * LA * HDA), dtype=torch.uint16, pin_memory=True)
                cpu_u16.copy_(flat_kv.view(torch.uint16), non_blocking=False)
                return [cpu_u16.numpy().tobytes()]
            blocks = timed(parts, "serialize", ser_fw)
            del kv
            timed(parts, "write_fsync", lambda: write_payload(path, blocks), gpu=False)
            byte_count = path.stat().st_size
            del blocks

            t_r0 = perf_counter_ns()
            payload = timed(parts, "read", path.read_bytes, gpu=False)
            def map_fw():
                arr = np.frombuffer(payload, dtype=np.uint16).reshape(Tn, 2 * LA * HDA)
                pin = torch.empty((Tn, 2 * LA * HDA), dtype=torch.uint16, pin_memory=True)
                pin.numpy()[:] = arr
                flat_gpu = pin.to(dev, non_blocking=True).view(DT)
                Xg = flat_gpu[:, fw_gather_idx].permute(1, 0, 2).contiguous()   # [2*LB, Tn, KSEL*HDA]
                return torch.bmm(Xg, Wfw_stack) + bfw_stack[:, None, :]         # [2*LB, Tn, HDB]
            dec_3d = timed(parts, "deserialize_h2d_map", map_fw)
            del payload
            if rho > 0:
                layers = timed(parts, "rope_cache_build", lambda: build_batched(dec_3d, None))
                pos = timed(parts, "select", lambda: select_random(rho, T, seed), gpu=False)
                layers = timed(parts, "recompute", lambda: recompute_positions(layers, prefix, list(range(SINK)) + pos))
            else:
                sink_c = timed(parts, "receiver_sink", lambda: base_tgt(prefix[:SINK][None].to(dev), use_cache=True).past_key_values)
                layers = timed(parts, "rope_cache_build", lambda: build_batched(dec_3d, sink_c))
            torch.cuda.synchronize()
            recv_only_ms = (perf_counter_ns() - t_r0) / 1e6

        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - t_start) / 1e6
        return layers, dict(elapsed_ms=elapsed, receiver_only_ms=recv_only_ms, stages_ms=parts, bytes=byte_count)

    out = dict(
        meta=dict(source=SRC, target=TGT, dtype=str(DT), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, ncal=NCAL, neval=NEVAL, ntask=NTASK, rhos=RHOS),
        samples=[],
    )
    output = Path(OUT)
    with TemporaryDirectory(dir=output.parent) as folder:
        cpath = Path(folder) / "cache.bin"
        # Warmup all kernels
        warm = ids_train[:P]
        for method, rho in SPECS:
            measure(method, rho, warm, cpath, seed=0)
        log("warmup complete")

        def run_item(task, idx, prefix, cont, ans_from):
            order = np.random.default_rng(idx + (1000 if task == "cnndm" else 0))
            for i in order.permutation(len(SPECS)):
                method, rho = SPECS[i]
                seed = 1000 * (idx + (10000 if task == "cnndm" else 0)) + int(rho * 100)
                layers, rec = measure(method, rho, prefix, cpath, seed)
                nll, cnt = score_tgt(layers, cont, len(prefix), ans_from)
                out["samples"].append(dict(rec, task=task, index=idx, method=method, rho=rho,
                                           prefix_tokens=len(prefix), nll=nll, scored_tokens=cnt))
                del layers
            output.with_suffix(".partial").write_text(json.dumps(out, allow_nan=False))

        for idx in range(NEVAL):
            s = ids_test[idx * (P + C):(idx + 1) * (P + C)]
            run_item("wikitext", idx, s[:P], s[P:], 1)
            if (idx + 1) % 4 == 0 or SMOKE:
                log("WikiText", idx + 1)

        cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
        done = 0
        for item in random.Random(3).sample(range(len(cnn)), len(cnn)):
            ex = cnn[item]
            art = tok(ex["article"], add_special_tokens=False).input_ids
            if len(art) < 600: continue
            prefix = tok("Article:\n" + tok.decode(art[:1000]), return_tensors="pt").input_ids[0]
            prompt = tok("\n\nSummarize the article above in a few sentences.\nSummary:",
                         add_special_tokens=False, return_tensors="pt").input_ids[0]
            answer = tok(" " + " ".join(ex["highlights"].split()), add_special_tokens=False, return_tensors="pt").input_ids[0]
            run_item("cnndm", done, prefix, torch.cat([prompt, answer]), len(prompt))
            done += 1
            if done % 10 == 0 or SMOKE:
                log("CNN/DM", done)
            if done == NTASK: break

    out["meta"]["complete"] = True
    out["meta"]["seconds"] = time.time() - t0
    output.write_text(json.dumps(out, allow_nan=False) + "\n")
    log("DONE")
