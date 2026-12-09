"""Batched wall-clock cost of the receiver-side steps (fp16, T = 1024 by default).

Same steps as experiments/08_receiver_timing.py, for a batch of B prompts processed together, so the
per-layer launch overhead that dominates batch-1 timing of small models is amortized. All prompts in a
batch recompute the same positions (only shapes matter for timing); maps, codes and source caches are
random tensors of the right shapes. Times are per batch; dividing by the receiver's own batched prefill
gives per-sequence shares.
"""
import gc, json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

E_ = os.environ.get
SMOKE = E_("KV_SMOKE") == "1"
OUT = E_("KV_OUT", "/content/bench_batched.json")
PAIRS = [tuple(p.split(">")) for p in E_("KV_PAIRS", "Qwen/Qwen3-0.6B>Qwen/Qwen3-1.7B,Qwen/Qwen3-1.7B>Qwen/Qwen3-0.6B,"
                                         "unsloth/Llama-3.2-1B>unsloth/Llama-3.2-3B,unsloth/Llama-3.2-3B>unsloth/Llama-3.2-1B").split(",")]
DT = {"fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "fp16")]
if SMOKE: PAIRS = PAIRS[:1]
T = 256 if SMOKE else int(E_("KV_T", "1024"))
BS = [1, 2] if SMOKE else [int(b) for b in E_("KV_BS", "1,2,4,8").split(",")]
RHOS = [0.1, 0.3, 0.5]
KSEL, RMAX, RANK, SINK = 8, 256, 128, 4
REP = 3 if SMOKE else 6
dev = "cuda"
torch.set_grad_enabled(False)   # setup forwards outside timed() must not keep autograd graphs
t0 = time.time()

def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

def shape(cfg):
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, cfg.num_key_value_heads, hd, cfg.num_key_value_heads * hd

@torch.no_grad()
def timed(fn, rep=REP):
    for _ in range(2): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]

def kv_of(cache, l):
    return (cache.layers[l].keys, cache.layers[l].values) if hasattr(cache, "layers") else (cache.key_cache[l], cache.value_cache[l])

def dump(final=False):
    json.dump(dict(results=RES, meta=dict(gpu=torch.cuda.get_device_name(), dtype=str(DT), T=T, ksel=KSEL, rmax=RMAX,
                                          rank=RANK, rhos=RHOS, rep=REP, torch=torch.__version__)),
              open(OUT if final else OUT + ".partial", "w"))

RES = {}
for src, tgt in PAIRS:
    LA, NHA, DA, HDA = shape(AutoConfig.from_pretrained(src))
    model = AutoModelForCausalLM.from_pretrained(tgt, dtype=DT, device_map=dev, attn_implementation="sdpa").eval()
    LB, NHB, DB, HDB = shape(model.config)
    base = model.model
    key = f"{src.split('/')[-1]} -> {tgt.split('/')[-1]}"
    RES[key] = {}
    log(key, dict(LA=LA, HDA=HDA, LB=LB, HDB=HDB, attn=model.config._attn_implementation))
    g = torch.Generator(device=dev).manual_seed(0)
    SEL = {}
    for l in range(LB):
        c = round(l * (LA - 1) / max(1, LB - 1)); st = min(max(0, c - KSEL // 2), LA - KSEL)
        SEL[l] = list(range(st, st + KSEL))
    W = {(k, l): torch.randn(KSEL * HDA, HDB, device=dev, dtype=DT, generator=g) * 0.01 for k in "kv" for l in range(LB)}
    D = {(k, l): torch.randn(KSEL * RMAX, HDB, device=dev, dtype=DT, generator=g) * 0.01 for k in "kv" for l in range(LB)}
    step = {(k, s): torch.rand(RMAX, device=dev, dtype=DT, generator=g) + 0.1 for k in "kv" for s in range(LA)}
    Vr = {(k, l): torch.linalg.qr(torch.randn(HDB, RANK, device=dev, generator=g))[0].to(DT) for k in "kv" for l in range(LB)}
    for B in BS:
        R = RES[key][str(B)] = {}
        torch.cuda.reset_peak_memory_stats()
        try:
            N = B * (T - SINK)
            ids = torch.randint(0, model.config.vocab_size, (B, T), device=dev, generator=g)
            kvA = {(k, j): torch.randn(N, HDA, device=dev, dtype=DT, generator=g) for k in "kv" for j in range(LA)}
            codes = {(k, s): torch.randint(-8, 8, (N, RMAX), device=dev, dtype=torch.int8, generator=g) for k in "kv" for s in range(LA)}
            R["prefill"] = timed(lambda: base(ids, use_cache=True))
            exact = base(ids, use_cache=True).past_key_values
            ex = [kv_of(exact, l) for l in range(LB)]

            def fw_map():
                return {(k, l): torch.cat([kvA[(k, j)] for j in SEL[l]], 1) @ W[(k, l)] for k in "kv" for l in range(LB)}
            R["fw_map"] = timed(fw_map)

            def code_dec():
                Zq = {ks: codes[ks].to(DT) * step[ks] for ks in codes}
                return {(k, l): torch.cat([Zq[(k, s)] for s in SEL[l]], 1) @ D[(k, l)] for k in "kv" for l in range(LB)}
            R["code_dec"] = timed(code_dec)

            dec = fw_map()
            pos = torch.arange(SINK, T, device=dev)[None].expand(B, -1)
            def build():
                layers = []
                for l in range(LB):
                    kk = dec[("k", l)].view(B, T - SINK, NHB, DB).transpose(1, 2)
                    cos, sin = base.rotary_emb(kk, pos)
                    kk = apply_rotary_pos_emb(kk, kk, cos, sin)[1]
                    vv = dec[("v", l)].view(B, T - SINK, NHB, DB).transpose(1, 2)
                    layers.append((torch.cat([ex[l][0][:, :, :SINK], kk], 2), torch.cat([ex[l][1][:, :, :SINK], vv], 2)))
                return layers
            R["build"] = timed(build)
            lay0 = build()

            def rankdis():
                s = 0
                for kl, y in dec.items():
                    s = s + (y.float() ** 2).sum(1) - ((y @ Vr[kl]).float() ** 2).sum(1)
                return s.view(B, T - SINK).topk(int(0.3 * (T - SINK)), dim=1).indices
            R["rankdis"] = timed(rankdis)

            neg = torch.finfo(DT).min
            for rho in RHOS:
                k_ = int(rho * (T - SINK))
                St = torch.sort(torch.randperm(T - SINK, device=dev, generator=g)[:k_] + SINK).values
                sel = torch.zeros(T, dtype=torch.bool, device=dev); sel[St] = True
                past_ok = (torch.arange(T, device=dev)[None, :] < St[:, None]) & ~sel[None, :]
                new_ok = torch.ones(k_, k_, dtype=torch.bool, device=dev).tril()
                mask = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(DT)[None, None].expand(B, 1, -1, -1)
                def recompute():
                    cache = DynamicCache()
                    for l, (kk, vv) in enumerate(lay0):
                        cache.update(kk, vv, l)
                    base(ids[:, St], past_key_values=cache, use_cache=True, position_ids=St[None].expand(B, -1), attention_mask=mask)
                    out = []
                    for l in range(LB):
                        kn, vn = kv_of(cache, l)
                        kb, vb = lay0[l][0].clone(), lay0[l][1].clone()
                        kb[:, :, St] = kn[:, :, T:]; vb[:, :, St] = vn[:, :, T:]
                        out.append((kb, vb))
                    return out
                R[f"recompute {rho:g}"] = timed(recompute)
        except torch.OutOfMemoryError:
            R["oom"] = True
            log(key, f"B={B}", "out of GPU memory, skipped")
        for _v in ("kvA", "codes", "dec", "lay0", "exact", "ex", "mask"):
            globals().pop(_v, None)
        gc.collect(); torch.cuda.empty_cache()
        R["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if not R.get("oom"):
            log(key, f"B={B}", {k: round(v, 1) for k, v in R.items()})
        dump()
    del model, W, D, step, Vr
    gc.collect(); torch.cuda.empty_cache()
dump(final=True)
log("DONE")
