"""Wall-clock cost of the receiver-side steps on a T4, fp16, batch 1.

Timing does not depend on fitted values, so maps, codes and source caches are random tensors of the
right shapes. For each source -> receiver pair and prompt length T:
  prefill      the receiver's own prefill (its transformer layers, no LM head)
  fw_map       full-width top-k map: concatenate k source layers, one GEMM per target layer and K/V
  fw_gemm      the same GEMMs on pre-concatenated inputs (lower bound for a fused implementation)
  code_dec     16x code decoder: dequantize int8 codes once per source slot, concatenate k slots,
               one GEMM per target layer and K/V
  build        apply the receiver's RoPE to decoded keys and assemble its cache (both bases need it)
  rankdis      RaReCache rank-disagreement score (r = 128)
  recompute    the receiver recomputes rho*T positions through all layers with the custom attention
               mask, attending to the transferred cache elsewhere, and merges the result
  encode       source side, once per stored prefix: 16x encoder GEMMs + quantization (for reference)
"""
import gc, json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

SMOKE = os.environ.get("KV_SMOKE") == "1"
OUT = os.environ.get("KV_OUT", "/content/bench.json")
PAIRS = [("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"), ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"),
         ("unsloth/Llama-3.2-1B", "unsloth/Llama-3.2-3B"), ("unsloth/Llama-3.2-3B", "unsloth/Llama-3.2-1B")]
if SMOKE: PAIRS = PAIRS[:1]
TS = [256] if SMOKE else [1024, 2048]
RHOS = [0.1, 0.2, 0.3, 0.5]
KSEL, RMAX, RANK, SINK = 8, 256, 128, 4
REP = 3 if SMOKE else 10
dev, DT = "cuda", torch.float16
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

RES = {}
for src, tgt in PAIRS:
    LA, NHA, DA, HDA = shape(AutoConfig.from_pretrained(src))
    model = AutoModelForCausalLM.from_pretrained(tgt, dtype=DT, device_map=dev).eval()
    LB, NHB, DB, HDB = shape(model.config)
    base = model.model
    key = f"{src.split('/')[-1]} -> {tgt.split('/')[-1]}"
    RES[key] = {}
    log(key, dict(LA=LA, HDA=HDA, LB=LB, HDB=HDB))
    g = torch.Generator(device=dev).manual_seed(0)
    SEL = {}   # k consecutive source layers around the proportional position (shapes are what matter)
    for l in range(LB):
        c = round(l * (LA - 1) / max(1, LB - 1)); st = min(max(0, c - KSEL // 2), LA - KSEL)
        SEL[l] = list(range(st, st + KSEL))
    W = {(k, l): torch.randn(KSEL * HDA, HDB, device=dev, dtype=DT, generator=g) * 0.01 for k in "kv" for l in range(LB)}
    bW = {(k, l): torch.zeros(HDB, device=dev, dtype=DT) for k in "kv" for l in range(LB)}
    D = {(k, l): torch.randn(KSEL * RMAX, HDB, device=dev, dtype=DT, generator=g) * 0.01 for k in "kv" for l in range(LB)}
    E = {(k, s): torch.randn(3 * HDA, RMAX, device=dev, dtype=DT, generator=g) * 0.01 for k in "kv" for s in range(LA)}
    step = {(k, s): torch.rand(RMAX, device=dev, dtype=DT, generator=g) + 0.1 for k in "kv" for s in range(LA)}
    Vr = {(k, l): torch.linalg.qr(torch.randn(HDB, RANK, device=dev, generator=g))[0].to(DT) for k in "kv" for l in range(LB)}
    mu = {(k, l): torch.zeros(HDB, device=dev, dtype=DT) for k in "kv" for l in range(LB)}
    for T in TS:
      R = RES[key][str(T)] = {}
      torch.cuda.reset_peak_memory_stats()
      try:
          ids = torch.randint(0, model.config.vocab_size, (1, T), device=dev, generator=g)
          kvA = {(k, j): torch.randn(T - SINK, HDA, device=dev, dtype=DT, generator=g) for k in "kv" for j in range(LA)}
          codes = {(k, s): torch.randint(-8, 8, (T - SINK, RMAX), device=dev, dtype=torch.int8, generator=g) for k in "kv" for s in range(LA)}

          R["prefill"] = timed(lambda: base(ids, use_cache=True))
          exact = base(ids, use_cache=True).past_key_values
          ex_layers = [(exact.layers[l].keys, exact.layers[l].values) if hasattr(exact, "layers") else
                       (exact.key_cache[l], exact.value_cache[l]) for l in range(LB)]

          def fw_map():
              return {(k, l): torch.cat([kvA[(k, j)] for j in SEL[l]], 1) @ W[(k, l)] + bW[(k, l)] for k in "kv" for l in range(LB)}
          R["fw_map"] = timed(fw_map)
          Xcat = {(k, l): torch.cat([kvA[(k, j)] for j in SEL[l]], 1) for k in "kv" for l in range(LB)}
          R["fw_gemm"] = timed(lambda: [torch.addmm(bW[kl], Xcat[kl], W[kl]) for kl in Xcat])
          del Xcat

          def code_dec():
              Zq = {ks: codes[ks].to(DT) * step[ks] for ks in codes}
              return {(k, l): torch.cat([Zq[(k, s)] for s in SEL[l]], 1) @ D[(k, l)] for k in "kv" for l in range(LB)}
          R["code_dec"] = timed(code_dec)

          def encode():
              out = {}
              for k in "kv":
                  for s in range(LA):
                      js = [max(0, min(LA - 1, s + d)) for d in (-1, 0, 1)]
                      Z = torch.cat([kvA[(k, j)] for j in js], 1) @ E[(k, s)]
                      out[(k, s)] = torch.clamp(torch.round(Z / step[(k, s)]), -8, 7).to(torch.int8)
              return out
          R["encode"] = timed(encode)

          dec = fw_map()
          pos = torch.arange(SINK, T, device=dev)[None]
          def build():
              layers = []
              for l in range(LB):
                  kk = dec[("k", l)].view(T - SINK, NHB, DB).transpose(0, 1)[None]
                  cos, sin = base.rotary_emb(kk, pos)
                  kk = apply_rotary_pos_emb(kk, kk, cos, sin)[1]
                  vv = dec[("v", l)].view(T - SINK, NHB, DB).transpose(0, 1)[None]
                  layers.append((torch.cat([ex_layers[l][0][:, :, :SINK], kk], 2), torch.cat([ex_layers[l][1][:, :, :SINK], vv], 2)))
              return layers
          R["build"] = timed(build)
          lay0 = build()

          def rankdis():
              s = 0
              for kl, y in dec.items():
                  z = y - mu[kl]
                  s = s + (z.float() ** 2).sum(1) - ((z @ Vr[kl]).float() ** 2).sum(1)
              return s.topk(int(0.3 * (T - SINK))).indices
          R["rankdis"] = timed(rankdis)

          neg = torch.finfo(DT).min
          for rho in RHOS:
              k_ = int(rho * (T - SINK))
              St = torch.sort(torch.randperm(T - SINK, device=dev, generator=g)[:k_] + SINK).values
              sel = torch.zeros(T, dtype=torch.bool, device=dev); sel[St] = True
              past_ok = (torch.arange(T, device=dev)[None, :] < St[:, None]) & ~sel[None, :]
              new_ok = torch.ones(k_, k_, dtype=torch.bool, device=dev).tril()
              mask = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(DT)[None, None]
              def recompute():
                  cache = DynamicCache()
                  for l, (kk, vv) in enumerate(lay0):
                      cache.update(kk, vv, l)
                  base(ids[:, St], past_key_values=cache, use_cache=True, position_ids=St[None], attention_mask=mask)
                  out = []
                  for l in range(LB):
                      kn, vn = (cache.layers[l].keys, cache.layers[l].values) if hasattr(cache, "layers") else (cache.key_cache[l], cache.value_cache[l])
                      kb, vb = lay0[l][0].clone(), lay0[l][1].clone()
                      kb[:, :, St] = kn[:, :, T:]; vb[:, :, St] = vn[:, :, T:]
                      out.append((kb, vb))
                  return out
              R[f"recompute {rho:g}"] = timed(recompute)
              del mask
          log(key, f"T={T}", {k: round(v, 2) for k, v in R.items()})
      except torch.OutOfMemoryError:
        R["oom"] = True
        log(key, f"T={T}", "out of GPU memory, skipped")
      for _v in ("kvA", "codes", "dec", "lay0", "exact", "ex_layers", "Xcat", "mask"):
        globals().pop(_v, None)
      gc.collect(); torch.cuda.empty_cache()
      R["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
      json.dump(dict(results=RES, meta=dict(gpu=torch.cuda.get_device_name(), dtype="fp16", ksel=KSEL, rmax=RMAX,
                                            rank=RANK, rhos=RHOS, rep=REP, torch=torch.__version__)), open(OUT + ".partial", "w"))
    del model, W, D, E, step, Vr
    gc.collect(); torch.cuda.empty_cache()
json.dump(dict(results=RES, meta=dict(gpu=torch.cuda.get_device_name(), dtype="fp16", ksel=KSEL, rmax=RMAX,
                                      rank=RANK, rhos=RHOS, rep=REP, torch=torch.__version__)), open(OUT, "w"))
log("DONE")
