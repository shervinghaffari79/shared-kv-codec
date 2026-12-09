"""bf16 noise floor: how far do two mathematically equal prefills of Qwen3-4B drift apart?"""
import torch, sys
OUTF = open("/content/diag.txt", "w")
def out(*a):
    print(*a, flush=True); print(*a, file=OUTF, flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from datasets import load_dataset
torch.set_grad_enabled(False)
dev = "cuda"
name = "Qwen/Qwen3-4B"
tok = AutoTokenizer.from_pretrained(name)
txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"][:400])
ids = tok(txt, return_tensors="pt").input_ids[0][:1024].to(dev)
T, SINK = len(ids), 4
def kv(c, l): return (c.layers[l].keys, c.layers[l].values) if hasattr(c, "layers") else (c.key_cache[l], c.value_cache[l])
for dt in (torch.bfloat16, torch.float16, torch.float32):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dt, device_map=dev).eval()
    L = m.config.num_hidden_layers
    a = m.model(ids[None], use_cache=True).past_key_values                      # default causal path
    neg = torch.finfo(dt).min
    mask = torch.full((T, T), neg, device=dev, dtype=dt).triu(1)[None, None]    # explicit additive causal mask
    b = m.model(ids[None], use_cache=True, attention_mask=mask).past_key_values
    # full recompute path: sinks from a, all other positions recomputed with a custom mask
    c0 = DynamicCache()
    for l in range(L): c0.update(kv(a, l)[0][:, :, :SINK].clone(), kv(a, l)[1][:, :, :SINK].clone(), l)
    S = torch.arange(SINK, T, device=dev)
    new_ok = torch.ones(T - SINK, T - SINK, dtype=torch.bool, device=dev).tril()
    past_ok = torch.ones(T - SINK, SINK, dtype=torch.bool, device=dev)
    mk = torch.where(torch.cat([past_ok, new_ok], 1), 0.0, neg).to(dt)[None, None]
    m.model(ids[S][None], past_key_values=c0, use_cache=True, position_ids=S[None], attention_mask=mk)
    def err(x, y, i):
        xs, ys = kv(x, l)[i].float(), kv(y, l)[i].float()
        return ((xs - ys).abs().max() / ys.abs().max()).item(), ((xs - ys).norm() / ys.norm()).item()
    for lab, other in (("explicit mask", b), ("full recompute", c0)):
        mx = max(max(err(other, a, 0)[0], err(other, a, 1)[0]) for l in range(L))
        fr = max(max(err(other, a, 0)[1], err(other, a, 1)[1]) for l in range(L))
        out(f"{str(dt):15s} {lab:15s} vs default prefill: max-abs rel {mx:.2e}, Frobenius rel (worst layer) {fr:.2e}")
    del m, a, b, c0; torch.cuda.empty_cache()
out("DIAG DONE")
