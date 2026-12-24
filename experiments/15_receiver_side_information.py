"""Cross-model cache transfer with receiver-side information.

A transfer method treats the receiver as blank, but the receiver already has the prompt text. It can compute
token identities for free, or run its own first m layers exactly for m/L of a prefill. The stored cache of the
other model then only has to supply what those do not predict. All maps are closed-form ridge regressions:

  S        layer l's K, V from the source's 16x codes (top-8 source layers), as in experiments 13-14
  own{m}   from the receiver's own state after m exact layers (m = 0: embeddings of the current and previous token).
           This is the idea of RidgeFill (2611.09709) and the baseline to beat: no other model is involved
  joint{m} from both. The question: how many exact layers does the other model's cache save?
  S_ex{m}  m exact layers, then S: separates "exact early layers" from "used as predictors"

  joint0p2 the embeddings of two previous tokens instead of one, and the source

Regression shrinks keys, so their length is restored. Receivers with a key normalization (Qwen3): keys are predicted
before it and passed through it; S_post predicts them after it (experiments 02-14) and S_var also restores their
variance. Receivers without one (Qwen2.5, Llama): each head's deviations from its mean key are scaled to the variance
seen in calibration; *_plain rows skip that. `+rc10_*` recomputes 10% of
the middle tokens exactly on top: at random, by the source model's surprisal (free: the source has read the text), or
by surprisal with each chosen token's successor (the key after a token is what an induction head matches).
Controls: `joint{m}_wrong` pairs the receiver's state with the cache of another document.
"""
import gc, json, math, os, random, time
from pathlib import Path
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

E_ = os.environ.get
SMOKE = E_("KV_SMOKE") == "1"
OUT = Path(E_("KV_OUT", "/content/receiver_side.json"))
SRC = E_("KV_SRC", "Qwen/Qwen3-0.6B")
TGT = E_("KV_TGT", "Qwen/Qwen3-4B")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "bf16")]
dev = E_("KV_DEVICE", "cuda")

T = int(E_("KV_T", "4096"))
PAGE, SINK_PAGES, RECENT_PAGES, SINK = 64, 1, 2, 4      # as in experiments 13-14
P_CAL = int(E_("KV_PCAL", "1024"))
C_WT = int(E_("KV_CWT", "256"))
NCAL = int(E_("KV_NCAL", "24" if SMOKE else "300"))     # sequences for the maps
NCODEC = min(NCAL, int(E_("KV_NCODEC", "24")))          # sequences for the 16x codec, as in experiments 13-14
NITEM = json.loads(E_("KV_NITEM", '{"digits": 2, "digits8": 2, "name": 2, "city": 2}' if SMOKE else
                      '{"digits": 48, "digits8": 24, "name": 24, "city": 24}'))
NWT = int(E_("KV_NWT", "2" if SMOKE else "24"))
KSEL, RMAX, RA = int(E_("KV_KSEL", "8")), 256, 16
SPLITS = [int(x) for x in E_("KV_SPLITS", "0,4,9,13").split(",")]
RHO, LAM = 0.10, 1e-3
HOT0, HOT1 = SINK_PAGES * PAGE, T - RECENT_PAGES * PAGE

QSTEP = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
QMSE = [1.0, 0.3634, 0.1188, 0.03744, 0.01154, 0.003490, 0.001035, 0.000300, 0.0000870]

if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
t0 = time.time()
torch.manual_seed(0)

def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

def free():
    gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()

def peak(what):
    if dev == "cuda":
        log(f"{what}: peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); torch.cuda.reset_peak_memory_stats()

def cache_kv(cache, i):
    return (cache.layers[i].keys, cache.layers[i].values) if hasattr(cache, "layers") else (cache.key_cache[i], cache.value_cache[i])

def mkcache(K, V):
    """K, V: sequences of [NH, Tc, DH], one per layer."""
    c = DynamicCache()
    for l in range(len(K)):
        c.update(K[l][None], V[l][None], l)
    return c

# ================================================================ prompts
tok = AutoTokenizer.from_pretrained(SRC)
tok_t = AutoTokenizer.from_pretrained(TGT)
v1, v2 = tok.get_vocab(), tok_t.get_vocab()
common = set(v1) & set(v2)
assert len(common) >= 0.999 * max(len(v1), len(v2)) and all(v1[k] == v2[k] for k in common), "tokenizers differ"
enc = lambda s: tok(s, add_special_tokens=False, return_tensors="pt").input_ids[0]

# The first half of each list is used for evaluation, the second half only in the digit/name-rich calibration text.
WORDS = ("umbrella lantern harbor velvet compass thunder orchard marble falcon blanket copper meadow candle anchor "
         "ribbon glacier saddle pepper mirror canyon violin basket feather pillow "
         "ladder walnut cotton hammer island garden button spider bridge carpet engine forest guitar helmet jacket "
         "kettle lemon magnet needle pencil rocket silver tunnel window").split()
FIRST = ("Margaret Daniel Sophie Victor Helen Oscar Laura Simon Alice Martin Clara Peter "
         "Julia Thomas Emma George Nora Philip Anna Robert Lucy Henry Grace Walter").split()
LAST = ("Holloway Bennett Fischer Morgan Lindgren Porter Sullivan Webster Carlson Dawson Ellison Foster "
        "Hughes Jensen Keller Lambert Mercer Norton Parker Quinn Russell Spencer Turner Wallace").split()
CITIES = ("Lisbon Vienna Dublin Prague Oslo Madrid Athens Warsaw Geneva Toronto Boston Seattle Chicago Denver Montreal "
          "Cairo Nairobi Sydney Tokyo Seoul "
          "Berlin Paris London Rome Moscow Delhi Beijing Havana Lima Zurich Hamburg Munich Naples Milan Helsinki "
          "Stockholm Budapest Brussels Houston Dallas").split()
half = lambda x: (x[:len(x) // 2], x[len(x) // 2:])
(WORDS_E, WORDS_C), (FIRST_E, FIRST_C), (LAST_E, LAST_C), (CITIES_E, CITIES_C) = map(half, (WORDS, FIRST, LAST, CITIES))

VAULT = ("\nThe secret passkey for the vault is {0}. Remember the passkey {0}.\n",
         "\nQuestion: What is the secret passkey for the vault?\nAnswer: The secret passkey for the vault is")
FRAMES = {"digits": VAULT, "digits8": VAULT, "word": VAULT, "name": VAULT,
          "city": ("\nThe annual meeting of the society was held in {0}. Members travelled to {0}.\n",
                   "\nQuestion: In which city was the annual meeting of the society held?\n"
                   "Answer: The annual meeting of the society was held in")}

def draw(kind, rng):
    if kind == "digits": return str(rng.randint(10000, 99999))
    if kind == "digits8": return str(rng.randint(10000000, 99999999))   # longer than any number in rich_text
    if kind == "word": return rng.choice(WORDS_E)
    if kind == "name": return f"{rng.choice(FIRST_E)} {rng.choice(LAST_E)}"
    return rng.choice(CITIES_E)

wt_train = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
wt_test = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids_train = tok(wt_train, return_tensors="pt").input_ids[0]
ids_test = tok(wt_test, return_tensors="pt").input_ids[0]

DEPTHS = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]
n_pages = T // PAGE

def insert(i, needle):
    page = max(SINK_PAGES, min(n_pages - RECENT_PAGES - 1, int(round(DEPTHS[i % 6] * n_pages))))
    pos = page * PAGE + 4
    off = (i * 7919) % max(1, len(ids_test) - T)
    hay = ids_test[off:off + T].clone()
    end = min(HOT1, pos + len(needle))
    hay[pos:end] = needle[:end - pos]
    return hay, pos, end

ITEMS = {}
for kind, n in NITEM.items():
    frame, q = FRAMES[kind]
    rv, ra = random.Random(42), random.Random(1234)      # the same prompts as experiment 14
    vals = [draw(kind, rv) for _ in range(48)]
    lst = []
    for i, val in enumerate(vals):
        cands = [val]
        while len(cands) < 10:
            c = draw(kind, ra)
            if c not in cands: cands.append(c)
        pre, s, e = insert(i, enc(frame.format(val)))
        lst.append(dict(pre=pre, span=(s, e), q=enc(q), cands=[enc(" " + c) for c in cands], text=cands, depth=DEPTHS[i % 6]))
    ITEMS[kind] = lst
WT = [(ids_test[i * (T + C_WT):i * (T + C_WT) + T], ids_test[i * (T + C_WT) + T:(i + 1) * (T + C_WT)])
      for i in range(min(NWT, len(ids_test) // (T + C_WT)))]
cal_ids = [ids_train[c * P_CAL:(c + 1) * P_CAL] for c in range(NCAL)]
assert len(cal_ids[-1]) == P_CAL
NCODE = int(E_("KV_CALCODE", "0"))                       # experiment 21: the last NCODE sequences are Python code (0 in all earlier experiments)
if NCODE:
    import sysconfig
    _lib = sorted(p for p in Path(sysconfig.get_paths()["stdlib"]).glob("*.py") if p.stat().st_size > 8000); random.Random(0).shuffle(_lib)
    ids_code = enc("\n\n".join(p.read_text(errors="ignore") for p in _lib))
    CODE = [(ids_code[i * (T + C_WT):i * (T + C_WT) + T], ids_code[i * (T + C_WT) + T:(i + 1) * (T + C_WT)]) for i in range(NWT)]
    assert len(ids_code) > NWT * (T + C_WT) + NCODE * P_CAL     # tested on the first files, calibrated on the last ones
    cal_ids[-NCODE:] = [ids_code[len(ids_code) - (c + 1) * P_CAL:len(ids_code) - c * P_CAL] for c in reversed(range(NCODE))]
log(f"T={T}, items {NITEM}, {len(WT)} WikiText items, {NCAL} calibration sequences")

# ================================================================ models
class M:
    def __init__(self, name):
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=DT, device_map=dev).eval()
        c = self.m.config
        self.name, self.L = name, c.num_hidden_layers
        self.NH = c.num_key_value_heads
        self.DH = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.HD = self.NH * self.DH
        self.cap = None
        for i, layer in enumerate(self.m.model.layers):
            at = layer.self_attn
            at.k_proj.register_forward_hook(self._hook(2 * self.L + i))
            (at.k_norm if hasattr(at, "k_norm") else at.k_proj).register_forward_hook(self._hook(i))
            at.v_proj.register_forward_hook(self._hook(self.L + i))
            layer.register_forward_pre_hook(self._state(i), with_kwargs=True)
        self.normed = hasattr(self.m.model.layers[0].self_attn, "k_norm")
        log(f"{name}: L={self.L} NH={self.NH} DH={self.DH} HD={self.HD}")

    def _hook(self, slot):
        def f(mod, inp, out):
            if self.cap is not None: self.cap[slot] = out[0].reshape(-1, self.HD)
        return f

    def _state(self, i):
        def f(mod, args, kw):
            if self.cap is not None and i in SPLITS and i > 0:
                self.states[i] = (args[0] if args else kw["hidden_states"])[0]
        return f

    def run(self, ids, want_cache=False):
        """K (after normalization) and V [2L, T, HD], K before normalization [L, T, HD], states at the splits, output."""
        self.cap, self.states = [None] * (3 * self.L), {}
        out = self.m.model(ids[None].to(dev), use_cache=want_cache)
        cap, self.cap = self.cap, None
        return torch.stack(cap[:2 * self.L]), torch.stack(cap[2 * self.L:]), self.states, out

    def knorm(self, l, k):
        """Receiver's own key normalization on [T, HD] (identity for models without it)."""
        if not self.normed: return k
        return self.m.model.layers[l].self_attn.k_norm(k.to(DT).view(-1, self.NH, self.DH)).reshape(-1, self.HD)

    def rope(self, K_pre):
        """[L, T, HD] -> [L, NH, T, DH] with RoPE at positions 0..T-1."""
        n = K_pre.shape[1]
        k = K_pre.to(DT).view(self.L, n, self.NH, self.DH).transpose(1, 2)
        cos, sin = self.m.model.rotary_emb(torch.empty((1, 1, n, self.DH), device=dev, dtype=DT), torch.arange(n, device=dev)[None])
        return apply_rotary_pos_emb(k, k, cos.expand(self.L, -1, -1), sin.expand(self.L, -1, -1))[0]

    def heads(self, V):
        return V.to(DT).view(self.L, V.shape[1], self.NH, self.DH).transpose(1, 2)

    def choose(self, K, V, item):
        """One pass over [question, cand 0, ..., cand 9]; a 4D mask hides candidates from each other."""
        q, cands = item["q"], item["cands"]
        Tc, Lq = K[0].shape[1], len(q)
        ids = torch.cat([q] + cands); n = len(ids)
        pos = torch.arange(n); seg = torch.zeros(n, dtype=torch.long)
        o = Lq; starts = []
        for j, c in enumerate(cands):
            pos[o:o + len(c)] = torch.arange(Lq, Lq + len(c)); seg[o:o + len(c)] = j + 1
            starts.append(o); o += len(c)
        ok = (torch.arange(n)[:, None] >= torch.arange(n)[None]) & ((seg[None] == 0) | (seg[None] == seg[:, None]))
        mask = torch.zeros(n, Tc + n, dtype=DT); mask[:, Tc:][~ok] = torch.finfo(DT).min
        out = self.m(ids[None].to(dev), past_key_values=mkcache(K, V), position_ids=(T + pos)[None].to(dev),
                     attention_mask=mask[None, None].to(dev), use_cache=False).logits[0].float()
        lps, em = [], None
        for s, c in zip(starts, cands):
            rows = [Lq - 1] + list(range(s, s + len(c) - 1))
            lg = out[rows]
            lps.append(-F.cross_entropy(lg, c.to(dev), reduction="none"))
            if em is None: pred = lg.argmax(-1).cpu(); em = float(torch.equal(pred, c))
        tot = torch.stack([x.sum() for x in lps])
        return dict(nll=round(-lps[0].mean().item(), 4), em=em, pick=int(tot.argmax()),
                    margin=round((tot[0] - tot[1]).item(), 4), lp=[round(x, 3) for x in lps[0].tolist()], pred=tok.convert_ids_to_tokens(pred.tolist()))

    def cont_nll(self, K, V, cont):
        out = self.m(cont[None].to(dev), past_key_values=mkcache(K, V),
                     position_ids=torch.arange(T, T + len(cont), device=dev)[None], use_cache=False)
        return round(F.cross_entropy(out.logits[0, :-1].float(), cont[1:].to(dev)).item(), 5)

A, B = M(SRC), M(TGT)
LA, LB, HB = A.L, B.L, B.m.config.hidden_size
SPLITS = [m for m in SPLITS if m < LB]

# ================================================================ codecs (same construction as experiment 13)
def allocate(var_w, budget):
    d = np.array(QMSE)
    gains = var_w[:, None] * (d[:-1] - d[1:])[None, :]
    flat = gains.ravel(); k = min(budget, flat.size)
    top = np.argpartition(-flat, k - 1)[:k]
    bits = np.zeros(var_w.shape[0], dtype=np.int64); np.add.at(bits, top // 8, 1)
    return bits

class Codec:
    """Per-layer PCA (rank <= 256) with fixed uniform quantizers at 16x, fitted on the base calibration set."""
    def __init__(self, acts, model):
        S, HD = 2 * model.L, model.HD
        R = min(RMAX, HD)
        self.mu, self.E = torch.empty(S, HD, device=dev), torch.empty(S, HD, R, device=dev)
        self.step, self.bits = torch.empty(S, R, device=dev), torch.empty(S, R, device=dev)
        for s in range(S):
            X = torch.cat([acts[c][s] for c in range(len(acts))]).to(dev).double()
            mu = X.mean(0); X -= mu
            ev, U = torch.linalg.eigh(X.T @ X / len(X))
            ev = ev[-R:].flip(0).clamp_min(0)
            w = allocate(ev.cpu().numpy(), 16 * HD // RA)
            st = ev.sqrt().float()
            for b, q in QSTEP.items(): st[torch.from_numpy(w == b).to(dev)] *= q
            self.mu[s], self.E[s], self.step[s], self.bits[s] = mu.float(), U[:, -R:].flip(1).float(), st, torch.from_numpy(w).to(dev).float()

    def encode(self, kv): return torch.bmm(kv.float() - self.mu[:, None], self.E)

    def quant(self, Z):
        half_ = (2 ** (self.bits - 1))[:, None]; st = self.step[:, None].clamp_min(1e-20)
        idx = torch.minimum(torch.maximum(torch.floor(Z / st), -half_), half_ - 1)
        return torch.where(self.bits[:, None] > 0, (idx + 0.5) * st, torch.zeros_like(Z))

    def decode(self, Z): return torch.bmm(Z, self.E.transpose(1, 2)) + self.mu[:, None]

log("fitting the 16x codec")
_a = [A.run(x)[0][:, SINK:].cpu() for x in cal_ids[:NCODEC]]
codA = Codec(_a, A); R = codA.E.shape[-1]
del _a; free()

# ================================================================ closed-form maps
# Receiver-side features, standardized: embeddings of the current and the two previous tokens, then the state at each split.
BLOCKS, LAY, _o = {}, {}, 3 * HB                         # block name -> columns, number of exact layers
for m in SPLITS:
    if m == 0: BLOCKS["0"], BLOCKS["0p2"], LAY["0"], LAY["0p2"] = slice(0, 2 * HB), slice(0, 3 * HB), 0, 0
    else: BLOCKS[str(m)], LAY[str(m)] = slice(_o, _o + HB), m; _o += HB
NHF, NZ, NY = _o, LA * R, LB * B.HD
KINDS = "kvp" if B.normed else "kv"                      # k: K before normalization, v: V, p: K after normalization

def hfeat(ids, states):
    e = B.m.model.embed_tokens(ids.to(dev)).float()
    return torch.cat([e, torch.cat([e[:1], e[:-1]]), torch.cat([e[:1], e[:1], e[:-2]])] + [states[m].float() for m in SPLITS if m > 0], 1)

flat = lambda x: x.transpose(0, 1).flatten(1).float()    # [L, T, d] -> [T, L * d]
Z0 = lambda n1, n2: torch.zeros(n1, n2, device=dev)
# The source encodes everything first, so that it does not share the GPU with the receiver and the covariances.
codes = [codA.quant(codA.encode(A.run(ids)[0]))[:, SINK:].half().cpu() for ids in cal_ids]
A.m.to("cpu"); free()
log(f"source codes ready, {sum(x.numel() for x in codes) * 2 / 1e9:.1f} GB in host memory")
GHH, GZH, GZZ = Z0(NHF, NHF), {k: Z0(NZ, NHF) for k in "kv"}, {k: Z0(NZ, NZ) for k in "kv"}
CH, CZ = {k: Z0(NHF, NY) for k in "kv"}, {k: Z0(NZ, NY) for k in KINDS}
SUM, YY, SH, n_tok = {}, {}, None, 0

for c, ids in enumerate(cal_ids):
    kvB, kpre, st, _ = B.run(ids)
    Z = codes[c].to(dev)
    D = {"h": hfeat(ids, st)[SINK:], "zk": flat(Z[:LA]), "zv": flat(Z[LA:]),
         "k": flat(kpre[:, SINK:]), "v": flat(kvB[LB:, SINK:])}
    if B.normed: D["p"] = flat(kvB[:LB, SINK:])
    if SH is None:                                       # constant shift (and scale for h) from the first sequence
        SH = {x: d.mean(0) for x, d in D.items()}; SDH = D["h"].std(0).clamp_min(1e-3)
        SUM = {x: torch.zeros(d.shape[1], dtype=torch.float64, device=dev) for x, d in D.items()}
        YY = {x: torch.zeros(NY, dtype=torch.float64, device=dev) for x in KINDS}
    for x in D: D[x] -= SH[x]
    D["h"] /= SDH
    for x, d in D.items(): SUM[x] += d.sum(0).double()
    for x in KINDS: YY[x] += D[x].pow(2).sum(0).double()
    n_tok += len(D["h"])
    GHH.addmm_(D["h"].T, D["h"])                         # in place: a temporary of this size would not fit next to a 7B model
    for k in "kv":
        z = D["z" + k]
        GZH[k].addmm_(z.T, D["h"]); GZZ[k].addmm_(z.T, z); CH[k].addmm_(D["h"].T, D[k]); CZ[k].addmm_(z.T, D[k])
    if B.normed: CZ["p"].addmm_(D["zk"].T, D["p"])
    codes[c] = None
    del D, Z, z, kvB, kpre, st
    if c % 50 == 49: log(f"calibration {c + 1}/{NCAL}")
peak("calibration")
B.m.to("cpu"); free()

MU = {x: s / n_tok for x, s in SUM.items()}
def cov_(M_, a, b): M_ /= n_tok; M_ -= torch.outer(MU[a], MU[b]).float(); return M_
cov_(GHH, "h", "h")
for k in "kv": cov_(GZH[k], "z" + k, "h"); cov_(GZZ[k], "z" + k, "z" + k); cov_(CH[k], "h", k); cov_(CZ[k], "z" + k, k)
if B.normed: cov_(CZ["p"], "zk", "p")
VAR = {x: (YY[x] / n_tok - MU[x] ** 2).view(LB, B.HD) for x in KINDS}

def chol(G):
    G = G.double(); G.diagonal().add_(LAM * G.diagonal().mean())
    return torch.linalg.cholesky(G)

src = lambda s: slice(s * R, (s + 1) * R)
SEL, FAC = {}, {}
for k in "kv":
    fac = [chol(GZZ[k][src(s), src(s)]) for s in range(LA)]
    for l in range(LB):
        Cl = CZ[k][:, l * B.HD:(l + 1) * B.HD].double()
        r2 = [(Cl[src(s)] * torch.cholesky_solve(Cl[src(s)], fac[s])).sum().item() for s in range(LA)]
        SEL[(k, l)] = torch.cat([torch.arange(LA * R)[src(s)] for s in sorted(np.argsort(r2)[-min(KSEL, LA):].tolist())]).to(dev)

MAP, R2, GAIN = {}, {}, {}
MAPDEV = "cpu" if sum(x.numel() * x.element_size() for x in B.m.parameters()) > 12e9 else dev   # next to a 7B model they do not fit

def store(name, x, l, idx, blk, WS, WH):
    """x: target; idx: code columns or None; blk: receiver-side block or None."""
    yl = slice(l * B.HD, (l + 1) * B.HD); z = "z" + ("k" if x == "p" else x)
    b = MU[x][yl] + SH[x][yl]; ev = torch.zeros(B.HD, dtype=torch.float64, device=dev)
    if WS is not None: b = b - MU[z][idx] @ WS; ev += (WS * CZ[x][:, yl][idx].double()).sum(0)
    if WH is not None: b = b - MU["h"][BLOCKS[blk]] @ WH; ev += (WH * CH[x][BLOCKS[blk], yl].double()).sum(0)
    keep = lambda W: None if W is None else W.half().to(MAPDEV)
    MAP[(name, x, l)] = (keep(WS), keep(WH), b.float(), idx, blk)
    R2.setdefault(name, {}).setdefault(x, []).append(round((ev.sum() / VAR[x][l].sum()).item(), 4))
    if x == "k":                                         # sd of the exact key over sd of its estimate, per head
        GAIN[(name, l)] = (VAR[x][l].view(B.NH, B.DH).sum(1) / ev.view(B.NH, B.DH).sum(1).clamp_min(1e-9)).sqrt().clamp_max(3.0).float()

for x, k in [("k", "k"), ("v", "v")] + ([("p", "k")] if B.normed else []):   # source only
    for l in range(LB):
        idx = SEL[(k, l)]
        WS = torch.cholesky_solve(CZ[x][:, l * B.HD:(l + 1) * B.HD][idx].double(), chol(GZZ[k][idx][:, idx]))
        store("S", x, l, idx, None, WS, None)
        if x == "p":
            est = (WS * (GZZ[k][idx][:, idx].double() @ WS)).sum(0).view(B.NH, B.DH).sum(1)
            FAC[l] = (VAR["p"][l].view(B.NH, B.DH).sum(1) / est).sqrt().float()
for blk, cols in BLOCKS.items():                         # receiver only, and both (block elimination of the shared part)
    m, LH = LAY[blk], chol(GHH[cols, cols])
    for k in "kv":
        P = torch.cholesky_solve(GZH[k][:, cols].T.double(), LH)                   # G_HH^-1 G_HZ
        Sc = GZZ[k].double() - GZH[k][:, cols].double() @ P
        ridge = LAM * GZZ[k].diagonal().double().mean()
        for l in range(m, LB):
            yl, idx = slice(l * B.HD, (l + 1) * B.HD), SEL[(k, l)]
            PY = torch.cholesky_solve(CH[k][cols, yl].double(), LH)
            if blk != "0p2": store(f"own{blk}", k, l, None, blk, None, PY)
            S2 = Sc[idx][:, idx]; S2.diagonal().add_(ridge)
            WS = torch.cholesky_solve(CZ[k][:, yl][idx].double() - P[:, idx].T @ CH[k][cols, yl].double(), torch.linalg.cholesky(S2))
            store(f"joint{blk}", k, l, idx, blk, WS, PY - P[:, idx] @ WS)
        del P, Sc
    log(f"block {blk}: explained variance over layers >= {m}, K / V: " + ", ".join(
        f"{n} {np.mean(R2[n]['k'][-(LB - m):]):.3f} / {np.mean(R2[n]['v'][-(LB - m):]):.3f}" for n in ("S", f"own{blk}", f"joint{blk}") if n in R2))
muP = {x: (MU[x] + SH[x]).float().view(LB, B.HD) for x in KINDS if x != "v"}
log("key gain, mean over heads and layers:", {n: round(torch.stack([g for (a_, _), g in GAIN.items() if a_ == n]).mean().item(), 3) for n in R2})
SH, SDH = {x: v.float() for x, v in SH.items()}, SDH.float()
del GHH, GZH, GZZ, CH, CZ, LH, S2; free()
peak("fitting")
A.m.to(dev); B.m.to(dev)

# ================================================================ conditions
HOT = torch.cat([torch.arange(HOT0), torch.arange(HOT1, T)]).to(dev)

class Prompt:
    def __init__(self, ids, wrong):
        self.ids = ids
        kvA, _, _, outA = A.run(ids)
        self.Z = codA.quant(codA.encode(kvA)).half()
        h = outA.last_hidden_state[0]                    # surprisal of every token under the source model
        self.sur = torch.zeros(T, device=dev)
        for i in range(0, T - 1, 512):
            j = min(i + 512, T - 1)
            self.sur[i + 1:j + 1] = F.cross_entropy(A.m.lm_head(h[i:j]).float(), ids[i + 1:j + 1].to(dev), reduction="none")
        del kvA, outA, h
        self.Zw = codA.quant(codA.encode(A.run(wrong)[0])).half()
        _, _, st, out = B.run(ids, want_cache=True)
        K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(LB)])
        self.Kx, self.Vx = torch.cat(K), torch.cat(V)
        self.H = ((hfeat(ids, st) - SH["h"]) / SDH).half()

    def predict(self, name, exact_until=0, post=False, var=None, Z=None):
        """Cache of the receiver: layers below exact_until are exact, the others come from the maps `name`.
        var restores the variance of the keys; by default only where no key normalization restores their length."""
        var = (not B.normed) if var is None else var
        Z = self.Z if Z is None else Z
        out = {}
        for k in "kv":
            x = "p" if (post and k == "k") else k
            zz = (flat(Z[:LA] if k == "k" else Z[LA:]) - SH["z" + k]) if name[0] in "Sj" else None
            Y = torch.zeros(LB, T, B.HD, device=dev, dtype=DT)
            for l in range(exact_until, LB):
                WS, WH, b, idx, blk = MAP[(name, x, l)]
                y = b.expand(T, -1).clone()
                if WS is not None: y += zz[:, idx] @ WS.to(dev).float()
                if WH is not None: y += self.H[:, BLOCKS[blk]].float() @ WH.to(dev).float()
                if var and k == "k": y = muP[x][l] + (FAC[l] if post else GAIN[(name, l)]).repeat_interleave(B.DH) * (y - muP[x][l])
                Y[l] = B.knorm(l, y) if x == "k" else y
            out[k] = Y
        K, V = B.rope(out["k"]), B.heads(out["v"]).clone()
        K[:, :, HOT], V[:, :, HOT] = self.Kx[:, :, HOT], self.Vx[:, :, HOT]
        K[:exact_until], V[:exact_until] = self.Kx[:exact_until], self.Vx[:exact_until]
        return K, V

    def pick(self, rule):
        n, mid = int(RHO * T), torch.arange(HOT0, HOT1, device=dev)
        if rule == "rand": return mid[torch.randperm(len(mid), generator=torch.Generator().manual_seed(0)).to(dev)[:n]].sort().values
        order = mid[self.sur[mid].argsort(descending=True)]
        if rule == "surp": return order[:n].sort().values
        both = torch.stack([order, (order + 1).clamp_max(HOT1 - 1)], 1).flatten().tolist()   # token and its successor
        return torch.tensor(list(dict.fromkeys(both))[:n], device=dev).sort().values

    def recompute(self, K, V, rule):
        """The receiver runs the chosen tokens through all layers, attending causally to the given cache and to each other."""
        s = self.pick(rule); keep = torch.ones(T, dtype=torch.bool, device=dev); keep[s] = False
        o = keep.nonzero()[:, 0]
        ok = torch.cat([s[:, None] > o[None], s[:, None] >= s[None]], 1)
        mask = torch.zeros(ok.shape, dtype=DT, device=dev).masked_fill_(~ok, torch.finfo(DT).min)
        c = B.m.model(self.ids[s.cpu()][None].to(dev), past_key_values=mkcache(K[:, :, o], V[:, :, o]), position_ids=s[None],
                      attention_mask=mask[None, None], use_cache=True).past_key_values
        K2, V2 = zip(*[cache_kv(c, l) for l in range(LB)])
        return torch.cat(K2), torch.cat(V2)

def conditions(p):
    yield "exact", p.Kx, p.Vx
    yield "drop", p.Kx[:, :, HOT], p.Vx[:, :, HOT]
    if B.normed:
        yield ("S_post", *p.predict("S", post=True))
        yield ("S_var", *p.predict("S", post=True, var=True))
    else: yield ("S_plain", *p.predict("S", var=False))
    base = {"S": p.predict("S")}
    yield ("S", *base["S"])
    for blk, m in LAY.items():
        if m > 0: yield (f"S_ex{m}", *p.predict("S", m))
        for n in (f"own{blk}", f"joint{blk}"):
            if n not in R2: continue
            r = p.predict(n, m)
            if blk == RC: base[n] = r
            yield (n, *r)
            if not B.normed: yield (f"{n}_plain", *p.predict(n, m, var=False))
        yield (f"joint{blk}_wrong", *p.predict(f"joint{blk}", m, Z=p.Zw))
    for n, rules in (("S", ("rand", "surp", "surp2")), (f"own{RC}", ("surp2",)), (f"joint{RC}", ("rand", "surp", "surp2"))):
        for rule in rules: yield (f"{n}+rc10_{rule}", *p.recompute(*base[n], rule))

RC = str(SPLITS[min(1, len(SPLITS) - 1)])                # block used for the recompute rows

# ================================================================ sanity
it = ITEMS["digits"][0]
p = Prompt(it["pre"], it["pre"])
n = len(it["cands"][0]); full = torch.cat([it["pre"], it["q"], it["cands"][0]])
lg = B.m(full[None].to(dev), logits_to_keep=n + 1).logits[0].float()
ref = F.cross_entropy(lg[-n - 1:-1], it["cands"][0].to(dev)).item()
got = B.choose(p.Kx, p.Vx, it)["nll"]
rc = B.choose(*p.recompute(p.Kx, p.Vx, "surp2"), it)["nll"]     # recomputing on an exact cache must change nothing
_kpre = B.run(it["pre"])[1]
dk = max((B.knorm(l, _kpre[l]).float() - B.run(it["pre"])[0][l].float()).abs().max().item() for l in (0, LB - 1))
log(f"sanity: answer NLL plain {ref:.4f}, exact cache {got:.4f}, after recompute on it {rc:.4f}; own key normalization reproduced to {dk:.1e}")
tol = 5e-3 if DT == torch.float32 else 0.15
assert abs(got - ref) < tol and abs(rc - got) < tol and dk < 1e-2
del p, lg, _kpre; free(); peak("sanity")

# ================================================================ evaluation
RES = {"meta": dict(src=SRC, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, ncal_tokens=n_tok, splits=SPLITS, layers=LB, rho=RHO, smoke=SMOKE, key_norm=B.normed,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__, r2=R2,
                    macs=dict(source=KSEL * R * B.HD * 2, state=HB * B.HD * 2, embed=2 * HB * B.HD * 2,
                              layer=sum(x.numel() for x in B.m.model.layers[0].parameters())),
                    key_gain={n: round(torch.stack([g for (a_, _), g in GAIN.items() if a_ == n]).mean().item(), 4) for n in R2}),
       "needle": {}, "wt2": []}

def save(final=False):
    RES["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    (OUT if final else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))

def show(rows, kind):
    f = lambda c: [r["cond"][c] for r in rows]
    names = list(rows[0]["cond"])
    if kind == "wikitext": return " ".join(f"{c}:{math.exp(np.mean(f(c))):.2f}" for c in names)
    return " ".join(f"{c}:{np.mean([x['em'] for x in f(c)]):.2f}/{np.mean([x['pick'] == 0 for x in f(c)]):.2f}/{np.mean([x['nll'] for x in f(c)]):.2f}" for c in names)

for kind, n_it in NITEM.items():
    RES["needle"][kind] = rows = []
    for i, it in enumerate(ITEMS[kind][:n_it]):
        # wrong document: same needle depth, other text, and a different answer (names of cities repeat)
        other = next(x for x in (ITEMS[kind][(i + 6 * k) % 48] for k in range(1, 8)) if x["text"][0] != it["text"][0])
        p = Prompt(it["pre"], other["pre"])
        s0, e0 = it["span"]
        row = dict(text=it["text"], depth=it["depth"], cond={},
                   covered={r: round(((p.pick(r) >= s0) & (p.pick(r) < e0)).sum().item() / (e0 - s0), 3) for r in ("rand", "surp", "surp2")})
        for name, K, V in conditions(p):
            row["cond"][name] = B.choose(K, V, it); del K, V
        rows.append(row); del p; free()
        if i == 0: peak(f"first {kind} prompt")
        if i % 8 == 7 or i == n_it - 1: log(f"{kind} {i + 1}/{n_it} (em/choice/nll)", show(rows, kind)); save()

for i, (pre, cont) in enumerate(WT):
    p = Prompt(pre, WT[(i + len(WT) // 2) % len(WT)][0])   # half the corpus away, as in experiment 14
    RES["wt2"].append(dict(cond={name: B.cont_nll(K, V, cont) for name, K, V in conditions(p)}))
    del p; free()
log("WikiText ppl", show(RES["wt2"], "wikitext"))
save(final=True)
log(f"PASSED, wrote {OUT}")
