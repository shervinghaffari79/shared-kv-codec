"""Why does a transferred cache lose passkeys? Causal diagnosis on one model pair.

Experiment 13 found 0% needle exact-match whenever the receiver reads transferred pages without
recomputing them. This script locates the loss. The first 64 tokens and the last 128 stay exact (as in
experiment 13), every middle token is present, and only the origin of the middle K and V changes:

  exact        receiver's own KV                      own16   receiver's own 16x codec (compression only)
  raw          uncompressed top-8 ridge map (A -> B)   rank    rank-256 codes, not quantized
  q16          16x codes (`cross_full_decode` of experiment 13)

  *_K / *_V        only K / only V transferred, the other one exact
  iso_*            only the needle sentence is transferred, everything else exact
  fix_*            only the needle sentence is exact, everything else transferred
  band{b}_*        keys exact (or transferred) in one quarter of the depth only
  *_Knorm          transferred K rescaled to the exact key's norm per token and head (oracle), exact V
  *_Kcal / *_Kvar  transferred K and V, K rescaled with calibration statistics only: to the mean key norm per
                   head / so that its variance around the mean matches the exact keys (undoes regression shrinkage)
  *_swap           cache of the same document with another passkey   (does the passkey reach the receiver?)
  *_wrong          cache of another document with a needle at the same position (is the effect specific?)
  *_more/*_digit   decoder fitted on 24 more WikiText sequences / on 24 sequences rich in numbers and names

Scores: exact match, answer NLL, and a 10-way forced choice among answers of the same type (chance 10%),
which stays comparable between digits, words, names and cities. Every prompt is saved.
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
OUT = Path(E_("KV_OUT", "/content/passkey.json"))
SRC = E_("KV_SRC", "Qwen/Qwen3-0.6B")
TGT = E_("KV_TGT", "Qwen/Qwen3-4B")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[E_("KV_DTYPE", "bf16")]
dev = E_("KV_DEVICE", "cuda")

T = int(E_("KV_T", "1024" if SMOKE else "4096"))
PAGE, SINK_PAGES, RECENT_PAGES, SINK = 64, 1, 2, 4      # as in experiment 13
P_CAL = int(E_("KV_PCAL", "1024"))
C_WT = int(E_("KV_CWT", "256"))
NCAL = int(E_("KV_NCAL", "24"))                         # sequences per calibration block
NITEM = int(E_("KV_NITEM", "12" if SMOKE else "48"))
NWT = int(E_("KV_NWT", "4" if SMOKE else "24"))
NHOLD = max(1, NCAL // 6)                               # held-out sequences for the ridge of the raw map
KSEL, RMAX, RA = int(E_("KV_KSEL", "8")), 256, 16
LAMS = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0]
TYPES = E_("KV_TYPES", "digits,digits8,word,name,city").split(",")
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

def rich_text(rng):
    """Records full of numbers, names, words and cities; no wording or content word shared with the test frames."""
    n = lambda a, b: rng.randint(a, b)
    who = lambda: f"{rng.choice(FIRST_C)} {rng.choice(LAST_C)}"
    forms = [lambda: f"Order {n(10000, 99999)} was shipped to {who()} in {rng.choice(CITIES_C)} on {n(1, 28)} March {n(1900, 2025)}.",
             lambda: f"{who()} paid {n(100, 99999)} for the {rng.choice(WORDS_C)}, invoice number {n(10000, 99999)}.",
             lambda: f"Tracking code {n(10000, 99999)}, label {rng.choice(WORDS_C)}, contact {who()}, phone {n(100, 999)} {n(1000, 9999)}.",
             lambda: f"Room {n(1, 999)} at the {rng.choice(CITIES_C)} office is assigned to {who()} (badge {n(10000, 99999)}).",
             lambda: f"The {rng.choice(WORDS_C)} weighs {n(1, 999)}.{n(0, 9)} kilograms and has serial number {n(10000, 99999)}."]
    return " ".join(rng.choice(forms)() for _ in range(P_CAL // 12))

_rc = random.Random(7)
cal_ids = [ids_train[c * P_CAL:(c + 1) * P_CAL] for c in range(2 * NCAL)] + [enc(rich_text(_rc))[:P_CAL] for _ in range(NCAL)]
assert all(len(x) == P_CAL for x in cal_ids)
CALSETS = {"base": list(range(NCAL)), "more": list(range(2 * NCAL)), "digit": list(range(NCAL)) + list(range(2 * NCAL, 3 * NCAL))}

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
for kind in TYPES:
    frame, q = FRAMES[kind]
    rv, ra = random.Random(42), random.Random(1234)   # rv(42) reproduces the passkeys of experiment 13 at its first T
    vals = [draw(kind, rv) for _ in range(NITEM)]
    lst = []
    for i, val in enumerate(vals):
        cands = [val]
        while len(cands) < 10:                        # candidate 1 is the passkey of the swapped document
            c = draw(kind, ra)
            if c not in cands: cands.append(c)
        nd, nd_alt = enc(frame.format(val)), enc(frame.format(cands[1]))
        pre, s, e = insert(i, nd)
        pre_alt, _, e2 = insert(i, nd_alt)
        lst.append(dict(pre=pre, pre_alt=pre_alt, span=(s, max(e, e2)), q=enc(q), cands=[enc(" " + c) for c in cands],
                        text=cands, depth=DEPTHS[i % 6],
                        digit_pos=[(s + j, int(tok.decode([t]))) for j, t in enumerate(nd.tolist()[:e - s])
                                   if tok.decode([t]).isdigit() and len(tok.decode([t])) == 1]))
    ITEMS[kind] = lst
WT = [(ids_test[i * (T + C_WT):i * (T + C_WT) + T], ids_test[i * (T + C_WT) + T:(i + 1) * (T + C_WT)])
      for i in range(min(NWT, len(ids_test) // (T + C_WT)))]
log(f"T={T}, {NITEM} items x {TYPES}, {len(WT)} WikiText items; e.g. {[ITEMS[k][0]['text'][:2] for k in TYPES]}")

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
            kmod = at.k_norm if hasattr(at, "k_norm") else at.k_proj
            kmod.register_forward_hook(self._hook(i))
            at.v_proj.register_forward_hook(self._hook(self.L + i))
        log(f"{name}: L={self.L} NH={self.NH} DH={self.DH} HD={self.HD}")

    def _hook(self, slot):
        def f(mod, inp, out):
            if self.cap is not None: self.cap[slot] = out[0].reshape(-1, self.HD)
        return f

    def pre(self, ids, want_cache=False):
        """pre-RoPE K and V: [2L, T, HD] (K first); optionally the exact post-RoPE cache as [L, NH, T, DH] pairs."""
        self.cap = [None] * (2 * self.L)
        out = self.m.model(ids[None].to(dev), use_cache=want_cache)
        kv, self.cap = torch.stack(self.cap), None
        if not want_cache: return kv
        K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(self.L)])
        return kv, torch.cat(K), torch.cat(V)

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
LA, LB = A.L, B.L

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
            X = torch.cat([acts[c][s] for c in CALSETS["base"]]).to(dev).double()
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

log("capturing calibration activations")
actA = [A.pre(x)[:, SINK:].cpu() for x in cal_ids]
actB = [B.pre(x)[:, SINK:].cpu() for x in cal_ids]
codA, codB = Codec(actA, A), Codec(actB, B)
log("16x codecs fitted")
codes = [codA.encode(a.to(dev)).half().cpu() for a in actA]
RA_ = codes[0].shape[-1]

def solve(G, C, lam):
    d = G.shape[0]
    L, info = torch.linalg.cholesky_ex(G + lam * G.diagonal().mean() * torch.eye(d, device=dev, dtype=G.dtype))
    return None if info.item() else torch.cholesky_solve(C, L)

def stats(X, Y):
    """Means and covariances; centres X in place (up to 1.6 GB), so callers must not reuse it."""
    mx, my = X.mean(0), Y.mean(0)
    X -= mx
    return mx, my, (X.T @ X) / len(X), (X.T @ (Y - my)) / len(X)

def peak(what):
    if dev == "cuda":
        log(f"{what}: peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); torch.cuda.reset_peak_memory_stats()

NT = P_CAL - SINK                                       # calibration tokens per sequence
ROWS = {cs: torch.cat([torch.arange(c * NT, (c + 1) * NT) for c in S]).to(dev) for cs, S in CALSETS.items()}

def side(acts, L, ki): return torch.cat([a[ki * L:(ki + 1) * L] for a in acts], 1)   # [L, all calibration tokens, d]
def xs(src, sel, cs): return src[sel].index_select(1, ROWS[cs]).transpose(0, 1).flatten(1).float()
def ys(l, cs): return YB[l].to(dev).index_select(0, ROWS[cs]).float()

# source layers per target layer: single-layer ridge R^2 on the codes, as in experiment 13
SEL, MAP, LAM, GAIN = {}, {}, {}, {}
A.m.to("cpu"); B.m.to("cpu"); free()                    # the fits need the memory
home = lambda cs: dev if cs == "base" else "cpu"        # maps of the other calibration sets are loaded when used

def head_gain(W, G, Y):
    """Per receiver head: sd of the exact target / sd of its regression estimate, on the calibration tokens."""
    est = (W * (G.double() @ W)).sum(0).view(B.NH, B.DH).sum(1)
    return (Y.double().var(0, unbiased=False).view(B.NH, B.DH).sum(1) / est).sqrt().float()

for ki in range(2):
    ZA, XA, YB = side(codes, LA, ki).to(dev), side(actA, LA, ki).to(dev), side(actB, LB, ki)
    X = xs(ZA, list(range(LA)), "base")
    mx = X.mean(0); X -= mx; G = (X.T @ X / len(X)).double()
    blk = [slice(s * RA_, (s + 1) * RA_) for s in range(LA)]
    fac = [torch.linalg.cholesky(G[b, b] + 1e-3 * G[b, b].diagonal().mean() * torch.eye(RA_, device=dev, dtype=torch.float64)) for b in blk]
    for l in range(LB):
        Y = ys(l, "base"); C = (X.T @ (Y - Y.mean(0)) / len(X)).double()
        r2 = [(C[b] * torch.cholesky_solve(C[b], f)).sum().item() for b, f in zip(blk, fac)]
        SEL[(ki, l)] = sorted(np.argsort(r2)[-min(KSEL, LA):].tolist())
    del X, G, fac, C; free()
    log(f"{'KV'[ki]}: source layers selected, e.g. last layer <-", SEL[(ki, LB - 1)])
    for cs in CALSETS:
        # hold out the end of the base block, which is present in every set
        hold = torch.zeros(len(ROWS[cs]), dtype=torch.bool, device=dev); hold[(NCAL - NHOLD) * NT:NCAL * NT] = True
        for l in range(LB):
            sel, Y = SEL[(ki, l)], ys(l, cs)
            mx, my, G, C = stats(xs(ZA, sel, cs), Y)
            W = solve(G.double(), C.double(), 1e-3)
            MAP[("code", cs, ki, l)] = (W.float().half().to(home(cs)), (my.double() - mx.double() @ W).float())
            if ki == 0 and cs == "base": GAIN[("code", l)] = head_gain(W, G, Y)
            X = xs(XA, sel, cs)
            mx, my, G, C = stats(X[~hold], Y[~hold]); errs = []
            for lam in LAMS:
                W = solve(G, C, lam)
                errs.append(float("inf") if W is None else ((X[hold] - mx) @ W + my - Y[hold]).pow(2).sum().item())
            lam = LAMS[int(np.argmin(errs))]; LAM[f"{cs}|{'kv'[ki]}|{l}"] = lam
            mx, my, G, C = stats(X, Y)
            W = solve(G.double(), C.double(), lam)
            MAP[("raw", cs, ki, l)] = (W.float().half().to(home(cs)), (my.double() - mx.double() @ W).float())
            if ki == 0 and cs == "base": GAIN[("raw", l)] = head_gain(W, G, Y)
            del X, Y, G, C, W
        log(f"{'KV'[ki]} maps fitted on '{cs}' ({len(CALSETS[cs])} sequences); raw ridge counts",
            {x: n for x in LAMS if (n := sum(v == x for k, v in LAM.items() if k.startswith(f"{cs}|{'kv'[ki]}")))})
    del ZA, XA, YB; free()
muV = torch.stack([torch.cat([actB[c][LB + l] for c in CALSETS["base"]]).float().mean(0) for l in range(LB)]).to(dev)
_k = [torch.cat([actB[c][l] for c in CALSETS["base"]]).float() for l in range(LB)]
muK = torch.stack([k.mean(0) for k in _k]).to(dev)                                                          # [LB, HD]
normK = torch.stack([k.view(-1, B.NH, B.DH).norm(dim=-1).mean(0) for k in _k]).to(dev)[:, :, None, None]     # [LB, NH, 1, 1]
GAIN = {h: torch.stack([GAIN[(h, l)] for l in range(LB)]) for h in ("raw", "code")}                          # [LB, NH]
del _k
log("K gain that undoes regression shrinkage, mean over heads and layers:", {h: round(g.mean().item(), 3) for h, g in GAIN.items()})
del actA, actB, codes; free()
A.m.to(dev); B.m.to(dev)
peak("map fitting")

def apply_map(src, how, cs):
    """src: [2LA, T, d] source KV or codes -> (K post-RoPE, V, V flat) of the receiver."""
    out = torch.empty(2, LB, src.shape[1], B.HD, device=dev)
    for ki in range(2):
        for l in range(LB):
            W, b = MAP[(how, cs, ki, l)]
            out[ki, l] = torch.cat([src[ki * LA + s] for s in SEL[(ki, l)]], 1).float() @ W.to(dev).float() + b
    return B.rope(out[0]), B.heads(out[1]), out[1], out[0]

# ================================================================ conditions
HOT = torch.cat([torch.arange(HOT0), torch.arange(HOT1, T)]).to(dev)
BANDS = [range(b * LB // 4, (b + 1) * LB // 4) for b in range(4)]
CPU = torch.device("cpu")

class Prompt:
    """All cache variants of one document. `ex` supplies the exact hot tokens to every variant."""
    def __init__(self, ids, span=None, alt=None, wrong=None, digit_pos=()):
        kvA = A.pre(ids)
        self.kvB, self.Kx, self.Vx = B.pre(ids, want_cache=True)
        self.span, self.kvA, self.src = span, kvA, {"exact": (self.Kx, self.Vx)}
        self.alt, self.wrong, self.pos = alt, wrong, torch.tensor(digit_pos, dtype=torch.long, device=dev)
        self.Kpre, self.err = {}, {}
        self.probe = {"exact": self.kvB[LB:][:, self.pos].float().cpu(), "source": kvA[LA:][:, self.pos].float().cpu()}

    def hot(self, K, V):
        K[:, :, HOT] = self.Kx[:, :, HOT]; V[:, :, HOT] = self.Vx[:, :, HOT]
        return K, V

    def transfer(self, how, cs="base", ids=None, keep=False):
        kvA = self.kvA if ids is None else A.pre(ids)
        if how == "raw": r = apply_map(kvA, "raw", cs)
        else:
            Z = codA.encode(kvA)
            r = apply_map(codA.quant(Z) if how == "q16" else Z, "code", cs)
        if ids is None:
            self.note(how if cs == "base" else f"{how}_{cs}", r[3], r[2])
            if cs == "base": self.Kpre[how] = r[3].to(DT)
        return self.hot(r[0], r[1])

    def own16(self):
        kv = codB.decode(codB.quant(codB.encode(self.kvB)))
        self.note("own16", kv[:LB], kv[LB:])
        return self.hot(B.rope(kv[:LB]), B.heads(kv[LB:]))

    def get(self, name):
        if name not in self.src:
            self.src[name] = self.own16() if name == "own16" else self.transfer(name)
        return self.src[name]

    def rescaled(self, how, rule):
        """Transferred keys with a corrected magnitude; hot tokens stay exact."""
        K, V = self.get(how)
        if rule == "Kvar":
            g = GAIN["raw" if how == "raw" else "code"].repeat_interleave(B.DH, 1)[:, None]
            K2 = B.rope(muK[:, None] + g * (self.Kpre[how] - muK[:, None]))
        else:
            want = normK if rule == "Kcal" else self.Kx.float().norm(dim=-1, keepdim=True)
            K2 = (K.float() * want / K.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(DT)
        return self.hot(K2, V.clone())

    def mix_span(self, base, over):
        s, e = self.span; r = base.clone(); r[:, :, s:e] = over[:, :, s:e]
        return r

    def note(self, name, Kh, Vh):
        """Squared error relative to the variance around the calibration mean, in the middle: layer 0, needle, rest."""
        self.probe[name] = Vh[:, self.pos].float().cpu()
        mid = torch.zeros(T, dtype=torch.bool, device=dev); mid[HOT0:HOT1] = True
        nd = torch.zeros_like(mid)
        if self.span: nd[self.span[0]:self.span[1]] = True
        for k, est, ref, mu in (("K", Kh, self.kvB[:LB], muK), ("V", Vh, self.kvB[LB:], muV)):
            num = torch.stack([(est[l].float() - ref[l].float()).pow(2).sum(-1) for l in range(LB)])
            den = torch.stack([(ref[l].float() - mu[l]).pow(2).sum(-1) for l in range(LB)])
            f = lambda m: (num[:, m].sum(1) / den[:, m].sum(1))
            e = {"l0": f(mid)[0].item(), "rest": f(mid & ~nd).mean().item()}
            if self.span: e["needle"] = f(nd).mean().item()
            self.err.setdefault(name, {})[k] = {x: round(y, 5) for x, y in e.items()}

def conditions(p, full, needle=True):
    """Yields (name, K, V); K and V are indexable by layer."""
    Kx, Vx = p.Kx, p.Vx
    yield "exact", Kx, Vx
    yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
    yield ("own16", *p.get("own16"))
    for h in ("raw", "q16"):
        K, V = p.get(h)
        yield h, K, V
        yield f"{h}_K", K, Vx
        yield f"{h}_V", Kx, V
        yield f"{h}_Knorm", p.rescaled(h, "Knorm")[0], Vx
        for rule in ("Kcal", "Kvar"): yield (f"{h}_{rule}", *p.rescaled(h, rule))
        if p.alt is not None: yield (f"{h}_swap", *p.transfer(h, ids=p.alt))
        if p.wrong is not None and full: yield (f"{h}_wrong", *p.transfer(h, ids=p.wrong))
    for h in ("raw", "q16"):
        for cs in ("more", "digit"): yield (f"{h}_{cs}", *p.transfer(h, cs))
    if not full: return
    yield ("rank", *p.transfer("rank"))
    if not needle: return
    keep = torch.ones(T, dtype=torch.bool, device=dev); keep[p.span[0]:p.span[1]] = False
    yield "iso_drop", Kx[:, :, keep], Vx[:, :, keep]
    for h in ("raw", "q16"):
        K, V = p.get(h); Ki, Vi = p.mix_span(Kx, K), p.mix_span(Vx, V)
        yield f"iso_{h}", Ki, Vi
        yield f"iso_{h}_K", Ki, Vx
        yield f"iso_{h}_V", Kx, Vi
        yield f"fix_{h}", p.mix_span(K, Kx), p.mix_span(V, Vx)
    K, V = p.get("raw")
    for b, band in enumerate(BANDS):
        yield f"band{b}_exactK", [Kx[l] if l in band else K[l] for l in range(LB)], V
        yield f"band{b}_rawK", [K[l] if l in band else Kx[l] for l in range(LB)], Vx

# ================================================================ sanity
it = ITEMS[TYPES[0]][0]
p = Prompt(it["pre"], it["span"])
K_re = B.rope(p.kvB[:LB].float())
dk = (K_re.float() - p.Kx.float()).abs().max().item() / p.Kx.float().abs().max().item()
r = B.choose(p.Kx, p.Vx, it)
full = torch.cat([it["pre"], it["q"], it["cands"][0]])
n = len(it["cands"][0])
lg = B.m(full[None].to(dev), logits_to_keep=n + 1).logits[0].float()
ref = F.cross_entropy(lg[-n - 1:-1], it["cands"][0].to(dev)).item()
log(f"sanity: rebuilt key max rel diff {dk:.1e}; packed answer NLL {r['nll']:.4f} vs plain forward {ref:.4f}")
rd = B.choose(p.Kx[:, :, HOT], p.Vx[:, :, HOT], it)
single = []
for c in it["cands"][:3]:   # packed scoring must equal one candidate at a time, also without the needle
    one = B.choose(p.Kx[:, :, HOT], p.Vx[:, :, HOT], dict(q=it["q"], cands=[c, c]))
    single.append(one["nll"])
log(f"sanity: dropped-page NLL packed {rd['nll']:.4f} vs alone {single[0]:.4f}")
tol = 5e-3 if DT == torch.float32 else 0.15
assert dk < 2e-2 and abs(r["nll"] - ref) < tol and abs(rd["nll"] - single[0]) < tol
del p, K_re, lg; free()

# ================================================================ evaluation
RES = {"meta": dict(src=SRC, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, nitem=NITEM, nwt=len(WT), smoke=SMOKE,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__,
                    sel={f"{'kv'[k]}|{l}": v for (k, l), v in SEL.items()}, lam=LAM, bands=[[b[0], b[-1]] for b in BANDS]),
       "needle": {}, "wt2": [], "probe": {}}

def save(final=False):
    RES["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    f = OUT if final else Path(str(OUT) + ".partial")
    f.write_text(json.dumps(RES))

PROBE = {}   # variant -> per item [layers, digit tokens, HD]
for kind in TYPES:
    full = kind == "digits"
    RES["needle"][kind] = rows = []
    for i, it in enumerate(ITEMS[kind]):
        wrong = ITEMS[kind][(i + 6) % NITEM]["pre"]     # same needle depth, other text, other passkey
        p = Prompt(it["pre"], it["span"], it["pre_alt"], wrong, [x for x, _ in it["digit_pos"]] if full else ())
        row = dict(text=it["text"], depth=it["depth"], cond={})
        for name, K, V in conditions(p, full):
            row["cond"][name] = B.choose(K, V, it)
            del K, V
        row["err"] = p.err
        outA = A.m.model(it["pre"][None].to(dev), use_cache=True).past_key_values
        row["cond"]["source"] = A.choose(*[torch.cat(x) for x in zip(*[cache_kv(outA, l) for l in range(LA)])], it)
        if full and it["digit_pos"]:
            for v, X in p.probe.items(): PROBE.setdefault(v, []).append(X)
        rows.append(row)
        del p, outA; free()
        if i == 0: peak(f"first {kind} prompt")
        if i % 6 == 5 or i == NITEM - 1:
            m = lambda c, f: np.mean([f(r["cond"][c]) for r in rows])
            log(f"{kind} {i + 1}/{NITEM}", " ".join(f"{c}:{m(c, lambda r: r['em']):.2f}/{m(c, lambda r: r['pick'] == 0):.2f}/{m(c, lambda r: r['nll']):.2f}"
                for c in ("source", "exact", "drop", "own16", "raw", "raw_K", "raw_V", "raw_Knorm", "raw_Kcal", "raw_Kvar", "q16", "q16_K", "q16_V", "q16_Kcal", "q16_Kvar", "raw_digit", "q16_digit")), "(em/choice/nll)")
            save()

# Is the digit still in V? Nearest class mean at the passkey tokens, fitted on odd prompts and tested on even prompts.
if PROBE:
    dig = [torch.tensor([d for _, d in it["digit_pos"]]) for it in ITEMS["digits"]]
    tr, te = range(1, NITEM, 2), range(0, NITEM, 2)
    ytr, yte = torch.cat([dig[i] for i in tr]), torch.cat([dig[i] for i in te])
    present = [c for c in range(10) if (ytr == c).any()]
    def probe(fit, test):
        X, Q = (torch.cat([PROBE[v][i] for i in idx], 1) for v, idx in ((fit, tr), (test, te)))
        mu = X.mean(1, keepdim=True)
        cen = F.normalize(torch.stack([X[:, ytr == c].mean(1) for c in present], 1) - mu, dim=-1)
        pred = torch.einsum("lnd,lcd->lnc", F.normalize(Q - mu, dim=-1), cen).argmax(-1)
        return [round((torch.tensor(present)[pr] == yte).float().mean().item(), 4) for pr in pred]
    for v in PROBE:
        RES["probe"][v] = dict(own_basis=probe(v, v), **({"receiver_basis": probe("exact", v)} if v != "source" else {}))
    log("digit probe (mean over layers):", {v: {k: round(float(np.mean(x)), 3) for k, x in r.items()} for v, r in RES["probe"].items()})

for i, (pre, cont) in enumerate(WT):
    # half the corpus away: the next chunk is often the same article and contains the continuation's phrases
    p = Prompt(pre, None, None, WT[(i + len(WT) // 2) % len(WT)][0])
    RES["wt2"].append(dict(cond={name: B.cont_nll(K, V, cont) for name, K, V in conditions(p, True, needle=False)},
                           err=p.err))
    del p; free()
log("WikiText ppl:", {c: round(math.exp(np.mean([r["cond"][c] for r in RES["wt2"]])), 2) for c in RES["wt2"][0]["cond"]})
save(final=True)
log(f"PASSED, wrote {OUT}")
