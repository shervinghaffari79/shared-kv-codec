"""Page summaries combined with the text + 16x cache transfer, with measured time to the first answer token.

Experiment 13 finds the relevant pages from summaries of the source's compressed cache, then recomputes them exactly, because
the transferred cache could not be read (0% on passkeys). Experiments 15-18 read it by adding the receiver's own token embeddings.
Here the two are combined. Every arm builds the receiver's cache from the token ids and the stored cache only; no arm uses a
full prefill, except `exact`. The first page and the last two pages are always computed by the receiver.

  exact, drop      full prefill; first and last pages only
  S, J             all pages from the 16x cache alone / from text + 16x cache
  rc@b             pages chosen by the summaries (fraction b of the middle pages), recomputed exactly: the method of experiment 13
  J@b, own@b       the same pages from text + 16x cache, or from the text alone; no recompute
  J{m}@b           as J@b, with the first m layers computed on the chosen pages (and not on the rest of the prompt)
  J+r4@b, J+r4     the 4 best pages recomputed, the other chosen pages (or all others) from text + 16x cache
  r4               only the 4 best pages, recomputed
Recomputed pages attend to everything before them that the arm has (in rc: only first page and chosen pages).

Page choice: two summaries of 32 tokens per page, the mean of the source codes. `J` maps them to receiver keys together with the
mean embeddings of these tokens, `S` without. Queries: the last 16 tokens of the question, or of the prompt for WikiText-2
(experiment 13 used the first tokens of the scored continuation there). Pages are chosen by `J`; the hit rate is given for both.
Times are wall-clock from stored bits and token ids on the GPU to the logits of the first answer token. The source's own work is timed apart.
The maps, codec and prompts come from experiments 15 and 18, whose files are executed up to their evaluation part.
"""
import json, os
from pathlib import Path
_smoke = os.environ.get("KV_SMOKE") == "1"
for _k, _v in {"KV_SRCS": "Qwen/Qwen3-0.6B", "KV_SPLITS": "0,4", "KV_OUT": "/content/pages_text_cache.json", "KV_PASSES": "16", "KV_SWAP": "1",
               "KV_T": "8192", "KV_NWT": "2" if _smoke else "48", "KV_NITEM": '{"digits8": 2, "digits": 2}' if _smoke else '{"digits8": 48, "digits": 24}'}.items():
    os.environ.setdefault(_k, _v)
_here = Path(__file__).resolve().parent
_head, _mark, _ = (_here / "18_two_sources_key_length.py").read_text().partition("# ================================================================ evaluation")
assert _mark and "," not in os.environ["KV_SRCS"]
exec(compile(_head, "18_two_sources_key_length.py", "exec"))
_, _m1, _rest = (_here / "13_paged_in_vram_recall.py").read_text().partition("class GPUPackerW0:")
_cls, _m2, _ = _rest.partition("\ndef fit_w0_codec")
assert _m1 and _m2
exec(compile(_m1 + _cls, "13_paged_in_vram_recall.py", "exec"))

BUDGETS = [float(x) for x in E_("KV_BUDGETS", "0.125,0.25").split(",")]
NMULTI = int(E_("KV_NMULTI", "2" if SMOKE else "48"))
NRC, SUB, NQTOK = int(E_("KV_NRC", "4")), 2, 16
RDT = {"fp32": torch.float32, "bf16": torch.bfloat16}[E_("KV_READ", "bf16")]    # dtype of the read-out matmuls
A0 = S[0]; LA, R = A0.L, A0.R
MID = torch.arange(SINK_PAGES, n_pages - RECENT_PAGES, device=dev)
toks_of = lambda pages: (pages[:, None] * PAGE + torch.arange(PAGE, device=dev)).reshape(-1)
SINKPOS, RECPOS, MIDPOS = torch.arange(HOT0, device=dev), torch.arange(HOT1, T, device=dev), toks_of(MID)
sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)

# ================================================================ more than one fact: 4 vaults with their own passkeys, one is asked for
def multi_item(i):
    rng = random.Random(9000 + i)
    words = rng.sample(WORDS_E, 4); vals = []
    while len(vals) < 10:
        v = str(rng.randint(10000, 99999))
        if v not in vals: vals.append(v)
    pages = sorted(rng.sample(MID.tolist(), 4)); ask = i % 4
    off = (i * 7919) % max(1, len(ids_test) - T); pre = ids_test[off:off + T].clone()
    for w, v, p in zip(words, vals, pages):
        x = enc(f"\nThe secret passkey for the {w} vault is {v}. Remember the passkey {v}.\n")
        pre[p * PAGE + 4:p * PAGE + 4 + len(x)] = x
    text = [vals[ask]] + vals[:ask] + vals[ask + 1:]
    s = pages[ask] * PAGE + 4
    return dict(pre=pre, span=(s, s + len(x)), depth=pages[ask] / n_pages, text=text, cands=[enc(" " + c) for c in text],
                q=enc(f"\nQuestion: What is the secret passkey for the {words[ask]} vault?\nAnswer: The secret passkey for the {words[ask]} vault is"))
ITEMS = {k: ITEMS[k][:n] for k, n in NITEM.items()} | {"multi": [multi_item(i) for i in range(NMULTI)]}

# ================================================================ stored cache: packed 16x codes and page summaries
_bits, _step, _ = A0.codec(16)
PACK = GPUPackerW0(_bits.long().cpu().numpy(), _step, dev)

def stored(ids):
    """What the source leaves behind: bit-packed codes [pages, PAGE, bytes] and the mean code of every 32 tokens, keys only."""
    kv = A0.M.run(ids)[0]
    p = PACK.pack_gpu(torch.bmm(kv.float() - A0.mu[:, None], A0.E))
    z = PACK.unpack_gpu(p)[:LA]
    return p.view(n_pages, PAGE, -1), z.view(LA, n_pages * SUB, PAGE // SUB, R).mean(2).half()

B.m.to("cpu"); free(); A0.M.m.to(dev)
_x = WT[0][0]; _kv = A0.M.run(_x)[0]
_p, _ = stored(_x)
assert torch.allclose(PACK.unpack_gpu(_p.view(T, -1)), A0.decode(A0.encode(_kv, 16), 16), rtol=1e-3, atol=1e-4), "bit packing changes the codes"
del _kv, _p
TIME = {"source": []}
for _ in range(4):
    sync(); _t = time.perf_counter(); stored(_x); sync(); TIME["source"].append((time.perf_counter() - _t) * 1e3)
TIME["source"] = round(float(np.median(TIME["source"][1:])), 2)
STORE = {k: [tuple(x.cpu() for x in stored(it["pre"])) for it in v] for k, v in ITEMS.items()} | {"wt": [tuple(x.cpu() for x in stored(pre)) for pre, _ in WT]}
A0.M.m.to("cpu"); free(); B.m.to(dev)
log(f"stored {sum(map(len, STORE.values()))} prompts; {PACK.bytes_per_token} bytes per token, receiver {2 * LB * B.HD * 2}; source prefill + encode {TIME['source']} ms")

# ================================================================ read-out: all layers at once, any set of positions
READ = {}
for name in (f"S{A0.tag}16.0", f"{A0.tag}16.0", f"{A0.tag}16.{M1}", "own.0"):
    m = int(name.split(".")[1]); e = {"m": m}
    for k in "kv":
        x = [MAP[(name, k, l)] for l in range(m, LB)]
        e[k] = dict(WS=None if x[0][0] is None else torch.stack([y[0] for y in x]).to(dev, RDT), WH=None if x[0][1] is None else torch.stack([y[1] for y in x], 1).flatten(1).to(dev, RDT),
                    b=torch.stack([y[2] for y in x]), sel=None if x[0][0] is None else torch.stack([y[3][::R] // R for y in x]))
    e["gain"] = None if B.normed else torch.stack([GAIN[(name, l)].repeat_interleave(B.DH) for l in range(m, LB)])
    READ[name] = e
CS, CJ, CM = f"S{A0.tag}16.0", f"{A0.tag}16.0", f"{A0.tag}16.{M1}"
if B.normed:
    _kn = [layer.self_attn.k_norm for layer in B.m.model.layers]
    KNW, KNE = torch.stack([x.weight.float() for x in _kn]), _kn[0].variance_epsilon

def rope_at(K, pos):
    """[L, n, HD] at positions pos -> [L, NH, n, DH]"""
    k = K.to(DT).view(K.shape[0], len(pos), B.NH, B.DH).transpose(1, 2)
    cos, sin = B.m.model.rotary_emb(torch.empty((1, 1, len(pos), B.DH), device=dev, dtype=DT), pos[None])
    return apply_rotary_pos_emb(k, k, cos, sin)[0]

def emb2(ids, pos):
    e = B.m.model.embed_tokens(torch.cat([ids[pos], ids[(pos - 1).clamp_min(0)]])).float()
    return torch.cat(e.chunk(2), 1)

def linear(name, k, z, h):
    """z [LA, n, R], h [n, features] -> [layers, n, HD] before key normalization"""
    e = READ[name][k]; n = h.shape[0] if h is not None else z.shape[1]
    y = e["b"][:, None].expand(-1, n, -1)
    if e["WH"] is not None: y = y + (h.to(RDT) @ e["WH"]).view(n, -1, B.HD).transpose(0, 1).float()
    if e["WS"] is not None: y = y + torch.bmm(z.to(RDT)[e["sel"]].transpose(1, 2).flatten(2), e["WS"]).float()
    return y

def finish_keys(name, y):
    m = READ[name]["m"]
    if not B.normed: return muK[m:, None] + READ[name]["gain"][:, None] * (y - muK[m:, None])
    x = y.view(y.shape[0], -1, B.NH, B.DH).float()
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + KNE) * KNW[m:, None, None]).flatten(2)

def read(name, d, pos, state=None):
    """Receiver K (rotated) and V at the positions pos, [layers, NH, n, DH]."""
    Ks, Vs = [], []
    for c in range(0, len(pos), 2048):
        p = pos[c:c + 2048]
        z = None if READ[name]["k"]["WS"] is None else PACK.unpack_gpu(d.packed.view(T, -1)[p])
        h = None
        if READ[name]["k"]["WH"] is not None:
            h = emb2(d.ids, p)
            if state is not None: h = torch.cat([h, state[c:c + 2048].float()], 1)
            h = (h - SH["h"][:h.shape[1]]) / SDh[:h.shape[1]]
        Ks.append(rope_at(finish_keys(name, linear(name, "k", None if z is None else z[:LA], h)), p))
        Vs.append(linear(name, "v", None if z is None else z[LA:], h).to(DT).view(-1, len(p), B.NH, B.DH).transpose(1, 2))
    return torch.cat(Ks, 2), torch.cat(Vs, 2)

# ================================================================ receiver passes
QCAP, _qon = {}, [False]
def _qhook(l):
    def f(mod, inp, out):
        if _qon[0]: QCAP[l] = out[0].reshape(out.shape[1], -1, B.DH)[-NQTOK:]
    return f
for l, layer in enumerate(B.m.model.layers):
    at = layer.self_attn; (at.q_norm if hasattr(at, "q_norm") else at.q_proj).register_forward_hook(_qhook(l))
layers_of = lambda out: tuple(torch.cat(x) for x in zip(*[cache_kv(out.past_key_values, l) for l in range(LB)]))    # [LB, NH, n, DH]

def first_layers(ids, pos, m):
    """The receiver's first m layers on the given tokens only: their K, V and the state after them."""
    c, got = B.m.config, {}
    h = B.m.model.norm.register_forward_pre_hook(lambda mod, a: got.__setitem__("x", a[0][0]))
    n, c.num_hidden_layers = c.num_hidden_layers, m
    try: out = B.m.model(ids[None], position_ids=pos[None], use_cache=True)
    finally: c.num_hidden_layers = n; h.remove()
    K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(m)])
    return torch.cat(K), torch.cat(V), got["x"]

def score(Q, y):
    """Q [LB, 16, NQ, DH] rotated queries, y [LB, pages * SUB, HD] summaries as keys -> one score per middle page (as in experiment 13)."""
    c = rope_at(y, torch.arange(n_pages * SUB, device=dev) * (PAGE // SUB) + PAGE // SUB // 2).float()             # [LB, NH, pages * SUB, DH]
    q = Q.float().mean(1).view(LB, B.NH, -1, B.DH)
    s = torch.einsum("lhgd,lhnd->lhgn", q, c).view(LB, B.NH, q.shape[2], n_pages, SUB).amax((2, 4)).mean(1)[:, MID]
    return ((s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-6)).mean(0)

class Doc:
    def __init__(self, ids, q, st):
        self.ids, self.q, self.packed, self.cent = ids.to(dev), None if q is None else q.to(dev), st[0].to(dev), st[1].to(dev)
        self.sel = None

    def choose_pages(self, which="J"):
        """First page and queries from a pass over the first page, the last pages and the question; then the page scores."""
        pos = torch.cat([SINKPOS, RECPOS]); ids = self.ids[pos]
        if self.q is not None: ids = torch.cat([ids, self.q]); pos = torch.cat([pos, torch.arange(T, T + len(self.q), device=dev)])
        _qon[0] = True; out = B.m.model(ids[None], position_ids=pos[None], use_cache=True); _qon[0] = False
        q = torch.stack([QCAP[l] for l in range(LB)]).transpose(1, 2)
        cos, sin = B.m.model.rotary_emb(torch.empty((1, 1, NQTOK, B.DH), device=dev, dtype=DT), pos[None, -NQTOK:])
        Q = apply_rotary_pos_emb(q, q, cos, sin)[0].transpose(1, 2)
        self.sinkK, self.sinkV = (x[:, :, :HOT0] for x in layers_of(out))
        name = CJ if which == "J" else CS
        h = None
        if which == "J":
            h = (emb2(self.ids, torch.arange(T, device=dev)) - SH["h"][:2 * HB]) / SDh[:2 * HB]
            h = h.view(n_pages * SUB, PAGE // SUB, -1).mean(1)
        s = score(Q, finish_keys(name, linear(name, "k", self.cent.float(), h)))
        return MID[s.argsort(descending=True)]

    def ranked(self):
        if self.sel is None: self.sel = self.choose_pages()
        return self.sel

def final(d, K, V, kpos, pages, extra):
    """Last receiver pass: recomputed pages, the last pages and the question, on top of the K, V at positions kpos."""
    pos = torch.cat([toks_of(pages), RECPOS]); ids = d.ids[pos]; mask = None
    if extra is not None: ids = torch.cat([ids, extra]); pos = torch.cat([pos, torch.arange(T, T + len(extra), device=dev)])
    if len(pages):
        ok = torch.cat([kpos[None] < pos[:, None], pos[None] <= pos[:, None]], 1)
        mask = torch.zeros(ok.shape, dtype=DT, device=dev).masked_fill_(~ok, torch.finfo(DT).min)[None, None]
    return B.m(ids[None], past_key_values=mkcache(K, V), position_ids=pos[None], attention_mask=mask, use_cache=True, logits_to_keep=1)

n_of = lambda b: max(1, int(round(b * len(MID))))
NONE = MID[:0]
ARMS = {"exact": None, "drop": None, "S": (CS, None, 0), "J": (CJ, None, 0), "J+r4": (CJ, None, NRC), "r4": ("rc", NRC, 0)}
for b in BUDGETS:
    t = f"@{b:g}"
    ARMS |= {"rc" + t: ("rc", n_of(b), 0), "own" + t: ("own.0", n_of(b), 0), "J" + t: (CJ, n_of(b), 0), f"J{M1}" + t: (CM, n_of(b), 0), "J+r4" + t: (CJ, n_of(b), NRC)}

def build(arm, d, extra=None):
    """The arm's receiver cache (extra = None), or the logits after the question `extra`."""
    if arm in ("exact", "drop") or ARMS[arm][0] == "rc":
        if arm == "exact": pos = torch.arange(T, device=dev)
        else: pos = torch.cat([SINKPOS, toks_of((d.ranked()[:ARMS[arm][1]] if arm != "drop" else NONE).sort().values), RECPOS])
        ids = d.ids[pos]
        if extra is not None: ids = torch.cat([ids, extra]); pos = torch.cat([pos, torch.arange(T, T + len(extra), device=dev)])
        out = B.m(ids[None], position_ids=pos[None], use_cache=True, logits_to_keep=1)
    else:
        name, n, r = ARMS[arm]; m = READ[name]["m"]
        if n is None and r == 0:                         # all pages: nothing to choose, only the first page to compute
            o = B.m.model(d.ids[SINKPOS][None], position_ids=SINKPOS[None], use_cache=True); sK, sV = layers_of(o); pages, again = MID, NONE
        else:
            rk = d.ranked(); sK, sV = d.sinkK, d.sinkV
            again = rk[:r].sort().values; pages = rk[r:len(rk) if n is None else n].sort().values
        pos = toks_of(pages)
        if m:
            p2 = torch.cat([SINKPOS, pos]); eK, eV, st = first_layers(d.ids[p2], p2, m)
            K, V = read(name, d, pos, st[HOT0:]); K, V = torch.cat([eK[:, :, HOT0:], K]), torch.cat([eV[:, :, HOT0:], V])
        else: K, V = read(name, d, pos)
        out = final(d, torch.cat([sK, K], 2), torch.cat([sV, V], 2), torch.cat([SINKPOS, pos]), again, extra)
    return layers_of(out) if extra is None else out.logits[0, -1]

# ================================================================ checks on one prompt
_it = ITEMS["digits8"][0]; d = Doc(_it["pre"], _it["q"], STORE["digits8"][0])
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
_p = Prompt(_it["pre"], _it["pre"]); CHECK = {}
for n in (CS, CJ):
    K, V = _p.predict(n); k, v = read(n, d, MIDPOS); CHECK[n] = [rel(k, K[:, :, MIDPOS]), rel(v, V[:, :, MIDPOS])]
_allp = torch.arange(T, device=dev); eK, eV, st = first_layers(d.ids, _allp, M1)
CHECK["first layers"] = [rel(eK, _p.Kx[:M1]), rel(eV, _p.Vx[:M1])]
K, V = _p.predict(CM); k, v = read(CM, d, MIDPOS, st[MIDPOS]); CHECK[CM] = [rel(k, K[M1:, :, MIDPOS]), rel(v, V[M1:, :, MIDPOS])]
del _p, K, V, k, v, eK, eV, st; free()
_ex = build("exact", d, d.q).float().log_softmax(-1)
d.ranked(); _all = final(d, d.sinkK, d.sinkV, SINKPOS, MID, d.q).logits[0, -1].float().log_softmax(-1)
CHECK["recompute everything, total variation"] = [0.5 * (_ex.exp() - _all.exp()).abs().sum().item()]
log("checks, relative differences to the earlier code or the plain pass:", {k: [round(x, 5) for x in v] for k, v in CHECK.items()})
assert all(max(v) < (0.08 if RDT != torch.float32 else 0.02) for v in CHECK.values()), "a check failed"
peak("checks")

# ================================================================ time to the first answer token
TIME["arms"] = {a: [] for a in ARMS}
for i in range(1 if SMOKE else 3):
    it = ITEMS["digits8"][i]; d = Doc(it["pre"], it["q"], STORE["digits8"][i])
    for a in ARMS:
        ts = []
        for _ in range(6 if dev == "cuda" else 2):
            d.sel = None; sync(); _t = time.perf_counter(); x = build(a, d, d.q).argmax().item(); sync(); ts.append((time.perf_counter() - _t) * 1e3)
        TIME["arms"][a].append(round(float(np.median(ts[1:])), 2))
        free()
TIME["arms"] = {a: round(float(np.median(v)), 2) for a, v in TIME["arms"].items()}
log("time to the first answer token, ms:", TIME["arms"])

# ================================================================ quality
RES = {"meta": dict(src=SRC, tgt=TGT, dtype=str(DT), read_dtype=str(RDT), T=T, ncal_tokens=n_tok, m1=M1, layers=LB, smoke=SMOKE, budgets=BUDGETS, n_rc=NRC, pages=len(MID),
                    pages_kept={a: None if v is None else v[1] for a, v in ARMS.items()}, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__,
                    bytes_per_token=PACK.bytes_per_token, summary_bytes_per_token=LA * R * 2 * SUB / PAGE, receiver_bytes_per_token=2 * LB * B.HD * 2,
                    time_ms=TIME, checks=CHECK, r2={k: [float(np.mean(R2[k]["k"])), float(np.mean(R2[k]["v"]))] for k in READ}), "needle": {}, "wt2": []}

def save(final_=False):
    RES["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    (OUT if final_ else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))

def show(rows, wt=False):
    f = lambda c: [r["cond"][c] for r in rows]
    if wt: return " ".join(f"{c}:{math.exp(np.mean(f(c))):.2f}" for c in ARMS)
    return " ".join(f"{c}:{np.mean([x['em'] for x in f(c)]):.2f}/{np.mean([x['nll'] for x in f(c)]):.2f}" for c in ARMS)

for i, (pre, cont) in enumerate(WT):
    d = Doc(pre, None, STORE["wt"][i])
    RES["wt2"].append(dict(cond={a: B.cont_nll(*build(a, d), cont) for a in ARMS})); del d; free()
    if i % 8 == 7 or i == len(WT) - 1: log(f"WikiText {i + 1}/{len(WT)} ppl", show(RES["wt2"], True)); save()
peak("WikiText")
for kind, items in ITEMS.items():
    RES["needle"][kind] = rows = []
    for i, it in enumerate(items):
        d = Doc(it["pre"], it["q"], STORE[kind][i]); need = set(range(it["span"][0] // PAGE, (it["span"][1] - 1) // PAGE + 1))
        rank = {w: d.choose_pages(w).tolist() for w in "SJ"}
        rows.append(dict(text=it["text"], depth=it["depth"], rank={w: max(r.index(p) for p in need) for w, r in rank.items()},    # 0 = best page
                         cond={a: B.choose(*build(a, d), it) for a in ARMS})); del d; free()
        if i % 8 == 7 or i == len(items) - 1: log(f"{kind} {i + 1}/{len(items)} (em/nll)", show(rows)); save()
save(final_=True)
log(f"PASSED, wrote {OUT}")
