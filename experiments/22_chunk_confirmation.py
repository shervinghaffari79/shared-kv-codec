"""Confirmation of the chunk-cache lead of experiment 21: a fixed correction table plus recomputing the first 64 tokens of every chunk.

One model. A document is cut in chunks of 512 tokens whose caches were computed alone. The table is the mean change that preceding context
causes at each position in a chunk, per layer: a constant tensor that never looks at the prompt.

  naive      chunk caches as they are                      re{n}       the first n tokens of every chunk recomputed in context
  tab        chunk caches + table                          tab+re{n}   both (the method under test, n = 64)
  one+re     one mean vector per layer instead of a table
Published ideas, rebuilt here in a simple form (not the authors' systems), with the same number of recomputed tokens:
  sel{n}     recompute the tokens whose cache deviates most from the exact one at the second layer: CacheBlend (2405.16444)
  shift{n}   the same choice per chunk, and their mean change added to the other tokens of the chunk: AgentKVShift (2607.21604)
  sur        every chunk encoded behind the same 512 tokens of unrelated prose, which are then dropped; sur+re{n} with the first n tokens
             recomputed: SurroKV (2612.32638). No online cost, like the table
  surT+re    new: a table fitted on what the surrogate context leaves uncorrected

Text: WikiText-2 validation and Python files not used before, and German books (no German in the calibration text).
Recall, eight digits, several vaults per prompt so that the code has to be bound to the right vault:
  split      the vault is named in the last tokens of one chunk, its code is in the first tokens of the next
  far        the vault is named at the end of one chunk, "Its passkey is ..." stands 200 to 400 tokens into the next one: no method that
             recomputes the start of chunks reaches it
The first chunk and the last two pages are exact in every arm.
"""
import json, os
from pathlib import Path
_smoke = os.environ.get("KV_SMOKE") == "1"; os.environ.setdefault("KV_TGT", "Qwen/Qwen3-4B"); os.environ["KV_SRC"] = os.environ["KV_TGT"]
NDOC, NREC = (2, 2) if _smoke else (int(os.environ.get("KV_NDOC", "24")), int(os.environ.get("KV_NREC", "32")))
for _k, _v in {"KV_CALCODE": "8" if _smoke else "100", "KV_NWT": str(24 + NDOC), "KV_NITEM": "{}", "KV_SPLITS": "0", "KV_OUT": "/content/chunk_confirmation.json"}.items(): os.environ.setdefault(_k, _v)
_head, _mark, _ = (Path(__file__).resolve().parent / "15_receiver_side_information.py").read_text().partition("A, B = M(SRC), M(TGT)")
assert _mark
exec(compile(_head, "15_receiver_side_information.py", "exec"))
B = M(TGT); LB = B.L; D2 = 2 * B.HD; CH = min(512, T // 4); N = T // CH; Q1, Q2 = (64, 160) if CH == 512 else (CH // 8, CH * 5 // 16)
HOT = torch.cat([torch.arange(HOT0), torch.arange(HOT1, T)]).to(dev); META = dict(chunk=CH, first=[Q1, Q2])

# ================================================================ documents and prompts
def cut(ids, n): L_ = T + C_WT; assert len(ids) >= n * L_, (len(ids), n * L_); return [(ids[i * L_:i * L_ + T], ids[i * L_ + T:(i + 1) * L_]) for i in range(n)]
ids_val = enc("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"]))
ids_de = enc("\n".join(x["de"] for x in load_dataset("Helsinki-NLP/opus_books", "de-en", split="train")["translation"][:20000]))
DOMAINS = {"wikitext": cut(ids_val, NDOC), "code": CODE[24:], "german": cut(ids_de, NDOC)}; assert len(DOMAINS["code"]) == NDOC

def recall(kind, i):
    rng = random.Random(f"{kind}{i}"); hay = ids_test[(o := (i * 7919) % (len(ids_test) - T)):o + T].clone(); nv = min(4, N - 1)
    where = sorted(rng.sample(range(1, N), nv)); names = rng.sample(CITIES_E, nv); codes_ = [str(rng.randint(10 ** 7, 10 ** 8 - 1)) for _ in range(9 + 1)]
    for c, name, code in zip(where, names, codes_):
        if kind == "split": a, b, at = f"\nThe passkey of the {name} vault is", f" {code}.\n", 0
        else: a, b, at = f"\nThis section is about the {name} vault.\n", f"\nIts passkey is {code}.\n", rng.randint(*sorted((CH * 25 // 64, min(CH * 25 // 32, HOT1 - (N - 1) * CH - 30))))
        a, b = enc(a), enc(b); p = c * CH; hay[p - len(a):p] = a; hay[p + at:p + at + len(b)] = b; assert p + at + len(b) <= HOT1
    j = i % nv; cands = [codes_[j]] + [c for k, c in enumerate(codes_) if k != j]
    return dict(pre=hay, q=enc(f"\nQuestion: What is the passkey of the {names[j]} vault?\nAnswer: The passkey of the {names[j]} vault is"), cands=[enc(" " + c) for c in cands], chunk=where[j], others=nv - 1)
RECALL = {k: [recall(k, i) for i in range(NREC)] for k in ("split", "far")}

# ================================================================ the table
def alone(ids): r = B.run(ids); return torch.cat([r[1], r[0][LB:]], -1).float()                         # [LB, t, 2 HD], K before norm and V
def chunks(ids): return torch.stack([alone(ids[c:c + CH]) for c in range(0, len(ids), CH)], 1)          # [LB, chunks, CH, 2 HD]
seqs = [torch.cat([cal_ids[i], cal_ids[i + 1]]) for i in range(0, NCAL - 1, 2)]; SUR = ids_train[NCAL * P_CAL:NCAL * P_CAL + CH]                                                       # prose outside the calibration text
def behind(ids): return torch.stack([alone(torch.cat([SUR, ids[c:c + CH]]))[:, CH:] for c in range(0, len(ids), CH)], 1)
acc = {k: torch.zeros(LB, CH, D2, device=dev, dtype=torch.float64) for k in ("alone", "behind")}
for q in seqs:
    y = alone(q).view(LB, -1, CH, D2)
    for k, f in (("alone", chunks), ("behind", behind)): acc[k] += (y - f(q))[:, 1:].sum(1).double()
per = 2 * P_CAL // CH - 1; TAB, TABS = ((acc[k] / (len(seqs) * per)).float() for k in ("alone", "behind")); ONE = TAB[:, 4:].mean(1, keepdim=True).expand(-1, CH, -1)
META["table_mb_fp16"] = round(TAB.numel() * 2 / 1e6, 1); del acc, y; free(); peak("table"); log("table size in fp16:", META["table_mb_fp16"], "MB")

# ================================================================ conditions
def to_kv(K, V): return B.rope(torch.stack([B.knorm(l, K[l]) for l in range(LB)])), B.heads(V).clone()
def exact_kv(ids):
    kv, kpre, _, out = B.run(ids, want_cache=True); K, V = zip(*[cache_kv(out.past_key_values, l) for l in range(LB)]); return torch.cat(K), torch.cat(V), torch.cat([kpre, kv[LB:]], -1).float()
def recompute(ids, K, V, pos):
    """Tokens at positions pos again, in context: they see all other entries of K, V before them and each other."""
    rest = torch.ones(T, dtype=torch.bool, device=dev); rest[pos] = False; kp = rest.nonzero()[:, 0]
    ok = torch.cat([kp[None] < pos[:, None], pos[None] <= pos[:, None]], 1); mask = torch.zeros(ok.shape, dtype=DT, device=dev).masked_fill_(~ok, torch.finfo(DT).min)[None, None]
    out = B.m.model(ids.to(dev)[pos][None], past_key_values=mkcache(K[:, :, kp], V[:, :, kp]), position_ids=pos[None], attention_mask=mask, use_cache=True)
    k, v = (torch.cat(x) for x in zip(*[cache_kv(out.past_key_values, l) for l in range(LB)])); K, V = K.clone(), V.clone(); K[:, :, pos], V[:, :, pos] = k[:, :, len(kp):], v[:, :, len(kp):]
    return K, V
P = {q: (v := torch.cat([torch.arange(c, c + q, device=dev) for c in range(CH, HOT1, CH)]))[v < HOT1] for q in (Q1, Q2)}; META["recomputed_share"] = {q: round(len(v) / T, 4) for q, v in P.items()}

def turn(k, sign=1):                                         # rotate [L, NH, T, DH] to its positions, or back
    cos, sin = B.m.model.rotary_emb(torch.empty((1, 1, T, B.DH), device=dev, dtype=torch.float32), torch.arange(T, device=dev)[None]); return apply_rotary_pos_emb(k, k, cos, sign * sin)[0]
def conditions(ids):
    Kx, Vx, y = exact_kv(ids); x = chunks(ids); fix = lambda t: torch.cat([x[:, :1], x[:, 1:] + t[:, None]], 1)
    def kv(z):
        K, V = to_kv(*z.flatten(1, 2).to(DT).split(B.HD, -1)); K[:, :, :CH], V[:, :, :CH], K[:, :, HOT1:], V[:, :, HOT1:] = Kx[:, :, :CH], Vx[:, :, :CH], Kx[:, :, HOT1:], Vx[:, :, HOT1:]; return K, V
    dev2 = sum((a - b).norm(dim=-1) / b.norm(dim=-1).mean() for a, b in zip(x[1].flatten(0, 1).split(B.HD, -1), y[1].split(B.HD, -1)))   # deviation at the second layer
    yield "exact", Kx, Vx
    yield "drop", Kx[:, :, HOT], Vx[:, :, HOT]
    K0, V0 = kv(x); yield "naive", K0, V0
    Kt, Vt = kv(fix(TAB)); yield "tab", Kt, Vt
    for q in (Q1, Q2): yield (f"re{q}", *recompute(ids, K0, V0, P[q]))
    yield (f"tab+re{Q1}", *recompute(ids, Kt, Vt, P[Q1])); del Kt, Vt
    yield (f"one+re{Q1}", *recompute(ids, *kv(fix(ONE)), P[Q1]))
    yield (f"sel{Q1}", *recompute(ids, K0, V0, (dev2[CH:HOT1].topk(len(P[Q1])).indices + CH).sort().values))
    spans = [(c, min(c + CH, HOT1)) for c in range(CH, HOT1, CH)]; pr = [(dev2[a:b].topk(min(Q1, b - a)).indices + a).sort().values for a, b in spans]
    K, V = recompute(ids, K0, V0, torch.cat(pr)); out = []
    for new, old, ex, rot in ((K, K0, Kx, True), (V, V0, Vx, False)):
        d = (new - old).float(); d = turn(d, -1) if rot else d; w = (ex[1].float() - old[1].float()).pow(2).sum((0, 2)).sqrt().clamp(max=1); add = torch.zeros_like(d)
        for (a, b), p in zip(spans, pr): add[:, :, a:b] = d[:, :, p].mean(2, keepdim=True) * w[a:b, None]; add[:, :, p] = 0
        out.append((new.float() + (turn(add) if rot else add)).to(DT))
    yield (f"shift{Q1}", *out); del K, V, out, d, add
    x = behind(ids); Ks, Vs = kv(x); yield "sur", Ks, Vs
    yield (f"sur+re{Q1}", *recompute(ids, Ks, Vs, P[Q1])); del Ks, Vs
    yield (f"surT+re{Q1}", *recompute(ids, *kv(fix(TABS)), P[Q1]))

_x = DOMAINS["wikitext"][0][0]; Kx, Vx, _ = exact_kv(_x); _m = torch.arange(HOT0, HOT1, device=dev); _k, _v = Kx.clone(), Vx.clone(); _k[:, :, _m] = 0; _v[:, :, _m] = 0
_e = [((a.float() - b.float()).norm() / b.float().norm()).item() for a, b in zip(recompute(_x, _k, _v, _m), (Kx, Vx))]; log("check: recomputing all middle tokens gives the exact cache, relative error", _e); assert max(_e) < .05

# time of each step, weights and stored caches on the GPU
def clock(f, n=5):
    ts = []
    for _ in range(n + 1):
        if dev == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); f()
        if dev == "cuda": torch.cuda.synchronize()
        ts.append(1e3 * (time.perf_counter() - t))
    return round(float(np.median(ts[1:])), 2)
_c = chunks(_x).to(DT); _t = TAB.to(DT)[:, None]
def _table(): z = _c.clone(); z[:, 1:] += _t; return to_kv(*z.flatten(1, 2).split(B.HD, -1))
META["ms"] = dict(prefill=clock(lambda: B.m.model(_x[None].to(dev), use_cache=True)), table=clock(_table), **{f"re{q}": clock(lambda: recompute(_x, Kx, Vx, P[q])) for q in P}); log("milliseconds", META["ms"]); del _k, _v, Kx, Vx, _c, _t; free()

# ================================================================ evaluation
RES = {"meta": dict(idea="chunk_confirmation", src=None, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, ncode=NCODE, layers=LB, smoke=SMOKE, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__), "text": {}, "needle": {}}
def save(final=False): RES["meta"].update(META, elapsed_s=round(time.time() - t0, 1)); (OUT if final else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))
for dom, docs in DOMAINS.items():
    RES["text"][dom] = rows = []
    for i, (pre, cont) in enumerate(docs):
        rows.append(dict(cond={n: B.cont_nll(K, V, cont) for n, K, V in conditions(pre)})); free()
        if i == 0: peak(f"first {dom} document"); full = B.m(torch.cat([pre, cont])[None].to(dev), logits_to_keep=len(cont)).logits[0, :-1].float(); d = F.cross_entropy(full, cont[1:].to(dev)).item() - rows[0]["cond"]["exact"]; log(f"sanity: exact cache against a plain run, NLL difference {d:+.4f}"); assert abs(d) < 0.03; del full
        if i % 8 == 7 or i == len(docs) - 1: log(f"{dom} {i + 1}/{len(docs)} ppl", " ".join(f"{c}:{math.exp(np.mean([r['cond'][c] for r in rows])):.2f}" for c in rows[0]["cond"])); save()
for kind, items in RECALL.items():
    RES["needle"][kind] = rows = []
    for i, it in enumerate(items):
        rows.append(dict(chunk=it["chunk"], others=it["others"], cond={n: B.choose(K, V, it) for n, K, V in conditions(it["pre"])})); free()
        if i % 8 == 7 or i == len(items) - 1: log(f"{kind} {i + 1}/{len(items)} (em/nll)", " ".join(f"{c}:{np.mean([r['cond'][c]['em'] for r in rows]):.2f}/{np.mean([r['cond'][c]['nll'] for r in rows]):.2f}" for c in rows[0]["cond"])); save()
save(final=True); log(f"PASSED, wrote {OUT}")
