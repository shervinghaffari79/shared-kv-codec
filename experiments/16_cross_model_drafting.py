"""Cross-model drafting, stage A (docs/experiment_plan.md): how much of a draft from a transferred cache is accepted?

The receiver drafts greedily from its approximate cache while its exact prefill would run. The draft is then checked
against the exact model, which keeps the longest prefix equal to its own greedy choices. This script is offline: it
measures accepted lengths, not time. Codec, maps and prompts are those of experiment 15, whose file is executed up to
its evaluation part, so both experiments use the same caches.

Drafts (all greedy, all read the question exactly on top of their cache of the document):
  joint0, joint{m}      text + the source's 16x cache, with 0 or m exact receiver layers
  S, S_old              16x cache alone, with and without the key correction for this receiver (experiments 02-14)
  own0, own{m}          receiver only (RidgeFill idea)
  source, source_16x    the source model writes the draft itself, from its exact or its 16x cache: the baseline to beat
  joint0_wrong, drop    controls: cache of another document; middle pages missing
Per draft: accepted = tokens equal to normal greedy decoding before the first difference; agree = share of positions
where the draft model picks the same token when it is fed the exact output (teacher forcing).
"""
import json, os
from pathlib import Path
_smoke = os.environ.get("KV_SMOKE") == "1"
for _k, _v in {"KV_SPLITS": "0,4", "KV_OUT": "/content/drafting.json", "KV_NWT": "4" if _smoke else "48",
               "KV_NITEM": '{"digits": 2, "digits8": 2}' if _smoke else '{"digits": 24, "digits8": 24}'}.items():
    os.environ.setdefault(_k, _v)
_code = (Path(__file__).resolve().parent / "15_receiver_side_information.py").read_text()
_head, _mark, _ = _code.partition("# ================================================================ evaluation")
assert _mark
exec(compile(_head, "15_receiver_side_information.py", "exec"))

NEW, NEW_ANS = int(E_("KV_NEW", "64")), 24               # drafted tokens: open-ended sets, short answers
NTASK = int(E_("KV_NTASK", "4" if SMOKE else "48"))
BATCH = int(E_("KV_BATCH", "4"))                         # approximate caches decoded together
EOS = {tok_t.eos_token_id, B.m.config.eos_token_id} | set(np.atleast_1d(B.m.generation_config.eos_token_id).tolist())

# ================================================================ prompts: every document has exactly T tokens
def pack(texts, start):
    """Concatenate texts from `start` until T tokens are full. Returns ids and the [begin, end) of every complete text."""
    parts, spans, n, i = [], [], 0, start
    while n < T:
        x = enc(texts(i)); parts.append(x); spans.append((i, n, n + len(x))); n += len(x); i += 1
    return torch.cat(parts)[:T], [s for s in spans if s[2] <= T], i

def middle(spans):
    """The complete text closest to the middle of the document that lies in the region taken from the other model."""
    ok = [s for s in spans if s[1] >= HOT0 and s[2] <= HOT1]
    return min(ok, key=lambda s: abs((s[1] + s[2]) / 2 - T / 2)) if ok else None

SETS = {"wikitext": [dict(pre=pre, q=cont[:1]) for pre, cont in WT], "cnndm": [], "squad": []}
cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
order = random.Random(3).sample(range(len(cnn)), len(cnn)); i = 0
while len(SETS["cnndm"]) < NTASK:
    first = i
    pre, spans, i = pack(lambda j: f"Article {j - first + 1}:\n{cnn[order[j]]['article']}\n\n", i)
    s = middle(spans)
    if s is None: continue
    k = s[0] - first + 1
    SETS["cnndm"].append(dict(pre=pre, q=enc(f"\n\nSummarize Article {k} above in a few sentences.\nSummary of Article {k}:")))
sq, by_ctx = load_dataset("rajpurkar/squad", split="validation"), {}
for ex in sq: by_ctx.setdefault(ex["context"], ex)       # first question of every paragraph
ctx = list(by_ctx); random.Random(3).shuffle(ctx); i = 0
while len(SETS["squad"]) < NTASK:
    pre, spans, i = pack(lambda j: ctx[j] + "\n\n", i)
    s = middle(spans)
    if s is None: continue
    ex = by_ctx[ctx[s[0]]]
    SETS["squad"].append(dict(pre=pre, q=enc(f"\n\nQuestion: {ex['question'].strip()}\nAnswer:"), gold=ex["answers"]["text"]))
for kind, n in NITEM.items(): SETS[kind] = [dict(pre=x["pre"], q=x["q"], gold=x["text"][:1]) for x in ITEMS[kind][:n]]
SHORT = {"squad", *NITEM}                                # the output ends at the first line break
log("sets", {k: len(v) for k, v in SETS.items()})

# ================================================================ decoding
def batch_cache(kvs):
    """kvs: list of (K, V), each [L, NH, Tc, DH]; emptied to free memory."""
    c = DynamicCache()
    for l in range(kvs[0][0].shape[0]):
        c.update(torch.stack([k[l] for k, _ in kvs]), torch.stack([v[l] for _, v in kvs]), l)
    n = kvs[0][0].shape[2]; kvs.clear()
    return c, n

def step(model, cache, ids, start):
    """ids [N, n] at positions T + start ...; returns the logits."""
    pos = torch.arange(T + start, T + start + ids.shape[1], device=dev)[None].expand(len(ids), -1)
    return model.m(ids.to(dev), past_key_values=cache, position_ids=pos, use_cache=True).logits

def decode(model, kvs, q, n, ref=None):
    """Greedy continuation of the question from each cache [N, n]; with ref also the teacher-forced choices [N, len(ref)]."""
    N = len(kvs); cache, _ = batch_cache(kvs); forced = None
    if ref is not None:
        ids = torch.cat([q, ref[:-1]])[None].expand(N, -1)
        forced = step(model, cache, ids, 0)[:, len(q) - 1:].argmax(-1).cpu(); cache.crop(-ids.shape[1])
    cur, start, out = q[None].expand(N, -1), 0, []
    for _ in range(n):
        nxt = step(model, cache, cur, start)[:, -1].argmax(-1, keepdim=True)
        start += cur.shape[1]; cur = nxt; out.append(nxt)
    return torch.cat(out, 1).cpu(), forced

def prefix(a, b):
    d = (a != b).nonzero()
    return len(a) if len(d) == 0 else int(d[0])

def verify(p, q, d):
    """One pass of the exact model over the draft d: accepted length, verified output, top-2 logit gap at every position."""
    cache, _ = batch_cache([(p.Kx, p.Vx)])
    lg = step(B, cache, torch.cat([q, d[:-1]])[None], 0)[0, len(q) - 1:].float()
    own = lg.argmax(-1).cpu(); n = prefix(d, own); gap = lg.topk(2).values
    return n, torch.cat([d[:n], own[n:n + 1]]), (gap[:, 0] - gap[:, 1]).cpu()

def stop_at(ids, short):
    """Length of the output including its last token."""
    for j, x in enumerate(ids.tolist()):
        if x in EOS or (short and "\n" in tok_t.decode([x])): return j + 1
    return len(ids)

J = f"joint{RC}"
def drafts(p):
    yield "S_old", lambda: p.predict("S", post=True) if B.normed else p.predict("S", var=False)
    yield "S", lambda: p.predict("S")
    yield "own0", lambda: p.predict("own0")
    yield "joint0", lambda: p.predict("joint0")
    yield "joint0_wrong", lambda: p.predict("joint0", Z=p.Zw)
    yield f"own{RC}", lambda: p.predict(f"own{RC}", LAY[RC])
    yield J, lambda: p.predict(J, LAY[RC])
    yield f"{J}_wrong", lambda: p.predict(J, LAY[RC], Z=p.Zw)

RES = {"meta": dict(src=SRC, tgt=TGT, dtype=str(DT), T=T, ncal=NCAL, ncal_tokens=n_tok, splits=SPLITS, layers=LB, smoke=SMOKE, new=NEW, new_short=NEW_ANS,
                    short=sorted(SHORT), key_norm=B.normed, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__), "sets": {}}

def save(final=False):
    RES["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    (OUT if final else Path(str(OUT) + ".partial")).write_text(json.dumps(RES))

for kind, items in SETS.items():
    RES["sets"][kind] = rows = []
    short = kind in SHORT; n = NEW_ANS if short else NEW
    for i, it in enumerate(items):
        q = it["q"]
        w = next(x for x in (items[(i + len(items) // 2 + k) % len(items)] for k in range(len(items))) if x is not it and x.get("gold") != it.get("gold", 0))
        p = Prompt(it["pre"], w["pre"])
        ref = decode(B, [(p.Kx, p.Vx)], q, n)[0][0]
        end = stop_at(ref, short); ref = ref[:end]
        row = dict(ref=tok_t.decode(ref.tolist()), n=end, gold=it.get("gold"), cond={}, verify={})
        def add(names, model, kvs):
            ds, fs = decode(model, kvs, q, end, ref)
            for name, d, f in zip(names, ds, fs):
                row["cond"][name] = dict(acc=prefix(d, ref), agree=round((f == ref).float().mean().item(), 4), text=tok_t.decode(d.tolist()))
                if name in ("joint0", J):
                    a, o, gap = verify(p, q, d); m = prefix(o, ref[:len(o)])
                    row["verify"][name] = dict(acc=a, same=m == len(o), gap=None if m == len(o) else round(gap[m].item(), 4))
        add(["exact"], B, [(p.Kx, p.Vx)])
        add(["drop"], B, [(p.Kx[:, :, HOT], p.Vx[:, :, HOT])])
        todo = list(drafts(p))
        for b in range(0, len(todo), BATCH): add([x for x, _ in todo[b:b + BATCH]], B, [f() for _, f in todo[b:b + BATCH]])
        outA = A.run(it["pre"], want_cache=True)[3].past_key_values
        Kx, Vx = (torch.cat(x) for x in zip(*[cache_kv(outA, l) for l in range(LA)])); del outA
        dec = codA.decode(p.Z.float())
        Kq, Vq = A.rope(dec[:LA]), A.heads(dec[LA:]).clone(); del dec
        Kq[:, :, HOT], Vq[:, :, HOT] = Kx[:, :, HOT], Vx[:, :, HOT]
        add(["source", "source_16x"], A, [(Kx, Vx), (Kq, Vq)])
        rows.append(row); del p, Kx, Vx, Kq, Vq; free()
        if i == 0: peak(f"first {kind} prompt")
        if i % 8 == 7 or i == len(items) - 1:
            log(f"{kind} {i + 1}/{len(items)} (median/mean accepted, agreement)", " ".join(
                f"{c}:{np.median([r['cond'][c]['acc'] for r in rows]):.0f}/{np.mean([r['cond'][c]['acc'] for r in rows]):.1f}/{np.mean([r['cond'][c]['agree'] for r in rows]):.2f}"
                for c in rows[0]["cond"])); save()
bad = [r["cond"]["exact"]["acc"] < r["n"] for rows in RES["sets"].values() for r in rows]
assert not any(bad), "decoding from the exact cache twice gave different tokens"
save(final=True)
log(f"PASSED, wrote {OUT}")
