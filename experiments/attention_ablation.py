"""Attention-metric factorial ablation for the 16× shared codec."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import random

import torch

from bitpacked_benchmark import PackedSlot


class AttentionMetrics:
    """Block-diagonal, calibration-only approximations to attention sensitivity."""

    offsets = (0, 16, 64, 256, 512)
    shrinkage = 0.1

    def __init__(self, models):
        self.enabled = False
        self.hooks = []
        self.grams = {}
        for name, meta in models.items():
            base = meta["model"].model
            h, d = meta["NH"], meta["DH"]
            for layer, block in enumerate(base.layers):
                attn = block.self_attn
                weights = attn.o_proj.weight.detach().float().T.reshape(h, -1, d, attn.o_proj.out_features)
                self.grams["v", name, layer] = torch.einsum("hgdo,hgeo->hde", weights, weights)
                self.hooks.append(attn.q_norm.register_forward_hook(
                    self.query_hook(base.rotary_emb, name, layer, h, d)
                ))

    def query_hook(self, rotary, name, layer, heads, width):
        def hook(_, __, output):
            if not self.enabled:
                return
            # Move continuation queries into key coordinates at fixed causal offsets.
            q = output[0, self.offsets[-1]::16].float()
            positions = torch.tensor(self.offsets, device=q.device)[None]
            cos, sin = rotary(q, positions)
            half = width // 2
            rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
            q = q[:, None] * cos[:, :, None, :] + rot[:, None] * sin[:, :, None, :]
            q = q.reshape(-1, heads, output.shape[-2] // heads, width)
            gram = torch.einsum("thgd,thge->hde", q, q)
            key = "k", name, layer
            if key in self.grams:
                self.grams[key].add_(gram)
            else:
                self.grams[key] = gram

        return hook

    @contextmanager
    def capture(self):
        self.enabled = True
        try:
            yield
        finally:
            self.enabled = False

    def finish(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        for key, gram in self.grams.items():
            width = gram.shape[-1]
            # One trace normalization across all heads retains between-head sensitivity.
            mean_diag = gram.diagonal(dim1=-2, dim2=-1).mean().clamp_min(1e-12)
            eye = torch.eye(width, device=gram.device)
            shrunk = (1 - self.shrinkage) * gram / mean_diag + self.shrinkage * eye
            self.grams[key] = torch.block_diag(*torch.linalg.cholesky(shrunk)).double().cpu()

    def factor(self, kind, model, layer, cov):
        G = self.grams[kind, model, layer].to(cov.device)
        return G, (G * (cov @ G)).sum().clamp_min(1e-12)


ARMS = {
    "neither": (1.0, False),
    "basis": (2.0, False),
    "bits": (1.0, True),
    "both": (2.0, True),
}


@torch.no_grad()
def run_ablation(scope):
    src, tgt = scope["SRC"], scope["TB"]
    keys = [(kind, s) for kind in "kv" for s in range(scope["LA"])]
    codec, decoder = scope["codec"], scope["DM"]
    sink, width = scope["SINK"], scope["HDA"]
    assert scope["DT"] == torch.bfloat16 and scope["KSEL"] == 8
    slots, encoders = {}, {}
    for key in keys:
        for w in (1.0, 2.0):
            cd = codec[key]["codecs"][w]
            encoders[key, w] = cd["E"].to(scope["dev"])
            for attention in (False, True):
                bits = cd["attention_bits"] if attention else cd["alloc"][16]
                assert bits.sum().item() == width
                steps = cd["sig"].clone()
                for b, step in scope["QSTEP"].items():
                    steps[bits == b] *= step
                slot = PackedSlot(bits.cpu().numpy(), steps)
                sample = torch.randn(9, steps.numel(), device=steps.device) * cd["sig"]
                torch.testing.assert_close(
                    slot.unpack(slot.pack(sample), len(sample)),
                    scope["quantize"](sample, cd["sig"], bits), rtol=0, atol=0,
                )
                slots[key, w, attention] = slot
    for mapper in decoder.values():
        mapper["D"] = mapper["D"].to(scope["dev"])

    out = {"meta": {
        "source": src, "target": tgt, "gpu": torch.cuda.get_device_name(),
        "dtype": str(scope["DT"]), "ratio": 16, "rank": scope["RMAX"],
        "ncal": scope["NCAL"], "neval": scope["NEVAL"], "ntask": scope["NTASK"],
        "offsets": AttentionMetrics.offsets, "shrinkage": AttentionMetrics.shrinkage,
        "decoder": "OLS source; fixed top-8 ridge receiver; no recompute",
        "torch": torch.__version__, "selected_layers": scope["SEL"],
    }, "samples": []}
    output = Path(scope["OUT"])

    def run_item(task, index, prefix, cont, answer_from):
        src_kv, src_cache = scope["prefill"](src, prefix)
        _, tgt_cache = scope["prefill"](tgt, prefix)
        caches = {src: src_cache, tgt: tgt_cache}
        tokens = len(prefix) - sink
        expected = len(keys) * tokens * width // 8

        def score_pair(arm, layers, size):
            for model, lay in layers.items():
                nll, count = scope["score"](model, lay, cont, len(prefix), answer_from)
                assert math.isfinite(nll) and count > 0
                out["samples"].append({
                    "task": task, "index": index, "arm": arm, "model": model,
                    "nll": nll, "scored_tokens": count, "bytes": size,
                    "prefix_tokens": len(prefix),
                })

        score_pair("exact", {n: [scope["cache_kv"](cache, l) for l in range(scope["M"][n]["L"])]
                             for n, cache in caches.items()}, 0)
        for w in (1.0, 2.0):
            z = {}
            for key in keys:
                X = scope["Xmat"](src_kv, *key) - codec[key]["muX"]
                z[key] = X @ encoders[key, w]
            for arm, (basis, weighted_bits) in ARMS.items():
                if basis != w:
                    continue
                size, unpacked = 0, {}
                for key in keys:
                    slot = slots[key, w, weighted_bits]
                    buf = slot.pack(z[key])
                    size += len(buf)
                    unpacked[key] = slot.unpack(buf, tokens)
                assert size == expected
                own = {k: unpacked[k] @ codec[k]["codecs"][w]["DA"] + codec[k]["muA"] for k in keys}
                transferred = {}
                for kind in "kv":
                    for layer, selected in scope["SEL"].items():
                        mapper = decoder[kind, layer, w]
                        inputs = torch.cat([unpacked[kind, s] for s in selected], dim=1)
                        transferred[kind, layer] = inputs @ mapper["D"] + mapper["b"]
                score_pair(arm, {src: scope["build"](src, src_cache, own),
                                 tgt: scope["build"](tgt, tgt_cache, transferred)}, size)
        output.with_suffix(".partial").write_text(json.dumps(out, allow_nan=False))

    for index in range(scope["NEVAL"]):
        P, C = scope["P"], scope["C"]
        sample = scope["ids_test"][index * (P + C):(index + 1) * (P + C)]
        run_item("wikitext", index, sample[:P], sample[P:], 1)
        if (index + 1) % 4 == 0 or scope["SMOKE"]:
            scope["log"]("attention ablation WikiText", index + 1)

    cnn = scope["load_dataset"]("abisee/cnn_dailymail", "3.0.0", split="test")
    tok = scope["tok"]
    done = 0
    for i in random.Random(3).sample(range(len(cnn)), len(cnn)):
        sample = cnn[i]
        tokens = tok(sample["article"], add_special_tokens=False).input_ids
        if len(tokens) < 600:
            continue
        prefix = tok("Article:\n" + tok.decode(tokens[:1000]), return_tensors="pt").input_ids[0]
        prompt = tok("\n\nSummarize the article above in a few sentences.\nSummary:",
                     add_special_tokens=False, return_tensors="pt").input_ids[0]
        answer = tok(" " + " ".join(sample["highlights"].split()), add_special_tokens=False,
                     return_tensors="pt").input_ids[0]
        run_item("cnndm", done, prefix, torch.cat([prompt, answer]), len(prompt))
        done += 1
        if done % 10 == 0 or scope["SMOKE"]:
            scope["log"]("attention ablation CNN/DailyMail", done)
        if done == scope["NTASK"]:
            break
    assert done == scope["NTASK"]
    out["meta"]["complete"] = True
    output.write_text(json.dumps(out, allow_nan=False) + "\n")
