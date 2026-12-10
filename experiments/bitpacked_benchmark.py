"""End-to-end prefix preparation with local, fsync-backed cache files.

Run via experiments/07_selective_recompute.py with KV_MODE=bitpacked,
KV_DTYPE=bf16, KV_WS=1, and an explicit source, target, and output path.
"""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import torch


class PackedSlot:
    """Fixed-width fields in coefficient order, independently packed per K/V slot."""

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


def timed(parts, name, fn, gpu=True):
    start = perf_counter_ns()
    answer = fn()
    if gpu:
        torch.cuda.synchronize()
    parts[name] = (perf_counter_ns() - start) / 1e6
    return answer


def write_payload(path, blocks):
    with path.open("wb") as handle:
        for block in blocks:
            handle.write(block)
        handle.flush()
        os.fsync(handle.fileno())


def restore_full(payload, keys, tokens, width, device):
    raw = np.frombuffer(payload, dtype=np.uint16).copy()
    raw = torch.from_numpy(raw).to(device).view(torch.bfloat16)
    return dict(zip(keys, raw.reshape(len(keys), tokens, width).float().unbind()))


@torch.no_grad()
def run_benchmark(scope):
    src, tgt = scope["SRC"], scope["TB"]
    sink, width, device = scope["SINK"], scope["HDA"], scope["dev"]
    assert scope["DT"] == torch.bfloat16 and scope["CW"] == [1.0]
    assert torch.cuda.is_bf16_supported(including_emulation=False)
    keys = [(kind, layer) for kind in "kv" for layer in range(scope["LA"])]
    slots, encoders = {}, {}
    for key in keys:
        entry = scope["codec"][key]["codecs"][1.0]
        widths = entry["alloc"][16].cpu().numpy()
        assert widths.sum() == width and widths.min() >= 0 and widths.max() <= 8
        steps = entry["sig"].clone()
        for bits, step in scope["QSTEP"].items():
            steps[entry["alloc"][16] == bits] *= step
        slots[key] = PackedSlot(widths, steps)
        encoders[key] = entry["E"].to(device)
        sample = torch.randn(17, len(widths), device=device) * entry["sig"]
        encoded = slots[key].pack(sample)
        assert len(encoded) == slots[key].size(len(sample))
        torch.testing.assert_close(
            slots[key].unpack(encoded, len(sample)),
            scope["quantize"](sample, entry["sig"], entry["alloc"][16]), rtol=0, atol=0,
        )
    for entry in scope["DM"].values():
        entry["D"] = entry["D"].to(device)

    models = scope["M"]
    fractions = [0.0, 0.1, 0.3, 0.5]
    specs = [("exact", 0.0)] + [(name, rho) for name in ("packed16", "full_width")
                               for rho in fractions]
    decoded_keys = [(kind, layer) for kind in "kv" for layer in range(scope["LB"])]

    def full_prefill(model, prefix):
        return models[model]["model"].model(prefix[None].to(device), use_cache=True).past_key_values

    def packed_encode(kv):
        blocks = []
        for key in keys:
            kind, layer = key
            centered = scope["Xmat"](kv, kind, layer) - scope["codec"][key]["muX"]
            blocks.append(slots[key].pack(centered @ encoders[key]))
        return blocks

    def packed_decode(payload, token_count):
        codes, offset = {}, 0
        for key in keys:
            end = offset + slots[key].size(token_count)
            codes[key] = slots[key].unpack(memoryview(payload)[offset:end], token_count)
            offset = end
        assert offset == len(payload)
        decoded = {}
        for kind, layer in decoded_keys:
            mapper = scope["DM"][(kind, layer, 1.0)]
            chunks = [codes[(kind, s)] for s in scope["SEL"][layer]]
            decoded[(kind, layer)] = torch.cat(chunks, 1) @ mapper["D"] + mapper["b"]
        return decoded

    def measure(method, rho, prefix, path):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        parts = {}
        byte_count = 0
        if method == "exact":
            cache = timed(parts, "receiver_prefill", lambda: full_prefill(tgt, prefix))
            layers = [scope["cache_kv"](cache, layer) for layer in range(scope["LB"])]
        else:
            kv, source_cache = timed(parts, "source_prefill", lambda: scope["prefill"](src, prefix))
            del source_cache
            if method == "packed16":
                blocks = timed(parts, "encode_quantize_pack", lambda: packed_encode(kv))
            else:
                def serialize():
                    return [kv[key][sink:].to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                            for key in keys]

                blocks = timed(parts, "serialize", serialize)
            del kv
            timed(parts, "write_fsync", lambda: write_payload(path, blocks), gpu=False)
            byte_count = path.stat().st_size
            del blocks
            payload = timed(parts, "read", path.read_bytes, gpu=False)
            assert len(payload) == byte_count
            token_count = len(prefix) - sink
            expected = (sum(slot.size(token_count) for slot in slots.values())
                        if method == "packed16" else len(keys) * token_count * width * 2)
            assert byte_count == expected
            if method == "packed16":
                decoded = timed(parts, "unpack_h2d_decode", lambda: packed_decode(payload, token_count))
                sub = {(k, l): scope["DM"][(k, l, 1.0)] for k, l in decoded_keys}
            else:
                def map_full():
                    kv = restore_full(payload, keys, token_count, width, device)
                    # fw_decode expects sink positions to be present and slices them off.
                    kv = {k: torch.nn.functional.pad(x, (0, 0, sink, 0)) for k, x in kv.items()}
                    return scope["fw_decode"](kv)

                decoded = timed(parts, "deserialize_h2d_map", map_full)
                sub = scope["FW"]
            del payload
            sink_cache = timed(parts, "receiver_sink", lambda: full_prefill(tgt, prefix[:sink]))
            layers = timed(parts, "rope_cache_build", lambda: scope["build"](tgt, sink_cache, decoded))
            if rho:
                def select():
                    ranks = scope["rank_disagreement"](decoded, sub)
                    return scope["select"]("rank disagreement", rho, len(prefix), ranks, seed=0)

                positions = timed(parts, "select", select)
                layers = timed(parts, "recompute", lambda: scope["recompute"](layers, prefix, positions))
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        return layers, {"elapsed_ms": elapsed, "stages_ms": parts, "bytes": byte_count}

    out = {
        "meta": {
            "source": src, "target": tgt, "dtype": str(scope["DT"]),
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "ncal": scope["NCAL"], "neval": scope["NEVAL"], "ntask": scope["NTASK"],
            "fractions": fractions, "storage": "Colab local disk; fsync write, immediate warm read",
            "batch_size": 1, "codec_layout": "raw payload; per-slot layout and fitted maps resident",
            "source_revision": getattr(models[src]["model"].config, "_commit_hash", None),
            "target_revision": getattr(models[tgt]["model"].config, "_commit_hash", None),
        },
        "samples": [],
    }
    output = Path(scope["OUT"])
    with TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "cache.bin"

        def run_item(task, index, prefix, cont, start):
            # Rotate order so one method does not consistently run first.
            order = np.random.default_rng(index + (1000 if task == "cnndm" else 0))
            for i in order.permutation(len(specs)):
                method, rho = specs[i]
                layers, rec = measure(method, rho, prefix, path)
                nll, count = scope["score"](tgt, layers, cont, len(prefix), answer_from=start)
                assert math.isfinite(nll) and count > 0
                out["samples"].append(dict(rec, task=task, index=index, method=method, rho=rho,
                                           prefix_tokens=len(prefix), nll=nll, scored_tokens=count))
            checkpoint = output.with_suffix(".partial")
            checkpoint.write_text(json.dumps(out, allow_nan=False))

        train = scope["ids_train"][:scope["P"]]
        for method, rho in specs:
            measure(method, rho, train, path)
        for index in range(scope["NEVAL"]):
            prefix_len, cont_len = scope["P"], scope["C"]
            i = index * (prefix_len + cont_len)
            sample = scope["ids_test"][i:i + prefix_len + cont_len]
            run_item("wikitext", index, sample[:prefix_len], sample[prefix_len:], 1)
            if (index + 1) % 4 == 0 or scope["SMOKE"]:
                scope["log"]("packed benchmark WikiText", index + 1)
        from datasets import load_dataset
        import random

        cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
        tok = scope["tok"]
        done = 0
        for item in random.Random(3).sample(range(len(cnn)), len(cnn)):
            example = cnn[item]
            article = tok(example["article"], add_special_tokens=False).input_ids
            if len(article) < 600:
                continue
            prefix = tok("Article:\n" + tok.decode(article[:1000]), return_tensors="pt").input_ids[0]
            prompt = tok("\n\nSummarize the article above in a few sentences.\nSummary:",
                         add_special_tokens=False, return_tensors="pt").input_ids[0]
            answer = tok(" " + " ".join(example["highlights"].split()), add_special_tokens=False,
                         return_tensors="pt").input_ids[0]
            run_item("cnndm", done, prefix, torch.cat([prompt, answer]), len(prompt))
            done += 1
            if done % 10 == 0 or scope["SMOKE"]:
                scope["log"]("packed benchmark CNN/DailyMail", done)
            if done == scope["NTASK"]:
                break
    assert done == scope["NTASK"]
    out["meta"]["complete"] = True
    output.write_text(json.dumps(out, allow_nan=False) + "\n")
