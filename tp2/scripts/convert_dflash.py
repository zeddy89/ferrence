#!/usr/bin/env python3
"""Convert a local Qwen4-35B-A3B DFlash2 BF16 safetensors file for Ferrence TP2.

Uses NumPy. This writes a standalone draft GGUF without a tokenizer. The
server uses the target's tokenizer, embedding and output layer. No model
repository code is needed.
"""
import argparse
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


# This converter intentionally covers only the tested RadixArk geometry.
# Source dimensions are in PyTorch order. GGUF stores the reverse.
CONFIG = dict(hidden_size=2048, intermediate_size=6144, num_hidden_layers=5,
              num_attention_heads=16, num_key_value_heads=2, head_dim=128,
              vocab_size=248320, rms_norm_eps=1e-6, sliding_window=2048,
              is_causal=True, hidden_act="silu", layer_types=["sliding_attention"] * 5)
DRAFT = dict(block_size=8, target_layer_ids=[19, 23, 27, 31, 35], mask_token_id=248077,
             attention_mode="gqa", conv_kernel_size=2, conv_group_size=16, selector_rank=256,
             selector_top_k=16, output_multiplier=1.0, final_logit_softcapping=None)
TENSORS = {
    "fc.weight": ("fc.weight", (2048, 10240)),
    "enc.output_norm.weight": ("hidden_norm.weight", (2048,)),
    "output_norm.weight": ("norm.weight", (2048,)),
    "selector_hidden.weight": ("candidate_selector.hidden_projection.weight", (256, 2048)),
    "selector_predecessor.weight": ("candidate_selector.predecessor_codebook", (248320, 256)),
    "selector_successor.weight": ("candidate_selector.successor_codebook", (248320, 256)),
}
LAYER = {
    "attn_conv_base": ("attention_conv.base_kernel", (2, 2, 2048)),
    "attn_conv_proj.weight": ("attention_conv.kernel_projection.weight", (512, 2048)),
    "ffn_conv_base": ("mlp_conv.base_kernel", (2, 2, 2048)),
    "ffn_conv_proj.weight": ("mlp_conv.kernel_projection.weight", (512, 2048)),
    "attn_norm.weight": ("input_layernorm.weight", (2048,)),
    "ffn_norm.weight": ("post_attention_layernorm.weight", (2048,)),
    "attn_q.weight": ("self_attn.q_proj.weight", (2048, 2048)),
    "attn_k.weight": ("self_attn.k_proj.weight", (256, 2048)),
    "attn_v.weight": ("self_attn.v_proj.weight", (256, 2048)),
    "attn_output.weight": ("self_attn.o_proj.weight", (2048, 2048)),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", (128,)),
    "attn_k_norm.weight": ("self_attn.k_norm.weight", (128,)),
    "ffn_gate.weight": ("mlp.gate_proj.weight", (6144, 2048)),
    "ffn_up.weight": ("mlp.up_proj.weight", (6144, 2048)),
    "ffn_down.weight": ("mlp.down_proj.weight", (2048, 6144)),
}
for layer in range(5):
    for dst, (src, shape) in LAYER.items():
        TENSORS[f"blk.{layer}.{dst}"] = (f"layers.{layer}.{src}", shape)


def validate_config(cfg):
    for values, expected in ((cfg, CONFIG), (cfg["dflash_config"], DRAFT)):
        for key, value in expected.items():
            if values.get(key) != value:
                raise ValueError(f"Unsupported {key}, expected {value}, got {values.get(key)}")
    if cfg.get("rope_theta", cfg.get("rope_parameters", {}).get("rope_theta")) != 10000000:
        raise ValueError("Requires rope_theta=10000000")


def q8_0(x):
    # GGML Q8_0 uses blocks of 32, one FP16 scale and 32 int8 values.
    x = x.reshape(-1, 32)
    scale = np.max(np.abs(x), axis=1, keepdims=True) / np.float32(127)
    inv = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale > 0)
    half = scale.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("Scale overflow")
    out = np.empty((len(scale), 34), dtype="u1")
    out[:, :2] = half.view("u1")
    a = x * inv
    # Round halves away from zero, including negative values.
    rounded = np.trunc(a)
    rounded += np.copysign((np.abs(a - rounded) >= 0.5).astype("f"), a)
    out[:, 2:] = rounded.astype("i1").view("u1")
    return out.tobytes()


def string(s):
    data = s.encode("utf8")
    return struct.pack("<Q", len(data)) + data


def header(name, cfg):
    draft = cfg["dflash_config"]
    # Ferrence taps the mixed input to the next block after each layer.
    taps = [i + 1 for i in draft["target_layer_ids"]]
    meta = {
        "general.architecture": "dflash", "general.name": name,
        "general.file_type": 7, "general.quantization_version": 2,
        "dflash.block_count": 5, "dflash.embedding_length": 2048,
        "dflash.feed_forward_length": 6144, "dflash.attention.head_count": 16,
        "dflash.attention.head_count_kv": 2, "dflash.attention.key_length": 128,
        "dflash.attention.value_length": 128, "dflash.rope.freq_base": 10000000.0,
        "dflash.attention.layer_norm_rms_epsilon": 1e-6, "dflash.attention.causal": True,
        "dflash.attention.sliding_window": 2048, "dflash.target_layers": taps,
        "dflash.block_size": 8, "dflash.conv_kernel_size": 2, "dflash.conv_group_size": 16,
        "dflash.selector_rank": 256, "dflash.selector_top_k": 16,
        "tokenizer.ggml.mask_token_id": draft["mask_token_id"],
        "dflash.context_length": cfg["max_position_embeddings"],
    }
    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(TENSORS), len(meta)))
    for key, value in meta.items():
        out += string(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + string(value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 4, len(value)) + struct.pack("<5I", *value)
        elif isinstance(value, bool):
            out += struct.pack("<I?", 7, value)
        elif isinstance(value, float):
            out += struct.pack("<If", 6, value)
        else:
            out += struct.pack("<II", 4, value)
    offset = 0
    for key, (_, dims) in TENSORS.items():
        quant = len(dims) == 2
        out += string(key) + struct.pack("<I", len(dims))
        out += struct.pack("<" + "Q" * len(dims), *reversed(dims))
        out += struct.pack("<IQ", 8 if quant else 0, offset)
        count = math.prod(dims)
        offset += count // 32 * 34 if quant else count * 4
        if offset % 32:
            raise ValueError(f"Unaligned tensor {key}")
    out += bytes(-len(out) % 32)
    return out


def write_weights(source, out):
    n = struct.unpack_from("<Q", source)[0]
    if n > 1 << 20:
        raise ValueError("Safetensors header exceeds 1 MiB")
    base = n + 8
    records = json.loads(source[8:base])
    records.pop("__metadata__", None)
    if set(records) != {key for key, _ in TENSORS.values()}:
        raise ValueError("Expected exactly the 81 DFlash2 tensors")
    ranges = []
    for key, dims in TENSORS.values():
        rec = records[key]
        start, end = rec["data_offsets"]
        if (rec["dtype"] != "BF16" or tuple(rec["shape"]) != dims or
                not 0 <= start < end <= len(source) - base or end - start != 2 * math.prod(dims)):
            raise ValueError(f"Invalid BF16 shape or offsets for {key}")
        ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError("Overlapping or missing tensor data")
        cursor = end
    if base + cursor != len(source):
        raise ValueError("Unexpected trailing data")
    for (_, dims), (start, end) in zip(TENSORS.values(), ranges):
        for pos in range(start, end, 1 << 23):
            nbytes = min(1 << 23, end - pos)
            bits = np.frombuffer(source, "<u2", nbytes // 2, base + pos).astype("<u4")
            x = np.left_shift(bits, 16).view("<f4")
            if not np.isfinite(x).all():
                raise ValueError("Non-finite weights")
            out.write(q8_0(x) if len(dims) == 2 else x.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", help="Expected SHA-256 of the input safetensors file")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf8"))
    validate_config(cfg)
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    with args.weights.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        digest = hashlib.sha256(data).hexdigest()
        if args.sha256 and digest != args.sha256.lower():
            parser.error("Input SHA-256 mismatch")
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
            tmp.write(header(args.output.stem, cfg))
            write_weights(data, tmp)
            tmp.flush()
            os.link(tmp.name, args.output)
        print(f"Wrote {args.output} from SHA-256 {digest}")


if __name__ == "__main__":
    main()
