# Ferrence — Engine Architecture

Zero-Python, pure **Rust + CUDA 13.4** inference engine tailored for `Qwen4-35B-A3B` (`qwen4exp`) across **RTX 5080 (`sm_120`, 16 GB) + RTX 4080 (`sm_89`, 16 GB)**.

## GPU Partitioning (V1–V5 Asymmetric Pipeline Split)

| Component | Device | Weight Size | Free VRAM Headroom |
|---|---|---:|---:|
| `token_embd.weight` (`IQ4_NL`) + Layers `0..=22` (18 GDN + 5 Full-Attn + Layer-1 PLE) | **GPU 0 (RTX 5080, `sm_120`)** | `12.91 GB` | **~3.7 GB** (KV + GDN states + scratch) |
| Layers `23..=39` (12 GDN + 5 Full-Attn) + `output_hc_*` + `output.weight` (`Q6_K`) | **GPU 1 (RTX 4080, `sm_89`)** | `11.21 GB` | **~5.5 GB** (KV + GDN + DFlash2 + MTP) |
| `per_layer_token_embd.weight` (`IQ4_NL`, `11.52 GB`) | **Host RAM (mmap, O(1) 16-row gather)** | `11.52 GB` RAM | 128 GB host RAM |

- Single cross-GPU activation transfer per decode step after Layer 22: `res_hc [2048, 4]` FP32 (`32 KB`, `~14 µs`) or FP16 (`16 KB`, `~9.7 µs`) via pinned host bounce buffer (`cudaMemcpyAsync` H2D/D2H).

## Module Layout

- `src/gguf.rs`: Zero-copy `mmap` multi-shard GGUF v3 parser (metadata + tensor offsets + exact GGML block sizes).
- `src/tokenizer.rs`: Native Rust GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata (no external files).
- `src/ple.rs`: Exact 3-gram XOR hash + EOS reset + CPU `IQ4_NL` / `BF16` row gather producing `[2048]` FP32 per token for Layer 1.
- `src/weights.rs`: Streams tensors straight from mmap'd GGUF into GPU 0 / GPU 1 device allocations, maintaining a clean flat descriptor table.
- `src/ffi.rs`: Thin `extern "C"` bindings to `libferrence_cuda.a`.
- `src/engine.rs`: Forward pass driver (prefill + single-token decode + multi-token verify), state/KV management, sampler, and parity dump hooks.
- `src/server.rs`: Minimal OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/health`).
- `cuda/`: Compiled by `build.rs` with `/usr/local/cuda/bin/nvcc -O3 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 --use_fast_math`:
  - `ferrence_cuda.h`: C ABI header shared between Rust and CUDA.
  - `quant_common.cuh`: Exact GGML block structs (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_NL`, `BF16`, `F16`, `F32`) + warp-vectorized dot products.
  - `gemv.cu`: High-bandwidth quantized GEMV/small-M GEMM + grouped top-8 MoE GEMV + fused SwiGLU.
  - `qwen4_ops.cu`: Hyper-Connections (`hc_mix`, `hc_combine`), PLE (grouped norm + signed-sqrt gate + dilated causal conv), GDN (`conv1d+silu`, L2 norm, recurrent delta-net, `rms_norm * sigmoid(z)`), Full Attention (`Q/K norm`, partial IMRoPE `64/256`, GQA KV cache + FlashDecode, sigmoid output gate), MoE router (`softmax` + top-8 + renorm).
