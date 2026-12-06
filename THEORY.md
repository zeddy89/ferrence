# Ferrence — Theoretical Performance Ceilings on Node 1 (192.168.1.168)

Target model: **Qwen4-35B-A3B** (`qwen4exp`, Unsloth `UD-Q4_K_XL`, 40 trunk layers + 1 MTP layer, 256 experts top-8 + 1 shared expert, 30 GDN linear-attention layers + 10 full GQA+QSA attention layers, Hyper-Connections `hc=4`, PLE Engram on layer 1).

## 1. Measured Hardware Ceilings (Clean Idle GPUs)

| Device | Arch | SMs | VRAM | L2 Cache | Persisting L2 Max | Measured Copy BW (512 MiB) | Measured FP16 GEMM (4096³) |
|---|---|---:|---:|---:|---:|---:|---:|
| GPU 0: RTX 5080 | `sm_120` | 84 | 15.53 GiB | 64.0 MiB | **40.0 MiB** | **800.93 GB/s** | 117.54 TFLOPS |
| GPU 1: RTX 4080 | `sm_89` | 76 | 15.62 GiB | 64.0 MiB | **44.0 MiB** | **599.25 GB/s** | 91.78 TFLOPS |
| **Combined** | — | 160 | **31.15 GiB** | 128.0 MiB | **84.0 MiB** | **1,400.18 GB/s** | 209.32 TFLOPS |

- **Inter-GPU PCIe (`PHB`, P2P=0, host-staged):** `4 KB = 8.35 µs`, `16 KB = 9.73 µs`, `64 KB = 21.54 µs`, `64 MB = 12.95 GB/s`.

## 2. Active Bytes per Token (Qwen4-35B-A3B `UD-Q4_K_XL`, Decode `M=1`)

Per layer active weight bytes:
- **Hyper-Connections (2× per layer, Q8_0):** `2 × (2.26 + 2.23) = 8.98 MB`
- **GDN Linear Attention (30 layers, Q8_0):** `attn_qkv_gate (26.74) + ssm_out (8.91) + ssm_beta_alpha (0.14) + conv/norms (0.14) = 35.93 MB`
  - Plus recurrent state `[128, 128, 32]` read+write = `4.19 MB` (FP32) or `2.10 MB` (FP16) — **0 DRAM bytes once pinned in persisting L2!**
- **Full Attention (10 layers, Q8_0):** `attn_q (17.83) + k (1.11) + v (1.11) + out (8.91) + indexer (2.62, skipped <=2K) = 28.96 MB` (+ KV cache `1 KB/tok/layer` in FP16)
- **PLE (layer 1 only, BF16):** `ple_key (33.55) + ple_value (8.39) = 41.94 MB` (+ 16×128 IQ4_NL host gather = `1.15 KB`)
- **MoE FFN (40 layers):**
  - Router `ffn_gate_inp` (`F32`): `2.10 MB`
  - Top-8 experts (`8/256 = 1/32` of `Q4_K` gate `150.99` + `Q4_K` up `150.99` + `Q5_K` down `184.55`): `15.20 MB`
  - Shared expert (`Q8_0` gate/up/down): `3.34 MB`
  - **FFN active total / layer = `20.64 MB`**
- **LM Head + Output HC:** `output_hc (4.46 MB) + output.weight Q6_K (417.18 MB) = 421.64 MB`

**Total active weight reads per plain AR token (`M=1`):**
- `30 × (8.98 + 35.93 + 20.64) = 1,966.5 MB` (30 GDN layers)
- `10 × (8.98 + 28.96 + 20.64) = 585.8 MB` (10 Full-Attn layers)
- `41.9 MB` (Layer 1 PLE) + `421.6 MB` (Output HC + LM Head) = `463.5 MB`
- **Grand Total = `3,015.8 MB` (`3.016 GB`) DRAM weight reads/token** (+ ~`126 MB` GDN state R+W if unpinned in DRAM → `3.142 GB/tok`).

## 3. Roofline Ceilings & Reference Baselines

| Mode | Active Bytes / Step | Effective BW | Inter-GPU Sync | Theoretical Ceiling | Reference (`llama.cpp` .168) |
|---|---:|---:|---:|---:|---:|
| **V1–V4 Pipeline Split (`23` on 5080, `17`+Head on 4080), AR `M=1`** | `1.54 GB` (5080) + `1.48 GB` (4080) | `801` / `599 GB/s` | `1 × 10 µs` (`0.01 ms`) | **`227.6 tok/s`** (`4.39 ms/tok`) | `134.7 tok/s` (`59.2%` eff.) |
| **V5 Pipeline + DFlash2 (`B=8`, pruned 32K draft, `a=4.0`)** | ~`3.8 GB` / 8-tok verify + `0.45 ms` draft | `801` / `599 GB/s` | `1 × 25 µs` | **`580–720 tok/s`** | `210.9 tok/s` (math) |
| **V6 Asymmetric `57/43` `TP=2`, AR `M=1`** | `3.02 GB` parallel | `1,400 GB/s` | `80 × 10 µs = 0.80 ms` | **`338 tok/s`** (`2.96 ms/tok`) | — |
| **V6 Asymmetric `57/43` `TP=2` + DFlash2 (`B=8`, `a=4.5`)** | ~`3.8 GB` parallel + `0.45 ms` draft | `1,400 GB/s` | `80 × 21 µs = 1.68 ms` | **`850–1,050 tok/s`** | — |

Key insight:
1. Even in **V1–V4 single-token AR** with the simple 1-hop pipeline split (`0..22` on RTX 5080, `23..39` + LM head on RTX 4080), `llama.cpp` leaves **~41% of hardware bandwidth on the table** (`134.7` vs `227.6 tok/s`) due to kernel launch overhead, unpinned GDN states, and unfused HC/GDN/MoE kernels.
2. With **Hardware L2 Persistence**, GPU 0's 18 GDN layers need `18 × 2.0 MiB = 36 MiB` (FP32) or `18 MiB` (FP16) — fitting **100%** inside RTX 5080's `40 MiB` persisting L2! GPU 1's 12 GDN layers need `24 MiB` (FP32) — fitting **100%** inside RTX 4080's `44 MiB` persisting L2!
