# Ferrence

Zero-Python **Rust + CUDA 13.4** (`sm_89` + `sm_120`) inference engine built from scratch for **`Qwen4-35B-A3B`** (`qwen4exp`) across **RTX 5080 (16 GB)** + **RTX 4080 (16 GB)** on Node 1 (`192.168.1.168`).

## Verified Performance (Qwen4-35B-A3B `UD-Q4_K_XL`, `M=1` AR & Native `DFlash2` Speculative Decoding)

| Version / Engine | Mode | Decode Speed | Prefill | Key Milestone |
|---|---|---:|---:|---|
| `llama.cpp` (`.168` baseline) | Plain AR | `134.7 tok/s` | — | Reference baseline |
| `llama.cpp` (`.168` baseline) | MTP / DFlash2 | `176.7` / `210.9 tok/s` | — | Reference speculative baseline |
| **Ferrence V1** | Plain AR | `92.07 tok/s` | `281.7 tok/s` | Bring-up (`cos=0.9956` vs `llama-CUDA`, L0 FP32 `71.1542 vs 71.1540`) |
| **Ferrence V2** | Plain AR | `117.45 tok/s` | `283.7 tok/s` | Split-K GEMV, fused HC, FlashDecode GQA, parallel MoE |
| **Ferrence V3B** | Plain AR | `123.66 tok/s` | `280.9 tok/s` | 2 Static CUDA Graphs + Hardware L2 Persistence (60 MiB GDN pinned) |
| **Ferrence V4C** | Plain AR | `146.90 tok/s` | `700.4 tok/s` | Hardware `__dp4a` `Q8_1` (`Q8_0/Q4_K/Q5_K/Q6_K`), beats `llama.cpp` AR |
| **Ferrence V5B** | DFlash2 | `192.03 tok/s` | `756.5 tok/s` | Native 5-layer DFlash2 drafter + GPU bigram selector + OpenAI HTTP/SSE |
| **Ferrence V6B** | AR / DFlash2 | **`161.9 tok/s`** AR / `244.2` code / `284.4` math | `907.4 tok/s` | Split-K narrow `M<=8` GEMM, zero-spill grouped MoE, 1-warp router, 64-CTA argmax, static `M=8` Verify CUDA Graphs |
| **Ferrence V7E** | **DFlash2** | **`266.4` code / `234.4` BST-384 / `303.1` math** | **`962.3 tok/s`** | Grouped `MoE Down` (`36-40` regs), smem-tiled 8-warp `Q8_0` GEMM (`0` bank conflicts), static DFlash2 Draft CUDA Graph, lossless `98K` shortlist, async rollback overlap |

- **vs `llama.cpp` Plain AR (`134.7 tok/s`):** **+20.2%** (`161.9 tok/s`, `6.18 ms/tok`).
- **vs `llama.cpp` DFlash2 (`210.9 tok/s`):** **+43.7%** on math (`303.1 tok/s`, `300.3 tok/s` full 248K vocab) and **+26.3%** on Python coding (`266.4 tok/s`).
- **Load time:** `2.44 s` from zero-copy `mmap` multi-shard GGUF (`0.08 s` DFlash2 drafter, `0.21 ms` draft graph capture).
- **Parity:** `cos = 0.9975` vs `llama-CUDA` (`10/10` top-10 overlap), `0.00000000` bit-exact unit tests across all `M=8` tiled/grouped/smem kernels, exact lossless match between full vocab and `98304` shortlist.

## Usage

```bash
MODEL=/models/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
DFLASH=/models/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf

# 1. OpenAI-compatible HTTP/SSE server with DFlash2 speculative decoding (266-303 tok/s):
./target/release/ferrence --model "$MODEL" --dflash "$DFLASH" --draft-vocab 98304 --serve 0.0.0.0:8088

# 2. CLI benchmark (DFlash2):
./target/release/ferrence --model "$MODEL" --dflash "$DFLASH" --draft-vocab 98304 --max-tokens 160 --reps 4 --prompt "..."

# 3. CLI benchmark (Plain AR, 162 tok/s):
./target/release/ferrence --model "$MODEL" --split-layer 27 --max-tokens 128 --reps 4 --prompt "..."
```
