# Prefix Caching & Multimodal Vision

Long agent conversations (50K–200K tokens) and screenshots would normally take 1–2+ minutes to re-prefill on every turn. Ferrence solves both with a **3-tier hybrid prefix cache** that works identically for text-only and multimodal chats.

---

## 1. How the 3-Tier Prefix Cache Works

Ferrence caches the complete recurrent + attention state of Qwen4 (`FullAttn KV`, `QSA` indexer + raw/pos rings, `GDN` SSM states & conv histories, `PLE` conv state, `3D M-RoPE rope_delta`, `has_multimodal`, and `DFlash2 KV`) inside a configurable host-RAM LRU (`--prefix-cache-mb`, e.g. `16384` MiB = 16 GiB).

On every incoming request, Ferrence tries three tiers in order:

| Tier | Mode Label | Restore Time | When It Triggers |
|---|---|---:|---|
| **Tier 0** | `live` | **`0.0 ms`** | Live GPU state is already an exact prefix of the incoming prompt (zero bytes copied) |
| **Tier 1 (Fast)** | `ckpt-fast` | **`~4–15 ms`** | Prompt matches a saved checkpoint whose tokens/images are still intact in live GPU KV — restores *only* the ~63 MiB recurrent GDN/conv/PLE state |
| **Tier 1 (Full)** | `ckpt-full` | **`~5–150 ms`** | Prompt matches a saved checkpoint after another session evicted live GPU KV — restores both recurrent state and KV from host RAM |
| **Miss** | `cold` | `0.0 ms` | No matching prefix (e.g. brand-new system prompt or prompt trimmed from token 0) |

### Automatic turn-boundary checkpoints
During prefill, Ferrence automatically snapshots at strategic `<|im_end|>\n` boundaries:
1. After the system prompt + tool definitions (shared across sessions).
2. Right before `<|im_start|>assistant` — so even when coding agents strip `<think>...</think>` blocks from earlier assistant turns, the next turn still hits **`ckpt-fast`** instead of cold-prefilling!

---

## 2. Multimodal Prefix Caching (Text + Images)

Earlier engines often dropped prefix caching whenever a conversation contained an image. Ferrence caches **full multimodal prefixes** safely by separating two concerns:

1. **Exact PLE n-gram history (`history_tokens: Vec<i32>`):**
   - Kept untouched (visual positions store `ple_image_token_id`) so Qwen4's per-layer 1..4-gram embeddings stay bit-exact across every image↔text boundary.
2. **Disjoint 64-bit cache keys (`cache_keys: Vec<u64>`):**
   - Text tokens use `(tok_id as u32) as u64` (**bit 63 = `0`**).
   - Visual tokens use a SplitMix64 hash of `(image_byte_len, fnv1a_128(image_bytes), tok_idx)` with **bit 63 = `1`**.
   - Different images of the exact same dimensions never false-hit, checkpoints never split mid-image, and `rope_delta` + `has_multimodal` are saved/restored in `EnginePrefixState` so 3D M-RoPE positions are 100% bit-exact after restoring from `ckpt-fast` or `ckpt-full`.

---

## 3. Vision Encoder (`ferrence-vision`)

To avoid consuming NVIDIA VRAM with a ViT encoder (which would steal hot MoE expert slots in hybrid mode), Ferrence spawns a persistent child helper process (`ferrence-vision`) that runs the `mmproj` vision projector on **AMD ROCm (Strix Halo)** or CPU using `llama.cpp`'s `libmtmd.so`:

- Uses **0 MiB** of NVIDIA VRAM in hybrid mode.
- Encoded image embeddings are cached in an in-memory **32-image LRU** (~0.2–0.8 ms repeat hits).
- Configured per model via the `"mmproj"` field in `models.json`.

### Building `ferrence-vision`

Point `LLAMA_DIR` at a built `llama.cpp` tree (built with ROCm/HIP or CPU support):

```bash
LLAMA_DIR=/opt/llm/llama.cpp
mkdir -p bin

g++ -O3 -std=c++17 vision/ferrence_vision.cpp \
  -I"${LLAMA_DIR}/include" \
  -I"${LLAMA_DIR}/ggml/include" \
  -I"${LLAMA_DIR}/tools/mtmd" \
  -L"${LLAMA_DIR}/build/bin" \
  -Wl,-rpath,"${LLAMA_DIR}/build/bin" \
  -lmtmd -lllama -lggml -lggml-base \
  -o bin/ferrence-vision
```

Ferrence looks for `/opt/ferrence/bin/ferrence-vision` by default, or you can override the path with:

```bash
export FERRENCE_VISION_BIN=/path/to/ferrence-vision
```
