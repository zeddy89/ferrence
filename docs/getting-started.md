# Getting Started

This guide walks you through installing prerequisites, building Ferrence for your GPU setup, downloading Qwen4 GGUF weights, and running Ferrence as a service.

---

## 1. Prerequisites

- **OS:** Linux x86_64 (tested on Fedora 45 / Ubuntu 24.04+)
- **Rust toolchain:** Rust 1.80+ (`rustup` / `cargo`)
- **Backend toolkits (install the one(s) you need):**
  - **CUDA mode:** NVIDIA Driver + CUDA Toolkit 12.8+ / 13.x (`nvcc`, `libcudart`, `libcublas`)
  - **HIP mode:** AMD ROCm (`hipcc`, `/opt/rocm/lib`) — for AMD Strix Halo APUs, set Linux `ttm.pages_limit` / `ttm.page_pool_size` so ROCm can allocate >50% of unified RAM
  - **Hybrid CUDA + HIP mode:** Both CUDA Toolkit and ROCm installed on the same machine
  - **Dual-HIP Hybrid mode:** AMD ROCm only (pure `libamdhip64`, zero `hipblas`/`rocblas`/Tensile dependency — tested on ROCm 10.2 with RDNA 3 `gfx1100`, RDNA 4 `gfx1201`, and Strix Halo `gfx1151`)
- **Vision (optional):** Prebuilt `llama.cpp` shared libraries (`libmtmd.so`, `libllama.so`, `libggml.so`) if you want image/screenshot support (see [Prefix Caching & Vision](prefix-caching-and-vision.md))

---

## 2. Build Ferrence

Choose the Cargo feature matching your hardware. Use separate `CARGO_TARGET_DIR` folders if you want to keep both HIP and Hybrid binaries side by side:

```bash
# Option A: NVIDIA CUDA only (1 or 2 NVIDIA GPUs)
cargo build --release
# Output: ./target/release/ferrence

# Option B: AMD ROCm / HIP only (e.g. Strix Halo Radeon 8060S)
CARGO_TARGET_DIR=target-hip cargo build --release \
  --no-default-features --features hip
# Output: ./target-hip/release/ferrence

# Option C: Dual-Vendor Hybrid (NVIDIA CUDA GPU + AMD HIP GPU/APU)
CARGO_TARGET_DIR=target-hybrid cargo build --release \
  --no-default-features --features hybrid
# Output: ./target-hybrid/release/ferrence

# Option D: Dual-HIP Parallel Hybrid (Discrete AMD RX 7900 XT/XTX or R9700 + Strix Halo APU)
CARGO_TARGET_DIR=target-hip-hybrid cargo build --release \
  --no-default-features --features hip-hybrid
# Output: ./target-hip-hybrid/release/ferrence
```

### Build & runtime environment overrides

| Variable | Default | Purpose |
|---|---|---|
| `HIP_ARCH` | `gfx1151` | Solo `hip` build AMD GPU arch (`gfx1151` = Strix Halo, `gfx1100` = RX 7900 XT/XTX, `gfx1201` = R9700 / RX 9070 XT) |
| `HIP_HOT_ARCH` | `gfx1100,gfx1201,gfx1151` | Multi-arch targets compiled into `hip-hybrid` hot-GPU kernels (comma-separated) |
| `HIP_COLD_ARCH` | `gfx1151` | Target arch for `cold_moe.hip` in `hybrid` / `hip-hybrid` builds |
| `FERRENCE_HOT_GPU` / `FERRENCE_COLD_GPU` | *auto* | Override automatic discrete=hot / integrated=cold GPU selection in hybrid modes |
| `HIPCC` | `/opt/rocm/bin/hipcc` | Path to `hipcc` compiler |
| `NVCC` | `/usr/local/cuda/bin/nvcc` | Path to `nvcc` compiler |

Verify your GPUs are detected before loading a model:

```bash
./target-hybrid/release/ferrence --probe
```

---

## 3. Download Models (GGUF + DFlash2 + Vision)

Ferrence reads standard multi-shard **GGUF** files directly via zero-copy `mmap` (just point `--model` at shard `00001-of-0000N` and sibling shards are discovered automatically).

### Recommended starting set (`Qwen4-35B-A3B`)

Using the Hugging Face CLI (`hf`):

```bash
mkdir -p /opt/models/qwen4-35b-a3b /opt/models/dflash2

# 1. Model weights (Unsloth Dynamic UD-Q4_K_XL, ~33.8 GiB) + Vision projector (mmproj-BF16, ~0.84 GiB)
HF_XET_HIGH_PERFORMANCE=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  mmproj-BF16.gguf \
  --local-dir /opt/models/qwen4-35b-a3b

# 2. DFlash2 block-diffusion drafter (~412 MiB, optional but 2x-4x faster!)
HF_XET_HIGH_PERFORMANCE=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --local-dir /opt/models/dflash2
```

### Quantization compatibility

Ferrence's fastest CUDA and HIP kernels target **`Q8_0`**, **`Q4_K`**, **`Q5_K`**, **`Q6_K`**, **`Q5_1`**, and **`BF16`**.
- **Best speed/quality balance:** Unsloth **`UD-Q4_K_XL`** (uses `Q4_K` gate/up, `Q5_K` down, `Q6_K` LM head).
- **Best quality (near-lossless):** **`Q8_0`** (hits Ferrence's fastest pure `Q8_0` Split-K kernels).

---

## 4. Configure `models.json`

Copy [`models.example.json`](../models.example.json) to `models.json` and update the file paths:

```json
{
  "default_model": "qwen4-35b-a3b",
  "models": [
    {
      "id": "qwen4-35b-a3b",
      "aliases": ["qwen4-35b-a3b-ud-q4"],
      "name": "Qwen4-35B-A3B (Unsloth UD-Q4_K_XL)",
      "model": "/opt/models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
      "dflash": "/opt/models/dflash2/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf",
      "draft_vocab": 98304,
      "expert_profile": "/opt/ferrence/qwen4_hot_experts.txt",
      "adapt_gamma": 1.3,
      "mmproj": "/opt/models/qwen4-35b-a3b/mmproj-BF16.gguf"
    }
  ]
}
```

- **`default_model`** loads automatically at startup (omit autoloading with `--no-autoload`).
- **`aliases`** let legacy client configs resolve seamlessly to the canonical model `id`.
- **`expert_profile`** (hybrid mode only) seeds which MoE experts start on the NVIDIA GPU; Ferrence automatically adapts and saves `<profile>.live.txt` over time.

---

## 5. Run as a systemd Service (Optional)

Example `/etc/systemd/system/ferrence.service`:

```ini
[Unit]
Description=Ferrence Qwen4 OpenAI Server & Dashboard
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/ferrence
Environment=LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/rocm/lib:/usr/lib64
ExecStart=/opt/ferrence/bin/ferrence-hybrid \
  --models-config /opt/ferrence/models.json \
  --verify-m auto --adapt-gamma 1.30 \
  --kv-quant q8 \
  --max-ctx 262144 \
  --max-batch 256 \
  --prefix-cache-mb 16384 \
  --serve 0.0.0.0:8080
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ferrence.service
journalctl -u ferrence.service -f
```
