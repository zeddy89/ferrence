# Getting Started

This guide covers prerequisites, building all 4 Ferrence backends, downloading Qwen4 GGUF weights, configuring `models.json`, and running Ferrence as a systemd service.

---

## 1. Prerequisites

- **OS:** Linux x86_64 (tested on Fedora 45 / Ubuntu 24.04+)
- **Rust** — Use the current stable toolchain with Cargo. The locked version of `clap` requires Rust 1.85 or newer.
- **GPU toolkit (install the one(s) matching your backend):**
  - **CUDA (`cuda`):** NVIDIA Driver + CUDA Toolkit 12.8+ / 13.x (`nvcc`, `libcudart`, `libcublas`)
  - **HIP (`hip`) & Dual-HIP (`hip-hybrid`):** AMD ROCm (`hipcc`, `/opt/rocm/lib`) — pure `libamdhip64`, **zero `hipblas`/`rocblas`/Tensile dependency** (tested on ROCm 10.2 and `ROCm/hrx-system` `libhrx`). On Strix Halo APUs, set Linux `ttm.pages_limit` / `ttm.page_pool_size` so ROCm can allocate >50% of unified RAM.
  - **Hybrid CUDA + HIP (`hybrid`):** Both CUDA Toolkit and ROCm installed on the same host.
- **Vision (optional):** Prebuilt `llama.cpp` shared libraries (`libmtmd.so`, `libllama.so`, `libggml.so`) — see [CLI, Tuning, Prefix Cache & Vision](cli-and-tuning.md#5-vision-encoder-ferrence-vision).

---

## 2. Build Ferrence

Use separate `CARGO_TARGET_DIR` folders if you want to keep multiple backend binaries side by side:

```bash
# NVIDIA CUDA only (1–2 GPUs)
cargo build --release

# Single AMD GPU / APU (e.g. Strix Halo 8060S)
CARGO_TARGET_DIR=target-hip cargo build --release --no-default-features --features hip

# Dual-Vendor Hybrid (NVIDIA CUDA + AMD HIP)
CARGO_TARGET_DIR=target-hybrid cargo build --release --no-default-features --features hybrid

# Dual-HIP Hybrid (Discrete AMD RX 7900 XT/XTX or R9700 + Strix Halo APU)
CARGO_TARGET_DIR=target-hip-hybrid cargo build --release --no-default-features --features hip-hybrid
```

### Backend regression checks

On a Linux build host with Rust and the selected SDKs, run one or more checks from the repository root.

```bash
bash scripts/check_backends.sh hip hip-hybrid hybrid
bash scripts/check_backends.sh cuda tp2-hip tp2-cuda
```

The [native build workflow](../.github/workflows/native-builds.yml) uses clean Linux runners without GPUs. It links release servers and test binaries, inspects their ELF dependencies and runs host tests, including expert allocation for both hybrid configurations. The two root HIP builds must link HIP without CUDA or hipBLAS. The mixed build needs both runtimes.

On a supported NVIDIA GPU, run `target/native-cuda/release/test-cuda-prefill-order` after `bash scripts/check_backends.sh cuda`. It checks that Q8_0 prefill sums expert contributions in router order, including when some routes are masked. It uses synthetic weights and needs no GGUF file.

For the AMD cold worker shared by both hybrid builds, run `bash scripts/check_backends.sh hip-hybrid` and then `target/native-hip-hybrid/release/test-hip-cold-order` on the cold GPU (default `gfx1151`, HIP device 0). This model-free test checks Q8_0 batches of 128, 61, 9, 8 and 1 tokens against a sum in router order, including tokens with no cold experts.

To check a full hybrid run, compare two fresh `--dump-logits` files with the same prompt, expert profile and hot expert count. Use a clean copy of the profile in each run so a sibling `.live.txt` cannot override it. Changing the split can change rounding even when each split is repeatable. For server comparisons, set `FERRENCE_NO_REBALANCE=1`, start with `--prefix-cache-mb 0`, and send identical requests with `temperature` set to zero.

The separate `tp2-hip` pipeline uses hipBLAS. Four additional compile checks exercise its Rust TP dispatcher with neither optional kernel set, tree verification alone, batched recovery alone and both enabled. These checks protect a future collective port. HIP TP2 execution is still unavailable.

The two `tp2-` jobs also build the [portable DFlash test](../tp2/scripts/test_dflash_portable.cpp). On a matching GPU, use the corresponding executable to check the selector, probabilities and feature copies without model weights. The paths below assume the default target directories. The argument is the device ordinal.

```bash
target/native-tp2-hip/release/test-dflash-hip 0
target/native-tp2-cuda/release/test-dflash-cuda 0
```

For root device tests use `cargo test --release --locked --no-default-features --features <feature>`. Set the architecture overrides below to match your GPUs before building.

### Build & runtime overrides

| Variable | Default | Purpose |
|---|---|---|
| `HIP_ARCH` | `gfx1151` | Solo `hip` build target (`gfx1151` Strix Halo, `gfx1100` RX 7900 XT/XTX, `gfx1201` R9700 / RX 9070 XT) |
| `HIP_HOT_ARCH` | `gfx1100,gfx1201,gfx1151` | Multi-arch targets compiled into `hip-hybrid` hot-GPU kernels (comma-separated) |
| `HIP_COLD_ARCH` | `gfx1151` | Target arch for `hip/cold_moe.hip` in `hybrid` and `hip-hybrid` builds |
| `FERRENCE_HOT_GPU` / `FERRENCE_COLD_GPU` | *auto* | Override automatic discrete=hot / integrated=cold selection in hybrid modes |
| `HIPCC` / `NVCC` | `/opt/rocm/bin/hipcc` / `/usr/local/cuda/bin/nvcc` | Compiler path overrides |

Verify GPU detection before loading weights:

```bash
./target-hip-hybrid/release/ferrence --probe
```

---

## 3. Download Models (GGUF + DFlash2 + Vision)

Ferrence reads multi-shard **GGUF** files via zero-copy `mmap` (pass shard `00001-of-0000N` to `--model`; sibling shards are discovered automatically).

```bash
mkdir -p /opt/models/qwen4-35b-a3b /opt/models/dflash2

# 1. Model weights — Unsloth UD-Q4_K_XL (33.75 GiB on disk -> 22.5 GiB GPU weights + 11.3 GiB host-mmap PLE)
HF_XET_HIGH_PERFORMANCE=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  mmproj-BF16.gguf \
  --local-dir /opt/models/qwen4-35b-a3b

# 2. DFlash2 block-diffusion drafter (~412 MiB, optional but 2x–4x faster decode)
HF_XET_HIGH_PERFORMANCE=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --local-dir /opt/models/dflash2
```

- **Fastest daily quant:** Unsloth **`UD-Q4_K_XL`** (`33.75 GiB` disk / `22.5 GiB` GPU weights — fits 100% in 32 GB VRAM).
- **Near-lossless quant:** **`Q8_0`** (`55.3–55.9 GiB` disk / `34.5 GiB` GPU weights — uses hybrid overflow on 16–32 GB GPUs).

---

## 4. Configure `models.json`

For a new installation, copy [`examples/models.example.json`](../examples/models.example.json) to `models.json` in the repository root. Update the model paths for your machine. Ferrence resolves relative paths from its working directory. The example assumes you start it from the repository root.

**Upgrading an existing installation?** Keep your `models.json`. If you use the bundled [expert profiles](../profiles/), change each `expert_profile` path to include `profiles/`. Move any matching `*.live.txt` files alongside the profiles to preserve the rankings Ferrence learned.

For example, a checkout at `/opt/ferrence` can use these absolute paths.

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
      "expert_profile": "/opt/ferrence/profiles/qwen4_hot_experts.txt",
      "adapt_gamma": 1.3,
      "mmproj": "/opt/models/qwen4-35b-a3b/mmproj-BF16.gguf"
    }
  ]
}
```

- `default_model` loads on startup (skip with `--no-autoload`).
- `expert_profile` seeds initial hot experts in hybrid mode. Ferrence saves updated rankings beside the original file, for example in `profiles/qwen4_hot_experts.live.txt`.

---

## 5. Run as a systemd Service (Optional)

```ini
[Unit]
Description=Ferrence Qwen4 OpenAI Server & Dashboard
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/ferrence
# /opt/hrx-install/lib is optional (drop-in libhrx); falls back to /opt/rocm/lib
Environment=LD_LIBRARY_PATH=/opt/hrx-install/lib:/opt/rocm/lib
ExecStart=/opt/ferrence/bin/ferrence-hip-hybrid \
  --models-config /opt/ferrence/models.json \
  --verify-m auto --adapt-gamma 1.30 \
  --kv-quant q8 --max-ctx 262144 --max-batch 256 --prefix-cache-mb 16384 \
  --serve 0.0.0.0:8080
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now ferrence.service
```
