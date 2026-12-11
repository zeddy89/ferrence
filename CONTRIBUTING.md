# Contributing to Ferrence

Thank you for your interest in contributing to **Ferrence**! Whether you are fixing a bug, tuning a CUDA/HIP kernel, adding quantization or hardware support, improving the dashboard, or clarifying docs, pull requests and issues are welcome.

---

## Ways to Contribute

- **Bug reports & hardware notes:** Tested Ferrence on a new GPU, ROCm release, OCuLink/TB5 dock, or kernel? Open an issue with your setup and logs.
- **CUDA / ROCm HIP kernel optimizations:** Decode GEMV, WMMA/Tensor Core prefill, QSA sparse attention, GDN, or hybrid PCIe/TB5 overlap improvements.
- **Model & quantization support:** Additional GGUF quant formats, PLE/DFlash2 improvements, or vision/M-RoPE updates.
- **API, tooling & dashboard:** OpenAI compatibility fixes, streaming/tool-call parser edge cases, or telemetry UI improvements in `web/`.
- **Documentation:** Clearer setup steps, troubleshooting tips, and examples in `docs/`.

---

## Development Setup

Before making changes, check [`docs/getting-started.md`](docs/getting-started.md) for toolchain prerequisites (Rust, CUDA Toolkit, and/or ROCm/HIP).

### Building each backend

Ferrence compiles three backends from the same codebase using Cargo features:

```bash
# NVIDIA CUDA only (default)
cargo build --release

# AMD ROCm / HIP only (e.g. Strix Halo gfx1151)
CARGO_TARGET_DIR=target-hip cargo build --release --no-default-features --features hip

# Dual-vendor Hybrid (NVIDIA CUDA + AMD HIP)
CARGO_TARGET_DIR=target-hybrid cargo build --release --no-default-features --features hybrid
```

Use `HIP_ARCH=<arch>` (for example `HIP_ARCH=gfx1151` or `HIP_ARCH=gfx1100`) if targeting a different AMD GPU architecture.

---

## Running Tests

### Fast CPU-only unit tests

Safe to run without disturbing a live GPU server:

```bash
CARGO_TARGET_DIR=target-hip cargo test --no-default-features --features hip -- \
  --skip test_qsa_indexer_and_sparse_attn_e2e \
  --skip test_hip_moe_q8_0_and_bf16_e2e
```

*(Swap `--no-default-features --features hip` for default CUDA if building on a CUDA-only machine.)*

### Full GPU / kernel tests

Run GPU regression tests when you have exclusive access to the target GPU(s) (stop any running `ferrence` server first so VRAM is free):

```bash
# CUDA / HIP kernel & E2E tests
cargo test --release

# Hybrid CUDA + HIP bridge, rebalancing, and cold MoE tests
CARGO_TARGET_DIR=target-hybrid cargo test --release --no-default-features --features hybrid -- --test-threads=1
```

---

## Benchmarking Kernel & Performance PRs

Ferrence's kernel development follows a strict **verify correctness first, then measure A/B** workflow (see [`ARCHITECTURE.md`](ARCHITECTURE.md), [`THEORY.md`](THEORY.md), [`THEORY_HIP.md`](THEORY_HIP.md), and [`THEORY_HYBRID.md`](THEORY_HYBRID.md)):

1. **Prove numerical parity:** For kernel changes, verify against the reference path (e.g., max absolute error `< 1e-3` or identical greedy `T=0` output tokens).
2. **Control noise:** Run A/B benchmarks with `temperature = 0` on fixed prompts, stable GPU clocks (lock clocks on Blackwell/TB5 setups — see [`docs/hybrid-and-egpu.md`](docs/hybrid-and-egpu.md)), and identical `--max-ctx` / `--kv-quant` / DFlash2 settings.
3. **Report full context in your PR:** Include GPU/APU model, driver/CUDA/ROCm versions, exact GGUF quant, context length, and before/after `tok/s` (decode and prefill).

---

## Pull Request Guidelines

- **Keep PRs focused:** One logical fix, feature, or kernel change per pull request.
- **Format Rust code:** Run `cargo fmt` before committing Rust changes.
- **Keep the repo clean:** Do not commit local `models.json`, `*.live.txt` runtime expert profiles, compiled binaries, or model weights (`.gitignore` already excludes these).
- **Update docs when behavior changes:** If you add or rename a CLI flag, environment variable, or HTTP endpoint, update [`docs/cli-and-tuning.md`](docs/cli-and-tuning.md) or [`docs/api-and-dashboard.md`](docs/api-and-dashboard.md).
- **Explain *why*:** Briefly note what problem the PR solves and which backend(s) you were able to build and test.

---

## License

By contributing to Ferrence, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
