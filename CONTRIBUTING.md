# Contributing to Ferrence

Contributions — bug reports, hardware test notes, CUDA/HIP kernel optimizations, quant support, dashboard improvements, and docs — are welcome.

---

## Development Setup

See [docs/getting-started.md](docs/getting-started.md) for Rust, CUDA, and ROCm/HIP prerequisites.

### Building all four backends

```bash
# 1. NVIDIA CUDA only (default)
cargo build --release

# 2. Single AMD GPU / APU (e.g. Strix Halo gfx1151, RX 7900 XT gfx1100, R9700 gfx1201)
CARGO_TARGET_DIR=target-hip cargo build --release --no-default-features --features hip

# 3. Dual-Vendor Hybrid (NVIDIA CUDA + AMD HIP)
CARGO_TARGET_DIR=target-hybrid cargo build --release --no-default-features --features hybrid

# 4. Dual-HIP Hybrid (Discrete AMD GPU + Strix Halo APU)
CARGO_TARGET_DIR=target-hip-hybrid cargo build --release --no-default-features --features hip-hybrid
```

Override target architectures with `HIP_ARCH=<arch>` (for `hip`), `HIP_HOT_ARCH=<arch1,arch2>` (for `hip-hybrid`), or `HIP_COLD_ARCH=<arch>`.

---

## Running Tests

### Fast CPU-only unit tests (safe while a GPU server is running)

```bash
CARGO_TARGET_DIR=target-hip cargo test --no-default-features --features hip -- \
  --skip engine::qsa_tests --skip engine::hip_moe_tests --skip engine::strix::tests
```

### Full GPU / kernel regression tests (stop running server first)

```bash
cargo test --release -- --test-threads=1
CARGO_TARGET_DIR=target-hip cargo test --release --no-default-features --features hip -- --test-threads=1
CARGO_TARGET_DIR=target-hybrid cargo test --release --no-default-features --features hybrid -- --test-threads=1
CARGO_TARGET_DIR=target-hip-hybrid cargo test --release --no-default-features --features hip-hybrid -- --test-threads=1
```

---

## Benchmarking Performance PRs

Kernel and runtime PRs follow a **correctness first, controlled A/B second** rule:

1. **Verify parity:** Prove numerical equivalence against the reference path (max abs error `< 1e-3` or identical greedy `T=0.0` token output).
2. **Control variance:** Run A/B comparisons at `temperature = 0.0` on fixed prompts with locked GPU clocks (see [docs/hybrid-and-egpu.md](docs/hybrid-and-egpu.md)) and identical `--max-ctx` / `--kv-quant` / DFlash2 flags.
3. **Include full regime context:** Report GPU/APU models, driver/CUDA/ROCm/`libhrx` versions, exact GGUF quant, operating regime (All-Hot single-GPU vs. Hybrid overflow — see [docs/benchmarks.md](docs/benchmarks.md)), and before/after decode + prefill `tok/s`.

---

## Pull Request Guidelines

- **Keep PRs focused** and run `cargo fmt` before committing Rust changes.
- **Keep the repo clean:** Never commit local `models.json`, `*.live.txt` runtime profiles, binaries, or model weights.
- **Update docs when behavior changes:** Keep [docs/cli-and-tuning.md](docs/cli-and-tuning.md) and [docs/api-and-dashboard.md](docs/api-and-dashboard.md) in sync with any CLI, env var, or API changes.

### Dependency updates

Dependabot checks both Cargo projects, the dashboard test package and GitHub
Actions weekly. GitHub also opens security updates when fixes are available.
Pull requests run dependency review, host tests, native builds and dashboard checks.

On `master`, the **Codex dependency review** status stays pending for Dependabot
until Codex approves the current commit and posts `Codex approved dependency update <full SHA>`
through the owner's Codex GitHub connection. The workflow checks the app identity,
comment and matching review. A new commit needs a fresh approval.

The owner's scheduled Codex task reviews and merges eligible updates after checks
pass. It sends GitHub the reviewed commit SHA so a concurrent push stops the merge.
GitHub's general auto-merge setting stays off. The verification workflow can publish
a status but cannot approve or merge. If the task is offline, updates wait for it.

---

## Publishing a source release

1. Run `python3 scripts/prepare_release.py 0.2.1` with the next stable version. It updates the Ferrence package in both Cargo manifests and lockfiles. Add user-facing notes and build instructions in `docs/releases/v0.2.1.md` using the same version.
2. Run `python3 scripts/prepare_release.py --check 0.2.1` and submit the changes by pull request. Verify relevant GPU behavior separately. Hosted builds compile the GPU tests without executing them.
3. After merge, wait for the dashboard and all six native builds on the exact `master` commit. Review the notes and the merged changes since the last release.
4. To approve publication, the repository owner runs **Actions → Publish Ferrence → Run workflow** on `master` with the version (without `v`) and the full 40-character commit SHA. The equivalent CLI command is `gh workflow run release.yml --ref master -f version=0.2.1 -f commit=FULL_SHA`.

The workflow checks the versions and successful push jobs, rejects a moved branch or existing tag, then creates a GitHub source release for that SHA. GitHub appends the changes since the previous stable release. Verify the release page and source download before notifying reporters. If publication fails, inspect the run, release and tag before retrying. Never move a published tag.

---

## License

By contributing to Ferrence, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
