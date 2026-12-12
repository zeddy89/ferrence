#!/usr/bin/env bash
# Compile, link, and exercise GPU-independent tests on a Linux build host.
# With no arguments, check all AMD configurations. Run one target per CI job.
set -euo pipefail
cd "$(dirname "$0")/.."

check_backend() (
    name=$1
    case "$name" in
        hip|hip-hybrid|hybrid|cuda) manifest=Cargo.toml; feature=$name ;;
        tp2-hip|tp2-cuda) manifest=tp2/Cargo.toml; feature=${name#tp2-} ;;
        *) echo "Unknown backend: $name" >&2; exit 2 ;;
    esac
    target=${CARGO_TARGET_DIR:-"$PWD/target/native-$name"}
    args=(--locked --release --manifest-path "$manifest" --target-dir "$target"
          --no-default-features --features "$feature")
    echo "Checking $manifest with $feature"
    # cargo check cannot catch references to kernels missing from a native archive.
    cargo build "${args[@]}"
    cargo test "${args[@]}" --no-run
    bin="$target/release/ferrence"
    libraries=$(readelf -d "$bin" | grep NEEDED)
    echo "$libraries"
    check_library() {
        if grep -Eq "$1" <<<"$libraries"; then actual=yes; else actual=no; fi
        if [[ "$actual" != "$2" ]]; then
            echo "$name: expected $1=$2, found $actual" >&2
            exit 1
        fi
    }
    case "$feature" in
        hip|hip-hybrid)
            check_library libamdhip64 yes
            check_library 'lib(cudart|cublas|cuda\.)' no
            if [[ "$manifest" == Cargo.toml ]]; then
                check_library 'lib(hipblas|rocblas)' no
            fi ;;
        hybrid) check_library libcudart yes; check_library libamdhip64 yes ;;
        cuda) check_library libcudart yes; check_library libamdhip64 no ;;
    esac
    if [[ "$name" == tp2-hip ]]; then
        if message=$(FERRENCE_DFLASH_TREE=1 "$bin" --tp 2 --probe 2>&1); then
            echo "HIP unexpectedly accepted --tp 2" >&2
            exit 1
        fi
        grep -F "HIP backend supports --tp 1" <<<"$message"
        # Type-check the dispatcher independently of CUDA. No HIP collective
        # library exists yet, so only link the actual HIP configuration above.
        # Pass cfg to the final crate to reuse dependencies between checks.
        check_tp() {
            echo "Checking portable TP dispatch with $*"
            cargo rustc --profile check --locked --manifest-path "$manifest" \
                --target-dir "$target" --no-default-features --features hip --tests \
                -- --cfg ferrence_tp "$@"
        }
        check_tp
        check_tp --cfg ferrence_tp_tree
        check_tp --cfg ferrence_tp_replay
        check_tp --cfg ferrence_tp_tree --cfg ferrence_tp_replay
    fi
    if [[ "$manifest" == Cargo.toml ]]; then
        # These suites allocate device buffers or execute kernels. They still
        # have to compile and link above, even on a runner with no GPU.
        cargo test "${args[@]}" -- --skip engine::hip_moe_tests --skip engine::qsa_tests \
            --skip engine::strix::tests --skip hybrid::tests
        if [[ "$feature" == *hybrid ]]; then
            # The allocator test is the one hybrid test with no device buffers.
            cargo test "${args[@]}" -- --exact hybrid::tests::test_variable_layer_nhot_equalizes_and_respects_budget
        fi
        if [[ "$feature" == cuda ]]; then
            # Build on GPU-free CI. Run on a CUDA host to check reduction order.
            "${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 --use_fast_math -Icuda \
                -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 \
                -gencode arch=compute_120,code=sm_120 scripts/test_cuda_prefill_order.cu \
                -lcublas -o "$target/release/test-cuda-prefill-order"
        fi
        if [[ "$feature" == hip-hybrid ]]; then
            # Both hybrid builds use the same HIP cold worker.
            hipcc=${HIPCC:-/opt/rocm/bin/hipcc}
            if [[ -z "${HIPCC:-}" && ! -x "$hipcc" ]]; then hipcc=hipcc; fi
            IFS=, read -ra cold_archs <<< "${HIP_COLD_ARCH:-gfx1151}"
            arch_args=()
            for arch in "${cold_archs[@]}"; do
                arch=${arch//[[:space:]]/}
                if [[ -n "$arch" ]]; then arch_args+=("--offload-arch=$arch"); fi
            done
            "$hipcc" -O3 -std=c++17 -ffast-math -Wno-unused-value -I. "${arch_args[@]}" \
                scripts/test_hip_cold_order.hip -o "$target/release/test-hip-cold-order"
        fi
    else
        # The two-GPU integration tests are #[ignore] by default. Compile
        # the portable kernel parity test on both SDKs even on CPU-only CI.
        cargo test "${args[@]}"
        smoke=(-O3 -std=c++17 -Itp2/cuda tp2/scripts/test_dflash_portable.cpp
               -o "$target/release/test-dflash-$feature")
        if [[ "$feature" == hip ]]; then
            hipcc="${HIPCC:-}"
            if [[ -z "$hipcc" ]]; then
                hipcc=/opt/rocm/bin/hipcc
                if [[ ! -x "$hipcc" ]]; then hipcc=hipcc; fi
            fi
            "$hipcc" -ffast-math "--offload-arch=${HIP_ARCH:-gfx1151}" -Itp2/hip "${smoke[@]}" tp2/hip/{dflash_ops,probe}.hip
        else
            "${NVCC:-/usr/local/cuda/bin/nvcc}" --use_fast_math \
                -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120a,code=sm_120a \
                "${smoke[@]}" tp2/cuda/{dflash_ops,probe}.cu
        fi
    fi
)

if (( $# == 0 )); then set -- hip hip-hybrid hybrid tp2-hip; fi
for backend in "$@"; do check_backend "$backend"; done
