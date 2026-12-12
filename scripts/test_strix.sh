#!/usr/bin/env bash
# Run with a single idle gfx1151 device visible. No model files are required.
set -euo pipefail
cd "$(dirname "$0")/.."
export HIP_ARCH=gfx1151
hipcc=${HIPCC:-hipcc}
if [[ -z ${HIPCC:-} && -x /opt/rocm/bin/hipcc ]]; then
    hipcc=/opt/rocm/bin/hipcc
fi
args=(--locked --release --no-default-features --features hip)
python3 -B scripts/test_strix_bench.py

# Ask Cargo for this build's archive. A target directory may also contain
# old HIP, multi-architecture and hybrid builds with the same library name.
libdir=$(
    cargo build "${args[@]}" --message-format=json-render-diagnostics |
        python3 -c '
import json, sys
from pathlib import Path
libs = {Path(m["out_dir"]) for m in map(json.loads, sys.stdin)
        if m["reason"] == "build-script-executed"
        and (Path(m["out_dir"]) / "libferrence_hip.a").is_file()}
if len(libs) != 1:
    sys.exit(f"Expected one native HIP archive, found {len(libs)}")
print(libs.pop())'
)
cargo test "${args[@]}" -- --test-threads=1
flags=(--offload-arch=gfx1151 -std=c++17 -O3 -I. -Icuda -Ihip)
for name in top16 qsa prefill attn; do
    case "$name" in
        top16|qsa) extra=(-L"$libdir" -lferrence_hip) ;;
        # Compile the reference and candidate implementations together.
        prefill|attn) extra=(-ffast-math -DFC_STRIX_HALO=1) ;;
    esac
    exe="$libdir/test_strix_$name"
    "$hipcc" "${flags[@]}" "scripts/test_strix_$name.hip" "${extra[@]}" -o "$exe"
    "$exe"
done
