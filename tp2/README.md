# Ferrence for two NVIDIA GPUs

This crate runs Qwen4-35B-A3B NVFP4 with tensor parallelism across two CUDA devices. It includes the Basalt v2 loader, DFlash2 speculative decoding, a prefix cache and an OpenAI-compatible server. The [root crate](../README.md) has separate build instructions for GGUF, HIP, hybrid and vision workloads.

The [latest TP2 comparison](benchmarks/verification.md) covers 168 requests, matched Basalt inputs and numerical checks against BF16. On an RTX 5080 and RTX 4080, the original 90-request suite improved from 441 to 490 tok/s. Cold prefill at 33K rose from 6,149 to 9,542 tok/s. See [the tested settings](benchmarks/verification.md#reproduction) before enabling tree verification or lossy Q8 transfers. Generated text can change.

The [initial single-user benchmarks](benchmarks/README.md) cover overlapping transfers during prefill and reusing unchanged KV rows when a conversation continues. The [DFlash2 benchmarks](benchmarks/dflash.md) compare the next round of changes to how the server proposes and verifies tokens.

The [nine-drafter comparison](benchmarks/drafters.md) measures coding, chat, long prompts and slow requests. It includes [instructions for converting compatible BF16 weights](benchmarks/drafters.md#compatibility-and-reproduction) to Q8_0. The TP2 selector supports eight positions, 16 candidates and rank 256. Check the checkpoint metadata before converting.

## Build

Run these commands from the repository root on Linux. The tested system used CUDA 13.4, Cargo 1.100.1, an RTX 5080 and an RTX 4080. The default build targets `sm_89` and `sm_120a`. Use a CUDA toolkit that supports both targets. The build looks for nvcc and CUDA libraries under `/usr/local/cuda`.

```bash
cd tp2
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo build --release --locked
cargo test --release --locked
```

### HIP and backend boundaries

Use the [root HIP builds](../docs/getting-started.md#2-build-ferrence) for supported AMD and mixed-vendor service deployments. The pipeline in this crate also compiles with HIP for GGUF testing. It needs hipBLAS and an offload target compatible with the installed AMD GPU.

```bash
HIP_ARCH=gfx1151 cargo build --release --locked --no-default-features --features hip
./target/release/ferrence --probe
```

In this crate HIP selects the linear `--tp 1` GGUF pipeline. It rejects NVFP4 execution, `--tp 2`, `--tp-bf16` and the multi-slot self-test before allocating weights. HIP retains ordinary interleaved Q8_0 blocks. Both backends share the DFlash2 candidate, probability and feature-copy layouts in [common](common/). The tree verifier, fused recovery and compressed prefill transfers currently require CUDA.

The [build script](build.rs) selects native capabilities for the [runtime dispatcher](src/runtime.rs) and [bindings](src/ffi.rs). These are internal compile settings. Only enable a capability when its implementation is linked.

| Capability | What a backend must provide |
|---|---|
| `ferrence_tp` | Linear TP support, including the collective transport, rank-local projection, recurrent state, attention, cache and slot operations in `src/ffi.rs`. The current TP loader also requires the NVFP4 format. |
| `ferrence_tp_tree` | Conditional scores, independent branch state, position-aware attention and compaction. Without it the drafter uses the existing linear verifier. |
| `ferrence_tp_replay` | Batched recurrent recovery. The per-layer recovery loop works independently of tree support. |
| `ferrence_cuda` | CUDA weight layouts and NVFP4 execution. Keep the ordinary interleaved Q8_0 layout for HIP. |

The [native checks](../scripts/check_backends.sh) link servers and tests with real SDKs and inspect their dynamic dependencies. The HIP job also type-checks the TP dispatcher with the tree verifier and batched recovery disabled, enabled individually and enabled together. These four checks do not link or execute a future HIP transport. To exercise the shared kernels on a GPU without model weights, follow the compiler examples in [test_dflash_portable.cpp](scripts/test_dflash_portable.cpp).

## Serve

Supply a Basalt v2 model and its matching Q8_0 DFlash2 draft. The weights are separate downloads. Adjust both paths and reserve enough system memory for the context and prefix cache. This example uses the benchmark settings and binds to loopback.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
./target/release/ferrence \
  --model /models/basalt/Qwen4-35B-A3B-NVFP4.basalt \
  --dflash /models/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --draft-vocab 98304 --tp 2 --tp-bf16 --kv-quant q8 \
  --max-slots 8 --max-ctx 1048576 --max-batch 512 \
  --verify-m auto --adapt-gamma 1.15 --prefix-cache-mb 24576 \
  --served-model-name Qwen4-35B-A3B-NVFP4 --serve 127.0.0.1:8080
```

From a second terminal, check that `/health` returns `"tp":2` and `"dflash2":true`, then send a short request.

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","prompt":"def fibonacci(n):","temperature":0,"max_tokens":64}'
```

## Diagnostics

The DFlash2 badge shows **committed tokens per verification round** across requests since startup. The eight is the maximum block size. The counter includes the target's correction or bonus token and can include a stop token. The DFlash2 panel breaks down the same measure for copied and neural proposals. Compare these values with decode tokens per second because wider blocks take longer to verify.

Set these variables before starting the CUDA TP2 server. Tree verification, Q8 prefill exchange and an unequal vocabulary split are opt-in. Validate both quality and speed on your workloads. Changing the verification order or precision can change the generated text even at temperature zero.

| Setting | Effect |
|---|---|
| `FERRENCE_DFLASH_TREE=1` | Let the server verify alternative continuations within eight rows when `--verify-m auto`, CUDA graphs, NVFP4 weights, Q8 KV and a supported Q8 DFlash2 selector are active. Unsupported configurations keep linear verification. |
| `FERRENCE_TP_HEAD_PERCENT=60` | Give rank 0 approximately 60% of the output vocabulary projection. The equal split is the default. Values 50–75 move whole 8,192-row strides to rank 0. This leaves the expert split unchanged. |
| `FERRENCE_PF_AR_Q8=1` | Compress large, host-staged prefill exchanges to signed bytes with one FP32 scale per 32 values. This is lossy and applies from 256 tokens at width 2,048. The default uses BF16. |
| `FERRENCE_PF_STRIPES=4` | Divide the host-staged prefill exchange into 2, 4, 8 or 16 stripes. Defaults to 4. |
| `FERRENCE_NO_PF_PIPELINE=1` | Use the original BF16 exchange for large host-staged prefill reductions. Direct GPU peer transfers and small messages already use the original path. |
| `FERRENCE_NO_ROLLBACK_GRAPHS=1` | Run DFlash2 rollback operations individually while leaving other CUDA graphs enabled. |
| `FERRENCE_COPY_MIN_MATCH=32` | Require this many matching tokens before reusing a continuation. The TP2 NVFP4 default is 32. Values 4–64 override the minimum, and 0 disables copy drafting. |
| `FERRENCE_KV_VRAM_CTX=4096` | Exercise host KV spill at a small context. The default VRAM limit is 262,144 rows. |

For paired HTTP checks and standalone CUDA tests, follow the [reproduction instructions](benchmarks/README.md#reproduction).
