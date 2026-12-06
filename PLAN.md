# Ferrence — Execution & Hill-Climb Roadmap

- **V1 (Correctness & Baseline Bring-Up):**
  - Clean Rust + CUDA 13.4 crate (`sm_89` + `sm_120`), zero-copy GGUF loader, native BPE tokenizer, all `qwen4exp` kernels, asymmetric `23 / 17` pipeline split.
  - **Hard Parity Gate:** Logit cosine similarity `>= 0.999` and exact greedy top-1 agreement across 32+ tokens vs `.168`'s `llama.cpp` reference.
  - Baseline benchmark (`reps=6`, interleaved vs `llama.cpp` `134.7 tok/s` AR).
- **V2 (CUDA Graphs):** Single unbroken `cudaStreamBeginCapture` graph per GPU for `M=1` decode (zero host kernel-launch overhead).
- **V3 (Hardware L2 Persistence):** Pin all 30 GDN recurrent states (`36 MiB` on GPU 0 <= `40 MiB` cap; `24 MiB` on GPU 1 <= `44 MiB` cap) via `cudaStreamAttributeAccessPolicyWindow`.
- **V4 (Kernel Fusion & Bandwidth Saturation):** Fuse HC pre/post, QKV+conv+GDN, MoE top-8 gate+up+SwiGLU, and tune `Q6_K` LM head (`output.weight`) to approach `>88%` of `227.6 tok/s` AR roofline (`>200 tok/s` plain AR!).
- **V5 (Native DFlash2 Speculative Decoding + Pruned 32K Shortlist):** Load `dflash2-Qwen4-35B-A3B-Q8_0.gguf` directly on GPU 1, build pruned 32K shortlist LM head, add deterministic JSON/code n-gram drafter, on-GPU rejection sampling, and `M=8` batched target verify (`400–600+ tok/s`).
- **V6 (Instant Boot + Blackwell PDL + Asymmetric TP=2):** Pre-packed flat GPU-layout binary cache (`O_DIRECT` parallel load <1.5s), `sm_120a` PDL on GPU 0, and evaluate asymmetric `57/43` `TP=2` for `B=8` verify (`700–1,000 tok/s`).
