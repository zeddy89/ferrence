# Ferrence HIP — Theoretical Ceilings on AMD Strix Halo (`192.168.1.242`)

Target model: **SC117/Qwen4-35B-A3B-abliterated-UD-GGUF (`UD-Q4_K_XL`, 33.75 GiB)** + **DFlash2 (`dflash2-Qwen4-35B-A3B-Q8_0.gguf`, 412 MiB & Q4_K test)**.

## 1. Measured Hardware Ceilings (`gfx1151`, Radeon 8060S, ROCm/HIP 7.2, Clang 22)
- **Compute:** 20 WGPs (40 RDNA 3.5 CUs), native **Wave32 (`warpSize = 32`)**, 2900 MHz boost, `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`) native 4-way int8/uint8 dot product.
- **Unified Memory:** 123 GiB LPDDR5X-8000 (`114.0 GiB` GPU GTT), **32 MiB MALL (L3)**, **2 MiB L2**.
- **Measured 512 MiB uncached `float4` read BW (`hipMalloc`):** **`243.36 GB/s`** nontemporal / **`242.15 GB/s`** cached (**95.1%** of 256 GB/s spec!).
- **Measured 512 MiB zero-copy `hipHostRegister(mmap)` read BW:** **`240.74 GB/s`** nontemporal / **`239.35 GB/s`** cached.
- **Measured 20 MiB MALL-resident read BW:** **`890.19 GB/s`** (`3.66×` DRAM).
- **Measured uncached `Q8_0` Wave32 `v_dot4_i32_iu8` GEMV (535 MiB ring):** **`232.91 GB/s`** (`95.7%` of raw `float4` DRAM!).
- **Measured 500-kernel dispatch:** Eager `0.999 ms` (`2.00 µs/kern`) | Static HIP Graph `0.865 ms` (`1.73 µs/kern`).

## 2. Roofline Ceilings (`233 GB/s` GEMV effective BW, single GPU — zero PCIe hop!)
| Mode | Active Weight Bytes / Round | Roofline Round Time | Ceiling tok/s | Reference on `.242` |
|---|---:|---:|---:|---|
| **Plain AR (`M=1`)** | `3.016 GB` | `12.94 ms` | **`77.3 tok/s`** | `llama.cpp` ROCm `45.5` / Vulkan `49.0` / `gufo` AR `58.9` |
| **DFlash2 `M=8` (98K `Q8_0` draft)** | `5.82 + 0.40 = 6.22 GB` | `26.7 ms` | **`144–166 tok/s`** (`a=3.85–4.42`) | `gufo` MTP `86.3` (think on) / `92.6` (think off, `104.4` code) |
| **DFlash2 `M=12` (wider / chained)** | `7.07 + 0.40 = 7.47 GB` | `32.1 ms` | **`162–187 tok/s`** (`a=5.2–6.0`) | `llama.cpp` Vulkan DFlash2 `58.5` |
| **DFlash2 `M=16` (wider / chained)** | `8.17 + 0.55 = 8.72 GB` | `37.4 ms` | **`160–195 tok/s`** (`a=6.0–7.3`) | — |
