# Hybrid Mode (CUDA+HIP & Dual-HIP) & eGPU Guide

Ferrence provides two parallel hybrid backends that split MoE weights across a fast discrete GPU and a large-memory secondary AMD GPU or Strix Halo APU:

- **Dual-Vendor Hybrid (`--features hybrid`):** NVIDIA RTX (PCIe, OCuLink, or TB5) + AMD GPU or Strix Halo APU.
- **Dual-HIP Hybrid (`--features hip-hybrid`):** Discrete AMD GPU (RX 7900 XT/XTX `gfx1100`, R9700 / RX 9070 XT `gfx1201`) + Strix Halo APU (`gfx1151`), linking only `libamdhip64` (zero `hipblas`/Tensile).

See [Benchmarks & Regimes](benchmarks.md) for measured speeds on each configuration.

---

## 1. How Parallel Hybrid Execution Works

MoE routing follows a steep power law: a small subset of hot experts per layer handles most token activations.

1. **Hot GPU (Discrete NVIDIA or AMD):** Holds the dense spine, 256K Q8_0 KV cache, QSA sparse indexer, DFlash2 drafter, and as many hot experts as fit in remaining VRAM (auto-sized at startup). When overflowing, `token_embd.weight` is mapped in zero-copy host RAM to reclaim extra expert slots.
2. **Cold GPU (Strix Halo APU or secondary AMD GPU):** Holds all remaining cold experts plus the optional `ferrence-vision` encoder (0 MiB hot-GPU VRAM).
3. **Automatic 100%-Fit GPU-Graph Fast Path:** If all experts fit inside the hot GPU's VRAM (e.g. `UD-Q4_K_XL` `22.5 GiB` GPU weights on a 32 GB R9700), Ferrence keeps `token_embd` in VRAM, bypasses the cross-GPU ring buffer entirely, and captures full static GPU Graphs (`M=1` and `M=2..8`) — **zero cold GPU calls**.
4. **Parallel Overflow & Idle Rebalancing:** When cold experts exist (e.g. `Q8_0` `34.5 GiB` GPU weights on a 32 GB R9700, or `UD-Q4_K_XL` on a 16–20 GB GPU), both GPUs share a 4 KiB-aligned zero-copy host ring buffer (`posix_memalign` + per-device `hipHostRegister` / `cudaHostRegister`) so hot and cold experts run concurrently every layer. Between requests, Ferrence swaps hot/cold experts based on live EMA routing histograms and saves `<expert_profile>.live.txt`.

---

## 2. Dual-HIP Setup (RX 7900 XT / R9700 + Strix Halo)

```bash
# Default multi-arch build (compiles gfx1100 + gfx1201 + gfx1151 hot, gfx1151 cold)
CARGO_TARGET_DIR=target-hip-hybrid cargo build --release \
  --no-default-features --features hip-hybrid

# Faster single-arch build for RX 7900 XT + Strix Halo:
HIP_HOT_ARCH="gfx1100" HIP_COLD_ARCH="gfx1151" \
  CARGO_TARGET_DIR=target-hip-hybrid cargo build --release \
  --no-default-features --features hip-hybrid

./target-hip-hybrid/release/ferrence --probe
```

- **Auto GPU selection:** Ferrence automatically assigns the discrete AMD GPU as Hot and the Strix Halo APU as Cold. Override with `FERRENCE_HOT_GPU=<idx>` and `FERRENCE_COLD_GPU=<idx>`.
- **Force high DPM clocks on the discrete AMD eGPU** (prevents `mclk` drops between requests):
  ```bash
  for card in /sys/class/drm/card*/device; do
    dev_id=$(cat "$card/device" 2>/dev/null || true)
    if [ -n "$dev_id" ] && [ "$dev_id" != "0x1586" ] && [ -w "$card/power_dpm_force_performance_level" ]; then
      echo high > "$card/power_dpm_force_performance_level"
    fi
  done
  ```
- **TB5 port quirks on Strix Halo:** Authorize the dock (`echo 1 > /sys/bus/thunderbolt/devices/<port>/authorized`) before starting Ferrence. On Minisforum MS-S1 Max boards, if one rear TB5 port logs `amdgpu: MES(1) SET_HW_RSRC -110` / `DMUB auto-load failed`, switch the dock to the other rear TB5 port (`0-1` vs `0-3`).
- **RDNA 4 (`gfx1201`) built-in workarounds:** Ferrence automatically adds `+1` bounds-checked CTA when a launch grid lands on `gfx1201`'s 65,536-thread CP/SPI dispatch cliff (`3.6×–8.2×` faster dense launches, zero overhead on `gfx1100`/`gfx1151`) and packs `Q` as `half2` in FlashDecoding to prevent scratch VGPR spills.

---

## 3. Optional libhrx Drop-In Runtime

Because Ferrence's HIP builds link only `libamdhip64.so.7` (zero `hipblas`/Tensile), you can drop in **`libhrx`** from [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system) via `LD_LIBRARY_PATH` with **no recompilation of Ferrence**. Both `gfx1100` (RX 7900 XT/XTX) and `gfx1201` (R9700) are first-class supported targets.

For **Dual-HIP overflow across two AMD GPUs**, apply [`patches/libhrx-dual-hip.patch`](../patches/libhrx-dual-hip.patch) (scopes `hipHostRegister` per HIP context so both GPUs can map the shared ring buffer, raises SDMA staging `64 KiB → 2 MiB`, and enables direct pinned sync `hipMemcpy`):

```bash
git clone --depth 1 https://github.com/ROCm/hrx-system.git /opt/hrx-system
cd /opt/hrx-system
git apply /path/to/ferrence/patches/libhrx-dual-hip.patch

cmake -G Ninja -B build/cmake -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-Wno-error=array-bounds -Wno-error=stringop-overflow" \
  -DCMAKE_CXX_FLAGS="-Wno-error=array-bounds -Wno-error=stringop-overflow" \
  -DLIBHRX_BUILD=ON -DLIBHRX_BUILD_HIP_BINDING=ON -DBUILD_SHARED_LIBS=OFF \
  -DIREE_HAL_DRIVER_AMD_XDNA=OFF -DIREE_HAL_DRIVER_WEBGPU=OFF \
  -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/cmake --target hrx hrx-info libhrx_src_binding_hip_amdhip64 -j "$(nproc)"

mkdir -p /opt/hrx-install/lib
cp -a build/cmake/libhrx/src/binding/hip/libamdhip64.so* /opt/hrx-install/lib/
cp -a build/cmake/libhrx/src/libhrx/libhrx.so* /opt/hrx-install/lib/

# Run Ferrence on libhrx (no rebuild needed!)
LD_LIBRARY_PATH=/opt/hrx-install/lib:/opt/rocm/lib ./target-hip-hybrid/release/ferrence ...
```

---

## 4. Linux Thunderbolt 5 + Blackwell (RTX 50-Series) eGPU Stability

Running an **RTX 5070 Ti / 5080** over **Thunderbolt 5** on an AMD Strix Halo host has three common pitfalls (`AMD Data Fabric Sync Flood [0x08000800]` resets or 35% clock-collapse loss):

1. **Use `nvidia-open`:** Blackwell requires the open kernel module (`%_with_kmod_nvidia_open 1` in `/etc/rpm/macros.nvidia-kmod` on Fedora; verify `license: Dual MIT/GPL` via `modinfo nvidia`).
2. **Disable Gen5 link retraining, ASPM, and ReBAR over TB5** (`/etc/modprobe.d/nvidia-tb5.conf`):
   ```text
   blacklist nvidia
   blacklist nvidia_uvm
   install nvidia_drm /bin/false
   install nvidia_modeset /bin/false
   options nvidia NVreg_DynamicPowerManagement=0x00 NVreg_EnableResizableBar=0 NVreg_EnableS0ixPowerManagement=0 NVreg_PreserveVideoMemoryAllocations=0 NVreg_EnablePCIERelaxedOrderingMode=0 NVreg_EnablePCIeErrorRecovery=0 NVreg_RegistryDwords="RMPcieLinkSpeed=0x95;RmBootGspRmWithBoostClocks=0x1;RmOverrideSupportChipsetAspm=0x0"
   ```
   Recommended GRUB boot args (adjust `ttm.pages_limit` for RAM size; `29884416` ≈ 114 GiB on 128 GB systems):
   ```text
   ttm.pages_limit=29884416 ttm.page_pool_size=29884416 iommu=pt rd.driver.blacklist=nouveau modprobe.blacklist=nouveau pci=noaer pcie_port_pm=off pcie_aspm.policy=performance thunderbolt.clx=0 thunderbolt.host_reset=0
   ```
3. **Lock memory + graphics clock floors before starting Ferrence** (prevents P8 bus drops and 195 MHz boost collapse between bursts):
   ```bash
   nvidia-smi -pm 1
   MAX_MEM=$(nvidia-smi --query-supported-clocks=mem --format=csv,noheader,nounits | sort -rn | head -n 1)
   nvidia-smi -lmc "${MAX_MEM},${MAX_MEM}"
   MAX_GR=$(nvidia-smi --query-gpu=clocks.max.gr --format=csv,noheader,nounits | head -n 1 | xargs)
   nvidia-smi -lgc "$((MAX_GR - 200)),${MAX_GR}"
   ```

> **Tip — Native PCIe / OCuLink:** If your Strix Halo box has an internal PCIe 4.0 ×4 slot (e.g. Minisforum MS-S1 Max), a low-profile PCIe 4.0 ×4 → OCuLink (SFF-8612) card bypasses the TB5 bridge entirely (+12–20% faster hybrid decode, zero TB5 quirks; not hot-pluggable).
