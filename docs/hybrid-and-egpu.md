# Dual-Vendor Hybrid Mode & Thunderbolt 5 / Blackwell eGPU Guide

Ferrence's **Hybrid CUDA + HIP** backend pairs a **16 GB NVIDIA GPU** (RTX 4080, RTX 5070 Ti, RTX 5080 — over native PCIe, OCuLink, or Thunderbolt 5) with an **AMD unified-memory APU** (such as an AMD Strix Halo Ryzen AI Max+ with Radeon 8060S and 128 GB LPDDR5X).

This lets you run 35B Q8/BF16 and 177B Q4 Mixture-of-Experts models with **256K context** at **160–280 tok/s** — 3×–4× faster than the APU alone, while fitting models far larger than 16 GB VRAM.

---

## 1. How Dual-Vendor Hybrid Mode Works

Mixture-of-Experts (MoE) routing follows a steep power law: in every layer, a small subset of "hot" experts handles 60–76% of all token activations.

Ferrence exploits this across two vendors simultaneously:

1. **NVIDIA GPU (CUDA 0, 16 GB GDDR7/6X):**
   - Holds the entire **dense spine** (norms, QKV/GDN projections, attention, routers, shared experts, LM head), **256K Q8_0 KV cache**, **QSA sparse indexer**, **DFlash2 drafter**, and as many **hot MoE experts** as fit in remaining VRAM (auto-sized at startup — e.g. `102/256` hot experts on `UD-Q4_K_XL`, `64/256` on `Q8_0`).
   - Maps `token_embd.weight` (`~515–644 MiB`) in zero-copy pinned host RAM to reclaim extra hot expert slots.
2. **AMD APU (HIP 0, 128 GB unified LPDDR5X):**
   - Holds all remaining **cold MoE experts** (`154/256` on `UD-Q4_K_XL`, `192/256` on `Q8_0`) plus the out-of-process `ferrence-vision` encoder (0 MiB NVIDIA VRAM).
3. **Zero-Copy Shared Ring Buffer + Parallel Execution:**
   - Each layer registers the exact same 4 KB-aligned host pages with both `cudaHostRegister(Mapped)` and `hipHostRegister`.
   - As soon as the router picks top-k experts, CUDA immediately launches **hot experts + shared expert** while signaling HIP over the zero-copy ring to execute **cold experts in parallel** on Strix Halo, then merges results with a coalesced DMA burst.
4. **Idle-Time Adaptive Expert Rebalancing:**
   - Between requests, Ferrence checks live per-layer routing histograms and swaps newly hot cold-experts onto the NVIDIA GPU in ~350–560 ms, persisting the tuned profile to `<expert_profile>.live.txt`.

---

## 2. Linux Thunderbolt 5 + Blackwell (RTX 50-Series) eGPU Setup

Running an **RTX 5070 Ti / 5080 (Blackwell)** over **Thunderbolt 5 (Intel Barlow Ridge)** on an **AMD Strix Halo** Linux host has **three notorious pitfalls** that cause instant hardware resets (`AMD Data Fabric Sync Flood [0x08000800]`) or 35% performance loss if left at defaults.

Here is the exact battle-tested configuration that makes it 100% stable at full **Gen4 ×4 (`5.8–6.15 GB/s`)**:

### Pitfall 1: Blackwell requires `nvidia-open` (not the closed proprietary kernel module)
Ada GPUs (RTX 4080) allowed disabling GSP via the proprietary module (`NVreg_EnableGpuFirmware=0`). **Blackwell strictly requires `nvidia-open`** (`Dual MIT/GPL` license), where GSP firmware is mandatory.

On Fedora (RPM Fusion `akmod-nvidia`):
```bash
# /etc/rpm/macros.nvidia-kmod
%_with_kmod_nvidia_open 1
```
Rebuild and verify `license: Dual MIT/GPL` with `modinfo nvidia`.

### Pitfall 2: Gen5/Gen1 PCIe link retraining over TB5 triggers AMD Data Fabric Sync Floods
By default, `nvidia-open` GSP tries to dynamically drop the PCIe link to **Gen1 (`2.5 GT/s`)** at idle (`P8`) and retrain up toward **Gen5 (`32 GT/s`)** under CUDA load. Across an Intel Barlow Ridge TB5 tunnel on AMD Strix Halo, this causes the GPU to fall off the bus (`CUDA error 46` / `Xid 79`) and triggers an immediate AMD Data Fabric Sync Flood reset (`0x08000800`).

**Fix — `/etc/modprobe.d/nvidia-tb5.conf`:**
```text
blacklist nvidia
blacklist nvidia_uvm
install nvidia_drm /bin/false
install nvidia_modeset /bin/false
options nvidia NVreg_DynamicPowerManagement=0x00 NVreg_EnableResizableBar=0 NVreg_EnableS0ixPowerManagement=0 NVreg_PreserveVideoMemoryAllocations=0 NVreg_EnablePCIERelaxedOrderingMode=0 NVreg_EnablePCIeErrorRecovery=0 NVreg_RegistryDwords="RMPcieLinkSpeed=0x95;RmBootGspRmWithBoostClocks=0x1;RmOverrideSupportChipsetAspm=0x0"
```

What each key does:
- **`RMPcieLinkSpeed=0x95`**: Bitmask enabling Gen2/Gen3/Gen4 (`0x1 | 0x4 | 0x10`) and **explicitly disabling Gen5 (`0x80`)** so Blackwell never attempts Gen5 training over a Gen4 TB5 tunnel.
- **`RmBootGspRmWithBoostClocks=0x1`**: Boots GSP with full clocks instead of dropping straight to Gen1/P8.
- **`RmOverrideSupportChipsetAspm=0x0`** + **`NVreg_DynamicPowerManagement=0x00`**: Disables ASPM and Runtime D3 power transitions over TB5.
- **`NVreg_EnableResizableBar=0`**: Prevents oversized BAR windows from overflowing the 256 MB TB5 MMIO aperture.
- **`install nvidia_drm /bin/false`** & **`nvidia_modeset`**: Keeps the eGPU headless for pure CUDA compute so the AMD APU owns display output cleanly.

**Recommended kernel boot parameters (GRUB):**
```text
ttm.pages_limit=29884416 ttm.page_pool_size=29884416 iommu=pt rd.driver.blacklist=nouveau modprobe.blacklist=nouveau pci=noaer pcie_port_pm=off pcie_aspm.policy=performance thunderbolt.clx=0 thunderbolt.host_reset=0
```
*(Adjust `ttm.pages_limit` for your RAM size: `29884416` 4 KB pages ≈ 114 GiB on a 128 GB Strix Halo system.)*

### Pitfall 3: Locking memory & graphics clock floors (+35–51% speedup & zero bus drops!)
In hybrid mode, the NVIDIA GPU has sub-millisecond pauses (~150 µs/layer) while waiting for Strix Halo's cold MoE pass. Without clock locking:
1. Dropping memory clocks (`P8`) can cause the GPU to fall off the TB5 bus.
2. Blackwell's boost governor drops graphics clocks toward **`195 MHz`** between bursts, costing **35–50% of decode throughput**.

Lock both persistence mode, max memory clock, and a high graphics clock floor in your launch script **before** starting `ferrence-hybrid`:

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. Authorize Thunderbolt 5 dock if not yet authorized
for d in /sys/bus/thunderbolt/devices/*; do
  if [ -f "$d/authorized" ] && [ "$(cat "$d/authorized" 2>/dev/null)" = "0" ]; then
    echo 1 > "$d/authorized"
    sleep 2
  fi
done

# 2. Load headless CUDA driver
modprobe nvidia || true
modprobe nvidia_uvm || true
nvidia-modprobe -u -c=0 || true
systemctl start nvidia-persistenced || true

# 3. Lock memory clock (prevents P8/Gen1 bus drops) + graphics floor (prevents 195 MHz boost collapse)
nvidia-smi -pm 1 || true
MAX_MEM=$(nvidia-smi --query-supported-clocks=mem --format=csv,noheader,nounits | sort -rn | head -n 1)
nvidia-smi -lmc "${MAX_MEM},${MAX_MEM}" || true
MAX_GR=$(nvidia-smi --query-gpu=clocks.max.gr --format=csv,noheader,nounits | head -n 1 | xargs)
nvidia-smi -lgc "$((MAX_GR - 200)),${MAX_GR}" || true
```

On an RTX 5070 Ti this holds **Gen4 ×4**, `2905–3105 MHz` core / `13801 MHz` GDDR7 at ~30–33°C and ~45 W idle — and jumps hybrid decode from **116 → 160–202 tok/s mean**!

> **Tip — Native PCIe / OCuLink:** If your Strix Halo mini-PC has an internal PCIe 4.0 ×4 slot (like the Minisforum MS-S1 Max) and your eGPU dock has an OCuLink port, using a low-profile **PCIe 4.0 ×4 → OCuLink (SFF-8612)** adapter with a ≤50 cm cable eliminates the TB5 bridge completely — cutting ~1.2–2.0 ms/round of hop latency (+12–20% faster decode) and removing TB5 driver quirks altogether. (Note: OCuLink is not hot-pluggable.)
