use crate::ffi::{
    alloc_page_aligned_zeroed, fc_device_count, fc_device_info, FerrenceDeviceInfo,
    cuda_check, fc_event_create, fc_event_destroy, fc_memcpy_d2h, fc_memcpy_d2h_async,
    fc_memcpy_h2d, fc_memcpy_h2d_async, fc_set_device, fc_stream_sync, DevBuf, PinnedHostBuf,
};
use crate::gguf::GgufModel;
use crate::weights::GpuTensor;
use anyhow::Result;
use std::os::raw::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

extern "C" {
    fn free(ptr: *mut c_void);

    // CUDA hybrid helpers (cuda/qwen4_ops.cu, cuda/gemv.cu, cuda/prefill_blas_impl.cuh)
    pub fn fc_host_register_mapped(ptr: *mut c_void, bytes: usize) -> c_int;
    pub fn fc_host_get_device_pointer(out_dev: *mut *mut c_void, host_ptr: *mut c_void) -> c_int;
    pub fn fc_stream_query(stream: *mut c_void) -> c_int;
    pub fn fc_host_unregister(ptr: *mut c_void) -> c_int;
    pub fn fc_event_sync(ev: *mut c_void) -> c_int;
    pub fn fc_mem_info(dev: c_int, free_b: *mut usize, total_b: *mut usize) -> c_int;

    pub fn fc_moe_split_pack_tx(
        expert_ids: *const i32,
        expert_wts: *const f32,
        expert_map: *const i32,
        qx_cur: *const c_void,
        hot_ids: *mut i32,
        tx_dev: *mut c_void,
        tx_host: *mut c_void,
        expert_hist: *mut u32,
        m: c_int,
        top_k: c_int,
        nb_k: c_int,
        ev_tx: *mut c_void,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_moe_split_pack_tx_zc(
        expert_ids: *const i32,
        expert_wts: *const f32,
        expert_map: *const i32,
        qx_cur: *const c_void,
        hot_ids: *mut i32,
        tx_cuda_dev: *mut c_void,
        expert_hist: *mut u32,
        m: c_int,
        top_k: c_int,
        nb_k: c_int,
        tx_seq_dev: *mut u64,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_add_cold_and_hc_combine_norm_q8_1(
        block_out: *mut f32,
        cold_out: *const f32,
        res_hc: *mut f32,
        inject: *const f32,
        next_w_norm: *const f32,
        next_xn: *mut f32,
        next_qx: *mut c_void,
        m: c_int,
        n: c_int,
        hc: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_moe_prefill_hot_only(
        w_gate: *const c_void,
        gate_type: c_int,
        w_up: *const c_void,
        up_type: c_int,
        w_down: *const c_void,
        down_type: c_int,
        cur_x: *const f32,
        qx_in: *const c_void,
        hot_ids: *const i32,
        expert_wts: *const f32,
        block_out_tmp: *mut f32,
        m: c_int,
        top_k: c_int,
        n: c_int,
        inter: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_pf_add_cold_shexp_hc_combine_norm(
        block_out_tmp: *mut f32,
        cold_out: *const f32,
        shexp_out: *const f32,
        shexp_gate_w: *const f32,
        cur_x: *const f32,
        res_hc: *mut f32,
        inject: *const f32,
        next_w_norm: *const f32,
        next_xn: *mut f32,
        m: c_int,
        n: c_int,
        hc: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    // AMD ROCm/HIP cold expert worker (hip/cold_moe.hip)
    pub fn fhc_set_device(dev: c_int) -> c_int;
    pub fn fhc_get_device() -> c_int;
    #[cfg(feature = "hip")]
    pub fn fc_device_is_integrated(dev: c_int) -> c_int;
    #[cfg(feature = "hip")]
    pub fn fc_malloc_host_coherent(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn fhc_init(max_batch: c_int, embd: c_int, inter: c_int, top_k: c_int) -> c_int;
    pub fn fhc_alloc_upload(out_ptr: *mut *mut c_void, host_src: *const c_void, bytes: usize) -> c_int;
    pub fn fhc_free(ptr: *mut c_void) -> c_int;
    pub fn fhc_register_shared(host_ptr: *mut c_void, bytes: usize, out_hip_dev_ptr: *mut *mut c_void) -> c_int;
    pub fn fhc_unregister_shared(host_ptr: *mut c_void) -> c_int;
    pub fn fhc_moe_cold_run_async(
        w_gate: *const c_void,
        gate_type: c_int,
        w_up: *const c_void,
        up_type: c_int,
        w_down: *const c_void,
        down_type: c_int,
        qx_hip: *const c_void,
        cold_ids_hip: *const i32,
        cold_wts_hip: *const f32,
        out_hip: *mut f32,
        m: c_int,
        top_k: c_int,
        n_cold: c_int,
        n: c_int,
        inter: c_int,
        k: c_int,
    ) -> c_int;
    pub fn fhc_moe_cold_run_async_seq(
        w_gate: *const c_void,
        gate_type: c_int,
        w_up: *const c_void,
        up_type: c_int,
        w_down: *const c_void,
        down_type: c_int,
        qx_hip: *const c_void,
        cold_ids_hip: *const i32,
        cold_wts_hip: *const f32,
        out_hip: *mut f32,
        rx_seq_hip: *mut u64,
        m: c_int,
        top_k: c_int,
        n_cold: c_int,
        n: c_int,
        inter: c_int,
        k: c_int,
    ) -> c_int;
    pub fn fhc_sync() -> c_int;
    pub fn fhc_memcpy_d2h(host_dst: *mut c_void, hip_src: *const c_void, bytes: usize) -> c_int;
    pub fn fhc_memcpy_h2d(hip_dst: *mut c_void, host_src: *const c_void, bytes: usize) -> c_int;
    pub fn fhc_release_scratch() -> c_int;
}

#[inline]
pub fn hip_check(code: c_int, what: &str) {
    if code != 0 {
        panic!("HIP cold-MoE error in {what}: code={code}");
    }
}

#[inline]
pub fn align64(x: usize) -> usize {
    x.checked_next_multiple_of(64).expect("hybrid alignment overflow")
}

/// Auto-detect (hot_dev, cold_dev) for Hybrid mode and configure `fhc_set_device(cold_dev)`.
/// - In CUDA+HIP (`--features hybrid`): hot = CUDA dev 0, cold = HIP dev 0 (overridable via FERRENCE_HOT_GPU / FERRENCE_COLD_GPU).
/// - In Dual-HIP (`--features hip-hybrid`): hot = discrete AMD GPU (`integrated == 0`, e.g. R9700 / RX 7900 XT),
///   cold = integrated AMD APU (`integrated == 1`, e.g. Strix Halo Radeon 8060S).
pub fn select_hybrid_devices() -> Result<(c_int, c_int, String, String)> {
    let env_hot = std::env::var("FERRENCE_HOT_GPU").ok().and_then(|s| s.parse::<c_int>().ok());
    let env_cold = std::env::var("FERRENCE_COLD_GPU").ok().and_then(|s| s.parse::<c_int>().ok());

    #[cfg(feature = "hip")]
    {
        let ndev = unsafe { fc_device_count() };
        if ndev <= 0 {
            anyhow::bail!("Dual-HIP Hybrid requires AMD ROCm/HIP GPUs, found {ndev}");
        }
        let mut infos: Vec<(c_int, bool, usize, String)> = Vec::new();
        for d in 0..ndev {
            let mut di = unsafe { std::mem::zeroed::<FerrenceDeviceInfo>() };
            cuda_check(unsafe { fc_device_info(d, &mut di) }, "dual-hip device_info");
            let name = di.name_str();
            let is_igpu = unsafe { fc_device_is_integrated(d) } != 0
                || name.contains("8060S")
                || name.contains("8050S")
                || name.contains("8040S")
                || name.contains("Radeon(TM) Graphics")
                || (di.sm_major == 11 && di.sm_minor == 5)
                || di.total_mem_bytes > (64usize << 30);
            infos.push((d, is_igpu, di.total_mem_bytes, name));
        }

        let (hot_dev, cold_dev) = if let (Some(h), Some(c)) = (env_hot, env_cold) {
            (h, c)
        } else if ndev >= 2 {
            let h = env_hot.unwrap_or_else(|| {
                infos.iter()
                    .filter(|(_, igpu, _, _)| !*igpu)
                    .max_by_key(|(_, _, mem, _)| *mem)
                    .map(|(d, _, _, _)| *d)
                    .unwrap_or_else(|| {
                        infos.iter().min_by_key(|(_, _, mem, _)| *mem).map(|(d, _, _, _)| *d).unwrap_or(0)
                    })
            });
            let c = env_cold.unwrap_or_else(|| {
                infos.iter()
                    .filter(|(d, igpu, _, _)| *d != h && *igpu)
                    .max_by_key(|(_, _, mem, _)| *mem)
                    .map(|(d, _, _, _)| *d)
                    .or_else(|| {
                        infos.iter()
                            .filter(|(d, _, _, _)| *d != h)
                            .max_by_key(|(_, _, mem, _)| *mem)
                            .map(|(d, _, _, _)| *d)
                    })
                    .unwrap_or(0)
            });
            (h, c)
        } else if std::env::var("FERRENCE_ALLOW_SINGLE_HIP_HYBRID").map_or(false, |v| v == "1") {
            (0, 0)
        } else {
            anyhow::bail!(
                "Dual-HIP Hybrid (--features hip-hybrid) needs 2 AMD GPUs (e.g. discrete RX 7900 XT / R9700 + integrated Strix Halo 8060S), found only 1: {}. Use --features hip for single-GPU mode.",
                infos[0].3
            );
        };

        hip_check(unsafe { fhc_set_device(cold_dev) }, "fhc_set_device");
        cuda_check(unsafe { fc_set_device(hot_dev) }, "dual-hip set hot_dev");
        let hot_name = infos.iter().find(|(d, _, _, _)| *d == hot_dev).map(|x| x.3.clone()).unwrap_or_else(|| format!("HIP {hot_dev}"));
        let cold_name = infos.iter().find(|(d, _, _, _)| *d == cold_dev).map(|x| x.3.clone()).unwrap_or_else(|| format!("HIP {cold_dev}"));
        println!(
            "[Dual-HIP] Selected Hot GPU = HIP {hot_dev} ({hot_name}) | Cold GPU = HIP {cold_dev} ({cold_name})"
        );
        Ok((hot_dev, cold_dev, format!("{hot_name} (HIP {hot_dev})"), format!("{cold_name} (HIP {cold_dev})")))
    }

    #[cfg(not(feature = "hip"))]
    {
        let hot_dev = env_hot.unwrap_or(0);
        let cold_dev = env_cold.unwrap_or(0);
        hip_check(unsafe { fhc_set_device(cold_dev) }, "fhc_set_device");
        let mut di = unsafe { std::mem::zeroed::<FerrenceDeviceInfo>() };
        let hot_name = if unsafe { fc_device_info(hot_dev, &mut di) } == 0 {
            format!("{} (CUDA {hot_dev})", di.name_str())
        } else {
            format!("CUDA {hot_dev}")
        };
        Ok((hot_dev, cold_dev, hot_name, format!("Radeon 8060S (HIP {cold_dev})")))
    }
}

pub struct HipDevBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl HipDevBuf {
    pub fn upload(data: &[u8]) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if !data.is_empty() {
            hip_check(
                unsafe { fhc_alloc_upload(&mut ptr, data.as_ptr() as *const c_void, data.len()) },
                "fhc_alloc_upload",
            );
        }
        Self { ptr, bytes: data.len() }
    }
}

impl Drop for HipDevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = fhc_free(self.ptr); }
        }
    }
}

pub struct HybridLayerCold {
    pub gate_exps: HipDevBuf,
    pub up_exps: HipDevBuf,
    pub down_exps: HipDevBuf,
    pub expert_map_cuda: DevBuf,          // [n_expert] i32 on RTX 4080
    pub expert_hist_cuda: Option<DevBuf>, // [n_expert] u32 on RTX 4080 (when profiling)
    pub expert_map_host: Vec<i32>,        // [n_expert] >=0 hot slot on 4080, <0 cold slot on 8060S
    pub n_hot: usize,
    pub n_cold: usize,
}

impl HybridLayerCold {
    /// Validate that `expert_map_host` is an exact bijection onto hot slots `0..n_hot`
    /// and cold slots `0..n_cold` and matches the allocated GPU buffer byte length.
    pub fn validate_expert_map(&self) {
        let n_exp = self.expert_map_host.len();
        assert_eq!(
            n_exp,
            self.n_hot + self.n_cold,
            "expert_map_host len {} != n_hot ({}) + n_cold ({})",
            n_exp, self.n_hot, self.n_cold
        );
        let map_bytes = std::mem::size_of_val(self.expert_map_host.as_slice());
        assert_eq!(
            map_bytes,
            self.expert_map_cuda.bytes,
            "expert_map_host bytes {} != expert_map_cuda allocated bytes {}",
            map_bytes, self.expert_map_cuda.bytes
        );
        let mut hot_seen = vec![false; self.n_hot];
        let mut cold_seen = vec![false; self.n_cold];
        for (eid, &slot) in self.expert_map_host.iter().enumerate() {
            if slot >= 0 {
                let hs = slot as usize;
                assert!(hs < self.n_hot, "expert {eid} mapped to out-of-range hot slot {hs} (n_hot={})", self.n_hot);
                assert!(!hot_seen[hs], "duplicate hot slot {hs} at expert {eid}");
                hot_seen[hs] = true;
            } else {
                let cs = (-slot - 1) as usize;
                assert!(cs < self.n_cold, "expert {eid} mapped to out-of-range cold slot {cs} (n_cold={})", self.n_cold);
                assert!(!cold_seen[cs], "duplicate cold slot {cs} at expert {eid}");
                cold_seen[cs] = true;
            }
        }
    }

    /// Single shared upload path for `expert_map_host` -> `expert_map_cuda` used at both
    /// startup and after every adaptive rebalance.
    pub fn upload_expert_map(&self, cuda_dev: c_int, what: &str) {
        self.validate_expert_map();
        let bytes = std::mem::size_of_val(self.expert_map_host.as_slice());
        cuda_check(unsafe { fc_set_device(cuda_dev) }, what);
        cuda_check(
            unsafe { fc_memcpy_h2d(self.expert_map_cuda.ptr, self.expert_map_host.as_ptr() as *const c_void, bytes) },
            what,
        );
    }
}

/// Shared zero-copy dual-vendor (NVIDIA CUDA <-> AMD HIP) ring buffer + scratch on RTX 4080.
pub struct HybridBridge {
    pub cuda_dev: c_int,
    tx_host: NonNull<u8>,
    pub tx_cuda_dev: *mut c_void,
    pub tx_hip_dev: *mut c_void,
    pub tx_bytes: usize,
    rx_host: NonNull<u8>,
    pub rx_cuda_dev: *mut c_void,
    pub rx_hip_dev: *mut c_void,
    pub rx_bytes: usize,
    pub tx_seq: AtomicU64,
    pub tx_seq_dev: DevBuf,
    pub rx_seq: AtomicU64,
    pub rx_seq_host: *mut u64,
    pub rx_seq_hip: *mut u64,
    pub rx_use_spin: bool,
    pub rx_use_dma: bool,
    pub hot_ids_dev: DevBuf,   // [max_batch * top_k] i32 on CUDA
    pub tx_dev: DevBuf,        // [tx_bytes] on CUDA
    pub cold_out_dev: DevBuf,  // [max_batch * embd] f32 on CUDA
    pub ev_tx: *mut c_void,    // CUDA event for D2H completion
    pub n_layers: usize,
    pub hot_hits: AtomicU64,
    pub cold_hits: AtomicU64,
    pub layer_hot_hits: Vec<AtomicU64>,
    pub layer_cold_hits: Vec<AtomicU64>,
    pub zero_cold_layers: AtomicU64,
    pub total_layers: AtomicU64,
    pub ns_ev_tx: AtomicU64,
    pub ns_hip_cold: AtomicU64,
    pub ns_cuda_enq: AtomicU64,
    pub rebal: RebalanceState,
    pub live_profile_path: Option<PathBuf>,
}

pub struct RebalanceState {
    pub initialized: bool,
    pub ema: Vec<Vec<f32>>,
    pub prev_hist: Vec<Vec<u32>>,
    pub swap_hot: Option<PinnedHostBuf>,
    pub swap_cold: Option<PinnedHostBuf>,
    pub total_swaps: u64,
    pub total_rebalances: u64,
}

impl RebalanceState {
    pub fn new() -> Self {
        Self {
            initialized: false,
            ema: Vec::new(),
            prev_hist: Vec::new(),
            swap_hot: None,
            swap_cold: None,
            total_swaps: 0,
            total_rebalances: 0,
        }
    }
}

impl HybridBridge {
    pub fn new(cuda_dev: c_int, max_batch: usize, embd: usize, inter: usize, top_k: usize) -> Self {
        // Keep the 64-byte TX header and the RX sequence cache line inside
        // their allocations even when model dimensions would overflow usize.
        let (_, _, off_qx) = Self::tx_offsets(max_batch, top_k);
        let tx_bytes = max_batch.checked_mul(embd / 32)
            .and_then(|blocks| blocks.checked_mul(36))
            .and_then(|bytes| off_qx.checked_add(bytes))
            .and_then(|bytes| bytes.checked_next_multiple_of(4096))
            .expect("hybrid TX size overflow");
        let out_bytes = max_batch.checked_mul(embd).and_then(|n| n.checked_mul(4))
            .expect("hybrid output size overflow");
        let off_rx_seq = align64(out_bytes);
        let rx_bytes = off_rx_seq.checked_add(64)
            .and_then(|bytes| bytes.checked_next_multiple_of(4096))
            .expect("hybrid RX size overflow");

        hip_check(
            unsafe { fhc_init(max_batch as c_int, embd as c_int, inter as c_int, top_k as c_int) },
            "fhc_init",
        );

        // Both GPUs map the same page-aligned, zeroed host rings until Drop.
        let tx_host = alloc_page_aligned_zeroed(tx_bytes);
        let rx_host = alloc_page_aligned_zeroed(rx_bytes);
        let tx_ptr = tx_host.as_ptr().cast();
        let rx_ptr = rx_host.as_ptr().cast();
        let mut tx_cuda_dev: *mut c_void = std::ptr::null_mut();
        let mut rx_cuda_dev: *mut c_void = std::ptr::null_mut();
        let mut tx_hip_dev: *mut c_void = std::ptr::null_mut();
        let mut rx_hip_dev: *mut c_void = std::ptr::null_mut();
        let default_rx_dma = !cfg!(feature = "hip"); // Dual-HIP wins across all M=2..8 with zero-copy RX
        let rx_use_dma = std::env::var("FERRENCE_RX_ZC").map_or(default_rx_dma, |v| v != "1");
        let rx_use_spin = std::env::var("FERRENCE_RX_SPIN").map_or(true, |v| v != "0");

        cuda_check(unsafe { fc_set_device(cuda_dev) }, "hybrid set_dev");
        cuda_check(unsafe { fc_host_register_mapped(tx_ptr, tx_bytes) }, "hostRegister tx");
        cuda_check(unsafe { fc_host_register_mapped(rx_ptr, rx_bytes) }, "hostRegister rx");
        cuda_check(unsafe { fc_host_get_device_pointer(&mut tx_cuda_dev, tx_ptr) }, "hostGetDevPtr tx");
        cuda_check(unsafe { fc_host_get_device_pointer(&mut rx_cuda_dev, rx_ptr) }, "hostGetDevPtr rx");
        hip_check(unsafe { fhc_register_shared(tx_ptr, tx_bytes, &mut tx_hip_dev) }, "cold hipHostRegister tx");
        hip_check(unsafe { fhc_register_shared(rx_ptr, rx_bytes, &mut rx_hip_dev) }, "cold hipHostRegister rx");
        cuda_check(unsafe { fc_set_device(cuda_dev) }, "hybrid restore hot_dev");
        assert!(!tx_cuda_dev.is_null() && !rx_cuda_dev.is_null(), "null hot GPU ring mapping");
        assert!(!tx_hip_dev.is_null() && !rx_hip_dev.is_null(), "null cold GPU ring mapping");

        let hot_ids_dev = DevBuf::alloc_zero(cuda_dev, max_batch * top_k * 4);
        let tx_seq_dev = DevBuf::alloc_zero(cuda_dev, 8);
        let tx_dev = DevBuf::alloc_zero(cuda_dev, tx_bytes);
        let cold_out_dev = DevBuf::alloc_zero(cuda_dev, out_bytes);
        let mut ev_tx: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_event_create(&mut ev_tx) }, "hybrid ev_tx");

        let bridge_tag = if cfg!(feature = "hip-hybrid") { "Dual-HIP Bridge" } else { "Hybrid Dual-Vendor Bridge" };
        let hot_kind = if cfg!(feature = "hip-hybrid") { "HIP" } else { "CUDA" };
        println!(
            "{bridge_tag} READY: shared zero-copy TX={:.1} KiB + RX={:.1} KiB ({hot_kind} dev {cuda_dev} <-> HIP cold GPU)",
            tx_bytes as f64 / 1024.0,
            rx_bytes as f64 / 1024.0,
        );

        Self {
            cuda_dev,
            tx_host,
            tx_cuda_dev,
            tx_hip_dev,
            tx_bytes,
            rx_host,
            rx_cuda_dev,
            rx_hip_dev,
            rx_bytes,
            tx_seq: AtomicU64::new(0),
            tx_seq_dev,
            rx_seq: AtomicU64::new(0),
            rx_seq_host: unsafe { rx_host.as_ptr().add(off_rx_seq).cast() },
            rx_seq_hip: rx_hip_dev.cast::<u8>().wrapping_add(off_rx_seq).cast(),
            rx_use_spin,
            rx_use_dma,
            hot_ids_dev,
            tx_dev,
            cold_out_dev,
            ev_tx,
            n_layers: 40,
            hot_hits: AtomicU64::new(0),
            cold_hits: AtomicU64::new(0),
            layer_hot_hits: (0..64).map(|_| AtomicU64::new(0)).collect(),
            layer_cold_hits: (0..64).map(|_| AtomicU64::new(0)).collect(),
            zero_cold_layers: AtomicU64::new(0),
            total_layers: AtomicU64::new(0),
            ns_ev_tx: AtomicU64::new(0),
            ns_hip_cold: AtomicU64::new(0),
            ns_cuda_enq: AtomicU64::new(0),
            rebal: RebalanceState::new(),
            live_profile_path: None,
        }
    }

    pub fn tx_offsets(m: usize, top_k: usize) -> (usize, usize, usize) {
        let slot_bytes = m.checked_mul(top_k).and_then(|n| n.checked_mul(4))
            .expect("hybrid slot size overflow");
        let stride = align64(slot_bytes);
        let off_cids = 64usize;
        let off_cwts = off_cids.checked_add(stride).expect("hybrid weight offset overflow");
        let off_qx = off_cwts.checked_add(stride).expect("hybrid QX offset overflow");
        (off_cids, off_cwts, off_qx)
    }

    #[inline]
    pub(crate) fn tx_host_ptr(&self) -> *mut c_void {
        self.tx_host.as_ptr().cast()
    }

    /// Read the zero-copy sequence and cold count in one volatile load.
    ///
    /// # Safety
    /// Poll only during the GPU's aligned 64-bit header protocol or after
    /// stream/event synchronization. Never poll during a DMA copy.
    #[inline]
    pub(crate) unsafe fn tx_header(&self) -> u64 {
        // The page-aligned TX allocation starts with a zeroed 64-byte header.
        unsafe { self.tx_host.cast::<u64>().read_volatile() }
    }

    /// # Safety
    /// The TX DMA completion event must have been synchronized before reading.
    #[inline]
    pub(crate) unsafe fn tx_cold_count(&self) -> usize {
        unsafe { self.tx_host.cast::<i32>().read_volatile() as usize }
    }

    pub fn copy_cold_out_h2d(&self, m: usize, embd: usize, stream: *mut c_void) {
        let bytes = m * embd * 4;
        cuda_check(
            unsafe { fc_memcpy_h2d_async(self.cold_out_dev.ptr, self.rx_host.as_ptr().cast(), bytes, stream) },
            "hybrid cold_out h2d",
        );
    }

    #[inline]
    pub fn record_layer_hits(&self, layer: usize, hot: usize, cold: usize) {
        self.hot_hits.fetch_add(hot as u64, Ordering::Relaxed);
        self.cold_hits.fetch_add(cold as u64, Ordering::Relaxed);
        self.total_layers.fetch_add(1, Ordering::Relaxed);
        if layer < self.layer_hot_hits.len() {
            self.layer_hot_hits[layer].fetch_add(hot as u64, Ordering::Relaxed);
            self.layer_cold_hits[layer].fetch_add(cold as u64, Ordering::Relaxed);
        }
    }

    pub fn reset_stats(&self) {
        self.hot_hits.store(0, Ordering::Relaxed);
        self.cold_hits.store(0, Ordering::Relaxed);
        for a in &self.layer_hot_hits { a.store(0, Ordering::Relaxed); }
        for a in &self.layer_cold_hits { a.store(0, Ordering::Relaxed); }
        self.zero_cold_layers.store(0, Ordering::Relaxed);
        self.total_layers.store(0, Ordering::Relaxed);
        self.ns_ev_tx.store(0, Ordering::Relaxed);
        self.ns_hip_cold.store(0, Ordering::Relaxed);
        self.ns_cuda_enq.store(0, Ordering::Relaxed);
    }

    /// Idle-time lossless hot/cold expert rebalancer (RTX 4080 <-> Radeon 8060S).
    /// Reads live per-layer expert routing histogram deltas, updates per-expert EMA scores,
    /// and swaps the hottest cold experts on 8060S with the coldest hot experts on 4080
    /// in-place via overlapped pinned host DMA staging (~0.65 ms per expert swap).
    /// Returns (swaps_done, elapsed_ms).
    pub fn rebalance_experts(
        &mut self,
        layers: &mut [crate::weights::LayerWeights],
        stream: *mut c_void,
        max_swaps_per_layer: usize,
    ) -> (usize, f64) {
        let t0 = std::time::Instant::now();
        let n_layers = layers.len();
        if n_layers == 0 || max_swaps_per_layer == 0 {
            return (0, 0.0);
        }
        cuda_check(unsafe { fc_set_device(self.cuda_dev) }, "rebal set_dev");
        cuda_check(unsafe { fc_stream_sync(stream) }, "rebal cuda sync");
        hip_check(unsafe { fhc_sync() }, "rebal hip sync");

        let n_exp = layers.first()
            .and_then(|l| l.hybrid_cold.as_ref())
            .map_or(256, |hc| hc.expert_map_host.len());
        if !self.rebal.initialized {
            self.rebal.ema = vec![vec![0.0f32; n_exp]; n_layers];
            self.rebal.prev_hist = vec![vec![0u32; n_exp]; n_layers];
            for (il, lw) in layers.iter().enumerate() {
                if let Some(ref hc) = lw.hybrid_cold {
                    let nh = hc.n_hot.max(1) as f32;
                    for e in 0..hc.expert_map_host.len() {
                        let m = hc.expert_map_host[e];
                        if m >= 0 {
                            self.rebal.ema[il][e] = 6.0 + 10.0 * (1.0 - (m as f32 / nh));
                        }
                    }
                }
            }
            self.rebal.initialized = true;
        }

        let mut plan: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut max_bpe = 0usize;
        let mut tmp = vec![0u32; n_exp];
        let mut deltas = vec![0u32; n_exp];

        for il in 0..n_layers {
            let Some(ref hc) = layers[il].hybrid_cold else { continue };
            if hc.n_hot == 0 || hc.n_cold == 0 { continue; }
            let Some(ref hb) = hc.expert_hist_cuda else { continue };
            let ne = hc.expert_map_host.len();
            cuda_check(
                unsafe { fc_memcpy_d2h(tmp.as_mut_ptr() as *mut c_void, hb.ptr, ne * 4) },
                "rebal hist d2h",
            );
            let mut layer_hits = 0u64;
            for e in 0..ne {
                let d = tmp[e].saturating_sub(self.rebal.prev_hist[il][e]);
                self.rebal.prev_hist[il][e] = tmp[e];
                deltas[e] = d;
                layer_hits += d as u64;
            }
            if layer_hits == 0 {
                continue;
            }
            let decay = 0.5_f32.powf((layer_hits as f32) / 6400.0).clamp(0.30, 0.96);
            for e in 0..ne {
                self.rebal.ema[il][e] = self.rebal.ema[il][e] * decay + (deltas[e] as f32);
            }

            let mut hot_scores: Vec<(f32, usize)> = Vec::with_capacity(hc.n_hot);
            let mut cold_scores: Vec<(f32, usize)> = Vec::with_capacity(hc.n_cold);
            for e in 0..ne {
                let s = self.rebal.ema[il][e];
                if hc.expert_map_host[e] >= 0 {
                    hot_scores.push((s, e));
                } else {
                    cold_scores.push((s, e));
                }
            }
            hot_scores.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            cold_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let mut pairs = Vec::new();
            let lim = max_swaps_per_layer.min(hot_scores.len()).min(cold_scores.len());
            for i in 0..lim {
                let (s_hot, e_hot) = hot_scores[i];
                let (s_cold, e_cold) = cold_scores[i];
                if s_cold > s_hot * 1.30 + 3.0 {
                    pairs.push((e_hot, e_cold));
                } else {
                    break;
                }
            }
            if !pairs.is_empty() {
                let lw = &layers[il];
                let bpe_g = lw.ffn_gate_exps.buf.bytes / hc.n_hot;
                let bpe_u = lw.ffn_up_exps.buf.bytes / hc.n_hot;
                let bpe_d = lw.ffn_down_exps.buf.bytes / hc.n_hot;
                max_bpe = max_bpe.max(bpe_g).max(bpe_u).max(bpe_d);
                plan.push((il, pairs));
            }
        }

        if plan.is_empty() {
            return (0, t0.elapsed().as_secs_f64() * 1000.0);
        }

        let need_bytes = max_bpe.max(1024 * 1024);
        if self.rebal.swap_hot.as_ref().map_or(true, |b| b.bytes < need_bytes) {
            self.rebal.swap_hot = Some(PinnedHostBuf::alloc(need_bytes));
            self.rebal.swap_cold = Some(PinnedHostBuf::alloc(need_bytes));
        }
        let buf_hot = self.rebal.swap_hot.as_ref().unwrap().ptr;
        let buf_cold = self.rebal.swap_cold.as_ref().unwrap().ptr;

        let mut total_swaps = 0usize;
        for (il, pairs) in plan {
            let lw = &mut layers[il];
            let hc = lw.hybrid_cold.as_mut().unwrap();
            let bpe_g = lw.ffn_gate_exps.buf.bytes / hc.n_hot;
            let bpe_u = lw.ffn_up_exps.buf.bytes / hc.n_hot;
            let bpe_d = lw.ffn_down_exps.buf.bytes / hc.n_hot;
            debug_assert_eq!(hc.gate_exps.bytes, hc.n_cold * bpe_g);
            debug_assert_eq!(hc.up_exps.bytes, hc.n_cold * bpe_u);
            debug_assert_eq!(hc.down_exps.bytes, hc.n_cold * bpe_d);

            let tensors: [(*mut u8, *mut u8, usize); 3] = [
                (lw.ffn_gate_exps.buf.ptr as *mut u8, hc.gate_exps.ptr as *mut u8, bpe_g),
                (lw.ffn_up_exps.buf.ptr as *mut u8, hc.up_exps.ptr as *mut u8, bpe_u),
                (lw.ffn_down_exps.buf.ptr as *mut u8, hc.down_exps.ptr as *mut u8, bpe_d),
            ];

            for (e_hot, e_cold) in pairs {
                let h_slot = hc.expert_map_host[e_hot];
                let c_neg = hc.expert_map_host[e_cold];
                debug_assert!(h_slot >= 0 && c_neg < 0);
                let hs = h_slot as usize;
                let cs = (-c_neg - 1) as usize;

                unsafe {
                    for &(cuda_base, hip_base, bpe) in &tensors {
                        let cuda_p = cuda_base.add(hs * bpe) as *mut c_void;
                        let hip_p = hip_base.add(cs * bpe) as *mut c_void;
                        cuda_check(fc_memcpy_d2h_async(buf_hot, cuda_p, bpe, stream), "rebal cuda d2h");
                        hip_check(fhc_memcpy_d2h(buf_cold, hip_p, bpe), "rebal hip d2h");
                        cuda_check(fc_stream_sync(stream), "rebal sync1");
                        cuda_check(fc_memcpy_h2d_async(cuda_p, buf_cold, bpe, stream), "rebal cuda h2d");
                        hip_check(fhc_memcpy_h2d(hip_p, buf_hot, bpe), "rebal hip h2d");
                        cuda_check(fc_stream_sync(stream), "rebal sync2");
                    }
                }
                hc.expert_map_host[e_cold] = h_slot;
                hc.expert_map_host[e_hot] = c_neg;
                total_swaps += 1;
            }
            hc.upload_expert_map(self.cuda_dev, "rebal upload map");
        }

        self.rebal.total_swaps += total_swaps as u64;
        self.rebal.total_rebalances += 1;
        (total_swaps, t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Atomically persist the adapted per-layer expert hotness ranking to disk (hot experts first by EMA,
    /// followed by cold experts by EMA) so restarts boot already warmed to the user's workload.
    pub fn save_live_profile(&self, layers: &[crate::weights::LayerWeights]) -> Result<Option<PathBuf>> {
        let Some(ref path) = self.live_profile_path else { return Ok(None); };
        if !self.rebal.initialized || self.rebal.ema.len() < layers.len() {
            return Ok(None);
        }
        let mut lines = Vec::with_capacity(layers.len() + 2);
        lines.push(format!(
            "# Ferrence adaptive live expert hotness profile (total_swaps={}, rebalances={})",
            self.rebal.total_swaps, self.rebal.total_rebalances
        ));
        let mut obs_tokens = Vec::with_capacity(layers.len());
        for (il, lw) in layers.iter().enumerate() {
            let Some(ref hc) = lw.hybrid_cold else { continue };
            let lh = self.layer_hot_hits.get(il).map_or(0, |a| a.load(Ordering::Relaxed));
            let lc = self.layer_cold_hits.get(il).map_or(0, |a| a.load(Ordering::Relaxed));
            let pct = if lh + lc >= 80 {
                100.0 * (lh as f64) / ((lh + lc) as f64)
            } else {
                let ema = &self.rebal.ema[il];
                let mut h_sum = 0.0f64;
                let mut tot_sum = 0.0f64;
                for e in 0..hc.expert_map_host.len() {
                    let v = ema[e].max(0.0) as f64;
                    tot_sum += v;
                    if hc.expert_map_host[e] >= 0 { h_sum += v; }
                }
                if tot_sum > 1e-6 { 100.0 * h_sum / tot_sum } else { 100.0 * (hc.n_hot as f64) / (hc.expert_map_host.len().max(1) as f64) }
            };
            obs_tokens.push(format!("{}:{:.2}", hc.n_hot, pct.clamp(5.0, 99.0)));
        }
        if obs_tokens.len() == layers.len() {
            lines.push(format!("# layer_hot_obs: {}", obs_tokens.join(" ")));
        }
        for (il, lw) in layers.iter().enumerate() {
            let Some(ref hc) = lw.hybrid_cold else { continue };
            let ema = &self.rebal.ema[il];
            let mut hot: Vec<(f32, usize)> = Vec::with_capacity(hc.n_hot);
            let mut cold: Vec<(f32, usize)> = Vec::with_capacity(hc.n_cold);
            for e in 0..hc.expert_map_host.len() {
                if hc.expert_map_host[e] >= 0 {
                    hot.push((ema[e], e));
                } else {
                    cold.push((ema[e], e));
                }
            }
            hot.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            cold.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let row = hot.iter().chain(cold.iter())
                .map(|(_, id)| id.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(row);
        }
        let content = lines.join("
") + "
";
        let tmp_path = path.with_extension("tmp");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp_path)?;
            f.write_all(content.as_bytes())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(Some(path.clone()))
    }


    /// Read back live 40x256 expert routing histograms into 640 (40x16) recency-heat cells (0..=255).
    /// Returns true if any new activations occurred since `prev`.
    pub fn sample_expert_hist(
        &self,
        layers: &[crate::weights::LayerWeights],
        prev: &mut Vec<u32>,
        out_heat_640: &mut [u8; 640],
    ) -> bool {
        let n_layers = layers.len().min(40);
        let n_exp = layers.first()
            .and_then(|l| l.hybrid_cold.as_ref())
            .map_or(256, |hc| hc.expert_map_host.len());
        let per_bucket = (n_exp / 16).max(1);
        if prev.len() != n_layers * n_exp {
            prev.resize(n_layers * n_exp, 0);
        }
        cuda_check(unsafe { fc_set_device(self.cuda_dev) }, "sample_hist set_dev");
        let mut tmp = vec![0u32; n_exp];
        let mut any_new = false;
        let mut bucket_deltas = [0u32; 640];
        let mut max_delta = 1u32;

        for il in 0..n_layers {
            let Some(ref hc) = layers[il].hybrid_cold else { continue };
            let Some(ref hb) = hc.expert_hist_cuda else { continue };
            let ne = hc.expert_map_host.len();
            cuda_check(
                unsafe { fc_memcpy_d2h(tmp.as_mut_ptr() as *mut c_void, hb.ptr, ne * 4) },
                "sample_hist d2h",
            );
            let base = il * n_exp;
            for b in 0..16 {
                let mut sum_d = 0u32;
                for j in 0..per_bucket {
                    let e = b * per_bucket + j;
                    if e >= ne { break; }
                    let cur = tmp[e];
                    let old = prev[base + e];
                    let d = cur.saturating_sub(old);
                    prev[base + e] = cur;
                    sum_d = sum_d.saturating_add(d);
                }
                if sum_d > 0 {
                    any_new = true;
                    bucket_deltas[il * 16 + b] = sum_d;
                    if sum_d > max_delta { max_delta = sum_d; }
                }
            }
        }
        if any_new {
            for i in 0..(n_layers * 16) {
                let d = bucket_deltas[i];
                if d > 0 {
                    // Log-curved brightness so both moderate and hot experts visibly pulse
                    let norm = ((d as f32).ln_1p() / (max_delta as f32).ln_1p()).clamp(0.0, 1.0);
                    let boost = (60.0 + norm * 195.0) as u8;
                    if boost > out_heat_640[i] {
                        out_heat_640[i] = boost;
                    }
                }
            }
        }
        any_new
    }

    pub fn print_stats(&self, tag: &str) {
        let h = self.hot_hits.load(Ordering::Relaxed);
        let c = self.cold_hits.load(Ordering::Relaxed);
        let tot = h + c;
        let zl = self.zero_cold_layers.load(Ordering::Relaxed);
        let tl = self.total_layers.load(Ordering::Relaxed);
        if tot > 0 {
            let nl = self.n_layers.max(1);
            let steps = (tl as f64 / (nl as f64)).max(1.0);
            let ms_ev = self.ns_ev_tx.load(Ordering::Relaxed) as f64 / 1e6 / steps;
            let ms_hip = self.ns_hip_cold.load(Ordering::Relaxed) as f64 / 1e6 / steps;
            let ms_enq = self.ns_cuda_enq.load(Ordering::Relaxed) as f64 / 1e6 / steps;
            println!(
                "[Hybrid {tag}] Hot-Expert Hit Rate = {:.1}% ({h}/{tot}) | Zero-Cold Layers = {:.1}% ({zl}/{tl}) | per-{nl}L: ev_tx={:.2}ms hip_cold={:.2}ms cuda_enq={:.2}ms",
                100.0 * (h as f64) / (tot as f64),
                if tl > 0 { 100.0 * (zl as f64) / (tl as f64) } else { 0.0 },
                ms_ev, ms_hip, ms_enq,
            );
            let mut min_p = 101.0f64;
            let mut max_p = -1.0f64;
            let mut min_l = 0usize;
            let mut max_l = 0usize;
            let mut per_l = Vec::new();
            for l in 0..nl.min(self.layer_hot_hits.len()) {
                let lh = self.layer_hot_hits[l].load(Ordering::Relaxed);
                let lc = self.layer_cold_hits[l].load(Ordering::Relaxed);
                if lh + lc > 0 {
                    let p = 100.0 * (lh as f64) / ((lh + lc) as f64);
                    if p < min_p { min_p = p; min_l = l; }
                    if p > max_p { max_p = p; max_l = l; }
                    per_l.push(format!("L{l}:{p:.0}%"));
                }
            }
            if !per_l.is_empty() {
                println!(
                    "[Hybrid {tag}] Layer hot spread: min={min_p:.1}% (L{min_l}) max={max_p:.1}% (L{max_l}) spread={:.1} pts",
                    max_p - min_p
                );
                if std::env::var("FERRENCE_PRINT_LAYER_HITS").map_or(false, |v| v == "1") {
                    println!("[Hybrid {tag}] Per-layer hot%: {}", per_l.join(" "));
                }
            }
        }
    }
}

impl Drop for HybridBridge {
    fn drop(&mut self) {
        unsafe {
            if !self.ev_tx.is_null() { let _ = fc_event_destroy(self.ev_tx); }
            let tx = self.tx_host_ptr();
            let rx = self.rx_host.as_ptr().cast();
            let _ = fhc_unregister_shared(tx);
            let _ = fhc_unregister_shared(rx);
            let _ = fc_set_device(self.cuda_dev);
            let _ = fc_host_unregister(tx);
            let _ = fc_host_unregister(rx);
            free(tx);
            free(rx);
        }
    }
}

// These layout checks run on CPU-only CI, which skips the GPU tests below.
#[test]
fn tx_offsets_reserve_header_and_align_each_payload() {
    assert_eq!(HybridBridge::tx_offsets(1, 8), (64, 128, 192));
    assert_eq!(HybridBridge::tx_offsets(9, 10), (64, 448, 832));
}

#[test]
#[should_panic(expected = "hybrid slot size overflow")]
fn tx_offsets_reject_overflow_in_release_builds() {
    let _ = HybridBridge::tx_offsets(usize::MAX / 4 + 1, 1);
}

/// Derive the sibling adaptive live profile path (e.g. `qwen4_hot_experts.txt` -> `qwen4_hot_experts.live.txt`)
/// so the calibrated baseline profile is never overwritten.
pub fn live_profile_path_for(base: &Path) -> PathBuf {
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("hot_experts");
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("txt");
    base.with_file_name(format!("{stem}.live.{ext}"))
}

/// Parse a 40-line expert hotness ranking file (each line: 256 expert IDs hottest-first).
pub fn load_expert_profile_with_obs(
    path: &Path,
    n_layer: usize,
    n_expert: usize,
) -> Result<(Vec<Vec<usize>>, Option<Vec<(usize, f64)>>)> {
    let txt = std::fs::read_to_string(path)?;
    let mut orders = Vec::with_capacity(n_layer);
    let mut layer_obs: Option<Vec<(usize, f64)>> = None;
    for (li, line) in txt.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# layer_hot_obs:") {
            let parsed: Vec<(usize, f64)> = rest
                .split_whitespace()
                .filter_map(|tok| {
                    let (a, b) = tok.split_once(':')?;
                    Some((a.parse::<usize>().ok()?, b.parse::<f64>().ok()?))
                })
                .collect();
            if parsed.len() == n_layer {
                layer_obs = Some(parsed);
            }
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        let ids: Vec<usize> = trimmed
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        anyhow::ensure!(
            ids.len() == n_expert,
            "expert profile line {li} has {} entries, expected {n_expert}",
            ids.len()
        );
        orders.push(ids);
    }
    anyhow::ensure!(
        orders.len() == n_layer,
        "expert profile has {} layers, expected {n_layer}",
        orders.len()
    );
    Ok((orders, layer_obs))
}

#[allow(dead_code)]
pub fn load_expert_profile(path: &Path, n_layer: usize, n_expert: usize) -> Result<Vec<Vec<usize>>> {
    Ok(load_expert_profile_with_obs(path, n_layer, n_expert)?.0)
}

pub fn compute_variable_layer_nhot(
    base_n_hot: usize,
    n_expert: usize,
    avail_bytes: usize,
    slot_bytes_per_layer: &[usize],
    obs: &[(usize, f64)],
) -> Option<Vec<usize>> {
    let n_layer = slot_bytes_per_layer.len();
    if n_layer == 0 || obs.len() != n_layer || base_n_hot == 0 || base_n_hot >= n_expert {
        return None;
    }
    let mut min_p = 101.0f64;
    let mut max_p = -1.0f64;
    for &(_, p) in obs {
        if p < min_p { min_p = p; }
        if p > max_p { max_p = p; }
    }
    if (max_p - min_p) <= 10.0 {
        return None;
    }

    let ne_f = n_expert as f64;
    let mut alphas = Vec::with_capacity(n_layer);
    for &(nh_obs, pct) in obs {
        let p = (pct / 100.0).clamp(0.05, 0.98);
        let frac = (nh_obs.clamp(8, n_expert - 1) as f64) / ne_f;
        let alpha = (p.ln() / frac.ln()).clamp(0.12, 2.2);
        alphas.push(alpha);
    }

    let min_hot = ((base_n_hot * 55) / 100).max(24).min(n_expert - 1);
    let max_hot = ((base_n_hot * 175) / 100).min(n_expert - 1).max(base_n_hot);
    let mut nh = vec![min_hot; n_layer];
    let mut used_bytes: usize = nh.iter().zip(slot_bytes_per_layer.iter()).map(|(&k, &b)| k * b).sum();
    if used_bytes > avail_bytes {
        return None;
    }

    let pred_h = |k: usize, alpha: f64| -> f64 {
        ((k as f64) / ne_f).powf(alpha)
    };

    loop {
        let mut best_l: Option<usize> = None;
        let mut best_score = f64::INFINITY;
        for l in 0..n_layer {
            if nh[l] >= max_hot { continue; }
            let cost = slot_bytes_per_layer[l];
            if used_bytes + cost > avail_bytes { continue; }
            let h_now = pred_h(nh[l], alphas[l]);
            if h_now < best_score {
                best_score = h_now;
                best_l = Some(l);
            }
        }
        match best_l {
            Some(l) => {
                nh[l] += 1;
                used_bytes += slot_bytes_per_layer[l];
            }
            None => break,
        }
    }
    Some(nh)
}

/// Dump accumulated per-layer expert activation counts as a sorted 40x256 hotness profile
/// and print theoretical hit-rate curves for different `n_hot` budgets!
pub fn dump_expert_profile(
    layers: &[crate::weights::LayerWeights],
    cuda_dev: c_int,
    path: &Path,
) -> Result<()> {
    let n_exp = layers.first()
        .and_then(|l| l.hybrid_cold.as_ref())
        .map_or(256, |hc| hc.expert_map_host.len());
    let mut lines = Vec::with_capacity(layers.len() + 1);
    lines.push(format!("# Qwen4 per-layer expert hotness ranking (hottest first, {n_exp} IDs/layer)"));
    let mut tot_all = 0u64;
    let budgets: Vec<usize> = if n_exp <= 256 {
        vec![96, 112, 120, 128, 144, 160, 192]
    } else {
        vec![24, 32, 40, 48, 56, 64, 96, 128]
    };
    let mut budget_hits = vec![0u64; budgets.len()];

    cuda_check(unsafe { fc_set_device(cuda_dev) }, "dump profile set_dev");
    for lw in layers {
        let hc = lw.hybrid_cold.as_ref().expect("hybrid_cold missing");
        let hbuf = hc.expert_hist_cuda.as_ref().expect("expert_hist_cuda missing");
        let ne = hc.expert_map_host.len();
        let mut counts = vec![0u32; ne];
        cuda_check(
            unsafe { fc_memcpy_d2h(counts.as_mut_ptr() as *mut c_void, hbuf.ptr, ne * 4) },
            "dump profile d2h",
        );
        let mut ranked: Vec<(usize, u32)> = counts.iter().enumerate().map(|(i, &c)| (i, c)).collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let ltot: u64 = ranked.iter().map(|&(_, c)| c as u64).sum();
        tot_all += ltot;
        for (bi, &k) in budgets.iter().enumerate() {
            let kh: u64 = ranked.iter().take(k).map(|&(_, c)| c as u64).sum();
            budget_hits[bi] += kh;
        }
        let row = ranked.iter().map(|(id, _)| id.to_string()).collect::<Vec<_>>().join(" ");
        lines.push(row);
    }
    std::fs::write(path, lines.join("\n") + "\n")?;
    println!("Saved expert hotness profile to {} ({tot_all} total expert activations):", path.display());
    if tot_all > 0 {
        for (bi, &k) in budgets.iter().enumerate() {
            println!(
                "  Top-{k:3}/{n_exp} ({:4.1}% VRAM) -> {:5.1}% activation hit rate",
                100.0 * k as f64 / (n_exp as f64),
                100.0 * budget_hits[bi] as f64 / tot_all as f64,
            );
        }
    }
    Ok(())
}

/// Partition one layer's 256 routed experts into `n_hot` on CUDA (RTX 4080) and `256 - n_hot` on HIP (8060S).
pub fn split_and_upload_layer_experts(
    gguf: &GgufModel,
    il: usize,
    n_expert: usize,
    n_hot: usize,
    order_opt: Option<&[usize]>,
    cuda_dev: c_int,
    enable_profile: bool,
) -> Result<(GpuTensor, GpuTensor, GpuTensor, HybridLayerCold)> {
    let n_hot = n_hot.min(n_expert);
    let n_cold = n_expert - n_hot;

    let default_order: Vec<usize> = (0..n_expert).collect();
    let order = order_opt.unwrap_or(&default_order);
    let mut expert_map = vec![0i32; n_expert];
    let mut hot_list = Vec::with_capacity(n_hot);
    let mut cold_list = Vec::with_capacity(n_cold);
    for (rank, &eid) in order.iter().enumerate() {
        if rank < n_hot {
            expert_map[eid] = rank as i32;
            hot_list.push(eid);
        } else {
            let cslot = rank - n_hot;
            expert_map[eid] = -((cslot as i32) + 1);
            cold_list.push(eid);
        }
    }

    let split_one = |suffix: &str| -> Result<(GpuTensor, HipDevBuf)> {
        let name = format!("blk.{il}.{suffix}");
        let (info, raw) = gguf.tensor_bytes(&name)?;
        assert_eq!(raw.len() % n_expert, 0, "{name} byte length not divisible by {n_expert}");
        let bpe = raw.len() / n_expert;

        let mut hot_bytes = Vec::with_capacity(n_hot * bpe);
        for &eid in &hot_list {
            hot_bytes.extend_from_slice(&raw[eid * bpe..(eid + 1) * bpe]);
        }
        let mut cold_bytes = Vec::with_capacity(n_cold * bpe);
        for &eid in &cold_list {
            cold_bytes.extend_from_slice(&raw[eid * bpe..(eid + 1) * bpe]);
        }

        let hot_buf = if hot_bytes.is_empty() {
            DevBuf::alloc(cuda_dev, 64)
        } else {
            DevBuf::upload(cuda_dev, &hot_bytes)
        };
        let cold_buf = HipDevBuf::upload(&cold_bytes);
        gguf.evict_tensor(&name);
        Ok((GpuTensor { buf: hot_buf, dtype: info.dtype }, cold_buf))
    };

    let (hot_gate, cold_gate) = split_one("ffn_gate_exps.weight")?;
    let (hot_up, cold_up) = split_one("ffn_up_exps.weight")?;
    let (hot_down, cold_down) = split_one("ffn_down_exps.weight")?;

    let map_byte_len = std::mem::size_of_val(expert_map.as_slice());
    let expert_map_cuda = DevBuf::alloc(cuda_dev, map_byte_len);
    let expert_hist_cuda = if enable_profile {
        Some(DevBuf::alloc_zero(cuda_dev, n_expert * std::mem::size_of::<u32>()))
    } else {
        None
    };

    let cold = HybridLayerCold {
        gate_exps: cold_gate,
        up_exps: cold_up,
        down_exps: cold_down,
        expert_map_cuda,
        expert_hist_cuda,
        expert_map_host: expert_map,
        n_hot,
        n_cold,
    };
    cold.upload_expert_map(cuda_dev, "startup upload map");
    Ok((hot_gate, hot_up, hot_down, cold))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{fc_stream_create, fc_stream_destroy, fc_stream_sync};
    use crate::gguf::GgmlType;
    static HIP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    use crate::weights::{FullAttnWeights, GpuTensor, LayerWeights, MixerWeights};
    use std::sync::Mutex;

    // Serialize GPU tests because `fhc::g_st` is a single global HIP worker state.
    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn dummy_tensor(dev: c_int) -> GpuTensor {
        GpuTensor { buf: DevBuf::alloc_zero(dev, 64), dtype: GgmlType::F32 }
    }

    /// Generate a unique deterministic payload for `(tensor_tag, expert_id)`.
    fn expert_payload(tensor_tag: u32, expert_id: usize, bpe: usize) -> Vec<u8> {
        assert_eq!(bpe % 4, 0);
        let n_words = bpe / 4;
        let mut out = Vec::with_capacity(bpe);
        let eid = expert_id as u32;
        for w in 0..n_words {
            let v = (tensor_tag.wrapping_mul(0x9E37_79B9))
                ^ (eid.wrapping_mul(0x85EB_CA6B))
                ^ ((w as u32).wrapping_mul(0xC2B2_AE35))
                ^ ((tensor_tag << 28) | ((eid & 0x3FF) << 18) | ((w as u32) & 0x3_FFFF));
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_synthetic_layer(
        cuda_dev: c_int,
        n_expert: usize,
        n_hot: usize,
        bpe_g: usize,
        bpe_u: usize,
        bpe_d: usize,
        gate_dtype: GgmlType,
        up_dtype: GgmlType,
        down_dtype: GgmlType,
        gate_all: &[Vec<u8>],
        up_all: &[Vec<u8>],
        down_all: &[Vec<u8>],
    ) -> LayerWeights {
        let n_cold = n_expert - n_hot;
        let mut expert_map = vec![0i32; n_expert];
        for e in 0..n_hot {
            expert_map[e] = e as i32;
        }
        for c in 0..n_cold {
            expert_map[n_hot + c] = -((c as i32) + 1);
        }

        let pack = |all: &[Vec<u8>], bpe: usize, dt: GgmlType| -> (GpuTensor, HipDevBuf) {
            let mut hot = Vec::with_capacity(n_hot * bpe);
            for e in 0..n_hot {
                hot.extend_from_slice(&all[e]);
            }
            let mut cold = Vec::with_capacity(n_cold * bpe);
            for c in 0..n_cold {
                cold.extend_from_slice(&all[n_hot + c]);
            }
            (GpuTensor { buf: DevBuf::upload(cuda_dev, &hot), dtype: dt }, HipDevBuf::upload(&cold))
        };

        let (hot_gate, cold_gate) = pack(gate_all, bpe_g, gate_dtype);
        let (hot_up, cold_up) = pack(up_all, bpe_u, up_dtype);
        let (hot_down, cold_down) = pack(down_all, bpe_d, down_dtype);

        let map_bytes = std::mem::size_of_val(expert_map.as_slice());
        let expert_map_cuda = DevBuf::alloc(cuda_dev, map_bytes);
        let expert_hist_cuda = Some(DevBuf::alloc_zero(cuda_dev, n_expert * std::mem::size_of::<u32>()));

        let cold = HybridLayerCold {
            gate_exps: cold_gate,
            up_exps: cold_up,
            down_exps: cold_down,
            expert_map_cuda,
            expert_hist_cuda,
            expert_map_host: expert_map,
            n_hot,
            n_cold,
        };
        cold.upload_expert_map(cuda_dev, "test startup upload map");

        LayerWeights {
            dev: cuda_dev,
            hc_attn_norm: dummy_tensor(cuda_dev),
            hc_attn_down_inject: dummy_tensor(cuda_dev),
            hc_attn_inject: None,
            hc_attn_up: dummy_tensor(cuda_dev),
            hc_ffn_norm: dummy_tensor(cuda_dev),
            hc_ffn_down_inject: dummy_tensor(cuda_dev),
            hc_ffn_inject: None,
            hc_ffn_up: dummy_tensor(cuda_dev),
            ple: None,
            mixer: MixerWeights::FullAttn(FullAttnWeights {
                attn_q: dummy_tensor(cuda_dev),
                attn_k: dummy_tensor(cuda_dev),
                attn_v: dummy_tensor(cuda_dev),
                attn_output: dummy_tensor(cuda_dev),
                attn_q_norm: dummy_tensor(cuda_dev),
                attn_k_norm: dummy_tensor(cuda_dev),
                qsa: None,
            }),
            ffn_gate_inp: dummy_tensor(cuda_dev),
            ffn_gate_exps: hot_gate,
            ffn_up_exps: hot_up,
            ffn_down_exps: hot_down,
            ffn_gate_inp_shexp: dummy_tensor(cuda_dev),
            ffn_gate_shexp: dummy_tensor(cuda_dev),
            ffn_up_shexp: dummy_tensor(cuda_dev),
            ffn_down_shexp: dummy_tensor(cuda_dev),
            hybrid_cold: Some(cold),
        }
    }

    fn verify_device_map_routing_and_weights(
        tag: &str,
        bridge: &HybridBridge,
        lw: &LayerWeights,
        stream: *mut c_void,
        qx_dummy: &DevBuf,
        nb_k: usize,
        gate_orig: &[Vec<u8>],
        up_orig: &[Vec<u8>],
        down_orig: &[Vec<u8>],
    ) {
        let hc = lw.hybrid_cold.as_ref().unwrap();
        let n_expert = hc.expert_map_host.len();
        hc.validate_expert_map();

        // 1. Read back the full device routing map and compare bit-for-bit with host map.
        let mut dev_map = vec![0i32; n_expert];
        cuda_check(unsafe { fc_set_device(bridge.cuda_dev) }, "test set_dev");
        cuda_check(
            unsafe {
                fc_memcpy_d2h(
                    dev_map.as_mut_ptr() as *mut c_void,
                    hc.expert_map_cuda.ptr,
                    std::mem::size_of_val(dev_map.as_slice()),
                )
            },
            "test read dev_map",
        );
        assert_eq!(
            dev_map, hc.expert_map_host,
            "[{tag}] device expert_map_cuda diverged from host map (n_expert={n_expert})"
        );

        // 2. Execute the real GPU routing kernel (`fc_moe_split_pack_tx_zc`) over EVERY expert 0..n_expert
        //    and verify both hot_ids (CUDA) and cold_ids (zero-copy TX) resolve each expert identically.
        let chunk_m = 8usize;
        let chunk_k = 8usize;
        let chunk_slots = chunk_m * chunk_k;
        assert_eq!(n_expert % chunk_slots, 0);
        let (off_cids, _off_cwts, _off_qx) = HybridBridge::tx_offsets(chunk_m, chunk_k);
        let mut gpu_routed_map = vec![0i32; n_expert];
        let mut eids_host = vec![0i32; chunk_slots];
        let ewts_host = vec![1.0f32; chunk_slots];
        let eids_dev = DevBuf::alloc(bridge.cuda_dev, chunk_slots * 4);
        let ewts_dev = DevBuf::upload(
            bridge.cuda_dev,
            unsafe { std::slice::from_raw_parts(ewts_host.as_ptr() as *const u8, chunk_slots * 4) },
        );
        let mut hot_ids_host = vec![0i32; chunk_slots];

        for base in (0..n_expert).step_by(chunk_slots) {
            for i in 0..chunk_slots {
                eids_host[i] = (base + i) as i32;
            }
            cuda_check(
                unsafe { fc_memcpy_h2d(eids_dev.ptr, eids_host.as_ptr() as *const c_void, chunk_slots * 4) },
                "test upload eids",
            );
            cuda_check(
                unsafe {
                    fc_moe_split_pack_tx_zc(
                        eids_dev.as_i32(),
                        ewts_dev.as_f32(),
                        hc.expert_map_cuda.as_i32(),
                        qx_dummy.ptr,
                        bridge.hot_ids_dev.as_i32_mut(),
                        bridge.tx_cuda_dev,
                        std::ptr::null_mut(),
                        chunk_m as c_int,
                        chunk_k as c_int,
                        nb_k as c_int,
                        bridge.tx_seq_dev.ptr as *mut u64,
                        stream,
                    )
                },
                "test fc_moe_split_pack_tx_zc",
            );
            cuda_check(unsafe { fc_stream_sync(stream) }, "test route sync");
            cuda_check(
                unsafe { fc_memcpy_d2h(hot_ids_host.as_mut_ptr() as *mut c_void, bridge.hot_ids_dev.ptr, chunk_slots * 4) },
                "test d2h hot_ids",
            );
            let cold_ids_slice = unsafe {
                std::slice::from_raw_parts(bridge.tx_host.as_ptr().add(off_cids).cast::<i32>(), chunk_slots)
            };
            for i in 0..chunk_slots {
                let eid = base + i;
                let h = hot_ids_host[i];
                let c = cold_ids_slice[i];
                if h >= 0 {
                    assert_eq!(c, -1, "[{tag}] expert {eid} routed to both hot={h} and cold={c}");
                    gpu_routed_map[eid] = h;
                } else {
                    assert!(c >= 0, "[{tag}] expert {eid} routed to neither hot nor cold (h={h}, c={c})");
                    gpu_routed_map[eid] = -(c + 1);
                }
            }
        }
        assert_eq!(
            gpu_routed_map, hc.expert_map_host,
            "[{tag}] GPU kernel routing result diverged from host map"
        );

        // 3. Using strictly the GPU-routed slots, read back EVERY expert's gate/up/down weight bytes
        //    from RTX 4080 (hot) or Radeon 8060S (cold) and verify exact byte equality with original weights!
        let bpe_g = gate_orig[0].len();
        let bpe_u = up_orig[0].len();
        let bpe_d = down_orig[0].len();
        let mut hot_g_all = vec![0u8; hc.n_hot * bpe_g];
        let mut hot_u_all = vec![0u8; hc.n_hot * bpe_u];
        let mut hot_d_all = vec![0u8; hc.n_hot * bpe_d];
        let mut cold_g_all = vec![0u8; hc.n_cold * bpe_g];
        let mut cold_u_all = vec![0u8; hc.n_cold * bpe_u];
        let mut cold_d_all = vec![0u8; hc.n_cold * bpe_d];

        cuda_check(unsafe { fc_memcpy_d2h(hot_g_all.as_mut_ptr() as *mut c_void, lw.ffn_gate_exps.buf.ptr, hot_g_all.len()) }, "d2h hot gate");
        cuda_check(unsafe { fc_memcpy_d2h(hot_u_all.as_mut_ptr() as *mut c_void, lw.ffn_up_exps.buf.ptr, hot_u_all.len()) }, "d2h hot up");
        cuda_check(unsafe { fc_memcpy_d2h(hot_d_all.as_mut_ptr() as *mut c_void, lw.ffn_down_exps.buf.ptr, hot_d_all.len()) }, "d2h hot down");
        hip_check(unsafe { fhc_memcpy_d2h(cold_g_all.as_mut_ptr() as *mut c_void, hc.gate_exps.ptr, cold_g_all.len()) }, "d2h cold gate");
        hip_check(unsafe { fhc_memcpy_d2h(cold_u_all.as_mut_ptr() as *mut c_void, hc.up_exps.ptr, cold_u_all.len()) }, "d2h cold up");
        hip_check(unsafe { fhc_memcpy_d2h(cold_d_all.as_mut_ptr() as *mut c_void, hc.down_exps.ptr, cold_d_all.len()) }, "d2h cold down");

        for eid in 0..n_expert {
            let slot = gpu_routed_map[eid];
            if slot >= 0 {
                let hs = slot as usize;
                assert_eq!(&hot_g_all[hs * bpe_g..(hs + 1) * bpe_g], gate_orig[eid].as_slice(), "[{tag}] gate weight mismatch for hot expert {eid} at slot {hs}");
                assert_eq!(&hot_u_all[hs * bpe_u..(hs + 1) * bpe_u], up_orig[eid].as_slice(), "[{tag}] up weight mismatch for hot expert {eid} at slot {hs}");
                assert_eq!(&hot_d_all[hs * bpe_d..(hs + 1) * bpe_d], down_orig[eid].as_slice(), "[{tag}] down weight mismatch for hot expert {eid} at slot {hs}");
            } else {
                let cs = (-slot - 1) as usize;
                assert_eq!(&cold_g_all[cs * bpe_g..(cs + 1) * bpe_g], gate_orig[eid].as_slice(), "[{tag}] gate weight mismatch for cold expert {eid} at slot {cs}");
                assert_eq!(&cold_u_all[cs * bpe_u..(cs + 1) * bpe_u], up_orig[eid].as_slice(), "[{tag}] up weight mismatch for cold expert {eid} at slot {cs}");
                assert_eq!(&cold_d_all[cs * bpe_d..(cs + 1) * bpe_d], down_orig[eid].as_slice(), "[{tag}] down weight mismatch for cold expert {eid} at slot {cs}");
            }
        }
    }

    fn run_rebalance_routing_regression(n_expert: usize, n_hot: usize) {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cuda_dev: c_int = 0;
        let embd = 2560usize;
        let inter = 640usize;
        let top_k = 10usize;
        let nb_k = embd / 32;
        let bpe = 4096usize;

        let mut bridge = HybridBridge::new(cuda_dev, 32, embd, inter, top_k);
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_set_device(cuda_dev) }, "test set_dev");
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "test stream_create");

        let gate_orig: Vec<Vec<u8>> = (0..n_expert).map(|e| expert_payload(1, e, bpe)).collect();
        let up_orig: Vec<Vec<u8>> = (0..n_expert).map(|e| expert_payload(2, e, bpe)).collect();
        let down_orig: Vec<Vec<u8>> = (0..n_expert).map(|e| expert_payload(3, e, bpe)).collect();

        let mut layers = vec![make_synthetic_layer(
            cuda_dev, n_expert, n_hot, bpe, bpe, bpe,
            GgmlType::Q4K, GgmlType::Q4K, GgmlType::Q5_1,
            &gate_orig, &up_orig, &down_orig,
        )];
        let qx_dummy = DevBuf::alloc_zero(cuda_dev, 8 * nb_k * 36);

        // Startup check
        verify_device_map_routing_and_weights(
            &format!("n={n_expert} startup"),
            &bridge, &layers[0], stream, &qx_dummy, nb_k,
            &gate_orig, &up_orig, &down_orig,
        );

        let mid = n_expert / 2;
        let mut hist = vec![0u32; n_expert];

        // Round 1: Spike BOTH lower-half cold experts and upper-half cold experts (including boundary & tail IDs)
        // so swaps cross both halves of the map!
        let r1_promote = [n_hot + 1, mid - 1, mid, mid + 1, mid + 40, n_expert - 2, n_expert - 1];
        for &e in &r1_promote {
            hist[e] += 500;
        }
        {
            let hb = layers[0].hybrid_cold.as_ref().unwrap().expert_hist_cuda.as_ref().unwrap();
            cuda_check(
                unsafe { fc_memcpy_h2d(hb.ptr, hist.as_ptr() as *const c_void, std::mem::size_of_val(hist.as_slice())) },
                "test upload hist r1",
            );
        }
        let (swaps1, _) = bridge.rebalance_experts(&mut layers, stream, 12);
        assert!(swaps1 >= r1_promote.len(), "expected >= {} swaps in round 1, got {swaps1}", r1_promote.len());
        {
            let map = &layers[0].hybrid_cold.as_ref().unwrap().expert_map_host;
            for &e in &r1_promote {
                assert!(map[e] >= 0, "round 1 expected expert {e} to become hot, got map[{e}]={}", map[e]);
            }
            assert!(
                (0..n_hot).any(|e| map[e] < 0),
                "round 1 expected at least one initial lower-half hot expert to demote to cold"
            );
        }
        verify_device_map_routing_and_weights(
            &format!("n={n_expert} round1"),
            &bridge, &layers[0], stream, &qx_dummy, nb_k,
            &gate_orig, &up_orig, &down_orig,
        );

        // Round 2: Promote previously demoted lower-half experts + new upper-half experts while letting
        // some Round-1 promoted upper-half experts demote back to cold!
        let demoted_lower: Vec<usize> = {
            let map = &layers[0].hybrid_cold.as_ref().unwrap().expert_map_host;
            (0..n_hot).filter(|&e| map[e] < 0).take(3).collect()
        };
        assert!(!demoted_lower.is_empty());
        let r2_upper = [mid + 2, mid + 77, n_expert - 3, n_expert - 4];
        for &e in &demoted_lower {
            hist[e] += 3000;
        }
        for &e in &r2_upper {
            hist[e] += 3000;
        }
        // Keep most original hot experts warm so previously promoted round-1 experts also rotate!
        for e in 0..n_hot {
            if layers[0].hybrid_cold.as_ref().unwrap().expert_map_host[e] >= 0 {
                hist[e] += 1500;
            }
        }
        {
            let hb = layers[0].hybrid_cold.as_ref().unwrap().expert_hist_cuda.as_ref().unwrap();
            cuda_check(
                unsafe { fc_memcpy_h2d(hb.ptr, hist.as_ptr() as *const c_void, std::mem::size_of_val(hist.as_slice())) },
                "test upload hist r2",
            );
        }
        let (swaps2, _) = bridge.rebalance_experts(&mut layers, stream, 12);
        assert!(swaps2 >= 4, "expected >= 4 swaps in round 2, got {swaps2}");
        verify_device_map_routing_and_weights(
            &format!("n={n_expert} round2"),
            &bridge, &layers[0], stream, &qx_dummy, nb_k,
            &gate_orig, &up_orig, &down_orig,
        );

        cuda_check(unsafe { fc_stream_destroy(stream) }, "test stream_destroy");
    }

    #[test]
    fn test_rebalance_routing_and_weights_256() {
        run_rebalance_routing_regression(256, 35);
    }

    #[test]
    fn test_rebalance_routing_and_weights_512() {
        run_rebalance_routing_regression(512, 35);
    }

    #[test]
    fn test_rebalance_512_hip_verify_and_prefill_e2e() {
        let _hip_guard = HIP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Exercises real Qwen3.8-Flash-Next shapes (512 experts, 35 hot / 477 cold, K=2560, inter=640, top_k=10,
        // Q4_K gate/up + Q5_1 down) across BOTH HIP verify (M=8) and HIP WMMA prefill (M=32) after cross-half swaps!
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cuda_dev: c_int = 0;
        let n_expert = 512usize;
        let n_hot = 35usize;
        let embd = 2560usize;
        let inter = 640usize;
        let top_k = 10usize;
        let nb_k = embd / 32;

        let bpe_gu = inter * (embd / 256) * 144; // Q4_K: 640 * 10 * 144 = 921,600 B
        let bpe_dn = embd * (inter / 32) * 24;   // Q5_1: 2560 * 20 * 24 = 1,228,800 B

        // Build valid non-zero quantized expert blocks (small deterministic scales + quants so outputs are
        // finite, distinct per expert, and exercise every multiply-accumulate path).
        let make_q4k_expert = |eid: usize, tag: u8| -> Vec<u8> {
            let mut buf = vec![0u8; bpe_gu];
            let scale_bits = half::f16::from_f32(0.0005 + 0.00001 * ((eid % 97) as f32)).to_le_bytes();
            let dmin_bits = half::f16::from_f32(0.0002).to_le_bytes();
            let q = (((eid as u8).wrapping_mul(7).wrapping_add(tag)) & 0x0F) | ((((eid as u8).wrapping_add(3)) & 0x0F) << 4);
            for blk in buf.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&scale_bits);
                blk[2..4].copy_from_slice(&dmin_bits);
                blk[4..16].fill(0x01);
                blk[16..144].fill(q);
            }
            buf
        };
        let make_q5_1_expert = |eid: usize| -> Vec<u8> {
            let mut buf = vec![0u8; bpe_dn];
            let d_bits = half::f16::from_f32(0.002 + 0.00002 * ((eid % 89) as f32)).to_le_bytes();
            let m_bits = half::f16::from_f32(-0.01).to_le_bytes();
            let q = (((eid as u8).wrapping_mul(11).wrapping_add(5)) & 0x0F) | ((((eid as u8).wrapping_add(9)) & 0x0F) << 4);
            for blk in buf.chunks_exact_mut(24) {
                blk[0..2].copy_from_slice(&d_bits);
                blk[2..4].copy_from_slice(&m_bits);
                blk[4..8].fill(0x55);
                blk[8..24].fill(q);
            }
            buf
        };

        let gate_orig: Vec<Vec<u8>> = (0..n_expert).map(|e| make_q4k_expert(e, 1)).collect();
        let up_orig: Vec<Vec<u8>> = (0..n_expert).map(|e| make_q4k_expert(e, 2)).collect();
        let down_orig: Vec<Vec<u8>> = (0..n_expert).map(make_q5_1_expert).collect();

        let mut bridge = HybridBridge::new(cuda_dev, 32, embd, inter, top_k);
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_set_device(cuda_dev) }, "e2e set_dev");
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "e2e stream_create");

        let mut layers = vec![make_synthetic_layer(
            cuda_dev, n_expert, n_hot, bpe_gu, bpe_gu, bpe_dn,
            GgmlType::Q4K, GgmlType::Q4K, GgmlType::Q5_1,
            &gate_orig, &up_orig, &down_orig,
        )];

        // Build valid Q8_1 input activations for M=32 tokens.
        let mut qx_host = vec![0u8; 32 * nb_k * 36];
        let d_q8 = half::f16::from_f32(0.02).to_le_bytes();
        let s_q8 = half::f16::from_f32(0.02 * 64.0).to_le_bytes();
        for (i, blk) in qx_host.chunks_exact_mut(36).enumerate() {
            blk[0..2].copy_from_slice(&d_q8);
            blk[2..4].copy_from_slice(&s_q8);
            let val = ((i % 5) as i8 + 1) as u8;
            blk[4..36].fill(val);
        }
        let qx_dev = DevBuf::upload(cuda_dev, &qx_host);

        // Helper to run cold MoE for a given batch of (expert_ids, expert_wts) via real CUDA pack -> HIP cold run.
        let run_cold = |bridge: &HybridBridge, lw: &LayerWeights, m: usize, eids: &[i32], ewts: &[f32]| -> (usize, Vec<f32>) {
            let hc = lw.hybrid_cold.as_ref().unwrap();
            let slots = m * top_k;
            assert_eq!(eids.len(), slots);
            assert_eq!(ewts.len(), slots);
            let eids_dev = DevBuf::upload(
                cuda_dev,
                unsafe { std::slice::from_raw_parts(eids.as_ptr() as *const u8, slots * 4) },
            );
            let ewts_dev = DevBuf::upload(
                cuda_dev,
                unsafe { std::slice::from_raw_parts(ewts.as_ptr() as *const u8, slots * 4) },
            );
            let n_cold_batch = if m <= 8 {
                cuda_check(
                    unsafe {
                        fc_moe_split_pack_tx_zc(
                            eids_dev.as_i32(), ewts_dev.as_f32(), hc.expert_map_cuda.as_i32(),
                            qx_dev.ptr, bridge.hot_ids_dev.as_i32_mut(), bridge.tx_cuda_dev,
                            std::ptr::null_mut(), m as c_int, top_k as c_int, nb_k as c_int,
                            bridge.tx_seq_dev.ptr as *mut u64, stream,
                        )
                    },
                    "e2e pack zc",
                );
                cuda_check(unsafe { fc_stream_sync(stream) }, "e2e zc sync");
                let packed = unsafe { bridge.tx_header() };
                (packed & 0xFFFF_FFFF) as usize
            } else {
                cuda_check(
                    unsafe {
                        fc_moe_split_pack_tx(
                            eids_dev.as_i32(), ewts_dev.as_f32(), hc.expert_map_cuda.as_i32(),
                            qx_dev.ptr, bridge.hot_ids_dev.as_i32_mut(), bridge.tx_dev.ptr, bridge.tx_host_ptr(),
                            std::ptr::null_mut(), m as c_int, top_k as c_int, nb_k as c_int,
                            bridge.ev_tx, stream,
                        )
                    },
                    "e2e pack dma",
                );
                cuda_check(unsafe { fc_event_sync(bridge.ev_tx) }, "e2e dma sync");
                unsafe { bridge.tx_cold_count() }
            };
            assert!(n_cold_batch > 0, "expected cold work for m={m}");
            let (off_cids, off_cwts, off_qx) = HybridBridge::tx_offsets(m, top_k);
            let base = bridge.tx_hip_dev as *const u8;
            hip_check(
                unsafe {
                    fhc_moe_cold_run_async(
                        hc.gate_exps.ptr, GgmlType::Q4K as c_int,
                        hc.up_exps.ptr, GgmlType::Q4K as c_int,
                        hc.down_exps.ptr, GgmlType::Q5_1 as c_int,
                        base.add(off_qx) as *const c_void,
                        base.add(off_cids) as *const i32,
                        base.add(off_cwts) as *const f32,
                        bridge.rx_hip_dev as *mut f32,
                        m as c_int, top_k as c_int, n_cold_batch as c_int,
                        embd as c_int, inter as c_int, embd as c_int,
                    )
                },
                "e2e fhc_moe_cold_run_async",
            );
            hip_check(unsafe { fhc_sync() }, "e2e fhc_sync");
            let out = unsafe { std::slice::from_raw_parts(bridge.rx_host.as_ptr().cast::<f32>(), m * embd) }.to_vec();
            for &v in &out {
                assert!(v.is_finite(), "non-finite cold MoE output for m={m}: {v}");
            }
            (n_cold_batch, out)
        };

        // Choose 10 cold experts spanning both halves (< 256 and >= 256) and measure baseline M=8 output
        // BEFORE rebalancing.
        let tracked_cold: [i32; 10] = [40, 100, 200, 255, 256, 300, 350, 400, 450, 511];
        let mut eids_m8 = Vec::with_capacity(8 * top_k);
        for _tok in 0..8 {
            eids_m8.extend_from_slice(&tracked_cold);
        }
        let ewts_m8 = vec![0.1f32; 8 * top_k];
        let (nc_before, out_before) = run_cold(&bridge, &layers[0], 8, &eids_m8, &ewts_m8);
        assert_eq!(nc_before, 80);
        let before_l2: f32 = out_before.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(before_l2 > 1e-3, "expected non-trivial cold MoE output, got L2={before_l2}");

        // Round 1 rebalance: promote upper-half experts [256, 300, 400, 511] + lower-half [40, 255] to hot,
        // demoting 6 initial hot experts (< 35) into their old cold slots!
        let mut hist = vec![0u32; n_expert];
        let promoted = [40usize, 255, 256, 300, 400, 511];
        for &e in &promoted {
            hist[e] += 1000;
        }
        {
            let hb = layers[0].hybrid_cold.as_ref().unwrap().expert_hist_cuda.as_ref().unwrap();
            cuda_check(unsafe { fc_memcpy_h2d(hb.ptr, hist.as_ptr() as *const c_void, hist.len() * 4) }, "e2e hist r1");
        }
        let (sw1, _) = bridge.rebalance_experts(&mut layers, stream, 12);
        assert!(sw1 >= promoted.len(), "expected >= {} swaps, got {sw1}", promoted.len());

        // Immediately run M=8 verify AND M=32 prefill mixing swapped lower-half (< 35, now cold!) AND
        // swapped upper-half (>= 256, now hot!) + remaining cold upper-half experts!
        // On 39e3f57, this exact batch aliased cold slots and caused the Radeon TCP read fault!
        let demoted_ids: Vec<i32> = {
            let map = &layers[0].hybrid_cold.as_ref().unwrap().expert_map_host;
            (0..n_hot).filter(|&e| map[e] < 0).map(|e| e as i32).collect()
        };
        assert_eq!(demoted_ids.len(), promoted.len());
        let mut eids_mix8 = Vec::with_capacity(8 * top_k);
        for tok in 0..8 {
            // Mix demoted lower-half experts, newly promoted upper-half experts, and untouched cold experts
            for k in 0..top_k {
                let eid = match k {
                    0..=3 => demoted_ids[(tok + k) % demoted_ids.len()],
                    4..=6 => promoted[(tok + k) % promoted.len()] as i32,
                    7 => 257 + (tok as i32),
                    8 => 350 + (tok as i32),
                    _ => 500 + (tok as i32),
                };
                eids_mix8.push(eid);
            }
        }
        let (_nc_mix8, _out_mix8) = run_cold(&bridge, &layers[0], 8, &eids_mix8, &ewts_m8);

        let mut eids_pf32 = Vec::with_capacity(32 * top_k);
        for tok in 0..32 {
            for k in 0..top_k {
                let eid = match k {
                    0..=2 => demoted_ids[(tok + k) % demoted_ids.len()],
                    3..=4 => promoted[(tok + k) % promoted.len()] as i32,
                    _ => ((tok * 13 + k * 47 + 250) % n_expert) as i32,
                };
                eids_pf32.push(eid);
            }
        }
        let ewts_pf32 = vec![0.1f32; 32 * top_k];
        let (_nc_pf32, _out_pf32) = run_cold(&bridge, &layers[0], 32, &eids_pf32, &ewts_pf32);

        // Round 2 rebalance: promote the demoted lower-half experts back to hot so `promoted` move BACK to cold
        // (potentially into different cold slots!), then re-run the original `tracked_cold` M=8 batch and assert
        // bit-for-bit identical output to `out_before`!
        for &e in &demoted_ids {
            hist[e as usize] += 5000;
        }
        for e in 0..n_hot {
            if layers[0].hybrid_cold.as_ref().unwrap().expert_map_host[e] >= 0 {
                hist[e] += 2500;
            }
        }
        {
            let hb = layers[0].hybrid_cold.as_ref().unwrap().expert_hist_cuda.as_ref().unwrap();
            cuda_check(unsafe { fc_memcpy_h2d(hb.ptr, hist.as_ptr() as *const c_void, hist.len() * 4) }, "e2e hist r2");
        }
        let (sw2, _) = bridge.rebalance_experts(&mut layers, stream, 12);
        assert!(sw2 >= promoted.len(), "expected round-2 demotion swaps >= {}, got {sw2}", promoted.len());
        {
            let map = &layers[0].hybrid_cold.as_ref().unwrap().expert_map_host;
            for &e in &tracked_cold {
                assert!(map[e as usize] < 0, "expected tracked expert {e} back in cold, got {}", map[e as usize]);
            }
        }
        let (nc_after, out_after) = run_cold(&bridge, &layers[0], 8, &eids_m8, &ewts_m8);
        assert_eq!(nc_after, nc_before);
        let max_diff = out_before.iter().zip(out_after.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-6,
            "cold MoE output changed after cross-half round-trip swaps! max_abs_diff={max_diff}"
        );

        cuda_check(unsafe { fc_stream_destroy(stream) }, "e2e stream_destroy");
    }

    #[test]
    #[should_panic(expected = "expert_map_cuda allocated bytes")]
    fn test_upload_expert_map_rejects_buffer_size_mismatch() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cuda_dev: c_int = 0;
        let n_hot = 35usize;
        let n_cold = 477usize;
        let mut map = vec![0i32; n_hot + n_cold];
        for i in 0..n_hot { map[i] = i as i32; }
        for i in 0..n_cold { map[n_hot + i] = -((i as i32) + 1); }

        let cold = HybridLayerCold {
            gate_exps: HipDevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            up_exps: HipDevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            down_exps: HipDevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            expert_map_cuda: DevBuf::alloc(cuda_dev, 256 * 4), // Deliberately undersized for 512 experts!
            expert_hist_cuda: None,
            expert_map_host: map,
            n_hot,
            n_cold,
        };
        cold.upload_expert_map(cuda_dev, "should panic");
    }

    #[test]
    #[should_panic(expected = "duplicate cold slot")]
    fn test_validate_expert_map_rejects_duplicate_slot() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cuda_dev: c_int = 0;
        let n_hot = 2usize;
        let n_cold = 2usize;
        let map = vec![0i32, 1i32, -1i32, -1i32]; // Duplicate cold slot 0!
        let cold = HybridLayerCold {
            gate_exps: HipDevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            up_exps: HipDevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            down_exps: HipDevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            expert_map_cuda: DevBuf::alloc(cuda_dev, std::mem::size_of_val(map.as_slice())),
            expert_hist_cuda: None,
            expert_map_host: map,
            n_hot,
            n_cold,
        };
        cold.validate_expert_map();
    }

    #[test]
    fn test_dma_prefill_clears_tx_seq_high_word_for_zc_verify() {
        let _hip_guard = HIP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Regression test for dirty recycled VRAM in tx_dev[4..8] after model unload/reload:
        // fc_moe_split_pack_tx (M > 8) must clear all 8 header bytes so subsequent M <= 8
        // zero-copy spin-waits never observe a stale high sequence word.
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cuda_dev: c_int = 0;
        let embd = 2560usize;
        let inter = 640usize;
        let top_k = 10usize;
        let nb_k = embd / 32;

        let bridge = HybridBridge::new(cuda_dev, 32, embd, inter, top_k);
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_set_device(cuda_dev) }, "tx_hdr set_dev");
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "tx_hdr stream_create");

        // Deliberately poison tx_dev with 0xFF (simulating recycled dirty VRAM after unload/reload)
        cuda_check(unsafe { crate::ffi::fc_memset(bridge.tx_dev.ptr, 0xFF, bridge.tx_dev.bytes) }, "tx_hdr poison");

        let mut map = vec![0i32; 512];
        for i in 0..35 { map[i] = i as i32; }
        for i in 35..512 { map[i] = -((i - 35) as i32 + 1); }
        let map_dev = DevBuf::upload(cuda_dev, unsafe { std::slice::from_raw_parts(map.as_ptr() as *const u8, map.len() * 4) });
        let qx_dev = DevBuf::alloc_zero(cuda_dev, 16 * nb_k * 36);
        let eids9 = vec![40i32; 9 * top_k];
        let ewts9 = vec![0.1f32; 9 * top_k];
        let eids9_dev = DevBuf::upload(cuda_dev, unsafe { std::slice::from_raw_parts(eids9.as_ptr() as *const u8, eids9.len() * 4) });
        let ewts9_dev = DevBuf::upload(cuda_dev, unsafe { std::slice::from_raw_parts(ewts9.as_ptr() as *const u8, ewts9.len() * 4) });

        // Run M=9 DMA path
        cuda_check(unsafe {
            fc_moe_split_pack_tx(
                eids9_dev.as_i32(), ewts9_dev.as_f32(), map_dev.as_i32(), qx_dev.ptr,
                bridge.hot_ids_dev.as_i32_mut(), bridge.tx_dev.ptr, bridge.tx_host_ptr(),
                std::ptr::null_mut(), 9, top_k as c_int, nb_k as c_int, bridge.ev_tx, stream,
            )
        }, "tx_hdr pack_tx");
        cuda_check(unsafe { fc_event_sync(bridge.ev_tx) }, "tx_hdr ev_sync");
        let hdr_after_dma = unsafe { bridge.tx_header() };
        assert_eq!(hdr_after_dma >> 32, 0, "DMA pack leaked non-zero high seq word: {hdr_after_dma:#x}");
        assert_eq!(hdr_after_dma & 0xFFFF_FFFF, 90);

        // Now run M=8 ZC path and verify exact sequence == 1
        let seq = bridge.tx_seq.fetch_add(1, Ordering::Relaxed) + 1;
        cuda_check(unsafe {
            fc_moe_split_pack_tx_zc(
                eids9_dev.as_i32(), ewts9_dev.as_f32(), map_dev.as_i32(), qx_dev.ptr,
                bridge.hot_ids_dev.as_i32_mut(), bridge.tx_cuda_dev,
                std::ptr::null_mut(), 8, top_k as c_int, nb_k as c_int,
                bridge.tx_seq_dev.ptr as *mut u64, stream,
            )
        }, "tx_hdr pack_zc");
        cuda_check(unsafe { fc_stream_sync(stream) }, "tx_hdr zc_sync");
        let hdr_after_zc = unsafe { bridge.tx_header() };
        assert_eq!(hdr_after_zc >> 32, seq);
        assert_eq!(hdr_after_zc & 0xFFFF_FFFF, 80);

        cuda_check(unsafe { fc_stream_destroy(stream) }, "tx_hdr stream_destroy");
    }

    #[test]
    fn test_cold_moe_q8_0_decode_verify_e2e() {
        let _guard = HIP_TEST_LOCK.lock().unwrap();
        let k_dim = 2048usize;
        let inter = 512usize;
        let n_dim = 2048usize;
        let top_k = 4usize;
        let n_cold = 6usize;

        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rng2: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_i8 = || -> i8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 33) % 21) as i8) - 10
        };
        let mut next_scale = || -> half::f16 {
            rng2 = rng2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = 0.004f32 + ((rng2 >> 40) & 0xFF) as f32 * (0.008f32 / 255.0f32);
            half::f16::from_f32(f)
        };

        let make_q8_0 = |n_rows: usize, cols: usize, next_i8: &mut dyn FnMut() -> i8, next_scale: &mut dyn FnMut() -> half::f16| -> (Vec<u8>, Vec<f32>) {
            let nb = cols / 32;
            let mut raw = vec![0u8; n_rows * nb * 34];
            let mut f32v = vec![0.0f32; n_rows * cols];
            for r in 0..n_rows {
                for b in 0..nb {
                    let off = (r * nb + b) * 34;
                    let d = next_scale();
                    let df = d.to_f32();
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for i in 0..32 {
                        let q = next_i8();
                        raw[off + 2 + i] = q as u8;
                        f32v[r * cols + b * 32 + i] = df * (q as f32);
                    }
                }
            }
            (raw, f32v)
        };

        let (wg_raw, wg_f) = make_q8_0(n_cold * inter, k_dim, &mut next_i8, &mut next_scale);
        let (wu_raw, wu_f) = make_q8_0(n_cold * inter, k_dim, &mut next_i8, &mut next_scale);
        let (wd_raw, wd_f) = make_q8_0(n_cold * n_dim, inter, &mut next_i8, &mut next_scale);

        hip_check(unsafe { fhc_init(64, k_dim as c_int, inter as c_int, top_k as c_int) }, "fhc_init q8");
        let wg_dev = HipDevBuf::upload(&wg_raw);
        let wu_dev = HipDevBuf::upload(&wu_raw);
        let wd_dev = HipDevBuf::upload(&wd_raw);
        let br = HybridBridge::new(0, 64, k_dim, inter, top_k);

        for m in [1usize, 2, 4, 8] {
            let (off_cids, off_cwts, off_qx) = HybridBridge::tx_offsets(m, top_k);
            let mut cids = vec![-1i32; m * top_k];
            let mut cwts = vec![0.0f32; m * top_k];
            for t in 0..m {
                cids[t * top_k + 0] = (t % n_cold) as i32;
                cwts[t * top_k + 0] = 0.6;
                cids[t * top_k + 1] = ((t + 2) % n_cold) as i32;
                cwts[t * top_k + 1] = 0.4;
            }
            let nb_k = k_dim / 32;
            let mut qx_bytes = vec![0u8; m * nb_k * 36];
            let mut x_deq = vec![0.0f32; m * k_dim];
            for t in 0..m {
                for b in 0..nb_k {
                    let off = (t * nb_k + b) * 36;
                    let d = half::f16::from_f32(0.015f32);
                    let df = d.to_f32();
                    let mut sum_q = 0i32;
                    for i in 0..32 {
                        let q = next_i8();
                        qx_bytes[off + 4 + i] = q as u8;
                        sum_q += q as i32;
                        x_deq[t * k_dim + b * 32 + i] = df * (q as f32);
                    }
                    let s_val = half::f16::from_f32(df * sum_q as f32);
                    qx_bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    qx_bytes[off + 2..off + 4].copy_from_slice(&s_val.to_le_bytes());
                }
            }

            let n_cold_slots = cids.iter().filter(|&&id| id >= 0).count() as c_int;
            unsafe {
                let tx = br.tx_host.as_ptr();
                std::ptr::copy_nonoverlapping(cids.as_ptr() as *const u8, tx.add(off_cids), cids.len() * 4);
                std::ptr::copy_nonoverlapping(cwts.as_ptr() as *const u8, tx.add(off_cwts), cwts.len() * 4);
                std::ptr::copy_nonoverlapping(qx_bytes.as_ptr(), tx.add(off_qx), qx_bytes.len());
                let base = br.tx_hip_dev as *const u8;
                hip_check(
                    fhc_moe_cold_run_async(
                        wg_dev.ptr, GgmlType::Q8_0 as c_int,
                        wu_dev.ptr, GgmlType::Q8_0 as c_int,
                        wd_dev.ptr, GgmlType::Q8_0 as c_int,
                        base.add(off_qx) as *const c_void,
                        base.add(off_cids) as *const i32,
                        base.add(off_cwts) as *const f32,
                        br.rx_hip_dev as *mut f32,
                        m as c_int, top_k as c_int, n_cold_slots,
                        n_dim as c_int, inter as c_int, k_dim as c_int,
                    ),
                    "q8_0 e2e run",
                );
                hip_check(fhc_sync(), "q8_0 e2e sync");
            }
            let got = unsafe { std::slice::from_raw_parts(br.rx_host.as_ptr().cast::<f32>(), m * n_dim) };

            let mut max_err = 0.0f32;
            for t in 0..m {
                let mut ref_out = vec![0.0f32; n_dim];
                for sl in 0..top_k {
                    let e = cids[t * top_k + sl];
                    if e < 0 { continue; }
                    let e = e as usize;
                    let w = cwts[t * top_k + sl];
                    let mut h = vec![0.0f32; inter];
                    for j in 0..inter {
                        let mut sg = 0.0f32;
                        let mut su = 0.0f32;
                        let rbase = (e * inter + j) * k_dim;
                        for kk in 0..k_dim {
                            let xv = x_deq[t * k_dim + kk];
                            sg += wg_f[rbase + kk] * xv;
                            su += wu_f[rbase + kk] * xv;
                        }
                        h[j] = (sg / (1.0 + (-sg).exp())) * su;
                    }
                    for j in 0..n_dim {
                        let mut sd = 0.0f32;
                        let dbase = (e * n_dim + j) * inter;
                        for ii in 0..inter {
                            sd += wd_f[dbase + ii] * h[ii];
                        }
                        ref_out[j] += w * sd;
                    }
                }
                for j in 0..n_dim {
                    let err = (got[t * n_dim + j] - ref_out[j]).abs();
                    if err > max_err { max_err = err; }
                }
            }
            assert!(max_err < 1e-3, "Q8_0 cold MoE mismatch at M={m}: max_err={max_err}");
        }
    }

    #[test]
    fn test_cold_moe_bf16_decode_verify_and_prefill_e2e() {
        let _hip_guard = HIP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Test real Qwen4 BF16 dimensions (K=2048, inter=512, N=2048) exercising vectorized uint4+LDS kernels!
        let mut br = HybridBridge::new(0, 32, 2048, 512, 2);
        let n_exp = 3usize;
        let n_dim = 2048usize;
        let inter = 512usize;
        let k_dim = 2048usize;
        let top_k = 2usize;

        let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let b = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        };
        let bf16_round = |v: f32| -> f32 { f32::from_bits(v.to_bits() & 0xFFFF_0000) };

        let mut wg = vec![0.0f32; n_exp * inter * k_dim];
        let mut wu = vec![0.0f32; n_exp * inter * k_dim];
        let mut wd = vec![0.0f32; n_exp * n_dim * inter];
        for (i, v) in wg.iter_mut().enumerate() { *v = bf16_round((((i * 17 + 3) % 29) as f32 - 14.0) * 0.03); }
        for (i, v) in wu.iter_mut().enumerate() { *v = bf16_round((((i * 23 + 7) % 31) as f32 - 15.0) * 0.03); }
        for (i, v) in wd.iter_mut().enumerate() { *v = bf16_round((((i * 13 + 5) % 23) as f32 - 11.0) * 0.03); }

        let wg_hip = HipDevBuf::upload(&f32_to_bf16_bytes(&wg));
        let wu_hip = HipDevBuf::upload(&f32_to_bf16_bytes(&wu));
        let wd_hip = HipDevBuf::upload(&f32_to_bf16_bytes(&wd));

        for &m in &[1usize, 6usize, 16usize] {
            let (off_cids, off_cwts, off_qx) = HybridBridge::tx_offsets(m, top_k);
            let mut cids = vec![0i32; m * top_k];
            let mut cwts = vec![0.0f32; m * top_k];
            for t in 0..m {
                cids[t * top_k + 0] = (t % n_exp) as i32;
                cids[t * top_k + 1] = if t % 3 == 0 { -1 } else { ((t + 1) % n_exp) as i32 };
                cwts[t * top_k + 0] = 0.6;
                cwts[t * top_k + 1] = 0.4;
            }
            let mut x_host = vec![0.0f32; m * k_dim];
            for (i, v) in x_host.iter_mut().enumerate() {
                *v = (((i * 11 + 1) % 19) as f32 - 9.0) * 0.1;
            }
            // Build exact Q8_1 blocks matching FcBlockQ8_1 (half2 ds, int8 qs[32])
            let nb_k = k_dim / 32;
            let mut qx_bytes = vec![0u8; m * nb_k * 36];
            let mut x_deq = vec![0.0f32; m * k_dim];
            for t in 0..m {
                for b in 0..nb_k {
                    let sl = &x_host[t * k_dim + b * 32 .. t * k_dim + (b + 1) * 32];
                    let amax = sl.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let d = half::f16::from_f32(amax / 127.0);
                    let df = d.to_f32();
                    let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                    let off = (t * nb_k + b) * 36;
                    let mut sum_q = 0i32;
                    for i in 0..32 {
                        let q = (sl[i] * inv).round().clamp(-127.0, 127.0) as i8;
                        qx_bytes[off + 4 + i] = q as u8;
                        sum_q += q as i32;
                        x_deq[t * k_dim + b * 32 + i] = df * (q as f32);
                    }
                    let s_val = half::f16::from_f32(df * sum_q as f32);
                    qx_bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    qx_bytes[off + 2..off + 4].copy_from_slice(&s_val.to_le_bytes());
                }
            }

            let n_cold = cids.iter().filter(|&&id| id >= 0).count() as c_int;
            unsafe {
                let tx = br.tx_host.as_ptr();
                std::ptr::copy_nonoverlapping(cids.as_ptr() as *const u8, tx.add(off_cids), cids.len() * 4);
                std::ptr::copy_nonoverlapping(cwts.as_ptr() as *const u8, tx.add(off_cwts), cwts.len() * 4);
                std::ptr::copy_nonoverlapping(qx_bytes.as_ptr(), tx.add(off_qx), qx_bytes.len());
                let base = br.tx_hip_dev as *const u8;
                hip_check(fhc_moe_cold_run_async(
                    wg_hip.ptr, GgmlType::Bf16 as c_int,
                    wu_hip.ptr, GgmlType::Bf16 as c_int,
                    wd_hip.ptr, GgmlType::Bf16 as c_int,
                    base.add(off_qx) as *const c_void,
                    base.add(off_cids) as *const i32,
                    base.add(off_cwts) as *const f32,
                    br.rx_hip_dev as *mut f32,
                    m as c_int, top_k as c_int, n_cold,
                    n_dim as c_int, inter as c_int, k_dim as c_int,
                ), "bf16 cold run");
                hip_check(fhc_sync(), "bf16 cold sync");
            }
            let got = unsafe { std::slice::from_raw_parts(br.rx_host.as_ptr().cast::<f32>(), m * n_dim) };

            // Exact CPU reference
            let mut max_err = 0.0f32;
            for t in 0..m {
                let mut ref_y = vec![0.0f32; n_dim];
                for sl in 0..top_k {
                    let e = cids[t * top_k + sl];
                    if e < 0 { continue; }
                    let e = e as usize;
                    let w = cwts[t * top_k + sl];
                    let mut h = vec![0.0f32; inter];
                    for j in 0..inter {
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        for k in 0..k_dim {
                            let xv = x_deq[t * k_dim + k];
                            g += wg[(e * inter + j) * k_dim + k] * xv;
                            u += wu[(e * inter + j) * k_dim + k] * xv;
                        }
                        h[j] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for j in 0..n_dim {
                        let mut d = 0.0f32;
                        for k in 0..inter {
                            d += wd[(e * n_dim + j) * inter + k] * h[k];
                        }
                        ref_y[j] += w * d;
                    }
                }
                for j in 0..n_dim {
                    max_err = max_err.max((got[t * n_dim + j] - ref_y[j]).abs());
                }
            }
            assert!(max_err < 1e-3, "BF16 cold MoE mismatch at M={m}: max_err={max_err}");
        }
        let _ = &mut br;
    }

    #[test]
    fn test_variable_layer_nhot_equalizes_and_respects_budget() {
        let n_layer = 48usize;
        let n_exp = 512usize;
        let base_n_hot = 181usize;
        let mut slot_bytes = vec![3_000_000usize; n_layer];
        for i in [0, 1, 2, 46, 47] { slot_bytes[i] = 3_500_000; }
        let avail: usize = slot_bytes.iter().map(|&b| b * base_n_hot).sum();
        let mut obs = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = if l == 21 || l == 22 { 31.0 } else if l == 15 || l == 31 { 79.0 } else { 55.0 };
            obs.push((base_n_hot, p));
        }
        let alloc = compute_variable_layer_nhot(base_n_hot, n_exp, avail, &slot_bytes, &obs).expect("should allocate");
        let used: usize = alloc.iter().zip(slot_bytes.iter()).map(|(&k, &b)| k * b).sum();
        assert!(used <= avail, "exceeded VRAM byte budget: {used} > {avail}");
        assert!(alloc[21] > base_n_hot + 40, "starved L21 should get far more slots: {}", alloc[21]);
        assert!(alloc[15] < base_n_hot - 30, "saturated L15 should donate slots: {}", alloc[15]);
        let flat_obs: Vec<(usize, f64)> = (0..n_layer).map(|l| (base_n_hot, 55.0 + (l % 5) as f64)).collect();
        assert!(compute_variable_layer_nhot(base_n_hot, n_exp, avail, &slot_bytes, &flat_obs).is_none());
    }
}
