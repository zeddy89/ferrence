use serde::Serialize;
use std::collections::VecDeque;
use std::fs;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const HEX_COUNT: usize = 640; // 40 layers x 16 cells (matches 640 of 10,240 shown)

#[derive(Clone, Serialize, Default)]
pub struct GpuInfo {
    pub index: usize,
    pub vendor: String, // "NVIDIA" | "AMD"
    pub name: String,
    pub short_name: String,
    pub is_integrated: bool,
    pub is_hot: bool,
    pub role: String,
    pub temp_c: f64,
    pub power_w: f64,
    pub power_limit_w: f64,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    pub util_pct: f64,
    pub link: String,
    pub driver: String,
    pub experts_held: usize,
}

#[derive(Clone, Serialize, Default)]
pub struct HardwareSnapshot {
    pub gpus: Vec<GpuInfo>,
    pub cpu_model: String,
    pub cpu_pct: f64,
    pub ram_used_gib: f64,
    pub ram_total_gib: f64,
}

#[derive(Clone, Serialize)]
pub struct ActiveRequestInfo {
    pub id: String,
    pub endpoint: String,
    pub model: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub max_tokens: usize,
    pub ctx_pos: usize,
    pub elapsed_s: f64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub dflash_accept: f64,
    pub dflash_draft_ms: f64,
    pub dflash_verify_ms: f64,
    pub temp: f32,
}

#[derive(Clone, Serialize)]
pub struct RecentRequest {
    pub time_hms: String,
    pub id: String,
    pub model: String,
    pub finish_reason: String,
    pub endpoint: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub prefill_s: f64,
    pub duration_s: f64,
    pub dflash_accept: f64,
    pub copy_hits: usize,
    pub hot_hit_pct: f64,
}

#[derive(Clone, Serialize)]
pub struct LogEntry {
    pub ts: String,
    pub level: String,  // "info" | "warn"
    pub source: String, // "engine" | "server" | "hybrid"
    pub msg: String,
}

#[derive(Clone, Serialize)]
pub struct LifecycleEvent {
    pub seq: u64,
    pub ts: String,
    pub kind: String, // "loading" | "loaded" | "unloaded" | "rebalance" | "error"
    pub title: String,
    pub detail: String,
}

#[derive(Clone, Serialize)]
pub struct DFlashSnapshot {
    pub enabled: bool,
    pub verify_mode: String,
    pub total_rounds: u64,
    pub total_commits: u64,
    pub copy_draft_hits: u64,
    pub avg_accept: f64,
    pub last_draft_ms: f64,
    pub last_verify_ms: f64,
    pub m_hist: [u64; 9],
}

#[derive(Clone, Serialize)]
pub struct PrefixCacheSnapshot {
    pub enabled: bool,
    pub max_mb: usize,
    pub entries: usize,
    pub used_mb: f64,
    pub hits_live: u64,
    pub hits_ckpt_fast: u64,
    pub hits_ckpt_full: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[derive(Clone, Serialize)]
pub struct ModelCatalogEntry {
    pub id: String,
    pub name: String,
    pub max_ctx: usize,
    pub status: String, // "loaded" | "loading" | "unloaded"
    pub has_dflash: bool,
    pub has_vision: bool,
}

#[derive(Clone, Serialize, Default)]
pub struct HybridTimingSnapshot {
    pub is_hybrid: bool,
    pub experts_per_layer: usize,
    pub hot_per_layer: usize,
    pub cold_per_layer: usize,
    pub hot_experts_total: usize,
    pub cold_experts_total: usize,
    pub total_experts: usize,
    pub hot_hit_pct: f64,
    pub cold_hit_pct: f64,
    pub zero_cold_pct: f64,
    pub ev_tx_ms: f64,
    pub hip_cold_ms: f64,
    pub cuda_enq_ms: f64,
    pub profiled: bool,
}

#[derive(Clone, Serialize)]
pub struct TelemetrySnapshot {
    pub version: String,
    pub host: String,
    pub mode: String, // "DUAL-HIP HYBRID" | "HYBRID CUDA+HIP" | "HIP" | "CUDA"
    pub model_name: String,
    pub active_model_id: Option<String>,
    pub loading_model_id: Option<String>,
    pub models: Vec<ModelCatalogEntry>,
    pub last_error: Option<String>,
    pub served_models: Vec<String>,
    pub kv_quant: String,
    pub max_ctx: usize,
    pub max_batch: usize,
    pub runtime: String,
    pub regime: String,
    pub status_detail: String,
    pub loading_elapsed_s: f64,
    pub last_event: Option<LifecycleEvent>,
    pub state: String, // "Idle" | "Prefilling" | "Generating" | "Thinking" | "Loading" | "Unloaded"
    pub uptime_s: f64,
    pub queue_depth: usize,
    pub live_decode_tps: f64,
    pub live_prefill_tps: f64,
    pub active: Option<ActiveRequestInfo>,
    pub last_request: Option<RecentRequest>,
    pub best_decode_tps: f64,
    pub best_prefill_tps: f64,
    pub decode_series: Vec<f64>,
    pub prefill_series: Vec<f64>,
    pub recent_requests: Vec<RecentRequest>,
    pub requests_served: u64,
    pub tokens_written: u64,
    pub prompt_tokens_total: u64,
    pub reused_from_cache_total: u64,
    pub time_reading_s: f64,
    pub time_generating_s: f64,
    pub avg_decode_tps: f64,
    pub avg_prefill_tps: f64,
    pub prefix_cache: PrefixCacheSnapshot,
    pub dflash: DFlashSnapshot,
    pub hybrid: HybridTimingSnapshot,
    pub hex_tiers: Vec<u8>, // 640 entries: 0 = 4080 Hot VRAM, 1 = 8060S Cold APU, 2 = CPU/RAM
    pub hex_heat: Vec<u8>,  // 640 entries: 0..255 live recency glow
    pub hardware: HardwareSnapshot,
    pub logs: Vec<LogEntry>,
    pub warn_count: usize,
    pub ticker_line: String,
}

pub struct TelemetryInner {
    pub started_at: Instant,
    pub host: String,
    pub mode: String,
    pub model_name: String,
    pub active_model_id: Option<String>,
    pub loading_model_id: Option<String>,
    pub models: Vec<ModelCatalogEntry>,
    pub last_error: Option<String>,
    pub served_models: Vec<String>,
    pub kv_quant: String,
    pub max_ctx: usize,
    pub max_batch: usize,
    pub runtime: String,
    pub status_detail: String,
    pub loading_started_at: Option<Instant>,
    pub event_seq: u64,
    pub last_event: Option<LifecycleEvent>,
    pub state: String,
    pub queue_depth: usize,
    pub live_decode_tps: f64,
    pub live_prefill_tps: f64,
    pub pending_prefill_peak: f64,
    pub active: Option<ActiveRequestInfo>,
    pub last_request: Option<RecentRequest>,
    pub best_decode_tps: f64,
    pub best_prefill_tps: f64,
    pub decode_series: VecDeque<f64>,
    pub prefill_series: VecDeque<f64>,
    pub recent_requests: VecDeque<RecentRequest>,
    pub requests_served: u64,
    pub tokens_written: u64,
    pub prompt_tokens_total: u64,
    pub reused_from_cache_total: u64,
    pub time_reading_s: f64,
    pub time_generating_s: f64,
    pub prefix_cache: PrefixCacheSnapshot,
    pub dflash: DFlashSnapshot,
    pub hybrid: HybridTimingSnapshot,
    pub hex_tiers: [u8; HEX_COUNT],
    pub hex_heat: [u8; HEX_COUNT],
    pub hardware: HardwareSnapshot,
    pub logs: VecDeque<LogEntry>,
    pub ticker_line: String,
}

pub struct TelemetryHandle {
    pub inner: Arc<Mutex<TelemetryInner>>,
}

impl Clone for TelemetryHandle {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

pub fn format_hms() -> String {
    // Local wall clock HH:MM:SS via /etc/localtime offset fallback to libc localtime_r
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    #[repr(C)]
    struct Tm {
        tm_sec: i32, tm_min: i32, tm_hour: i32, tm_mday: i32, tm_mon: i32, tm_year: i32,
        tm_wday: i32, tm_yday: i32, tm_isdst: i32, tm_gmtoff: i64, tm_zone: *const u8,
    }
    extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }
    let mut tm = Tm {
        tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 0, tm_mon: 0, tm_year: 0,
        tm_wday: 0, tm_yday: 0, tm_isdst: 0, tm_gmtoff: 0, tm_zone: std::ptr::null(),
    };
    unsafe { localtime_r(&secs, &mut tm); }
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

impl TelemetryHandle {
    pub fn new(
        host: String,
        mode: String,
        model_name: String,
        active_model_id: Option<String>,
        loading_model_id: Option<String>,
        models: Vec<ModelCatalogEntry>,
        served_models: Vec<String>,
        kv_quant: String,
        max_ctx: usize,
        max_batch: usize,
        prefix_cache_mb: usize,
        dflash_enabled: bool,
        verify_mode: String,
        hybrid: HybridTimingSnapshot,
        hex_tiers: [u8; HEX_COUNT],
        initial_state: &str,
    ) -> Self {
        let mut decode_series = VecDeque::with_capacity(64);
        let mut prefill_series = VecDeque::with_capacity(64);
        for _ in 0..60 {
            decode_series.push_back(0.0);
            prefill_series.push_back(0.0);
        }
        let hw = sample_hardware(None);
        let startup_msg = format!(
            "ready | {} | {} | ctx={} | KV={} | DFlash2={}",
            mode,
            model_name,
            max_ctx,
            kv_quant,
            if dflash_enabled { "ON" } else { "OFF" },
        );
        let mut logs = VecDeque::with_capacity(200);
        logs.push_back(LogEntry {
            ts: format_hms(),
            level: "info".into(),
            source: "engine".into(),
            msg: startup_msg.clone(),
        });

        let inner = Arc::new(Mutex::new(TelemetryInner {
            started_at: Instant::now(),
            host,
            mode: mode.clone(),
            model_name,
            active_model_id,
            loading_model_id,
            models,
            last_error: None,
            served_models,
            kv_quant,
            max_ctx,
            max_batch,
            runtime: detect_runtime(&mode),
            status_detail: startup_msg.clone(),
            loading_started_at: if initial_state == "Loading" { Some(Instant::now()) } else { None },
            event_seq: 0,
            last_event: None,
            state: initial_state.into(),
            queue_depth: 0,
            live_decode_tps: 0.0,
            live_prefill_tps: 0.0,
            pending_prefill_peak: 0.0,
            active: None,
            last_request: None,
            best_decode_tps: 0.0,
            best_prefill_tps: 0.0,
            decode_series,
            prefill_series,
            recent_requests: VecDeque::with_capacity(24),
            requests_served: 0,
            tokens_written: 0,
            prompt_tokens_total: 0,
            reused_from_cache_total: 0,
            time_reading_s: 0.0,
            time_generating_s: 0.0,
            prefix_cache: PrefixCacheSnapshot {
                enabled: prefix_cache_mb > 0,
                max_mb: prefix_cache_mb,
                entries: 0,
                used_mb: 0.0,
                hits_live: 0,
                hits_ckpt_fast: 0,
                hits_ckpt_full: 0,
                misses: 0,
                evictions: 0,
            },
            dflash: DFlashSnapshot {
                enabled: dflash_enabled,
                verify_mode,
                total_rounds: 0,
                total_commits: 0,
                copy_draft_hits: 0,
                avg_accept: 0.0,
                last_draft_ms: 0.0,
                last_verify_ms: 0.0,
                m_hist: [0; 9],
            },
            hybrid: hybrid.clone(),
            hex_tiers,
            hex_heat: [0; HEX_COUNT],
            hardware: hw,
            logs,
            ticker_line: format!("{}  engine  {}", format_hms(), startup_msg),
        }));

        // Background 1s ticker + 2s hardware sampler daemon thread
        let bg = Arc::clone(&inner);
        std::thread::spawn(move || {
            let mut prev_cpu = read_cpu_stat();
            let mut tick = 0u64;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                tick += 1;

                // Sample hardware every 2s outside the mutex!
                let hw_opt = if tick % 2 == 0 {
                    let cur_cpu = read_cpu_stat();
                    let cpu_pct = compute_cpu_pct(prev_cpu, cur_cpu);
                    prev_cpu = cur_cpu;
                    Some(sample_hardware(Some(cpu_pct)))
                } else {
                    None
                };

                let mut g = bg.lock().unwrap();
                let dec_val = if g.active.is_some() && (g.state.starts_with("Generating") || g.state == "Thinking") {
                    g.live_decode_tps
                } else {
                    0.0
                };
                if g.decode_series.len() >= 60 { g.decode_series.pop_front(); }
                g.decode_series.push_back((dec_val * 10.0).round() / 10.0);

                let pre_val = if g.pending_prefill_peak > 0.0 {
                    let v = g.pending_prefill_peak;
                    g.pending_prefill_peak = 0.0;
                    v
                } else if g.state == "Prefilling" {
                    g.live_prefill_tps
                } else {
                    0.0
                };
                if g.prefill_series.len() >= 60 { g.prefill_series.pop_front(); }
                g.prefill_series.push_back((pre_val * 10.0).round() / 10.0);

                // Smooth exponential decay of honeycomb recency brightness
                for h in g.hex_heat.iter_mut() {
                    if *h > 0 {
                        *h = ((*h as f32) * 0.78) as u8;
                    }
                }
                if let Some(hw) = hw_opt {
                    g.hardware = hw;
                }
            }
        });

        Self { inner }
    }

    pub fn set_loading(&self, id: &str, display_name: &str, reason: &str, catalog: Vec<ModelCatalogEntry>) {
        let mut g = self.inner.lock().unwrap();
        let prev = g.active_model_id.clone();
        g.state = "Loading".into();
        g.loading_model_id = Some(id.to_string());
        g.loading_started_at = Some(Instant::now());
        g.model_name = format!("Loading {display_name}...");
        g.models = catalog;
        g.last_error = None;
        g.live_decode_tps = 0.0;
        g.live_prefill_tps = 0.0;
        let detail = if let Some(p) = prev {
            format!("Switching {p} -> {id} ({reason}) · releasing VRAM & loading weights...")
        } else {
            format!("Loading {display_name} ({reason}) · mapping GGUF & uploading weights...")
        };
        g.status_detail = detail.clone();
        g.event_seq += 1;
        let ts = format_hms();
        g.last_event = Some(LifecycleEvent {
            seq: g.event_seq,
            ts: ts.clone(),
            kind: "loading".into(),
            title: format!("Switching model -> {display_name}"),
            detail: detail.clone(),
        });
        g.ticker_line = format!("{ts}  model  {detail}");
        if g.logs.len() >= 200 { g.logs.pop_front(); }
        g.logs.push_back(LogEntry { ts, level: "info".into(), source: "model".into(), msg: detail });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_loaded(
        &self,
        active_id: String,
        display_name: String,
        kv_quant: String,
        max_ctx: usize,
        max_batch: usize,
        prefix_cache_mb: usize,
        dflash_enabled: bool,
        verify_mode: String,
        hybrid: HybridTimingSnapshot,
        hex_tiers: [u8; HEX_COUNT],
        catalog: Vec<ModelCatalogEntry>,
    ) {
        let mut g = self.inner.lock().unwrap();
        g.active_model_id = Some(active_id);
        g.loading_model_id = None;
        g.model_name = display_name;
        g.kv_quant = kv_quant;
        g.max_ctx = max_ctx;
        g.max_batch = max_batch;
        g.state = "Idle".into();
        g.last_error = None;
        g.models = catalog;
        g.prefix_cache = PrefixCacheSnapshot {
            enabled: prefix_cache_mb > 0,
            max_mb: prefix_cache_mb,
            entries: 0,
            used_mb: 0.0,
            hits_live: 0,
            hits_ckpt_fast: 0,
            hits_ckpt_full: 0,
            misses: 0,
            evictions: 0,
        };
        g.dflash = DFlashSnapshot {
            enabled: dflash_enabled,
            verify_mode,
            total_rounds: 0,
            total_commits: 0,
            copy_draft_hits: 0,
            avg_accept: 0.0,
            last_draft_ms: 0.0,
            last_verify_ms: 0.0,
            m_hist: [0; 9],
        };
        let regime = compute_regime(&g.mode, &hybrid, "Idle");
        let epl = hybrid.experts_per_layer;
        let split_note = if hybrid.cold_per_layer == 0 && hybrid.hot_per_layer > 0 && (hybrid.is_hybrid || g.mode.contains("HYBRID")) {
            format!("{}/{} hot · 0 cold · GPU Graphs ON", hybrid.hot_per_layer, epl)
        } else if hybrid.is_hybrid && epl > 0 {
            format!("{}/{} hot + {} cold overflow", hybrid.hot_per_layer, epl, hybrid.cold_per_layer)
        } else {
            format!("{} experts/layer", epl)
        };
        g.loading_started_at = None;
        g.status_detail = format!("Ready · {regime} ({split_note}) · {}", g.runtime);
        g.hybrid = hybrid;
        g.hex_tiers = hex_tiers;
        g.hex_heat = [0; HEX_COUNT];
        let title = format!("Loaded {}", g.model_name);
        let detail = format!("{regime} · {split_note} · DFlash2={} · KV={}", if dflash_enabled { "ON" } else { "OFF" }, g.kv_quant);
        g.event_seq += 1;
        let ts = format_hms();
        g.last_event = Some(LifecycleEvent {
            seq: g.event_seq,
            ts,
            kind: "loaded".into(),
            title,
            detail,
        });
        drop(g);
        let hw = sample_hardware(None);
        let mut g2 = self.inner.lock().unwrap();
        g2.hardware = hw;
    }

    pub fn set_unloaded(&self, catalog: Vec<ModelCatalogEntry>) {
        let mut g = self.inner.lock().unwrap();
        g.active_model_id = None;
        g.loading_model_id = None;
        g.model_name = "No model loaded".into();
        g.state = "Unloaded".into();
        g.models = catalog;
        g.live_decode_tps = 0.0;
        g.live_prefill_tps = 0.0;
        g.active = None;
        g.dflash.enabled = false;
        g.prefix_cache.entries = 0;
        g.prefix_cache.used_mb = 0.0;
        g.hybrid = HybridTimingSnapshot { is_hybrid: g.hybrid.is_hybrid, ..Default::default() };
        g.hex_tiers = [0; HEX_COUNT];
        g.hex_heat = [0; HEX_COUNT];
        g.loading_started_at = None;
        g.status_detail = "Unloaded · GPU VRAM released".into();
        g.event_seq += 1;
        let ts = format_hms();
        g.last_event = Some(LifecycleEvent {
            seq: g.event_seq,
            ts,
            kind: "unloaded".into(),
            title: "Model unloaded".into(),
            detail: "GPU VRAM and host bridge memory released.".into(),
        });
        drop(g);
        let hw = sample_hardware(None);
        let mut g2 = self.inner.lock().unwrap();
        g2.hardware = hw;
    }

    pub fn set_load_error(&self, err: String, catalog: Vec<ModelCatalogEntry>) {
        let mut g = self.inner.lock().unwrap();
        g.loading_model_id = None;
        g.active_model_id = catalog.iter().find(|m| m.status == "loaded").map(|m| m.id.clone());
        g.loading_started_at = None;
        g.status_detail = format!("Error: {err}");
        g.event_seq += 1;
        let ts = format_hms();
        g.last_event = Some(LifecycleEvent {
            seq: g.event_seq,
            ts,
            kind: "error".into(),
            title: "Model load failed".into(),
            detail: err.clone(),
        });
        g.last_error = Some(err);
        g.models = catalog;
        g.state = if g.active_model_id.is_some() { "Idle".into() } else { "Unloaded".into() };
        if g.active_model_id.is_none() {
            g.model_name = "No model loaded".into();
        }
    }

    pub fn push_log(&self, level: &str, source: &str, msg: String) {
        let mut g = self.inner.lock().unwrap();
        let ts = format_hms();
        g.ticker_line = format!("{ts}  {source}  {msg}");
        if g.logs.len() >= 200 {
            g.logs.pop_front();
        }
        g.logs.push_back(LogEntry {
            ts,
            level: level.into(),
            source: source.into(),
            msg,
        });
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let g = self.inner.lock().unwrap();
        let avg_decode_tps = if g.time_generating_s > 0.01 {
            g.tokens_written as f64 / g.time_generating_s
        } else {
            0.0
        };
        let avg_prefill_tps = if g.time_reading_s > 0.01 {
            g.prompt_tokens_total.saturating_sub(g.reused_from_cache_total) as f64 / g.time_reading_s
        } else {
            0.0
        };
        let warn_count = g.logs.iter().filter(|l| l.level == "warn").count();
        let active = g.active_model_id.is_some() && !matches!(g.state.as_str(), "Loading" | "Unloaded");
        let hybrid = if active {
            g.hybrid.clone()
        } else {
            HybridTimingSnapshot { is_hybrid: g.hybrid.is_hybrid, ..Default::default() }
        };
        let dual_override = g.mode == "DUAL-HIP HYBRID"
            && ["FERRENCE_HOT_GPU", "FERRENCE_COLD_GPU"]
                .iter()
                .any(|key| std::env::var(key).is_ok_and(|value| value.parse::<i32>().is_ok()));
        let mut hardware = g.hardware.clone();
        hardware.place_experts(&g.mode, &hybrid, dual_override);
        TelemetrySnapshot {
            version: concat!("Ferrence ", env!("CARGO_PKG_VERSION")).into(),
            host: g.host.clone(),
            mode: g.mode.clone(),
            model_name: g.model_name.clone(),
            active_model_id: g.active_model_id.clone(),
            loading_model_id: g.loading_model_id.clone(),
            models: g.models.clone(),
            last_error: g.last_error.clone(),
            served_models: g.served_models.clone(),
            kv_quant: g.kv_quant.clone(),
            max_ctx: g.max_ctx,
            max_batch: g.max_batch,
            runtime: g.runtime.clone(),
            regime: compute_regime(&g.mode, &hybrid, &g.state),
            status_detail: g.status_detail.clone(),
            loading_elapsed_s: g.loading_started_at.map_or(0.0, |t| t.elapsed().as_secs_f64()),
            last_event: g.last_event.clone(),
            state: g.state.clone(),
            uptime_s: g.started_at.elapsed().as_secs_f64(),
            queue_depth: g.queue_depth,
            live_decode_tps: g.live_decode_tps,
            live_prefill_tps: g.live_prefill_tps,
            active: g.active.clone(),
            last_request: g.last_request.clone(),
            best_decode_tps: g.best_decode_tps,
            best_prefill_tps: g.best_prefill_tps,
            decode_series: g.decode_series.iter().copied().collect(),
            prefill_series: g.prefill_series.iter().copied().collect(),
            recent_requests: g.recent_requests.iter().cloned().collect(),
            requests_served: g.requests_served,
            tokens_written: g.tokens_written,
            prompt_tokens_total: g.prompt_tokens_total,
            reused_from_cache_total: g.reused_from_cache_total,
            time_reading_s: g.time_reading_s,
            time_generating_s: g.time_generating_s,
            avg_decode_tps,
            avg_prefill_tps,
            prefix_cache: g.prefix_cache.clone(),
            dflash: g.dflash.clone(),
            hybrid,
            hex_tiers: if active { g.hex_tiers.to_vec() } else { vec![0; HEX_COUNT] },
            hex_heat: if active { g.hex_heat.to_vec() } else { vec![0; HEX_COUNT] },
            hardware,
            logs: g.logs.iter().cloned().collect(),
            warn_count,
            ticker_line: g.ticker_line.clone(),
        }
    }
}

fn read_cpu_stat() -> (u64, u64) {
    if let Ok(txt) = fs::read_to_string("/proc/stat") {
        if let Some(line) = txt.lines().next() {
            let vals: Vec<u64> = line
                .split_whitespace()
                .skip(1)
                .filter_map(|s| s.parse().ok())
                .collect();
            if vals.len() >= 4 {
                let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
                let total: u64 = vals.iter().sum();
                return (idle, total);
            }
        }
    }
    (0, 0)
}

fn compute_cpu_pct(prev: (u64, u64), cur: (u64, u64)) -> f64 {
    let dt = cur.1.saturating_sub(prev.1);
    let di = cur.0.saturating_sub(prev.0);
    if dt == 0 {
        0.0
    } else {
        (100.0 * (dt.saturating_sub(di)) as f64 / dt as f64).clamp(0.0, 100.0)
    }
}

fn read_cpu_model() -> String {
    if let Ok(txt) = fs::read_to_string("/proc/cpuinfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    return val.trim().to_string();
                }
            }
        }
    }
    "Unknown CPU".into()
}

fn read_ram_gib() -> (f64, f64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    if let Ok(txt) = fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(v) = line.strip_prefix("MemTotal:") {
                total_kb = v.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("MemAvailable:") {
                avail_kb = v.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            }
        }
    }
    let tot = total_kb as f64 / (1024.0 * 1024.0);
    let used = total_kb.saturating_sub(avail_kb) as f64 / (1024.0 * 1024.0);
    (used, tot)
}

fn read_u64_file(path: &str) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

// Sampling is asynchronous. Resolve placement only when creating the API
// snapshot so an old hardware poll cannot restore a previous model's roles.
impl HardwareSnapshot {
    fn place_experts(&mut self, mode: &str, hyb: &HybridTimingSnapshot, dual_override: bool) {
        for gpu in &mut self.gpus {
            gpu.is_hot = false;
            gpu.experts_held = 0;
            gpu.role = if gpu.is_integrated {
                "Standby APU"
            } else {
                "Standby GPU"
            }
            .into();
        }
        if hyb.total_experts == 0 {
            return;
        }

        // nvidia-smi and DRM inventory positions are not runtime device IDs.
        // Attribute a tier only when exactly one device can own it.
        let ambiguous_dual = mode == "DUAL-HIP HYBRID"
            && (dual_override
                || (hyb.cold_experts_total > 0
                    && self.gpus.iter().filter(|g| g.vendor == "AMD").count() < 2));
        if ambiguous_dual {
            // Explicit HIP ordinals may reverse the default discrete/APU
            // split. A single visible adapter cannot identify both workers.
            for gpu in self.gpus.iter_mut().filter(|g| g.vendor == "AMD") {
                gpu.role = "Placement unconfirmed".into();
            }
            return;
        }
        let mut assign =
            |vendor: &str, integrated: Option<bool>, hot: bool, count: usize, label: &str| {
                if count == 0 {
                    return;
                }
                let matches = |g: &GpuInfo| {
                    g.vendor == vendor && integrated.map_or(true, |apu| g.is_integrated == apu)
                };
                let unique = self.gpus.iter().filter(|g| matches(g)).count() == 1;
                for gpu in self.gpus.iter_mut().filter(|g| matches(g)) {
                    if unique {
                        gpu.is_hot = hot;
                        gpu.experts_held = count;
                        gpu.role = label.into();
                    } else {
                        gpu.role = "Placement unconfirmed".into();
                    }
                }
            };
        let hot = hyb.hot_experts_total;
        let cold = hyb.cold_experts_total;
        let hot_role = "Hot Experts · Spine · KV · DFlash2";
        match mode {
            "HIP" => assign(
                "AMD",
                None,
                true,
                hyb.total_experts,
                &format!("Primary {} Inference", detect_hip_runtime()),
            ),
            "CUDA" => assign("NVIDIA", None, true, hyb.total_experts, "CUDA Inference"),
            "HYBRID CUDA+HIP" => {
                assign("NVIDIA", None, true, hot, hot_role);
                assign("AMD", None, false, cold, "Cold MoE Worker");
            }
            "DUAL-HIP HYBRID" => {
                let role = if cold == 0 {
                    "All-Hot Single-GPU · Spine · KV · DFlash2 (HIP Graphs)"
                } else {
                    hot_role
                };
                assign("AMD", Some(false), true, hot, role);
                assign(
                    "AMD",
                    Some(true),
                    false,
                    cold,
                    "Cold MoE Worker · Unified RAM",
                );
            }
            _ => {}
        }
    }
}

fn amd_is_integrated(pci_id: &str, vram: u64, gtt: u64) -> bool {
    matches!(pci_id, "0x1586" | "0x164e") || (vram > 0 && vram <= 8 << 30 && gtt >= 32 << 30)
}

fn sample_hardware(cpu_pct_opt: Option<f64>) -> HardwareSnapshot {
    let mut gpus = Vec::new();
    let mut idx = 0usize;

    // 1. Poll NVIDIA GPUs via nvidia-smi (if present & online)
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,temperature.gpu,power.draw,power.limit,memory.used,memory.total,utilization.gpu,pcie.link.gen.current,pcie.link.width.current,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for line in stdout.lines() {
                let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if cols.len() >= 10 {
                    let name = cols[0].replace("NVIDIA GeForce ", "");
                    let temp_c: f64 = cols[1].parse().unwrap_or(0.0);
                    let power_w: f64 = cols[2].parse().unwrap_or(0.0);
                    let power_limit_w: f64 = cols[3].parse().unwrap_or(0.0);
                    let vram_used_gib: f64 = cols[4].parse::<f64>().unwrap_or(0.0) / 1024.0;
                    let vram_total_gib: f64 = cols[5].parse::<f64>().unwrap_or(0.0) / 1024.0;
                    let util_pct: f64 = cols[6].parse().unwrap_or(0.0);
                    let gen = cols[7];
                    let width = cols[8];
                    let driver = format!("NVIDIA {} · CUDA 13.5", cols[9]);
                    let link = if gen == "4" && width == "4" {
                        "TB5 · Gen4 x4".into()
                    } else {
                        format!("Gen{gen} x{width}")
                    };
                    let short_name = name.replace("NVIDIA ", "");
                    gpus.push(GpuInfo {
                        index: idx,
                        vendor: "NVIDIA".into(),
                        name,
                        short_name,
                        temp_c,
                        power_w,
                        power_limit_w,
                        vram_used_gib,
                        vram_total_gib,
                        util_pct,
                        link,
                        driver,
                        ..Default::default()
                    });
                    idx += 1;
                }
            }
        }
    }

    // 2. Poll AMD ROCm/libhrx GPUs via /sys/class/drm/card*/device (distinguishes discrete R9700/7900 vs integrated 8060S APU!)
    let hip_rt = detect_hip_runtime();
    if let Ok(rd) = fs::read_dir("/sys/class/drm") {
        let mut cards: Vec<String> = rd
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with("card") && !n.contains('-'))
            .collect();
        cards.sort();
        for card in cards {
            let dev = format!("/sys/class/drm/{card}/device");
            let vendor = fs::read_to_string(format!("{dev}/vendor")).unwrap_or_default();
            if vendor.trim() != "0x1002" {
                continue;
            }
            let pci_id = fs::read_to_string(format!("{dev}/device"))
                .unwrap_or_default()
                .trim()
                .to_lowercase();
            let vram_u = read_u64_file(&format!("{dev}/mem_info_vram_used")).unwrap_or(0);
            let vram_t = read_u64_file(&format!("{dev}/mem_info_vram_total")).unwrap_or(0);
            let gtt_u = read_u64_file(&format!("{dev}/mem_info_gtt_used")).unwrap_or(0);
            let gtt_t = read_u64_file(&format!("{dev}/mem_info_gtt_total")).unwrap_or(0);
            let busy = read_u64_file(&format!("{dev}/gpu_busy_percent")).unwrap_or(0) as f64;
            let mut temp_c = 0.0;
            let mut power_w = 0.0;
            let mut power_limit_w = 0.0;
            if let Ok(hrd) = fs::read_dir(format!("{dev}/hwmon")) {
                for he in hrd.flatten() {
                    let hp = he.path();
                    if let Some(t) = read_u64_file(&format!("{}/temp1_input", hp.display())) {
                        temp_c = t as f64 / 1000.0;
                    }
                    if let Some(p) = read_u64_file(&format!("{}/power1_average", hp.display()))
                        .or_else(|| read_u64_file(&format!("{}/power1_input", hp.display())))
                    {
                        power_w = p as f64 / 1_000_000.0;
                    }
                    if let Some(cap) = read_u64_file(&format!("{}/power1_cap", hp.display())) {
                        power_limit_w = cap as f64 / 1_000_000.0;
                    }
                }
            }

            let is_apu = amd_is_integrated(&pci_id, vram_t, gtt_t);
            let (name, short_name, arch, link, default_cap) = match pci_id.as_str() {
                "0x1586" => ("Radeon 8060S (gfx1151)".into(), "8060S".into(), "RDNA 3.5", "Unified LPDDR5X · 233 GB/s".into(), 120.0),
                "0x7551" => ("Radeon AI PRO R9700 (gfx1201)".into(), "R9700".into(), "RDNA 4", "GDDR6 · 576 GB/s".into(), 300.0),
                "0x7550" => ("Radeon RX 9070 XT (gfx1201)".into(), "RX 9070 XT".into(), "RDNA 4", "GDDR6 · 640 GB/s".into(), 304.0),
                "0x744c" => ("Radeon RX 7900 XT/XTX (gfx1100)".into(), "RX 7900".into(), "RDNA 3", "GDDR6 · 800 GB/s".into(), 315.0),
                _ => {
                    let prod = fs::read_to_string(format!("{dev}/product_name"))
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| if is_apu { "AMD Radeon APU".into() } else { format!("AMD GPU ({pci_id})") });
                    let short = if is_apu { "AMD APU".into() } else { "AMD GPU".into() };
                    let link = if is_apu { "Unified RAM" } else { "Discrete VRAM" };
                    (prod, short, if is_apu { "RDNA APU" } else { "RDNA" }, link.into(), if is_apu { 0.0 } else { 250.0 })
                }
            };
            if power_limit_w <= 0.0 { power_limit_w = default_cap; }

            let (used_gib, tot_gib) = if is_apu {
                (
                    (vram_u + gtt_u) as f64 / (1024.0 * 1024.0 * 1024.0),
                    (vram_t + gtt_t) as f64 / (1024.0 * 1024.0 * 1024.0),
                )
            } else {
                (
                    vram_u as f64 / (1024.0 * 1024.0 * 1024.0),
                    vram_t as f64 / (1024.0 * 1024.0 * 1024.0),
                )
            };

            gpus.push(GpuInfo {
                index: idx,
                vendor: "AMD".into(),
                name,
                short_name,
                is_integrated: is_apu,
                temp_c,
                power_w,
                power_limit_w,
                vram_used_gib: used_gib,
                vram_total_gib: tot_gib,
                util_pct: busy,
                link,
                driver: format!("{hip_rt} · {arch}"),
                ..Default::default()
            });
            idx += 1;
        }
    }

    let (ram_used_gib, ram_total_gib) = read_ram_gib();
    HardwareSnapshot {
        gpus,
        cpu_model: read_cpu_model(),
        cpu_pct: cpu_pct_opt.unwrap_or(0.0),
        ram_used_gib,
        ram_total_gib,
    }
}

fn detect_hip_runtime() -> &'static str {
    use std::sync::OnceLock;
    static RT: OnceLock<&'static str> = OnceLock::new();
    *RT.get_or_init(|| {
        if let Ok(maps) = fs::read_to_string("/proc/self/maps") {
            if maps.contains("hrx-install") || maps.contains("libhrx") {
                return "libhrx";
            }
        }
        "ROCm HIP"
    })
}

fn detect_runtime(mode: &str) -> String {
    let hip = detect_hip_runtime();
    if mode.contains("DUAL-HIP") || mode == "HIP" {
        hip.to_string()
    } else if mode.contains("HYBRID") {
        format!("CUDA + {hip}")
    } else {
        "CUDA".to_string()
    }
}

fn compute_regime(mode: &str, hyb: &HybridTimingSnapshot, state: &str) -> String {
    if state == "Loading" {
        return "Loading".into();
    }
    if state == "Unloaded" || hyb.total_experts == 0 {
        return "Unloaded".into();
    }
    if hyb.cold_per_layer == 0 && hyb.hot_per_layer > 0 && (hyb.is_hybrid || mode.contains("HYBRID")) {
        "All-Hot Single-GPU".into()
    } else if hyb.is_hybrid {
        if mode.contains("DUAL-HIP") {
            "Dual-HIP Overflow".into()
        } else {
            "Hybrid Overflow".into()
        }
    } else {
        "Single GPU".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only synthetic inventory and placement facts. No GPU runtime is needed.
    fn inventory(devices: &[(&str, bool)]) -> HardwareSnapshot {
        let gpus = devices
            .iter()
            .enumerate()
            .map(|(index, &(vendor, is_integrated))| GpuInfo {
                index,
                vendor: vendor.into(),
                is_integrated,
                ..Default::default()
            })
            .collect();
        HardwareSnapshot {
            gpus,
            ..Default::default()
        }
    }

    fn model(cold: usize) -> HybridTimingSnapshot {
        HybridTimingSnapshot {
            is_hybrid: cold > 0,
            total_experts: 10240,
            hot_experts_total: 10240 - cold,
            cold_experts_total: cold,
            ..Default::default()
        }
    }

    fn standby(gpu: &GpuInfo) {
        assert!(!gpu.is_hot);
        assert_eq!(gpu.experts_held, 0);
        assert!(gpu.role.starts_with("Standby"), "{}", gpu.role);
    }

    fn unconfirmed(gpu: &GpuInfo) {
        assert!(!gpu.is_hot);
        assert_eq!(gpu.experts_held, 0);
        assert_eq!(gpu.role, "Placement unconfirmed");
    }

    #[test]
    fn unloaded_builds_clear_previous_placements() {
        let mut hw = inventory(&[("NVIDIA", false), ("NVIDIA", false), ("AMD", true)]);
        for mode in ["HIP", "DUAL-HIP HYBRID", "HYBRID CUDA+HIP", "CUDA"] {
            hw.place_experts("HIP", &model(0), false);
            assert!(hw.gpus[2].is_hot);
            let empty = HybridTimingSnapshot {
                is_hybrid: mode.contains("HYBRID"),
                ..Default::default()
            };
            hw.place_experts(mode, &empty, false);
            hw.gpus.iter().for_each(standby);
        }
    }

    #[test]
    fn hip_does_not_use_detected_nvidia_cards() {
        assert!(amd_is_integrated("0x164e", 512 << 20, 4 << 30));
        assert!(amd_is_integrated("0x1586", 64 << 30, 64 << 30));
        assert!(!amd_is_integrated("0x7551", 32 << 30, 32 << 30));
        let mut hw = inventory(&[("NVIDIA", false), ("NVIDIA", false), ("AMD", true)]);
        hw.place_experts("HIP", &model(0), false);
        standby(&hw.gpus[0]);
        standby(&hw.gpus[1]);
        assert!(hw.gpus[2].is_hot);
        assert_eq!(hw.gpus[2].experts_held, 10240);
    }

    #[test]
    fn dual_hip_uses_the_discrete_amd_and_apu_in_either_order() {
        for (hot, cold) in [(0, 2), (2, 0)] {
            let mut hw = inventory(&[("AMD", cold == 0), ("NVIDIA", false), ("AMD", cold == 2)]);
            hw.place_experts("DUAL-HIP HYBRID", &model(2240), false);
            standby(&hw.gpus[1]);
            assert!(hw.gpus[hot].is_hot);
            assert_eq!(hw.gpus[hot].experts_held, 8000);
            assert!(!hw.gpus[cold].is_hot);
            assert_eq!(hw.gpus[cold].experts_held, 2240);
            hw.place_experts("DUAL-HIP HYBRID", &model(0), false);
            standby(&hw.gpus[cold]);
            assert_eq!(hw.gpus[hot].experts_held, 10240);

            // Explicit runtime ordinals cannot be decoded from DRM order.
            hw.place_experts("DUAL-HIP HYBRID", &model(2240), true);
            unconfirmed(&hw.gpus[hot]);
            unconfirmed(&hw.gpus[cold]);
        }
    }

    #[test]
    fn dual_hip_does_not_assign_a_second_worker_to_a_lone_apu() {
        let mut hw = inventory(&[("NVIDIA", false), ("NVIDIA", false), ("AMD", true)]);
        hw.place_experts("DUAL-HIP HYBRID", &model(2240), false);
        standby(&hw.gpus[0]);
        standby(&hw.gpus[1]);
        unconfirmed(&hw.gpus[2]);
    }

    #[test]
    fn cuda_hip_keeps_confirmed_cold_assignment_when_hot_is_ambiguous() {
        let mut hw = inventory(&[("AMD", true), ("NVIDIA", false)]);
        hw.place_experts("HYBRID CUDA+HIP", &model(2240), false);
        assert!(hw.gpus[1].is_hot);
        assert_eq!(hw.gpus[1].experts_held, 8000);
        assert_eq!(hw.gpus[0].experts_held, 2240);

        for (mode, vendor) in [("HYBRID CUDA+HIP", "NVIDIA"), ("DUAL-HIP HYBRID", "AMD")] {
            let mut hw = inventory(&[("AMD", true), (vendor, false), (vendor, false)]);
            hw.place_experts(mode, &model(2240), false);
            assert_eq!(hw.gpus[0].experts_held, 2240);
            unconfirmed(&hw.gpus[1]);
            unconfirmed(&hw.gpus[2]);
        }
    }
}
