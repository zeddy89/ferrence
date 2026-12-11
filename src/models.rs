use crate::cache::PrefixCache;
use crate::dflash::DFlash2Drafter;
use crate::engine::Qwen4Engine;
use crate::ffi::{fc_device_count, fc_device_sync, fc_release_prefill_scratch};
use crate::gguf::{GgufModel, Qwen4HParams};
use crate::telemetry::{HybridTimingSnapshot, ModelCatalogEntry, HEX_COUNT};
use crate::tokenizer::BpeTokenizer;
use crate::vision::VisionEncoder;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub name: Option<String>,
    pub model: PathBuf,
    #[serde(default)]
    pub ple: Option<PathBuf>,
    #[serde(default)]
    pub dflash: Option<PathBuf>,
    #[serde(default)]
    pub mmproj: Option<PathBuf>,
    #[serde(default)]
    pub draft_vocab: Option<usize>,
    #[serde(default)]
    pub expert_profile: Option<PathBuf>,
    #[serde(default)]
    pub hot_experts: Option<usize>,
    #[serde(default)]
    pub max_ctx: Option<usize>,
    #[serde(default)]
    pub max_batch: Option<usize>,
    #[serde(default)]
    pub kv_quant: Option<String>,
    #[serde(default)]
    pub verify_m: Option<String>,
    #[serde(default)]
    pub adapt_gamma: Option<f32>,
    #[serde(default)]
    pub prefix_cache_mb: Option<usize>,
    #[serde(default)]
    pub split_layer: Option<usize>,
    #[serde(default)]
    pub reverse_stages: Option<bool>,
}

impl ModelSpec {
    pub fn display_name(&self) -> String {
        if let Some(ref n) = self.name {
            if !n.trim().is_empty() {
                return n.clone();
            }
        }
        derive_display_name(&self.model)
    }
}

pub fn derive_display_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .split("-00001-of-")
        .next()
        .unwrap_or("model")
        .to_string()
}

#[derive(Debug, Deserialize)]
struct ModelsConfigFile {
    #[serde(default)]
    default_model: Option<String>,
    models: Vec<ModelSpec>,
}

#[derive(Clone, Debug)]
pub struct ServerDefaults {
    pub max_ctx: usize,
    pub max_batch: usize,
    pub kv_quant: String,
    pub verify_m: String,
    pub adapt_gamma: f32,
    pub prefix_cache_mb: usize,
    pub draft_vocab: usize,
    pub hot_experts: usize,
    pub split_layer: usize,
    pub reverse_stages: bool,
    pub use_graphs: bool,
    pub use_l2_persist: bool,
}

#[derive(Clone, Debug)]
pub struct ModelRegistry {
    pub default_model: Option<String>,
    pub models: Vec<ModelSpec>,
    pub defaults: ServerDefaults,
}

impl ModelRegistry {
    pub fn from_file(path: &Path, defaults: ServerDefaults) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read models config {}", path.display()))?;
        let cfg: ModelsConfigFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse models config {}", path.display()))?;
        anyhow::ensure!(!cfg.models.is_empty(), "models config {} has empty models list", path.display());

        let mut seen = std::collections::HashSet::new();
        for m in &cfg.models {
            anyhow::ensure!(!m.id.trim().is_empty(), "model entry has empty id");
            let low = m.id.to_ascii_lowercase();
            anyhow::ensure!(seen.insert(low), "duplicate model id '{}' in {}", m.id, path.display());
            anyhow::ensure!(
                m.model.exists(),
                "model '{}' path does not exist: {}",
                m.id,
                m.model.display()
            );
            if let Some(ref df) = m.dflash {
                anyhow::ensure!(
                    df.exists(),
                    "model '{}' dflash path does not exist: {}",
                    m.id,
                    df.display()
                );
            }
        }

        let default_model = match cfg.default_model {
            Some(ref d) => {
                anyhow::ensure!(
                    cfg.models.iter().any(|m| m.id.eq_ignore_ascii_case(d)),
                    "default_model '{}' not found in {}",
                    d,
                    path.display()
                );
                Some(d.clone())
            }
            None => Some(cfg.models[0].id.clone()),
        };

        Ok(Self {
            default_model,
            models: cfg.models,
            defaults,
        })
    }

    pub fn from_single_cli(
        model_path: PathBuf,
        ple: Option<PathBuf>,
        dflash: Option<PathBuf>,
        expert_profile: Option<PathBuf>,
        served_names: &[String],
        defaults: ServerDefaults,
    ) -> Self {
        let primary_id = served_names
            .first()
            .cloned()
            .unwrap_or_else(|| derive_display_name(&model_path).to_ascii_lowercase());
        let aliases = if served_names.len() > 1 {
            served_names[1..].to_vec()
        } else {
            Vec::new()
        };
        let spec = ModelSpec {
            id: primary_id.clone(),
            aliases,
            name: Some(derive_display_name(&model_path)),
            model: model_path,
            ple,
            dflash,
            mmproj: None,
            draft_vocab: Some(defaults.draft_vocab),
            expert_profile,
            hot_experts: Some(defaults.hot_experts),
            max_ctx: Some(defaults.max_ctx),
            max_batch: Some(defaults.max_batch),
            kv_quant: Some(defaults.kv_quant.clone()),
            verify_m: Some(defaults.verify_m.clone()),
            adapt_gamma: Some(defaults.adapt_gamma),
            prefix_cache_mb: Some(defaults.prefix_cache_mb),
            split_layer: Some(defaults.split_layer),
            reverse_stages: Some(defaults.reverse_stages),
        };
        Self {
            default_model: Some(primary_id),
            models: vec![spec],
            defaults,
        }
    }

    pub fn resolve(&self, requested: &str) -> Option<&ModelSpec> {
        let q = requested.trim();
        if q.is_empty() {
            return None;
        }
        // 1. Exact ID match
        if let Some(m) = self.models.iter().find(|m| m.id == q) {
            return Some(m);
        }
        // 2. Exact alias match
        if let Some(m) = self.models.iter().find(|m| m.aliases.iter().any(|a| a == q)) {
            return Some(m);
        }
        // 3. Case-insensitive ID or alias match
        self.models.iter().find(|m| {
            m.id.eq_ignore_ascii_case(q) || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(q))
        })
    }

    pub fn default_spec(&self) -> Option<&ModelSpec> {
        self.default_model
            .as_deref()
            .and_then(|id| self.resolve(id))
            .or_else(|| self.models.first())
    }

    pub fn ids(&self) -> Vec<String> {
        self.models.iter().map(|m| m.id.clone()).collect()
    }

    pub fn catalog_entries(
        &self,
        active_id: Option<&str>,
        loading_id: Option<&str>,
    ) -> Vec<ModelCatalogEntry> {
        self.models
            .iter()
            .map(|m| {
                let status = if loading_id == Some(m.id.as_str()) {
                    "loading"
                } else if active_id == Some(m.id.as_str()) {
                    "loaded"
                } else {
                    "unloaded"
                };
                ModelCatalogEntry {
                    id: m.id.clone(),
                    name: m.display_name(),
                    max_ctx: m.max_ctx.unwrap_or(self.defaults.max_ctx),
                    status: status.to_string(),
                    has_dflash: m.dflash.is_some(),
                    has_vision: m.mmproj.is_some(),
                }
            })
            .collect()
    }
}

pub struct LoadedModel {
    pub spec: ModelSpec,
    #[allow(dead_code)]
    pub gguf: Arc<GgufModel>,
    pub tok: BpeTokenizer,
    pub eng: Qwen4Engine,
    pub dflash: Option<DFlash2Drafter>,
    pub vision: Option<VisionEncoder>,
    pub cache: PrefixCache,
    pub verify_m: String,
    pub adapt_gamma: f32,
    pub verify_t_ms: [f64; 9],
    pub verify_t_seen: [u64; 9],
    pub prefix_cache_mb: usize,
    pub kv_quant: String,
    pub load_secs: f64,
}

impl LoadedModel {
    pub fn load(spec: &ModelSpec, defaults: &ServerDefaults) -> Result<Self> {
        let t0 = Instant::now();
        let gguf = Arc::new(GgufModel::open(&spec.model, spec.ple.as_deref())?);
        let hp = Qwen4HParams::from_gguf(&gguf)?;
        let tok = BpeTokenizer::from_gguf(&gguf)?;
        println!(
            "[ModelLoader] Opened '{}' ({} shards, {} tensors, {} experts, {} layers) + tokenizer ({} vocab) in {:.1} ms",
            spec.id,
            gguf.mmaps.len(),
            gguf.tensors.len(),
            hp.n_expert,
            hp.n_layer,
            tok.id_to_token.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        let max_ctx = spec.max_ctx.unwrap_or(defaults.max_ctx);
        let max_batch = spec.max_batch.unwrap_or(defaults.max_batch);
        let kv_quant_str = spec
            .kv_quant
            .as_deref()
            .unwrap_or(&defaults.kv_quant)
            .to_string();
        let kv_q8 = match kv_quant_str.as_str() {
            "q8" | "q8_0" => true,
            "f16" | "fp16" => false,
            other => anyhow::bail!("Unsupported kv_quant '{other}' for model '{}' (expected f16 or q8)", spec.id),
        };
        let verify_m = spec
            .verify_m
            .as_deref()
            .unwrap_or(&defaults.verify_m)
            .to_string();
        let adapt_gamma = spec.adapt_gamma.unwrap_or(defaults.adapt_gamma);
        let prefix_cache_mb = spec.prefix_cache_mb.unwrap_or(defaults.prefix_cache_mb);
        let draft_vocab = spec.draft_vocab.unwrap_or(defaults.draft_vocab);
        let hot_experts = spec.hot_experts.unwrap_or(defaults.hot_experts);
        let cfg_split = spec.split_layer.unwrap_or(defaults.split_layer);
        let cfg_rev = spec.reverse_stages.unwrap_or(defaults.reverse_stages);

        let (split_layer, _reverse_stages) = if let Some(ref df_path) = spec.dflash {
            if !cfg_rev && cfg_split == 23 {
                let min_tap = GgufModel::open(df_path, None)
                    .ok()
                    .and_then(|dg| dg.kv.get("dflash.target_layers").and_then(|v| v.as_u32_vec().ok()))
                    .and_then(|v| v.into_iter().min())
                    .map(|x| x as usize)
                    .unwrap_or(20);
                (min_tap, true)
            } else {
                (cfg_split, cfg_rev)
            }
        } else {
            (cfg_split, cfg_rev)
        };

        #[cfg(feature = "hybrid_runtime")]
        let mut eng = Qwen4Engine::new_hybrid(
            Arc::clone(&gguf),
            hp.clone(),
            split_layer,
            max_ctx,
            max_batch,
            defaults.use_l2_persist,
            kv_q8,
            hot_experts,
            spec.expert_profile.as_deref(),
            true,
        )?;
        #[cfg(not(feature = "hybrid_runtime"))]
        let mut eng = {
            let _ = hot_experts;
            Qwen4Engine::new(
                Arc::clone(&gguf),
                hp.clone(),
                split_layer,
                max_ctx,
                max_batch,
                defaults.use_graphs,
                defaults.use_l2_persist,
                _reverse_stages,
                kv_q8,
            )?
        };

        let dflash = if let Some(ref df_path) = spec.dflash {
            let shared_emb = if eng.weights.stage0_dev == eng.weights.stage1_dev {
                Some((eng.weights.tok_embd.ptr(), eng.weights.tok_embd.dtype))
            } else {
                None
            };
            let mut df = DFlash2Drafter::load(
                df_path,
                &gguf,
                eng.weights.stage1_dev,
                max_ctx,
                max_batch,
                hp.n_vocab,
                draft_vocab,
                shared_emb,
            )?;
            eng.enable_dflash_verify(df.target_layers.clone());
            if defaults.use_graphs {
                let (lm_ptr, lm_dt) = eng.lm_head_info();
                df.capture_draft_graph(lm_ptr, lm_dt, eng.stage1_stream());
            }
            Some(df)
        } else {
            None
        };

        let cache = PrefixCache::new(prefix_cache_mb);
        let load_secs = t0.elapsed().as_secs_f64();
        println!(
            "[ModelLoader] Ready '{}' ({}) in {:.2}s | DFlash2={} | KV={} | MaxCtx={}",
            spec.id,
            spec.display_name(),
            load_secs,
            if dflash.is_some() { "ON" } else { "OFF" },
            if kv_q8 { "Q8_0" } else { "F16" },
            max_ctx
        );

        Ok(Self {
            spec: spec.clone(),
            gguf,
            tok,
            eng,
            dflash,
            vision: spec.mmproj.as_ref().map(|mp| VisionEncoder::new(spec.model.clone(), mp.clone())),
            cache,
            verify_m,
            adapt_gamma,
            verify_t_ms: crate::dflash::default_verify_t_ms(),
            verify_t_seen: [0; 9],
            prefix_cache_mb,
            kv_quant: if kv_q8 { "q8".into() } else { "f16".into() },
            load_secs,
        })
    }

    pub fn build_hybrid_telemetry(&self) -> (HybridTimingSnapshot, [u8; HEX_COUNT]) {
        let n_layers = self.eng.weights.layers.len();
        let n_exp = self.eng.hp.n_expert;
        #[allow(unused_mut)]
        let mut hex_tiers = [0u8; HEX_COUNT];
        #[allow(unused_mut)]
        let mut meta = HybridTimingSnapshot {
            is_hybrid: false,
            experts_per_layer: n_exp,
            hot_per_layer: n_exp,
            cold_per_layer: 0,
            hot_experts_total: n_layers * n_exp,
            cold_experts_total: 0,
            total_experts: n_layers * n_exp,
            hot_hit_pct: 100.0,
            cold_hit_pct: 0.0,
            zero_cold_pct: 100.0,
            ev_tx_ms: 0.0,
            hip_cold_ms: 0.0,
            cuda_enq_ms: 0.0,
            profiled: false,
        };

        #[cfg(feature = "hybrid_runtime")]
        if self.eng.weights.layers.iter().any(|l| l.hybrid_cold.is_some()) {
            let hot_tot: usize = self.eng.weights.layers.iter().filter_map(|l| l.hybrid_cold.as_ref()).map(|x| x.n_hot).sum();
            let cold_tot: usize = self.eng.weights.layers.iter().filter_map(|l| l.hybrid_cold.as_ref()).map(|x| x.n_cold).sum();
            let nh = (hot_tot + n_layers / 2) / n_layers.max(1);
            let nc = n_exp.saturating_sub(nh);
            let is_prof = self.eng.hybrid.as_ref().map_or(false, |b| b.live_profile_path.is_some());
            meta = HybridTimingSnapshot {
                is_hybrid: true,
                experts_per_layer: n_exp,
                hot_per_layer: nh,
                cold_per_layer: nc,
                hot_experts_total: hot_tot,
                cold_experts_total: cold_tot,
                total_experts: n_layers * n_exp,
                hot_hit_pct: 100.0 * (hot_tot as f64) / ((n_layers * n_exp).max(1) as f64),
                cold_hit_pct: 100.0 * (cold_tot as f64) / ((n_layers * n_exp).max(1) as f64),
                zero_cold_pct: 0.0,
                ev_tx_ms: 0.0,
                hip_cold_ms: 0.0,
                cuda_enq_ms: 0.0,
                profiled: is_prof,
            };
            let hex_stride = (n_exp / 16).max(1);
            for il in 0..n_layers.min(40) {
                if let Some(ref hc) = self.eng.weights.layers[il].hybrid_cold {
                    for b in 0..16 {
                        let eid = b * hex_stride + ((il * 5 + b * 3) % hex_stride);
                        let is_hot = hc.expert_map_host.get(eid).copied().unwrap_or(-1) >= 0;
                        hex_tiers[il * 16 + b] = if is_hot { 0 } else { 1 };
                    }
                }
            }
        }
        (meta, hex_tiers)
    }
}

/// Drop the currently loaded model and release all cached CUDA/HIP prefill & staging scratch buffers
/// so the next model load sees clean baseline free VRAM & unified RAM.
pub fn unload_active_model(active: &mut Option<LoadedModel>) {
    if let Some(m) = active.take() {
        let id = m.spec.id.clone();
        drop(m);
        unsafe {
            let ndev = fc_device_count().max(0).min(8);
            for d in 0..ndev {
                let _ = fc_release_prefill_scratch(d);
            }
            let _ = fc_device_sync();
            #[cfg(feature = "hybrid_runtime")]
            {
                let _ = crate::hybrid::fhc_release_scratch();
            }
        }
        println!("[ModelLoader] Unloaded '{}' and released GPU scratch buffers", id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_defaults() -> ServerDefaults {
        ServerDefaults {
            max_ctx: 262144,
            max_batch: 256,
            kv_quant: "q8".into(),
            verify_m: "auto".into(),
            adapt_gamma: 1.30,
            prefix_cache_mb: 16384,
            draft_vocab: 65536,
            hot_experts: 0,
            split_layer: 23,
            reverse_stages: false,
            use_graphs: true,
            use_l2_persist: true,
        }
    }

    #[test]
    fn test_registry_resolve_id_alias_and_unknown() {
        let reg = ModelRegistry {
            default_model: Some("qwen3.8-flash-next".into()),
            models: vec![
                ModelSpec {
                    id: "qwen3.8-flash-next".into(),
                    aliases: vec!["qwen3.8-flash-next-uncensored".into()],
                    name: Some("Qwen3.8-Flash-Next (177B)".into()),
                    model: PathBuf::from("/tmp/a.gguf"),
                    ple: None, dflash: None, mmproj: None, draft_vocab: None, expert_profile: None,
                    hot_experts: None, max_ctx: None, max_batch: None, kv_quant: None,
                    verify_m: None, adapt_gamma: None, prefix_cache_mb: None,
                    split_layer: None, reverse_stages: None,
                },
                ModelSpec {
                    id: "qwen4-35b-a3b-uncensored-q8".into(),
                    aliases: vec!["qwen4-35b-a3b-uncensored".into()],
                    name: Some("Qwen4-35B-A3B Uncensored (Q8_0)".into()),
                    model: PathBuf::from("/tmp/b.gguf"),
                    ple: None, dflash: None, mmproj: None, draft_vocab: Some(98304), expert_profile: None,
                    hot_experts: None, max_ctx: Some(131072), max_batch: None, kv_quant: None,
                    verify_m: None, adapt_gamma: None, prefix_cache_mb: None,
                    split_layer: None, reverse_stages: None,
                },
            ],
            defaults: test_defaults(),
        };

        assert_eq!(reg.resolve("qwen3.8-flash-next").unwrap().id, "qwen3.8-flash-next");
        assert_eq!(reg.resolve("QWEN3.8-FLASH-NEXT-UNCENSORED").unwrap().id, "qwen3.8-flash-next");
        assert_eq!(reg.resolve("qwen4-35b-a3b-uncensored").unwrap().id, "qwen4-35b-a3b-uncensored-q8");
        assert!(reg.resolve("nonexistent-model").is_none());

        let cat = reg.catalog_entries(Some("qwen3.8-flash-next"), None);
        assert_eq!(cat.len(), 2);
        assert_eq!(cat[0].status, "loaded");
        assert_eq!(cat[1].status, "unloaded");
        assert_eq!(cat[1].max_ctx, 131072);

        let cat_loading = reg.catalog_entries(Some("qwen3.8-flash-next"), Some("qwen4-35b-a3b-uncensored-q8"));
        assert_eq!(cat_loading[0].status, "loaded");
        assert_eq!(cat_loading[1].status, "loading");
    }
}
