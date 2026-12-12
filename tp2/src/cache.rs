use crate::dflash::{DfKvSnapshot, DFlash2Drafter};
use crate::engine::EnginePrefixState;
use crate::tp_engine::RunEngine;
use std::time::Instant;

const IM_END_ID: i32 = 248046;
const NEWLINE_ID: i32 = 198;

pub struct PrefixCheckpoint {
    pub eng: EnginePrefixState,
    pub df: Option<DfKvSnapshot>,
    pub last_used: u64,
    pub bytes: usize,
}

pub struct PrefixCache {
    entries: Vec<PrefixCheckpoint>,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    pub hits_live: u64,
    pub hits_ckpt_fast: u64,
    pub hits_ckpt_full: u64,
    pub misses: u64,
}

impl PrefixCache {
    pub fn new(max_mb: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_bytes: max_mb.saturating_mul(1024 * 1024),
            total_bytes: 0,
            tick: 0,
            hits_live: 0,
            hits_ckpt_fast: 0,
            hits_ckpt_full: 0,
            misses: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn total_mb(&self) -> f64 {
        self.total_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Save the current engine (and optional DFlash2) state at `eng.pos()` into the LRU.
    pub fn save_snapshot(&mut self, eng: &mut RunEngine, df: Option<&DFlash2Drafter>) {
        if !self.is_enabled() || eng.pos() < 32 {
            return;
        }
        let toks = &eng.history_tokens()[..eng.pos()];
        let want_df = df.map_or(false, |d| d.ctx_len == eng.pos());

        // If an identical prefix is already cached, refresh LRU (and upgrade df_kv if previously missing).
        if let Some(existing) = self.entries.iter_mut().find(|e| e.eng.tokens.as_slice() == toks) {
            self.tick += 1;
            existing.last_used = self.tick;
            if want_df && existing.df.is_none() {
                let d = df.unwrap();
                let snap = d.snapshot_kv(eng.stage1_stream());
                let extra = snap.byte_size();
                if self.total_bytes + extra <= self.max_bytes {
                    existing.df = Some(snap);
                    existing.bytes += extra;
                    self.total_bytes += extra;
                }
            }
            return;
        }

        if eng.estimated_snapshot_bytes() > self.max_bytes {
            return;
        }
        let eng_snap = eng.snapshot_prefix();
        let df_snap = if want_df {
            Some(df.unwrap().snapshot_kv(eng.stage1_stream()))
        } else {
            None
        };
        let bytes = eng_snap.byte_size() + df_snap.as_ref().map_or(0, |d| d.byte_size());
        if bytes > self.max_bytes {
            return;
        }

        while self.total_bytes + bytes > self.max_bytes && !self.entries.is_empty() {
            if let Some((idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                let rem = self.entries.swap_remove(idx);
                self.total_bytes = self.total_bytes.saturating_sub(rem.bytes);
            } else {
                break;
            }
        }

        self.tick += 1;
        self.total_bytes += bytes;
        self.entries.push(PrefixCheckpoint {
            eng: eng_snap,
            df: df_snap,
            last_used: self.tick,
            bytes,
        });
    }

    /// Restore the deepest valid cached prefix strictly shorter than `prompt_ids.len()`
    /// (leaving >= 1 suffix token so the final forward pass produces exact next-token logits).
    /// Returns `(cached_len, mode_label, restore_ms)`.
    pub fn prepare_prefill(
        &mut self,
        eng: &mut RunEngine,
        mut df: Option<&mut DFlash2Drafter>,
        prompt_ids: &[i32],
        use_df: bool,
    ) -> (usize, &'static str, f64) {
        if !self.is_enabled() || prompt_ids.len() <= 1 {
            eng.reset();
            if let Some(d) = df { d.reset(); }
            self.misses += 1;
            return (0, "cold", 0.0);
        }

        // Tier 0 (0.0 ms): live GPU state is already a strict prefix of prompt_ids!
        if eng.pos() > 0
            && eng.pos() < prompt_ids.len()
            && eng.history_tokens().len() >= eng.pos()
            && prompt_ids[..eng.pos()] == eng.history_tokens()[..eng.pos()]
        {
            let df_ok = !use_df || df.as_ref().map_or(false, |d| d.ctx_len == eng.pos());
            if df_ok {
                self.hits_live += 1;
                return (eng.pos(), "live", 0.0);
            }
        }

        // Before modifying live state for a diverging request, preserve the current session tail
        // if it's non-trivial and not yet cached (enables instant multi-session ping-pong!).
        if eng.pos() >= 64 && eng.history_tokens().len() >= eng.pos() {
            let live_toks = &eng.history_tokens()[..eng.pos()];
            let already = self.entries.iter().any(|e| e.eng.tokens.as_slice() == live_toks);
            if !already {
                let df_ref = df.as_deref().filter(|d| d.ctx_len == eng.pos());
                self.save_snapshot(eng, df_ref);
            }
        }

        // Tier 1: find the longest matching checkpoint strictly shorter than prompt_ids.
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, cp) in self.entries.iter().enumerate() {
            let n = cp.eng.tokens.len();
            if n > best_len
                && n < prompt_ids.len()
                && (!use_df || cp.df.is_some())
                && prompt_ids[..n] == cp.eng.tokens[..]
            {
                best_len = n;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            let t0 = Instant::now();
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            let cp = &self.entries[idx];
            let cp_len = cp.eng.tokens.len();

            // Equal token IDs can produce different KV rows when chunk
            // boundaries change. Only pair the saved recurrent state with
            // rows from this checkpoint's actual GPU computation.
            let live_kv_valid = eng.has_live_kv(&cp.eng)
                && eng.history_tokens().get(..cp_len) == Some(cp.eng.tokens.as_slice());
            eng.restore_prefix(&cp.eng, !live_kv_valid);

            let mode = if use_df {
                let d = df.as_deref_mut().unwrap();
                // DFlash2 uses a circular SWA ring buffer of size `kv_cap`; if `d.ctx_len`
                // ever exceeded `kv_cap`, earlier ring slots were overwritten so restore
                // the tiny (~10 MiB) DFlash2 KV snapshot even on the target `ckpt-fast` path.
                let df_kv_valid = live_kv_valid && d.ctx_len >= cp_len && d.ctx_len <= d.kv_cap;
                d.restore_kv(cp.df.as_ref().unwrap(), !df_kv_valid, eng.stage1_stream());
                if live_kv_valid {
                    self.hits_ckpt_fast += 1;
                    "ckpt-fast"
                } else {
                    self.hits_ckpt_full += 1;
                    "ckpt-full"
                }
            } else if live_kv_valid {
                self.hits_ckpt_fast += 1;
                "ckpt-fast"
            } else {
                self.hits_ckpt_full += 1;
                "ckpt-full"
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return (cp_len, mode, ms);
        }

        // Cold miss
        eng.reset();
        if let Some(d) = df { d.reset(); }
        self.misses += 1;
        (0, "cold", 0.0)
    }

    /// Plan strategic auto-checkpoint boundaries inside `prompt_ids` strictly in `(start_pos .. prompt_ids.len())`:
    ///  1. First `<|im_end|>\n` boundary (system prompt + tools block) — shared across sessions & branches.
    ///  2. Last `<|im_end|>\n` boundary (right before `<|im_start|>assistant`) — guarantees multi-turn hit
    ///     even when clients like OpenCode/Hermes strip `<think>...</think>` from prior assistant turns!
    ///  3. Fallback for non-chat prompts: `prompt_ids.len() - 1` when length >= 256.
    pub fn plan_checkpoints(prompt_ids: &[i32], start_pos: usize) -> Vec<usize> {
        let len = prompt_ids.len();
        if len < 64 {
            return Vec::new();
        }
        let mut turn_ends: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < len {
            if prompt_ids[i] == IM_END_ID {
                let end_idx = if i + 1 < len && prompt_ids[i + 1] == NEWLINE_ID {
                    i + 2
                } else {
                    i + 1
                };
                if end_idx >= 64 && end_idx < len {
                    turn_ends.push(end_idx);
                }
                i = end_idx;
            } else {
                i += 1;
            }
        }

        let mut plan: Vec<usize> = Vec::new();
        // 1st boundary: control + tools turn; 2nd boundary: user system prompt turn (OpenCode/Hermes!)
        for &idx in turn_ends.iter().take(2) {
            if idx > start_pos && !plan.contains(&idx) {
                plan.push(idx);
            }
        }
        // Last boundary: right before <|im_start|>assistant (multi-turn hit even when <think> is stripped!)
        if let Some(&last) = turn_ends.last() {
            if last > start_pos && !plan.contains(&last) {
                plan.push(last);
            }
        }
        if turn_ends.is_empty() && len >= 256 && len - 1 > start_pos {
            plan.push(len - 1);
        }
        plan.sort_unstable();
        plan.dedup();
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_checkpoints_multi_turn() {
        let mut ids = vec![10i32; 100]; // system + tools
        ids.push(IM_END_ID);
        ids.push(NEWLINE_ID); // boundary at 102
        ids.extend(vec![20i32; 40]); // user turn 1
        ids.push(IM_END_ID);
        ids.push(NEWLINE_ID); // boundary at 144
        ids.extend([248045, 77091, 198, 248068]); // <|im_start|>assistant\n<think>

        let p0 = PrefixCache::plan_checkpoints(&ids, 0);
        assert_eq!(p0, vec![102, 144]);

        // Second turn starting from cached system boundary (102)
        let p1 = PrefixCache::plan_checkpoints(&ids, 102);
        assert_eq!(p1, vec![144]);

        // Already at 144 -> nothing left to checkpoint
        let p2 = PrefixCache::plan_checkpoints(&ids, 144);
        assert!(p2.is_empty());
    }

    #[test]
    fn test_plan_checkpoints_raw_completion() {
        let ids = vec![42i32; 512];
        assert_eq!(PrefixCache::plan_checkpoints(&ids, 0), vec![511]);
        assert!(PrefixCache::plan_checkpoints(&ids, 511).is_empty());
    }
}
