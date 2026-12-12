//! The GGUF pipeline is shared by both backends. Only builds that compile a
//! collective transport have a tensor-parallel engine or its native bindings.
use crate::basalt_file::ModelSource;
use crate::draft_tree::DraftTree;
use crate::engine::{EnginePrefixState, Qwen4Engine};
use crate::gguf::Qwen4HParams;
#[cfg(ferrence_tp)]
use crate::tp_engine::Tp2Engine;
use crate::weights::GpuTensor;
use anyhow::{bail, Result};
use std::os::raw::{c_int, c_void};
use std::rc::Rc;

macro_rules! dispatch {
    ($this:expr, $e:ident => $action:expr) => {
        match $this {
            Self::Pipeline($e) => $action,
            #[cfg(ferrence_tp)]
            Self::Tp2($e) => $action,
        }
    };
}

pub enum VerifyOutput {
    Greedy(Vec<i32>),
    Candidates(Vec<f32>, Vec<i32>),
}

/// Unified runtime engine wrapper dispatching either Pipeline (`--tp 1`) or True Tensor Parallel (`--tp 2`).
pub enum RunEngine<'a> {
    Pipeline(Qwen4Engine<'a>),
    #[cfg(ferrence_tp)]
    Tp2(Tp2Engine<'a>),
}

// Some arguments only occur in the TP arms (slot IDs, batch geometry).
#[cfg_attr(not(ferrence_tp), allow(unused_variables))]
impl<'a> RunEngine<'a> {
    #[cfg(not(ferrence_tp))]
    #[allow(dead_code)]
    pub fn sample_router(&mut self, _width: usize) -> Option<Vec<i32>> {
        None
    }

    /// A branch commit needs the accepted path. A linear verifier always
    /// recovers from its committed prefix, on CUDA and HIP alike.
    pub fn commit_verified(
        &mut self,
        tree: Option<&DraftTree>,
        visited: &[usize],
        block_len: usize,
    ) {
        #[cfg(all(ferrence_tp, ferrence_cuda))]
        if let (Some(t), Self::Tp2(tp)) = (tree, &mut *self) {
            return tp.commit_tree(t, visited);
        }
        assert!(tree.is_none());
        self.rollback_verify(block_len, visited.len());
    }

    pub fn verify_draft(
        &mut self,
        block: &[i32],
        tree: Option<&DraftTree>,
        topk: bool,
    ) -> Result<VerifyOutput> {
        assert!((2..=8).contains(&block.len()));
        match self {
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.verify_draft(block, tree, topk),
            Self::Pipeline(e) => {
                assert!(tree.is_none());
                let ids = e.forward_dflash_step(block, true, true)?;
                if topk {
                    let (v, i) = e.extract_verify_topk(block.len());
                    Ok(VerifyOutput::Candidates(v, i))
                } else {
                    Ok(VerifyOutput::Greedy(ids))
                }
            }
        }
    }

    pub fn has_live_kv(&self, st: &EnginePrefixState) -> bool {
        match self {
            Self::Pipeline(e) => e.live_kv.can_reuse(&st.attn_kv),
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.has_live_kv(st),
        }
    }

    /// The rank-0 embedding tensor already lives on the same GPU as DFlash.
    /// The pipeline drafter runs on the other GPU and needs its own upload.
    pub fn draft_embedding(&self, model: &ModelSource) -> Result<Rc<GpuTensor>> {
        match self {
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => Ok(e.weights.tok_embd[0].clone()),
            Self::Pipeline(_) => {
                let (dtype, bytes) = model.token_embd_bytes()?;
                Ok(Rc::new(GpuTensor::from_bytes(
                    self.stage1_dev(),
                    dtype,
                    bytes,
                )))
            }
        }
    }

    pub fn hp(&self) -> &Qwen4HParams {
        dispatch!(self, e => &e.hp)
    }
    pub fn pos(&self) -> usize {
        dispatch!(self, e => e.pos)
    }
    pub fn max_ctx(&self) -> usize {
        dispatch!(self, e => e.max_ctx)
    }
    pub fn max_batch(&self) -> usize {
        dispatch!(self, e => e.max_batch())
    }
    pub fn kv_q8(&self) -> bool {
        match self {
            Self::Pipeline(e) => e.kv_q8,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.kv_q8(),
        }
    }
    pub fn is_tp2(&self) -> bool {
        !matches!(self, Self::Pipeline(_))
    }
    pub fn is_tp2_nvfp4(&self) -> bool {
        match self {
            Self::Pipeline(_) => false,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.model.is_basalt(),
        }
    }
    pub fn history_tokens(&self) -> &[i32] {
        match self {
            Self::Pipeline(e) => &e.history_tokens,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.history_tokens(),
        }
    }
    pub fn stage1_dev(&self) -> c_int {
        match self {
            Self::Pipeline(e) => e.weights.stage1_dev,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.stage1_dev(),
        }
    }
    pub fn stage1_stream(&self) -> *mut c_void {
        dispatch!(self, e => e.stage1_stream())
    }
    pub fn lm_head_info(&self) -> (*const c_void, c_int) {
        dispatch!(self, e => e.lm_head_info())
    }
    pub fn target_features_ptr(&self) -> *const f32 {
        dispatch!(self, e => e.target_features_ptr())
    }
    pub fn reset(&mut self) {
        dispatch!(self, e => e.reset())
    }
    pub fn enable_dflash_verify(&mut self, tap_layers: Vec<usize>) {
        dispatch!(self, e => e.enable_dflash_verify(tap_layers))
    }
    pub fn forward(
        &mut self,
        tokens: &[i32],
        return_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>)> {
        dispatch!(self, e => e.forward(tokens, return_logits))
    }
    pub fn forward_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        dispatch!(self, e => e.forward_prefill_only(tokens))
    }
    pub fn prefill(
        &mut self,
        tokens: &[i32],
        return_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>)> {
        dispatch!(self, e => e.prefill(tokens, return_logits))
    }
    pub fn forward_dflash_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        dispatch!(self, e => e.forward_dflash_prefill_only(tokens))
    }
    pub fn forward_dflash_step(
        &mut self,
        tokens: &[i32],
        snapshot_for_rollback: bool,
        all_logits_argmax: bool,
    ) -> Result<Vec<i32>> {
        match self {
            Self::Pipeline(e) => {
                e.forward_dflash_step(tokens, snapshot_for_rollback, all_logits_argmax)
            }
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.forward_dflash_step(tokens, snapshot_for_rollback, all_logits_argmax),
        }
    }
    pub fn rollback_verify(&mut self, block_len: usize, n_commit: usize) {
        dispatch!(self, e => e.rollback_verify(block_len, n_commit))
    }
    pub fn extract_prefill_topk(&self) -> (Vec<f32>, Vec<i32>) {
        dispatch!(self, e => e.extract_prefill_topk())
    }
    #[cfg(all(test, ferrence_cuda, ferrence_tp))]
    pub fn extract_verify_topk(&self, m: usize) -> (Vec<f32>, Vec<i32>) {
        dispatch!(self, e => e.extract_verify_topk(m))
    }
    pub fn read_prefill_logits(&self) -> Vec<f32> {
        dispatch!(self, e => e.read_prefill_logits())
    }
    pub fn read_verify_logits_row(&self, row: usize) -> Vec<f32> {
        dispatch!(self, e => e.read_verify_logits_row(row))
    }
    pub fn estimated_snapshot_bytes(&self) -> usize {
        dispatch!(self, e => e.estimated_snapshot_bytes())
    }
    pub fn snapshot_prefix(&mut self) -> EnginePrefixState {
        dispatch!(self, e => e.snapshot_prefix())
    }
    pub fn restore_prefix(&mut self, st: &EnginePrefixState, restore_kv: bool) {
        dispatch!(self, e => e.restore_prefix(st, restore_kv))
    }
    pub fn max_slots(&self) -> usize {
        match self {
            Self::Pipeline(_) => 1,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.max_slots(),
        }
    }
    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::Pipeline(e) => e.max_ctx,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.slot_ctx_cap(),
        }
    }
    pub fn slot_pos(&self, slot: usize) -> usize {
        match self {
            Self::Pipeline(e) => e.pos,
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.slot_pos(slot),
        }
    }
    pub fn sync_slot0_from_single(&mut self) {
        #[cfg(ferrence_tp)]
        if let Self::Tp2(e) = self {
            e.sync_slot0_from_single();
        }
    }
    pub fn reset_slot(&mut self, slot: usize) {
        match self {
            Self::Pipeline(e) => e.reset(),
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.reset_slot(slot),
        }
    }
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        need_topk: bool,
    ) -> Result<(i32, Option<(Vec<f32>, Vec<i32>)>)> {
        match self {
            Self::Pipeline(_) => bail!("multi-slot prefill requires --tp 2"),
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.prefill_slot(slot, tokens, need_topk),
        }
    }
    pub fn forward_batched_slots(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        need_topk: &[bool],
    ) -> Result<Vec<(i32, Option<(Vec<f32>, Vec<i32>)>)>> {
        match self {
            Self::Pipeline(_) => bail!("multi-slot forward requires --tp 2"),
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.forward_batched_slots(slots, tokens, need_topk),
        }
    }
    pub fn read_batched_logits_row(&self, row: usize) -> Vec<f32> {
        match self {
            Self::Pipeline(_) => panic!("multi-slot logits require --tp 2"),
            #[cfg(ferrence_tp)]
            Self::Tp2(e) => e.read_batched_logits_row(row),
        }
    }
}
