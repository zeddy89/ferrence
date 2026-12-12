//! The two stage streams can replay their own recurrent layers independently.
use super::*;

// Same layout as FcReplayLayer in hip/qwen4_ops.hip. The verifier and engine
// own every referenced allocation. The table is immutable after upload.
#[repr(C)]
struct ReplayLayer {
    state: *mut f32,
    conv: *mut f32,
    raw: *const f32,
    qkv: *const f32,
    gate: *const f32,
    beta: *const f32,
}

extern "C" {
    pub(super) fn fc_strix_gdn_prefill(
        qkv_z: *const f32,
        weights: *const f32,
        history: *mut f32,
        scratch: *mut f32,
        gate: *const f32,
        beta: *const f32,
        state: *mut f32,
        out: *mut f32,
        m: c_int,
        nk: c_int,
        nv: c_int,
        stride: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn fc_strix_pf_generation(dev: c_int) -> u64;
    fn fc_strix_recover(
        layers: *const ReplayLayer,
        count: c_int,
        prefix: c_int,
        nk: c_int,
        nv: c_int,
        stride: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

// A sequence of hipMemset calls may still be running on the default
// stream. Wait once per device before either stage reuses the states.
pub(super) fn finish_reset(weights: &ModelWeights) {
    let wait = |dev| unsafe {
        cuda_check(fc_set_device(dev), "reset device");
        cuda_check(fc_stream_sync(std::ptr::null_mut()), "finish reset");
    };
    wait(weights.stage0_dev);
    if weights.stage1_dev != weights.stage0_dev {
        wait(weights.stage1_dev);
    }
}

// M=16 uses prefill scratch. The smaller graphs never reference it.
pub(super) fn scratch_generations(weights: &ModelWeights) -> [u64; 2] {
    [weights.stage0_dev, weights.stage1_dev].map(|dev| unsafe { fc_strix_pf_generation(dev) })
}

impl VerifyRollbackBufs {
    pub(super) fn invalidate_stale_wide_graphs(&mut self, weights: &ModelWeights) {
        if self.graphs_s0[16].is_null() || self.wide_generation == scratch_generations(weights) {
            return;
        }
        for graph in [&mut self.graphs_s0[16], &mut self.graphs_s1[16]] {
            cuda_check(
                unsafe { fc_graph_exec_destroy(*graph) },
                "release stale M=16 graph",
            );
            *graph = std::ptr::null_mut();
        }
    }
}

pub(super) struct Recovery {
    stages: [Option<DevBuf>; 2],
}

impl Recovery {
    pub(super) fn new(engine: &Qwen4Engine, vb: &VerifyRollbackBufs) -> Option<Self> {
        let hp = &engine.hp;
        if hp.ssm_d_state != 128
            || hp.ssm_d_conv != 4
            || hp.ssm_n_group == 0
            || hp.ssm_n_group > hp.ssm_dt_rank
            || std::env::var("FERRENCE_NO_BATCHED_RECOVERY").as_deref() == Ok("1")
        {
            return None;
        }

        let mut layers = [Vec::new(), Vec::new()];
        for (il, layer) in engine.layer_states.iter().enumerate() {
            if let LayerState::Gdn {
                conv_state,
                ssm_ptr,
            } = layer
            {
                let stage = usize::from(il >= engine.weights.split_layer);
                layers[stage].push(ReplayLayer {
                    state: *ssm_ptr,
                    conv: conv_state.as_f32_mut(),
                    raw: vb.saved_qkv_raw[il].as_ref()?.as_f32(),
                    qkv: vb.saved_qkv_conv[il].as_ref()?.as_f32(),
                    gate: vb.saved_gate[il].as_ref()?.as_f32(),
                    beta: vb.saved_beta[il].as_ref()?.as_f32(),
                });
            }
        }
        Some(Self {
            stages: [
                Self::upload(engine.s0.dev, &layers[0]),
                Self::upload(engine.s1.dev, &layers[1]),
            ],
        })
    }

    fn upload(dev: c_int, layers: &[ReplayLayer]) -> Option<DevBuf> {
        if layers.is_empty() {
            return None;
        }
        // repr(C), six pointers, no padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(layers.as_ptr().cast(), std::mem::size_of_val(layers))
        };
        Some(DevBuf::upload(dev, bytes))
    }

    pub(super) fn apply(&self, engine: &Qwen4Engine, prefix: usize) {
        let hp = &engine.hp;
        let stride = (2 * hp.ssm_n_group + hp.ssm_dt_rank) * 128 + hp.ssm_d_inner;
        for (stage, table) in [&engine.s0, &engine.s1].into_iter().zip(&self.stages) {
            let Some(table) = table else { continue };
            let count = table.bytes / std::mem::size_of::<ReplayLayer>();
            unsafe {
                cuda_check(fc_set_device(stage.dev), "recovery device");
                cuda_check(
                    fc_strix_recover(
                        table.ptr.cast(),
                        count as c_int,
                        prefix as c_int,
                        hp.ssm_n_group as c_int,
                        hp.ssm_dt_rank as c_int,
                        stride as c_int,
                        stage.stream,
                    ),
                    "batched GDN recovery",
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(buf: &DevBuf) -> Vec<u32> {
        let mut v = vec![0u32; buf.bytes / 4];
        unsafe {
            cuda_check(
                fc_memcpy_d2h(v.as_mut_ptr().cast(), buf.ptr, buf.bytes),
                "read state",
            );
        }
        v
    }

    fn inputs(dev: c_int) -> impl FnMut(usize) -> DevBuf {
        let mut seed = 1729u32;
        move |len| {
            let mut values = Vec::with_capacity(len * 4);
            for _ in 0..len {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                values.extend_from_slice(&((seed as i32 as f32) * 2e-11).to_ne_bytes());
            }
            DevBuf::upload(dev, &values)
        }
    }

    #[test]
    fn packed_gdn_matches_convolution_and_recurrence() {
        const NK: usize = 2;
        const NV: usize = 5;
        const DIM: usize = (2 * NK + NV) * 128; // Include a partial V tile.
        const STRIDE: usize = DIM + NV * 128;
        let dev = 0;
        let mut input = inputs(dev);
        let weights = input(DIM * 4);
        let history = input(DIM * 3);
        let expected_history = DevBuf::alloc(dev, history.bytes);
        let state = input(NV * 128 * 128);
        let expected_state = DevBuf::alloc(dev, state.bytes);
        let stream = std::ptr::null_mut();
        for m in [16usize, 17, 18, 19, 37, 512, 1537] {
            let raw = input(STRIDE * m);
            let beta = input(m * NV);
            let gate = input(m * NV);
            let tmp = DevBuf::alloc(dev, m * DIM * 4);
            let expected = DevBuf::alloc(dev, m * NV * 128 * 4);
            let got = DevBuf::alloc(dev, expected.bytes);
            unsafe {
                // The split verifier uses one workgroup per channel tile.
                cuda_check(
                    fc_gdn_conv_silu_l2_split(
                        raw.as_f32(),
                        weights.as_f32(),
                        history.as_f32(),
                        expected_history.as_f32_mut(),
                        tmp.as_f32_mut(),
                        m as c_int,
                        DIM as c_int,
                        STRIDE as c_int,
                        NK as c_int,
                        128,
                        1e-6,
                        stream,
                    ),
                    "reference convolution",
                );
                cuda_check(
                    fc_gdn_recurrence_split(
                        tmp.as_f32(),
                        gate.as_f32(),
                        beta.as_f32(),
                        state.as_f32(),
                        expected_state.as_f32_mut(),
                        expected.as_f32_mut(),
                        m as c_int,
                        NK as c_int,
                        NV as c_int,
                        128,
                        stream,
                    ),
                    "reference recurrence",
                );
                cuda_check(
                    fc_strix_gdn_prefill(
                        raw.as_f32(),
                        weights.as_f32(),
                        history.as_f32_mut(),
                        tmp.as_f32_mut(),
                        gate.as_f32(),
                        beta.as_f32(),
                        state.as_f32_mut(),
                        got.as_f32_mut(),
                        m as c_int,
                        NK as c_int,
                        NV as c_int,
                        STRIDE as c_int,
                        1e-6,
                        stream,
                    ),
                    "packed GDN",
                );
                cuda_check(fc_stream_sync(stream), "wait for convolution");
            }
            assert!(read(&state) == read(&expected_state), "state for M={m}");
            assert!(read(&got) == read(&expected), "output for M={m}");
            assert!(
                read(&history) == read(&expected_history),
                "history for M={m}"
            );
        }
    }

    #[test]
    fn recover_all_prefixes_and_full_commit() {
        const NK: usize = 2;
        const NV: usize = 4;
        const DIM: usize = (2 * NK + NV) * 128;
        const STRIDE: usize = DIM + NV * 128;
        let dev = 0;
        let mut stream = std::ptr::null_mut();
        unsafe {
            cuda_check(fc_set_device(dev), "device");
            cuda_check(fc_stream_create(&mut stream), "stream");
        }
        let mut input = inputs(dev);
        let mut layers = vec![];
        let mut data = vec![];
        for _ in 0..3 {
            let state = input(NV * 128 * 128);
            let conv = input(DIM * 3);
            let expected_state = DevBuf::alloc(dev, state.bytes);
            let expected_conv = DevBuf::alloc(dev, conv.bytes);
            let raw = input(MAX_VERIFY_M * STRIDE);
            let qkv = input(MAX_VERIFY_M * DIM);
            let gate = input(MAX_VERIFY_M * NV);
            let beta = input(MAX_VERIFY_M * NV);
            layers.push(ReplayLayer {
                state: state.as_f32_mut(),
                conv: conv.as_f32_mut(),
                raw: raw.as_f32(),
                qkv: qkv.as_f32(),
                gate: gate.as_f32(),
                beta: beta.as_f32(),
            });
            data.push([
                state,
                conv,
                expected_state,
                expected_conv,
                raw,
                qkv,
                gate,
                beta,
            ]);
        }
        let table = Recovery::upload(dev, &layers).unwrap();
        let out = DevBuf::alloc(dev, MAX_VERIFY_M * NV * 128 * 4);
        let verify_out = DevBuf::alloc(dev, out.bytes);
        // Include full commits. Chain prefixes to exercise nonzero incoming state.
        for m in 1..=MAX_VERIFY_M {
            unsafe {
                for [state, conv, expected, expected_conv, raw, qkv, gate, beta] in &data {
                    cuda_check(
                        fc_memcpy_d2d_async(expected.ptr, state.ptr, state.bytes, stream),
                        "copy state",
                    );
                    cuda_check(
                        fc_memcpy_d2d_async(expected_conv.ptr, conv.ptr, conv.bytes, stream),
                        "copy conv",
                    );
                    cuda_check(
                        fc_conv_state_advance(
                            expected_conv.as_f32_mut(),
                            raw.as_f32(),
                            m as _,
                            DIM as _,
                            3,
                            STRIDE as _,
                            stream,
                        ),
                        "advance conv",
                    );
                    cuda_check(
                        fc_gdn_recurrence(
                            qkv.as_f32(),
                            gate.as_f32(),
                            beta.as_f32(),
                            expected.as_f32_mut(),
                            out.as_f32_mut(),
                            m as _,
                            NK as _,
                            NV as _,
                            128,
                            stream,
                        ),
                        "reference state",
                    );
                    cuda_check(
                        fc_gdn_recurrence_split(
                            qkv.as_f32(),
                            gate.as_f32(),
                            beta.as_f32(),
                            state.as_f32(),
                            std::ptr::null_mut(),
                            verify_out.as_f32_mut(),
                            m as _,
                            NK as _,
                            NV as _,
                            128,
                            stream,
                        ),
                        "read-only verification",
                    );
                    cuda_check(fc_stream_sync(stream), "check verifier");
                    let n = m * NV * 128;
                    assert!(
                        read(&verify_out)[..n] == read(&out)[..n],
                        "GDN output m={m}"
                    );
                }
                cuda_check(
                    fc_strix_recover(
                        table.ptr.cast(),
                        layers.len() as _,
                        m as _,
                        NK as _,
                        NV as _,
                        STRIDE as _,
                        stream,
                    ),
                    "batched replay",
                );
                cuda_check(fc_stream_sync(stream), "sync");
            }
            for [state, conv, expected, expected_conv, ..] in &data {
                for (kind, x, y) in [("state", state, expected), ("conv", conv, expected_conv)] {
                    let a = read(x);
                    let b = read(y);
                    if let Some(i) = a.iter().zip(&b).position(|(u, v)| u != v) {
                        panic!(
                            "{kind} m={m} element {i}: {} != {}",
                            f32::from_bits(a[i]),
                            f32::from_bits(b[i])
                        );
                    }
                }
            }
        }
        unsafe {
            cuda_check(fc_stream_destroy(stream), "destroy stream");
        }
    }
}
