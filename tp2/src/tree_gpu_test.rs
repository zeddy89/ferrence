//! Offline integration test. Run only on two idle CUDA GPUs with the TP2 model.
//! Set FERRENCE_KV_VRAM_CTX=128 to exercise host spill during compaction.
use crate::basalt_file::ModelSource;
use crate::draft_tree::DraftTree;
use crate::ffi::{fc_memcpy_d2h, fc_set_device, fc_stream_sync};
use crate::tp_engine::Tp2Engine;
use std::path::Path;

const TAPS: [usize; 5] = [20, 24, 28, 32, 36];

#[test]
#[ignore = "needs two idle GPUs and FERRENCE_TEST_MODEL"]
fn verify_readout_matches_separate_topk() {
    use crate::tp_engine::{RunEngine, VerifyOutput};
    let path = std::env::var("FERRENCE_TEST_MODEL").unwrap();
    let model = ModelSource::open(Path::new(&path), None).unwrap();
    for graphs in [true, false] {
        let hp = model.hparams().unwrap();
        let mut tp = Tp2Engine::new(&model, hp, 8192, 256, graphs, true, true, true, 1).unwrap();
        tp.enable_dflash_verify(TAPS.to_vec());
        if graphs {
            tp.enable_tree_verify();
        }
        let mut eng = RunEngine::Tp2(tp);
        let prefix: Vec<_> = (0..126).map(|i| (i * 991 + 333) % 25000).collect();
        for len in 2..=8 {
            let t = DraftTree {
                len,
                tokens: [122, 382, 8888, 105, 202, 5678, 901, 5],
                paths: [1, 3, 5, 13, 19, 45, 65, 173],
            };
            for tree in [None, Some(&t)] {
                if tree.is_some() && (!graphs || len < 4) {
                    continue;
                }
                let block = &t.tokens[..len];
                eng.reset();
                eng.forward_dflash_prefill_only(&prefix).unwrap();
                let VerifyOutput::Candidates(v, i) = eng.verify_draft(block, tree, true).unwrap()
                else {
                    panic!("missing sampled readout")
                };
                let separate = eng.extract_verify_topk(len);
                assert!(v == separate.0 && i == separate.1);
                eng.reset();
                eng.forward_dflash_prefill_only(&prefix).unwrap();
                let VerifyOutput::Greedy(ids) = eng.verify_draft(block, tree, false).unwrap()
                else {
                    panic!("missing greedy readout")
                };
                for (r, &id) in ids.iter().enumerate() {
                    let row = eng.read_verify_logits_row(r);
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(max, row[id as usize]);
                    assert_eq!(
                        max,
                        v.chunks_exact(v.len() / len)
                            .nth(r)
                            .unwrap()
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max)
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs two idle GPUs, FERRENCE_TEST_MODEL and FERRENCE_TEST_DRAFT"]
fn large_batch_draft_ring() {
    use crate::dflash::DFlash2Drafter;
    use crate::tp_engine::RunEngine;
    let path = std::env::var("FERRENCE_TEST_MODEL").unwrap();
    let draft = std::env::var("FERRENCE_TEST_DRAFT").unwrap();
    let model = ModelSource::open(Path::new(&path), None).unwrap();
    let hp = model.hparams().unwrap();
    let vocab = hp.n_vocab;
    let embd = hp.n_embd;
    let mut eng =
        RunEngine::Tp2(Tp2Engine::new(&model, hp, 8192, 4096, true, true, true, true, 1).unwrap());
    let embedding = eng.draft_embedding(&model).unwrap();
    assert_eq!(embedding.buf.dev, eng.stage1_dev());
    let mut df = DFlash2Drafter::load_auto(
        Path::new(&draft),
        &model,
        embedding.clone(),
        8192,
        4096,
        vocab,
        40282, // regression for a non-float4-aligned selector stride
    )
    .unwrap();
    assert_eq!(std::rc::Rc::strong_count(&embedding), 3);
    assert!(df.kv_cap < 4096);
    let stride = df.target_layers.len() * embd;
    eng.enable_dflash_verify(df.target_layers.clone());
    let (head, dtype) = eng.lm_head_info();
    let stream = eng.stage1_stream();
    df.capture_draft_graph(head, dtype, stream);
    let tokens: Vec<_> = (0..4096).map(|i| (i * 2371 + 321) % 45000).collect();
    eng.forward_dflash_prefill_only(&tokens).unwrap();
    let rows = eng.target_features_ptr();
    df.inject_context(rows, 4096, 0, stream);
    let large = df.snapshot_kv(stream);
    assert_eq!(large.pos, 4096);
    let expected = df.draft_block(760, 4096, head, dtype, stream);
    assert!(expected.iter().all(|&v| (0..vocab as i32).contains(&v)));

    // Overwrite the ring, then replay exactly its retained suffix with the
    // original absolute positions. Compare every byte, including wraparound.
    df.reset();
    df.inject_context(rows, df.kv_cap, 0, stream);
    let start = 4096 - df.kv_cap;
    let tail = unsafe { rows.add(start * stride) };
    df.inject_context(tail, df.kv_cap, start, stream);
    let split = df.snapshot_kv(stream);
    assert_eq!(split.pos, large.pos);
    assert!(split.k_layers == large.k_layers && split.v_layers == large.v_layers);
    assert_eq!(df.draft_block(760, 4096, head, dtype, stream), expected);
}

fn prefill(eng: &mut Tp2Engine<'_>, prefix: &[i32]) {
    eng.reset();
    for chunk in prefix.chunks(512) {
        eng.forward_dflash_step(chunk, false, false).unwrap();
    }
}

fn exercise(
    eng: &mut Tp2Engine<'_>,
    prefix: &[i32],
    tree: &DraftTree,
    visit: &[usize],
    linear: bool,
) -> [Vec<f32>; 3] {
    prefill(eng, prefix);
    let selected: Vec<_> = visit.iter().map(|&r| tree.tokens[r]).collect();
    let logits;
    if linear {
        let mut block = selected.clone();
        // For paths with at least two rows this also checks the fast commit
        // path against compaction and replay of a wider speculative block.
        block.resize(selected.len().max(2), 666);
        eng.forward_dflash_step(&block, true, true).unwrap();
        logits = eng.read_verify_logits_row(selected.len() - 1);
        eng.rollback_verify(block.len(), selected.len());
    } else {
        eng.forward_tree(tree).unwrap();
        logits = eng.read_verify_logits_row(*visit.last().unwrap());
        eng.commit_tree(tree, visit);
    }
    assert_eq!(eng.history_tokens(), [prefix, &selected].concat());
    assert_eq!(eng.pos, eng.history_tokens().len());
    let mut features = vec![0f32; selected.len() * TAPS.len() * eng.hp.n_embd];
    unsafe {
        assert_eq!(fc_set_device(eng.stage1_dev()), 0);
        assert_eq!(fc_stream_sync(eng.stage1_stream()), 0);
        assert_eq!(
            fc_memcpy_d2h(
                features.as_mut_ptr().cast(),
                eng.target_features_ptr().cast(),
                features.len() * 4
            ),
            0
        );
    }
    eng.forward_dflash_step(&[29, 417, 99, 812], true, true)
        .unwrap();
    let follow = eng.read_verify_logits_row(3);
    eng.rollback_verify(4, 4);
    [logits, features, follow]
}

#[test]
#[ignore = "needs two idle CUDA GPUs and FERRENCE_TEST_MODEL"]
fn tree_gpu_sibling_isolation() {
    let model_path = std::env::var("FERRENCE_TEST_MODEL").unwrap();
    let model = ModelSource::open(Path::new(&model_path), None).unwrap();
    let hp = model.hparams().unwrap();
    let mut eng = Tp2Engine::new(&model, hp, 8192, 512, true, true, true, true, 1).unwrap();
    eng.enable_dflash_verify(TAPS.to_vec());
    eng.enable_tree_verify();
    for prefix_len in [23, 53, 125, 188, 247, 323] {
        let prefix: Vec<i32> = (0..prefix_len).map(|i| (i * 2237 + 41) % 43000).collect();
        let mut reference = Vec::new();
        for width in (2..=8).rev() {
            prefill(&mut eng, &prefix);
            let tokens = [121, 322, 8014, 33, 246, 191, 266, 3700];
            eng.forward_dflash_step(&tokens[..width], true, true)
                .unwrap();
            let v = eng.read_verify_logits_row(0);
            assert!(v.iter().all(|x| x.is_finite()));
            if reference.is_empty() {
                reference = v;
            } else {
                assert!(
                    v == reference,
                    "anchor changed at prefix={prefix_len} width={width}"
                );
            }
            eng.rollback_verify(width, 1);
        }
    }
    // Cover both sides of split boundaries, including a non-contiguous
    // gather from spill to VRAM and overlapping attention tiles.
    let mut checked = 0;
    for (prefix_len, len, paths) in [
        (23, 4, [1, 3, 5, 13, 19, 45, 65, 173]),
        (31, 5, [1, 3, 5, 13, 19, 45, 65, 173]),
        (123, 6, [1, 3, 5, 13, 19, 45, 65, 173]),
        (129, 7, [1, 3, 5, 13, 19, 45, 65, 173]),
        (326, 8, [1, 3, 5, 13, 19, 45, 65, 173]),
        (126, 8, [1, 3, 5, 9, 17, 33, 65, 129]),
        (125, 8, [1, 3, 5, 13, 29, 61, 125, 253]),
        (2239, 8, [1, 3, 5, 13, 19, 45, 65, 173]),
        (4509, 8, [1, 3, 5, 13, 29, 61, 125, 253]),
    ] {
        let prefix: Vec<i32> = (0..prefix_len).map(|i| (i * 2371 + 321) % 45000).collect();
        let tree = DraftTree {
            len,
            tokens: [122, 382, 8888, 105, 202, 5678, 901, 5],
            paths,
        };
        for node in 0..len {
            if prefix_len > 512 && node != len - 1 {
                continue;
            }
            let visit: Vec<_> = (0..len)
                .filter(|r| tree.paths[node] & (1 << r) != 0)
                .collect();
            let mut changed = tree.clone();
            for i in 0..len {
                if !visit.contains(&i) {
                    changed.tokens[i] += 16537;
                }
            }
            let a = exercise(&mut eng, &prefix, &tree, &visit, false);
            let b = exercise(&mut eng, &prefix, &changed, &visit, false);
            let c = exercise(&mut eng, &prefix, &tree, &visit, true);
            for (i, what) in ["logits", "draft features", "subsequent logits"]
                .iter()
                .enumerate()
            {
                let id = format!("prefix={prefix_len} len={len} node={node} {what}");
                assert!(a[i].iter().all(|v| v.is_finite()), "non-finite {id}");
                assert!(a[i] == b[i], "sibling leak at {id}");
                assert!(a[i] == c[i], "linear path mismatch at {id}");
            }
            checked += 1;
        }
    }
    println!(
        "Checked {checked} paths with KV VRAM capacity {}",
        eng.vram_ctx
    );
}
