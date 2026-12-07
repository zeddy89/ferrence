use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use anyhow::{bail, Result};
use half::{bf16, f16};

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
pub fn dequant_iq4_nl_row(src: &[u8], dst: &mut [f32]) {
    let k = dst.len();
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    for b in 0..nb {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            out[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
            out[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

#[inline]
pub fn dequant_bf16_row(src: &[u8], dst: &mut [f32]) {
    for (i, out) in dst.iter_mut().enumerate() {
        *out = bf16::from_le_bytes([src[2 * i], src[2 * i + 1]]).to_f32();
    }
}

#[inline]
pub fn dequant_q8_0_row(src: &[u8], dst: &mut [f32]) {
    let k = dst.len();
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    for b in 0..nb {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..34];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..32 {
            out[j] = d * ((qs[j] as i8) as f32);
        }
    }
}

/// Compute PLE n-gram row indices and gather [n_tokens, ple_n_heads * ple_head_dim] FP32 from mmap'd table.
/// Matches llama.cpp `llm_graph_input_qwen4exp_ple::set_input` bit-for-bit.
pub fn gather_ple_embeddings(
    gguf: &GgufModel,
    hp: &Qwen4HParams,
    history_tokens: &[i32], // all tokens up to and including the current batch
    batch_start: usize,     // index in history_tokens where current batch begins
    out: &mut [f32],        // length = n_tokens * (ple_n_heads * ple_head_dim)
) -> Result<()> {
    let (info, table_bytes) = gguf.tensor_bytes("per_layer_token_embd.weight")?;
    let n_tokens = history_tokens.len() - batch_start;
    let n_gram = hp.ple_ngram_size;
    let n_heads = hp.ple_n_heads;
    let per_gram = hp.ple_heads_per_ngram;
    let head_dim = hp.ple_head_dim;
    let eos = hp.ple_eos_token_id;
    let row_bytes = info.dtype.row_bytes(head_dim);

    let scale: f32 = if let Ok((_, sb)) = gguf.tensor_bytes("per_layer_token_embd.scale") {
        f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
    } else {
        1.0
    };

    for i in 0..n_tokens {
        let pos = batch_start + i;
        let mut ctx = [0i64; 8];
        ctx[0] = history_tokens[pos] as i64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut || pos < s {
                -1
            } else {
                history_tokens[pos - s]
            };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos as i64 } else { t as i64 };
        }

        let tok_out = &mut out[i * n_heads * head_dim..(i + 1) * n_heads * head_dim];
        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(hp.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(hp.ple_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = ((mixed % hp.ple_head_vocab_sizes[h_i]) + hp.ple_head_offsets[h_i]) as usize;
                let row_slice = &table_bytes[row * row_bytes..(row + 1) * row_bytes];
                let dst_slice = &mut tok_out[h_i * head_dim..(h_i + 1) * head_dim];
                match info.dtype {
                    GgmlType::Iq4Nl => dequant_iq4_nl_row(row_slice, dst_slice),
                    GgmlType::Q8_0 => dequant_q8_0_row(row_slice, dst_slice),
                    GgmlType::Bf16 => dequant_bf16_row(row_slice, dst_slice),
                    GgmlType::F16 => {
                        for j in 0..head_dim {
                            dst_slice[j] = f16::from_le_bytes([row_slice[2 * j], row_slice[2 * j + 1]]).to_f32();
                        }
                    }
                    GgmlType::F32 => {
                        for j in 0..head_dim {
                            dst_slice[j] = f32::from_le_bytes(row_slice[4 * j..4 * j + 4].try_into().unwrap());
                        }
                    }
                    other => bail!("unsupported PLE table dtype {:?}", other),
                }
                if scale != 1.0 {
                    for x in dst_slice.iter_mut() {
                        *x *= scale;
                    }
                }
            }
        }
    }
    Ok(())
}
