//! Consolidated Mistral safetensors Metal weight loader for `NemoChonk-Nano-95B-A7B-Preview`.
//!
//! Opens `consolidated-*.safetensors` via mmap, skips unused multimodal `vision_encoder.*` prefixes,
//! converts `.qscale_weight` (and optionally dense/GDP/`routed_expert_up_proj`/`output`) tensors
//! into `1x32 MXFP8` (`E4M3` + `UE8M0`) in parallel on CPU directly into `MTLBuffer`s, stacks
//! `512` `MXFP4` experts per layer into contiguous buffers, and DROPS the `Safetensors` mmap
//! before KV cache / state / scratch allocation so peak unified memory never double-counts!

use crate::nemochonk_config::{
    f32_to_e4m3_rtne, quantize_bf16_qscale_to_mxfp8_cpu, upward_pow2_scale_f32, NemoBlockSpec,
    NemoChonkConfig, NemoFfnKind, NemoMixerKind,
};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{ensure, Result};
use half::bf16;
use std::path::Path;
use vk::{Buf, Gpu};

pub enum LinearWeight {
    Bf16(Buf),
    Mxfp8 { codes: Buf, scales: Buf },
}

pub struct NemoWideConnMetal {
    pub read_logit: Buf,      // BF16 [3]
    pub write_logit: Buf,     // BF16 [3]
    pub retention_logit: Buf, // BF16 [3]
}

pub struct NemoGdpMetal {
    pub w_proj_all: LinearWeight,
    pub conv_w: Buf,   // BF16 [conv_dim, 4]
    pub a_log: Buf,    // BF16 [H]
    pub dt_bias: Buf,  // BF16 [H]
    pub o_norm_w: Buf, // BF16 [o_dim]
    pub wo: LinearWeight,
}

pub struct NemoDsaMetal {
    pub wqkv: LinearWeight,
    pub wo: LinearWeight,
    pub q_input_norm_w: Buf, // BF16 [dim]
    pub q_input_norm_b: Buf, // BF16 [dim]
    pub indexer_wq_b: LinearWeight,
    pub indexer_wk_weights: LinearWeight,
    pub indexer_k_norm_w: Buf, // BF16 [dsa_hd]
    pub indexer_k_norm_b: Buf, // BF16 [dsa_hd]
}

pub enum NemoMixerMetal {
    Gdp(NemoGdpMetal),
    Dsa(NemoDsaMetal),
}

pub struct NemoDenseFfnMetal {
    pub w1: LinearWeight,
    pub w2: LinearWeight,
}

pub struct NemoLatentMoEMetal {
    pub shortcut_read_logit: Option<Buf>, // BF16 [3] (None on MTP)
    pub shortcut_pre_norm_w: Buf,         // BF16 [dim]
    pub gate_and_down: LinearWeight,      // BF16 [E + latent_dim, dim]
    pub router_biases: Buf,               // F32 [E]
    pub experts_w1: Buf,                  // U8 [E, moe_hidden, latent_dim / 2]
    pub experts_w1_scale: Buf,            // U8 [E, moe_hidden, latent_dim / 32]
    pub experts_w2: Buf,                  // U8 [E, latent_dim, moe_hidden / 2]
    pub experts_w2_scale: Buf,            // U8 [E, latent_dim, moe_hidden / 32]
    pub routed_expert_norm_w: Buf,        // BF16 [latent_dim]
    pub routed_expert_up_proj: LinearWeight,
    pub shared_w1: LinearWeight,
    pub shared_w2: LinearWeight,
}

pub enum NemoFfnMetal {
    None,
    Dense {
        norm_w: Buf,
        conn: NemoWideConnMetal,
        mlp: NemoDenseFfnMetal,
    },
    LatentMoE {
        norm_w: Buf,
        conn: NemoWideConnMetal,
        moe: NemoLatentMoEMetal,
    },
}

pub struct NemoBlockMetal {
    pub spec: NemoBlockSpec,
    pub attn_norm_w: Buf,
    pub attn_conn: NemoWideConnMetal,
    pub mixer: NemoMixerMetal,
    pub ffn: NemoFfnMetal,
}

pub struct NemoMtpMetal {
    pub norm_e_w: Buf,
    pub norm_h_w: Buf,
    pub mtp_linear: LinearWeight,
    pub attn_norm_w: Buf,
    pub dsa: NemoDsaMetal,
    pub ffn_norm_w: Buf,
    pub moe: NemoLatentMoEMetal,
    pub final_norm_w: Buf,
}

pub struct NemoChonkWeightsMetal {
    pub tok_embeddings: Buf,   // BF16 [vocab_size, dim]
    pub final_read_logit: Buf, // BF16 [3]
    pub final_norm_w: Buf,     // BF16 [dim]
    pub lm_head: LinearWeight,
    pub blocks: Vec<NemoBlockMetal>,
    pub mtp: Option<NemoMtpMetal>,
    pub total_bytes: u64,
}

fn alloc_from_slice(gpu: &Gpu, bytes: &[u8], total: &mut u64) -> Result<Buf> {
    let sz = (bytes.len().max(16) as u64 + 15) & !15;
    let buf = gpu.alloc(sz)?;
    if !bytes.is_empty() {
        gpu.write_buf(&buf, bytes)?;
    }
    *total += sz;
    Ok(buf)
}

fn alloc_stacked_slices(gpu: &Gpu, parts: &[&[u8]], total: &mut u64) -> Result<Buf> {
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let sz = (len.max(16) as u64 + 15) & !15;
    let buf = gpu.alloc(sz)?;
    let mut off = 0u64;
    for p in parts {
        if !p.is_empty() {
            gpu.write_buf_at(&buf, off, p)?;
            off += p.len() as u64;
        }
    }
    *total += sz;
    Ok(buf)
}

/// Parallel CPU BF16 `[rows, cols]` -> `1x32 MXFP8` (`E4M3` + `UE8M0`).
/// Matches `upward_pow2_scale_f32(amax, 0.0, 448.0)` and `f32_to_e4m3_rtne` verbatim.
/// Constant-time exact BF16 -> E4M3FN lookup table (64 KiB, initialized once).
pub(crate) fn f32_to_e4m3_rtne_fast(val: f32) -> u8 {
    use std::sync::OnceLock;
    static BF16_E4M3_LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    let lut = BF16_E4M3_LUT.get_or_init(|| {
        let mut t = Box::new([0u8; 65536]);
        for bits in 0..=u16::MAX {
            t[bits as usize] = f32_to_e4m3_rtne(bf16::from_bits(bits).to_f32());
        }
        t
    });
    if val.is_nan() {
        return 0x7F;
    }
    let clamped = bf16::from_f32(val.clamp(-448.0, 448.0));
    lut[clamped.to_bits() as usize]
}

fn quantize_bf16_to_mxfp8_parallel(w_bytes: &[u8], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(cols % 32 == 0, "MXFP8 cols must be divisible by 32, got {cols}");
    ensure!(w_bytes.len() == rows * cols * 2, "BF16 byte len mismatch");
    let k32 = cols / 32;
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![127u8; rows * k32];

    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(rows.max(1)).min(16);
    let rows_per = rows.div_ceil(n_threads);

    std::thread::scope(|sc| {
        let mut c_rest = codes.as_mut_slice();
        let mut s_rest = scales.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * rows_per;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per).min(rows);
            let cnt = r1 - r0;
            let (c_chunk, c_tail) = c_rest.split_at_mut(cnt * cols);
            let (s_chunk, s_tail) = s_rest.split_at_mut(cnt * k32);
            c_rest = c_tail;
            s_rest = s_tail;
            let w_chunk = &w_bytes[r0 * cols * 2..r1 * cols * 2];
            sc.spawn(move || {
                for r in 0..cnt {
                    let row_w = &w_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let row_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let row_s = &mut s_chunk[r * k32..(r + 1) * k32];
                    for g in 0..k32 {
                        let base = g * 32;
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for j in 0..32 {
                            let idx = (base + j) * 2;
                            let v = bf16::from_le_bytes([row_w[idx], row_w[idx + 1]]).to_f32();
                            vals[j] = v;
                            let a = v.abs();
                            if a > amax {
                                amax = a;
                            }
                        }
                        let (_s, inv, exp) = upward_pow2_scale_f32(amax, 0.0, 448.0);
                        row_s[g] = if amax > 0.0 { exp } else { 127 };
                        for j in 0..32 {
                            row_c[base + j] = f32_to_e4m3_rtne_fast(vals[j] * inv);
                        }
                    }
                }
            });
        }
    });
    Ok((codes, scales))
}

pub(super) fn quantize_bf16_qscale_parallel(
    w_bytes: &[u8],
    qs_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if rows < 256 || cols % 32 != 0 {
        return quantize_bf16_qscale_to_mxfp8_cpu(w_bytes, qs_bytes, rows, cols);
    }
    let k32 = cols / 32;
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![127u8; rows * k32];
    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(rows).min(16);
    let rows_per = rows.div_ceil(n_threads);
    let first_err = std::sync::Mutex::new(None::<anyhow::Error>);
    std::thread::scope(|sc| {
        let mut c_rest = codes.as_mut_slice();
        let mut s_rest = scales.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * rows_per;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per).min(rows);
            let cnt = r1 - r0;
            let (c_chunk, c_tail) = c_rest.split_at_mut(cnt * cols);
            let (s_chunk, s_tail) = s_rest.split_at_mut(cnt * k32);
            c_rest = c_tail;
            s_rest = s_tail;
            let w_chunk = &w_bytes[r0 * cols * 2..r1 * cols * 2];
            let q_chunk = &qs_bytes[r0 * k32 * 4..r1 * k32 * 4];
            let err_ref = &first_err;
            sc.spawn(move || {
                for r in 0..cnt {
                    let row_w = &w_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let row_q = &q_chunk[r * k32 * 4..(r + 1) * k32 * 4];
                    let row_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let row_s = &mut s_chunk[r * k32..(r + 1) * k32];
                    for g in 0..k32 {
                        let s_bits = u32::from_le_bytes(row_q[g * 4..g * 4 + 4].try_into().unwrap());
                        if (s_bits & 0x807F_FFFF) != 0 {
                            let mut slot = err_ref.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(anyhow::anyhow!(
                                    "MXFP8 qscale_weight must be a positive power of two (got bits 0x{s_bits:08x})"
                                ));
                            }
                            return;
                        }
                        let exp = ((s_bits >> 23) & 0xFF) as u8;
                        if !(1..=254).contains(&exp) {
                            let mut slot = err_ref.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(anyhow::anyhow!(
                                    "MXFP8 qscale_weight exponent {exp} out of [1, 254]"
                                ));
                            }
                            return;
                        }
                        let inv_s = 1.0f32 / f32::from_bits(s_bits);
                        row_s[g] = exp;
                        let base = g * 32;
                        for j in 0..32 {
                            let idx = (base + j) * 2;
                            let v = bf16::from_le_bytes([row_w[idx], row_w[idx + 1]]).to_f32();
                            row_c[base + j] = f32_to_e4m3_rtne_fast(v * inv_s);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    Ok((codes, scales))
}

fn load_linear_maybe_mxfp8(
    gpu: &Gpu,
    st: &Safetensors,
    prefix: &str,
    rows: usize,
    cols: usize,
    auto_quant_mxfp8: bool,
    total: &mut u64,
) -> Result<LinearWeight> {
    let w_name = format!("{prefix}.weight");
    let qs_name = format!("{prefix}.qscale_weight");
    let w_bytes = st.get(&w_name, Dtype::Bf16, &[rows, cols])?;
    if auto_quant_mxfp8 && st.has(&qs_name) && cols.is_multiple_of(32) {
        let qs_bytes = st.get(&qs_name, Dtype::F32, &[rows, cols / 32])?;
        let (codes, scales) = quantize_bf16_qscale_parallel(w_bytes, qs_bytes, rows, cols)?;
        let c_buf = alloc_from_slice(gpu, &codes, total)?;
        let s_buf = alloc_from_slice(gpu, &scales, total)?;
        Ok(LinearWeight::Mxfp8 { codes: c_buf, scales: s_buf })
    } else if auto_quant_mxfp8 && cols.is_multiple_of(32) {
        let (codes, scales) = quantize_bf16_to_mxfp8_parallel(w_bytes, rows, cols)?;
        let c_buf = alloc_from_slice(gpu, &codes, total)?;
        let s_buf = alloc_from_slice(gpu, &scales, total)?;
        Ok(LinearWeight::Mxfp8 { codes: c_buf, scales: s_buf })
    } else {
        Ok(LinearWeight::Bf16(alloc_from_slice(gpu, w_bytes, total)?))
    }
}

fn load_stacked_linear_maybe_mxfp8(
    gpu: &Gpu,
    st: &Safetensors,
    parts: &[(&str, usize)],
    cols: usize,
    auto_quant_mxfp8: bool,
    total: &mut u64,
) -> Result<LinearWeight> {
    let all_have_qscale = parts.iter().all(|(p, _)| st.has(&format!("{p}.qscale_weight")));
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if auto_quant_mxfp8 && all_have_qscale && cols.is_multiple_of(32) {
        let c_sz = ((total_rows * cols).max(16) as u64 + 15) & !15;
        let s_sz = ((total_rows * (cols / 32)).max(16) as u64 + 15) & !15;
        let c_buf = gpu.alloc(c_sz)?;
        let s_buf = gpu.alloc(s_sz)?;
        *total += c_sz + s_sz;
        let mut r_off = 0usize;
        for &(pfx, rows) in parts {
            let w_bytes = st.get(&format!("{pfx}.weight"), Dtype::Bf16, &[rows, cols])?;
            let qs_bytes = st.get(&format!("{pfx}.qscale_weight"), Dtype::F32, &[rows, cols / 32])?;
            let (codes, scales) = quantize_bf16_qscale_parallel(w_bytes, qs_bytes, rows, cols)?;
            gpu.write_buf_at(&c_buf, (r_off * cols) as u64, &codes)?;
            gpu.write_buf_at(&s_buf, (r_off * (cols / 32)) as u64, &scales)?;
            r_off += rows;
        }
        Ok(LinearWeight::Mxfp8 { codes: c_buf, scales: s_buf })
    } else if auto_quant_mxfp8 && cols.is_multiple_of(32) {
        let c_sz = ((total_rows * cols).max(16) as u64 + 15) & !15;
        let s_sz = ((total_rows * (cols / 32)).max(16) as u64 + 15) & !15;
        let c_buf = gpu.alloc(c_sz)?;
        let s_buf = gpu.alloc(s_sz)?;
        *total += c_sz + s_sz;
        let mut r_off = 0usize;
        for &(pfx, rows) in parts {
            let w_bytes = st.get(&format!("{pfx}.weight"), Dtype::Bf16, &[rows, cols])?;
            let (codes, scales) = quantize_bf16_to_mxfp8_parallel(w_bytes, rows, cols)?;
            gpu.write_buf_at(&c_buf, (r_off * cols) as u64, &codes)?;
            gpu.write_buf_at(&s_buf, (r_off * (cols / 32)) as u64, &scales)?;
            r_off += rows;
        }
        Ok(LinearWeight::Mxfp8 { codes: c_buf, scales: s_buf })
    } else {
        let mut slices = Vec::with_capacity(parts.len());
        for &(pfx, rows) in parts {
            slices.push(st.get(&format!("{pfx}.weight"), Dtype::Bf16, &[rows, cols])?);
        }
        Ok(LinearWeight::Bf16(alloc_stacked_slices(gpu, &slices, total)?))
    }
}

fn load_wide_conn(
    gpu: &Gpu,
    st: &Safetensors,
    pfx: &str,
    n_res: usize,
    total: &mut u64,
) -> Result<NemoWideConnMetal> {
    Ok(NemoWideConnMetal {
        read_logit: alloc_from_slice(
            gpu,
            st.get(&format!("{pfx}.reader.read_logit"), Dtype::Bf16, &[n_res])?,
            total,
        )?,
        write_logit: alloc_from_slice(
            gpu,
            st.get(&format!("{pfx}.writer.write_logit"), Dtype::Bf16, &[n_res])?,
            total,
        )?,
        retention_logit: alloc_from_slice(
            gpu,
            st.get(&format!("{pfx}.writer.discount.retention_logit"), Dtype::Bf16, &[n_res])?,
            total,
        )?,
    })
}

fn load_dsa(
    gpu: &Gpu,
    st: &Safetensors,
    pfx: &str,
    cfg: &NemoChonkConfig,
    fp8_weights: bool,
    total: &mut u64,
) -> Result<NemoDsaMetal> {
    let wq_p = format!("{pfx}.attention.wq");
    let wk_p = format!("{pfx}.attention.wk");
    let wv_p = format!("{pfx}.attention.wv");
    let wqkv = load_stacked_linear_maybe_mxfp8(
        gpu,
        st,
        &[
            (&wq_p, cfg.n_heads * cfg.head_dim),
            (&wk_p, cfg.n_kv_heads * cfg.head_dim),
            (&wv_p, cfg.n_kv_heads * cfg.head_dim),
        ],
        cfg.dim,
        fp8_weights,
        total,
    )?;
    let wo = load_linear_maybe_mxfp8(
        gpu,
        st,
        &format!("{pfx}.attention.wo"),
        cfg.dim,
        cfg.n_heads * cfg.head_dim,
        fp8_weights,
        total,
    )?;
    let q_input_norm_w = alloc_from_slice(
        gpu,
        st.get(&format!("{pfx}.attention.indexer.q_input_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
        total,
    )?;
    let q_input_norm_b = alloc_from_slice(
        gpu,
        st.get(&format!("{pfx}.attention.indexer.q_input_norm.bias"), Dtype::Bf16, &[cfg.dim])?,
        total,
    )?;
    let indexer_wq_b = load_linear_maybe_mxfp8(
        gpu,
        st,
        &format!("{pfx}.attention.indexer.wq_b"),
        cfg.dsa_n_heads * cfg.dsa_head_dim,
        cfg.dim,
        fp8_weights,
        total,
    )?;
    let iwk = st.get(
        &format!("{pfx}.attention.indexer.wk.weight"),
        Dtype::Bf16,
        &[cfg.dsa_head_dim, cfg.dim],
    )?;
    let iwp = st.get(
        &format!("{pfx}.attention.indexer.weights_proj.weight"),
        Dtype::Bf16,
        &[cfg.dsa_n_heads, cfg.dim],
    )?;
    let indexer_wk_weights = LinearWeight::Bf16(alloc_stacked_slices(gpu, &[iwk, iwp], total)?);
    let indexer_k_norm_w = alloc_from_slice(
        gpu,
        st.get(&format!("{pfx}.attention.indexer.k_norm.weight"), Dtype::Bf16, &[cfg.dsa_head_dim])?,
        total,
    )?;
    let indexer_k_norm_b = alloc_from_slice(
        gpu,
        st.get(&format!("{pfx}.attention.indexer.k_norm.bias"), Dtype::Bf16, &[cfg.dsa_head_dim])?,
        total,
    )?;
    Ok(NemoDsaMetal {
        wqkv,
        wo,
        q_input_norm_w,
        q_input_norm_b,
        indexer_wq_b,
        indexer_wk_weights,
        indexer_k_norm_w,
        indexer_k_norm_b,
    })
}

fn load_latent_moe(
    gpu: &Gpu,
    st: &Safetensors,
    pfx: &str,
    cfg: &NemoChonkConfig,
    fp8_weights: bool,
    has_wide_reader: bool,
    total: &mut u64,
) -> Result<NemoLatentMoEMetal> {
    let load_shortcut_reader = has_wide_reader && cfg.moe_shortcut;
    let load_shortcut_norm = load_shortcut_reader || (!has_wide_reader && cfg.mtp_shortcut_moe);
    let shortcut_read_logit = if load_shortcut_reader {
        Some(alloc_from_slice(
            gpu,
            st.get(&format!("{pfx}.shortcut_moe_reader.read_logit"), Dtype::Bf16, &[cfg.num_residuals])?,
            total,
        )?)
    } else {
        None
    };
    let shortcut_pre_norm_w = if load_shortcut_norm {
        alloc_from_slice(
            gpu,
            st.get(&format!("{pfx}.shortcut_moe_pre_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
            total,
        )?
    } else {
        // Keep a valid placeholder binding for the MTP placeholder pipe when shortcut-MoE is
        // disabled; the tensor is never read in that case.
        alloc_from_slice(gpu, &[0u8; 16], total)?
    };
    let gate_b = st.get(&format!("{pfx}.gate.weight"), Dtype::Bf16, &[cfg.moe_num_experts, cfg.dim])?;
    let down_b = st.get(
        &format!("{pfx}.routed_expert_down_proj.weight"),
        Dtype::Bf16,
        &[cfg.moe_latent_dim, cfg.dim],
    )?;
    let gate_and_down = LinearWeight::Bf16(alloc_stacked_slices(gpu, &[gate_b, down_b], total)?);

    let router_biases = if cfg.moe_use_bias {
        alloc_from_slice(
            gpu,
            st.get(&format!("{pfx}.router_biases"), Dtype::F32, &[cfg.moe_num_experts])?,
            total,
        )?
    } else {
        let sz = (cfg.moe_num_experts * 4).max(16) as u64;
        let b = gpu.alloc(sz)?;
        *total += sz;
        b
    };

    let e_cnt = cfg.moe_num_experts;
    let w1_one = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 2);
    let w1s_one = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 32);
    let w2_one = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 2);
    let w2s_one = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 32);

    let experts_w1 = gpu.alloc(((e_cnt * w1_one).max(16) as u64 + 15) & !15)?;
    let experts_w1_scale = gpu.alloc(((e_cnt * w1s_one).max(16) as u64 + 15) & !15)?;
    let experts_w2 = gpu.alloc(((e_cnt * w2_one).max(16) as u64 + 15) & !15)?;
    let experts_w2_scale = gpu.alloc(((e_cnt * w2s_one).max(16) as u64 + 15) & !15)?;
    *total += ((e_cnt * w1_one).max(16) as u64 + 15) & !15;
    *total += ((e_cnt * w1s_one).max(16) as u64 + 15) & !15;
    *total += ((e_cnt * w2_one).max(16) as u64 + 15) & !15;
    *total += ((e_cnt * w2s_one).max(16) as u64 + 15) & !15;

    let mut w1_slices = Vec::with_capacity(e_cnt);
    let mut w1s_slices = Vec::with_capacity(e_cnt);
    let mut w2_slices = Vec::with_capacity(e_cnt);
    let mut w2s_slices = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        w1_slices.push(st.get(
            &format!("{pfx}.experts.{e}.w1.weight"),
            Dtype::U8,
            &[cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 2],
        )?);
        w1s_slices.push(st.get(
            &format!("{pfx}.experts.{e}.w1.weight_scale"),
            Dtype::U8,
            &[cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 32],
        )?);
        w2_slices.push(st.get(
            &format!("{pfx}.experts.{e}.w2.weight"),
            Dtype::U8,
            &[cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 2],
        )?);
        w2s_slices.push(st.get(
            &format!("{pfx}.experts.{e}.w2.weight_scale"),
            Dtype::U8,
            &[cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 32],
        )?);
    }
    let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(e_cnt.max(1)).min(12);
    let chunk = e_cnt.div_ceil(n_threads);
    std::thread::scope(|sc| {
        for t in 0..n_threads {
            let e0 = t * chunk;
            if e0 >= e_cnt {
                break;
            }
            let e1 = (e0 + chunk).min(e_cnt);
            let (w1_r, w1s_r, w2_r, w2s_r) = (&experts_w1, &experts_w1_scale, &experts_w2, &experts_w2_scale);
            let (s1, s1s, s2, s2s) = (&w1_slices[e0..e1], &w1s_slices[e0..e1], &w2_slices[e0..e1], &w2s_slices[e0..e1]);
            sc.spawn(move || {
                for i in 0..(e1 - e0) {
                    let e = e0 + i;
                    gpu.write_buf_at(w1_r, (e * w1_one) as u64, s1[i]).unwrap();
                    gpu.write_buf_at(w1s_r, (e * w1s_one) as u64, s1s[i]).unwrap();
                    gpu.write_buf_at(w2_r, (e * w2_one) as u64, s2[i]).unwrap();
                    gpu.write_buf_at(w2s_r, (e * w2s_one) as u64, s2s[i]).unwrap();
                }
            });
        }
    });

    let routed_expert_norm_w = alloc_from_slice(
        gpu,
        st.get(&format!("{pfx}.routed_expert_norm.weight"), Dtype::Bf16, &[cfg.moe_latent_dim])?,
        total,
    )?;
    let routed_expert_up_proj = load_linear_maybe_mxfp8(
        gpu,
        st,
        &format!("{pfx}.routed_expert_up_proj"),
        cfg.dim,
        cfg.moe_latent_dim,
        fp8_weights,
        total,
    )?;
    let sh_hid = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
    let shared_w1 = load_linear_maybe_mxfp8(
        gpu,
        st,
        &format!("{pfx}.shared_experts.w1"),
        sh_hid,
        cfg.dim,
        fp8_weights,
        total,
    )?;
    let shared_w2 = load_linear_maybe_mxfp8(
        gpu,
        st,
        &format!("{pfx}.shared_experts.w2"),
        cfg.dim,
        sh_hid,
        fp8_weights,
        total,
    )?;

    Ok(NemoLatentMoEMetal {
        shortcut_read_logit,
        shortcut_pre_norm_w,
        gate_and_down,
        router_biases,
        experts_w1,
        experts_w1_scale,
        experts_w2,
        experts_w2_scale,
        routed_expert_norm_w,
        routed_expert_up_proj,
        shared_w1,
        shared_w2,
    })
}

fn get_conv1d_slice<'a>(st: &'a Safetensors, name: &str, ch: usize, kw: usize) -> Result<&'a [u8]> {
    if let Ok(b) = st.get(name, Dtype::Bf16, &[ch, kw]) {
        Ok(b)
    } else {
        st.get(name, Dtype::Bf16, &[ch, 1, kw])
    }
}

impl NemoChonkWeightsMetal {
    pub fn load(
        gpu: &Gpu,
        dir: &Path,
        cfg: &NemoChonkConfig,
        fp8_weights: bool,
        load_mtp: bool,
    ) -> Result<Self> {
        let st = Safetensors::open_dir(dir)?;
        let mut total = 0u64;

        let emb_bytes = st.get("tok_embeddings.weight", Dtype::Bf16, &[cfg.vocab_size, cfg.dim])?;
        let tok_embeddings = alloc_from_slice(gpu, emb_bytes, &mut total)?;
        let final_read_logit = alloc_from_slice(
            gpu,
            st.get("wide_residual_readout.read_logit", Dtype::Bf16, &[cfg.num_residuals])?,
            &mut total,
        )?;
        let final_norm_w = alloc_from_slice(gpu, st.get("norm.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
        let lm_head = if cfg.tied_embeddings {
            if fp8_weights && cfg.dim.is_multiple_of(32) {
                let (codes, scales) = quantize_bf16_to_mxfp8_parallel(emb_bytes, cfg.vocab_size, cfg.dim)?;
                let c_buf = alloc_from_slice(gpu, &codes, &mut total)?;
                let s_buf = alloc_from_slice(gpu, &scales, &mut total)?;
                LinearWeight::Mxfp8 { codes: c_buf, scales: s_buf }
            } else {
                LinearWeight::Bf16(alloc_from_slice(gpu, emb_bytes, &mut total)?)
            }
        } else {
            load_linear_maybe_mxfp8(gpu, &st, "output", cfg.vocab_size, cfg.dim, fp8_weights, &mut total)?
        };

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for spec in &cfg.blocks {
            let mpfx = format!("layers.{}", spec.mixer_sublayer);
            let attn_norm_w = alloc_from_slice(
                gpu,
                st.get(&format!("{mpfx}.attention_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let attn_conn = load_wide_conn(gpu, &st, &format!("{mpfx}.attention_connection"), cfg.num_residuals, &mut total)?;
            let mixer = match spec.mixer {
                NemoMixerKind::Gdp => {
                    let wq_p = format!("{mpfx}.attention.wq");
                    let wk_p = format!("{mpfx}.attention.wk");
                    let wv_p = format!("{mpfx}.attention.wv");
                    let wg_p = format!("{mpfx}.attention.wo_gate");
                    let wd_p = format!("{mpfx}.attention.w_decay");
                    let wb_p = format!("{mpfx}.attention.w_beta");
                    let w_proj_all = load_stacked_linear_maybe_mxfp8(
                        gpu,
                        &st,
                        &[
                            (&wq_p, cfg.gdp_q_dim()),
                            (&wk_p, cfg.gdp_k_dim()),
                            (&wv_p, cfg.gdp_v_dim()),
                            (&wg_p, cfg.gdp_o_dim()),
                            (&wd_p, cfg.gdp_v_heads),
                            (&wb_p, cfg.gdp_v_heads * cfg.gdp_num_householder),
                        ],
                        cfg.dim,
                        fp8_weights,
                        &mut total,
                    )?;
                    let qc = get_conv1d_slice(&st, &format!("{mpfx}.attention.q_conv1d.weight"), cfg.gdp_q_dim(), cfg.gdp_conv_kernel)?;
                    let kc = get_conv1d_slice(&st, &format!("{mpfx}.attention.k_conv1d.weight"), cfg.gdp_k_dim(), cfg.gdp_conv_kernel)?;
                    let vc = get_conv1d_slice(&st, &format!("{mpfx}.attention.v_conv1d.weight"), cfg.gdp_v_dim(), cfg.gdp_conv_kernel)?;
                    let conv_w = alloc_stacked_slices(gpu, &[qc, kc, vc], &mut total)?;
                    let a_log = alloc_from_slice(
                        gpu,
                        st.get(&format!("{mpfx}.attention.decay.A_log"), Dtype::Bf16, &[cfg.gdp_v_heads])?,
                        &mut total,
                    )?;
                    let dt_bias = alloc_from_slice(
                        gpu,
                        st.get(&format!("{mpfx}.attention.decay.dt_bias"), Dtype::Bf16, &[cfg.gdp_v_heads])?,
                        &mut total,
                    )?;
                    let o_norm_w = alloc_from_slice(
                        gpu,
                        st.get(&format!("{mpfx}.attention.o_norm.weight"), Dtype::Bf16, &[cfg.gdp_o_dim()])?,
                        &mut total,
                    )?;
                    let wo = load_linear_maybe_mxfp8(
                        gpu,
                        &st,
                        &format!("{mpfx}.attention.wo"),
                        cfg.dim,
                        cfg.gdp_o_dim(),
                        fp8_weights,
                        &mut total,
                    )?;
                    NemoMixerMetal::Gdp(NemoGdpMetal {
                        w_proj_all,
                        conv_w,
                        a_log,
                        dt_bias,
                        o_norm_w,
                        wo,
                    })
                }
                NemoMixerKind::Dsa { .. } => {
                    NemoMixerMetal::Dsa(load_dsa(gpu, &st, &mpfx, cfg, fp8_weights, &mut total)?)
                }
            };

            let ffn = if let Some(flid) = spec.consolidated_ffn_layer_id() {
                let fpfx = format!("layers.{flid}");
                let norm_w = alloc_from_slice(
                    gpu,
                    st.get(&format!("{fpfx}.ffn_norm.weight"), Dtype::Bf16, &[cfg.dim])?,
                    &mut total,
                )?;
                let conn = load_wide_conn(gpu, &st, &format!("{fpfx}.ffn_connection"), cfg.num_residuals, &mut total)?;
                match spec.ffn {
                    NemoFfnKind::Dense => {
                        let w1 = load_linear_maybe_mxfp8(
                            gpu,
                            &st,
                            &format!("{fpfx}.ffn.ffn.w1"),
                            cfg.hidden_dim,
                            cfg.dim,
                            fp8_weights,
                            &mut total,
                        )?;
                        let w2 = load_linear_maybe_mxfp8(
                            gpu,
                            &st,
                            &format!("{fpfx}.ffn.ffn.w2"),
                            cfg.dim,
                            cfg.hidden_dim,
                            fp8_weights,
                            &mut total,
                        )?;
                        NemoFfnMetal::Dense {
                            norm_w,
                            conn,
                            mlp: NemoDenseFfnMetal { w1, w2 },
                        }
                    }
                    NemoFfnKind::LatentMoE => NemoFfnMetal::LatentMoE {
                        norm_w,
                        conn,
                        moe: load_latent_moe(gpu, &st, &fpfx, cfg, fp8_weights, true, &mut total)?,
                    },
                    NemoFfnKind::None => unreachable!(),
                }
            } else {
                NemoFfnMetal::None
            };

            blocks.push(NemoBlockMetal {
                spec: spec.clone(),
                attn_norm_w,
                attn_conn,
                mixer,
                ffn,
            });
        }

        let mtp = if load_mtp && cfg.mtp_n_layers > 0 && st.has("mtp_linear.weight") {
            let norm_e_w = alloc_from_slice(gpu, st.get("mtp_norm_e.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
            let norm_h_w = alloc_from_slice(gpu, st.get("mtp_norm_h.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
            let mtp_linear = load_linear_maybe_mxfp8(
                gpu,
                &st,
                "mtp_linear",
                cfg.dim,
                cfg.dim * 2,
                fp8_weights,
                &mut total,
            )?;
            let attn_norm_w = alloc_from_slice(
                gpu,
                st.get("mtp_layers.0.attention_norm.weight", Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let dsa = load_dsa(gpu, &st, "mtp_layers.0", cfg, fp8_weights, &mut total)?;
            let ffn_norm_w = alloc_from_slice(
                gpu,
                st.get("mtp_layers.0.ffn_norm.weight", Dtype::Bf16, &[cfg.dim])?,
                &mut total,
            )?;
            let moe = load_latent_moe(gpu, &st, "mtp_layers.0", cfg, fp8_weights, false, &mut total)?;
            let final_norm_w = alloc_from_slice(gpu, st.get("mtp_norm.weight", Dtype::Bf16, &[cfg.dim])?, &mut total)?;
            Some(NemoMtpMetal {
                norm_e_w,
                norm_h_w,
                mtp_linear,
                attn_norm_w,
                dsa,
                ffn_norm_w,
                moe,
                final_norm_w,
            })
        } else {
            None
        };

        // Explicitly drop `Safetensors` mmap before allocating KV caches / states / ring!
        drop(st);

        Ok(Self {
            tok_embeddings,
            final_read_logit,
            final_norm_w,
            lm_head,
            blocks,
            mtp,
            total_bytes: total,
        })
    }
}
