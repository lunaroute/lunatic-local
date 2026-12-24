//! End-to-end `MuseGlimmer` CUDA Vision Tower (`vit_ops.cu` `Dh = 96` sparse window/full FA2,
//! HF ModelOpt `MXFP8` + `W4A16_NVFP4` + `BF16` loader, and GGUF `muse-glimmer-1.5` `mmproj` loader)
//! numerical parity test against a pure-Rust `FP32` reference oracle.

#![cfg(feature = "cuda")]

use cuda::vision::glimmer_hf_vision_proj_dim;
use cuda::VisionEncoderCuda;
use gguf::Gguf;
use half::{bf16, f16};
use image::{ImageBuffer, ImageFormat, Rgb};
use model::safetensors::write_safetensors;
use model::vision::{glimmer_smart_resize, preprocess_glimmer_image_rgb8, VisionArch, VisionConfig};
use quant::fp8_e4m3_to_f32;
use std::io::Cursor;
use std::path::Path;

const E2M1_VALS: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Valid finite FP8 E4M3 test codes (positive & negative, avoiding 0x7F / 0xFF NaN).
const TEST_FP8_CODES: [u8; 16] = [
    0x30, 0x34, 0x38, 0x3A, 0x3C, 0x28, 0x2C, 0x20,
    0xB0, 0xB4, 0xB8, 0xBA, 0xBC, 0xA8, 0xAC, 0x00,
];

/// Positive finite FP8 E4M3 block-scale codes for NVFP4 `weight_scale`.
const TEST_NVFP4_SCALES: [u8; 8] = [0x30, 0x34, 0x38, 0x3C, 0x2C, 0x32, 0x36, 0x3A];

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn rand_bf16_vec(seed: u64, n: usize, scale: f32, offset: f32) -> (Vec<u8>, Vec<f32>) {
    let mut st = seed;
    let mut raw = Vec::with_capacity(n * 2);
    let mut f32s = Vec::with_capacity(n);
    for _ in 0..n {
        let u = ((lcg(&mut st) >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        let b = bf16::from_f32(u * scale + offset);
        raw.extend_from_slice(&b.to_bits().to_le_bytes());
        f32s.push(b.to_f32());
    }
    (raw, f32s)
}

/// Synthesize a ModelOpt `MXFP8` matrix (`weight: F8_E4M3 [rows, cols]`,
/// `weight_scale_inv: U8 [rows, cols / 32]` UE8M0 `2^(e - 127)`), returning `(w_u8, scale_inv_u8, dequant_f32)`.
fn make_mxfp8_matrix(seed: u64, rows: usize, cols: usize, exp_base: u8) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    assert_eq!(cols % 32, 0);
    let mut st = seed;
    let n_groups = cols / 32;
    let mut w_raw = vec![0u8; rows * cols];
    let mut s_inv = vec![0u8; rows * n_groups];
    let mut deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for g in 0..n_groups {
            let e = exp_base + ((lcg(&mut st) >> 56) as u8 % 3); // e.g. 122..=124 -> 2^-5..2^-3
            assert_ne!(e, 0xFF);
            s_inv[r * n_groups + g] = e;
            let scale = f32::from_bits((e as u32) << 23);
            for j in 0..32 {
                let c = g * 32 + j;
                let code = TEST_FP8_CODES[((lcg(&mut st) >> 48) as usize) % TEST_FP8_CODES.len()];
                w_raw[r * cols + c] = code;
                // Round through F16 so HF and F16-GGUF hold bit-identical effective GEMM weights.
                let v = f16::from_f32(fp8_e4m3_to_f32(code) * scale).to_f32();
                deq[r * cols + c] = v;
            }
        }
    }
    (w_raw, s_inv, deq)
}

/// Synthesize a ModelOpt `W4A16_NVFP4` matrix (`weight: U8 [rows, cols / 2]`,
/// `weight_scale: F8_E4M3 [rows, cols / 16]`, `weight_scale_2: F32 [1]`).
fn make_nvfp4_matrix(seed: u64, rows: usize, cols: usize, ws2: f32) -> (Vec<u8>, Vec<u8>, [u8; 4], Vec<f32>) {
    assert_eq!(cols % 16, 0);
    let mut st = seed;
    let n_groups = cols / 16;
    let mut w_raw = vec![0u8; rows * (cols / 2)];
    let mut ws_raw = vec![0u8; rows * n_groups];
    let mut deq = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for g in 0..n_groups {
            let sc_code = TEST_NVFP4_SCALES[((lcg(&mut st) >> 48) as usize) % TEST_NVFP4_SCALES.len()];
            ws_raw[r * n_groups + g] = sc_code;
            let sc = fp8_e4m3_to_f32(sc_code) * ws2;
            for b in 0..8 {
                let nib0 = ((lcg(&mut st) >> 52) as u8) & 0xF;
                let nib1 = ((lcg(&mut st) >> 52) as u8) & 0xF;
                w_raw[r * (cols / 2) + g * 8 + b] = nib0 | (nib1 << 4);
                let c0 = g * 16 + 2 * b;
                deq[r * cols + c0] = f16::from_f32(E2M1_VALS[nib0 as usize] * sc).to_f32();
                deq[r * cols + c0 + 1] = f16::from_f32(E2M1_VALS[nib1 as usize] * sc).to_f32();
            }
        }
    }
    (w_raw, ws_raw, ws2.to_le_bytes(), deq)
}

/// Convert NeoX half-split `[n_head * d_head, cols]` Q/K rows `(k, k + d_head/2)` into GGUF's
/// interleaved `(2*k, 2*k+1)` layout (`_permute_for_rope`), verifying GGUF loader's `_unpermute_for_rope`.
fn permute_neox_to_interleaved_rows(src: &[f32], n_head: usize, d_head: usize, cols: usize) -> Vec<f32> {
    let half = d_head / 2;
    let mut dst = vec![0.0f32; n_head * d_head * cols];
    for h in 0..n_head {
        for k in 0..half {
            let src_r0 = (h * d_head + k) * cols;
            let src_r1 = (h * d_head + k + half) * cols;
            let dst_r0 = (h * d_head + 2 * k) * cols;
            let dst_r1 = (h * d_head + 2 * k + 1) * cols;
            dst[dst_r0..dst_r0 + cols].copy_from_slice(&src[src_r0..src_r0 + cols]);
            dst[dst_r1..dst_r1 + cols].copy_from_slice(&src[src_r1..src_r1 + cols]);
        }
    }
    dst
}

#[derive(Clone)]
struct OracleLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: Vec<f32>,
    bq: Vec<f32>,
    wk: Vec<f32>,
    bk: Vec<f32>,
    wv: Vec<f32>,
    bv: Vec<f32>,
    wo: Vec<f32>,
    bo: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    is_full: bool,
}

struct OracleModel {
    d: usize,
    n_head: usize,
    d_head: usize,
    n_ff: usize,
    patch_size: usize,
    merge_size: usize,
    pos_h: usize,
    pos_w: usize,
    use_ij: bool,
    adapter_dim: usize,
    proj_dim: usize,
    ln_eps: f32,
    rms_eps: f32,
    rope_theta: f32,
    mean: [f32; 3],
    std: [f32; 3],
    patch_w_full: Vec<f32>, // [d, 2 * 3 * ps * ps]
    pos_table: Vec<f32>,    // [pos_h * pos_w, d]
    ln_pre_w: Vec<f32>,
    ln_pre_b: Vec<f32>,
    layers: Vec<OracleLayer>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    fc1_w: Vec<f32>,  // [adapter_dim, 4 * d]
    fc2_w: Vec<f32>,  // [adapter_dim, adapter_dim]
    proj_w: Vec<f32>, // [proj_dim, adapter_dim]
}

fn erf_f32(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (< 1.5e-7 max abs error); libm-free exact-erf oracle.
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-a * a).exp())
}

fn gelu_erf_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn layernorm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mean) * inv * w[i] + b[i])
        .collect()
}

fn matmul_nt(x: &[f32], n_tok: usize, k: usize, w: &[f32], m_out: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * m_out];
    for t in 0..n_tok {
        let xr = &x[t * k..(t + 1) * k];
        let yr = &mut out[t * m_out..(t + 1) * m_out];
        for m in 0..m_out {
            let wr = &w[m * k..(m + 1) * k];
            let mut acc = bias.map_or(0.0f32, |b| b[m]);
            for j in 0..k {
                acc += xr[j] * wr[j];
            }
            yr[m] = acc;
        }
    }
    out
}

/// Pure-Rust `FP32` reference implementation of `muse_glimmer.py` vision forward pass.
/// If `clamp_border_pos_bug` is true, simulates the wrong clamped border weights instead of
/// `_get_pos_emb_layout`'s zero-masked out-of-bounds weights (used to prove our test catches it).
fn run_glimmer_vision_oracle(m: &OracleModel, rgb: &[u8], gh: usize, gw: usize, clamp_border_pos_bug: bool) -> Vec<f32> {
    let ps = m.patch_size;
    let img_w = gw * ps;
    let p_area = ps * ps;
    let frame_dim = 3 * p_area;
    let n_patches = gh * gw;

    // 1. Duplicated two-frame `[frame, frame]` still-image patch extraction `[n_patches, 2 * frame_dim]`.
    let mut patches_2t = vec![0.0f32; n_patches * 2 * frame_dim];
    for gy in 0..gh {
        for gx in 0..gw {
            let p = gy * gw + gx;
            for ch in 0..3 {
                for py in 0..ps {
                    for px in 0..ps {
                        let y = gy * ps + py;
                        let x = gx * ps + px;
                        let raw = rgb[(y * img_w + x) * 3 + ch] as f32 / 255.0;
                        let norm = (raw - m.mean[ch]) / m.std[ch];
                        let idx = (ch * ps + py) * ps + px;
                        patches_2t[p * 2 * frame_dim + idx] = norm;
                        patches_2t[p * 2 * frame_dim + frame_dim + idx] = norm;
                    }
                }
            }
        }
    }

    // 2. Patch linear `[n_patches, 2 * frame_dim] @ patch_w_full^T` -> `[n_patches, D]`.
    let mut x = matmul_nt(&patches_2t, n_patches, 2 * frame_dim, &m.patch_w_full, m.d, None);

    // 3. Zero-masked bilinear `position_embedding_table` (`_get_pos_emb_layout`).
    let h_coords: Vec<f32> = (0..gh)
        .map(|r| (r as f32 + 0.5) * (m.pos_h as f32 / gh as f32) - 0.5)
        .collect();
    let w_coords: Vec<f32> = (0..gw)
        .map(|c| (c as f32 + 0.5) * (m.pos_w as f32 / gw as f32) - 0.5)
        .collect();
    for p in 0..n_patches {
        let (hy, wx) = if m.use_ij {
            (h_coords[p / gw], w_coords[p % gw])
        } else {
            (h_coords[p % gh], w_coords[p / gh])
        };
        if clamp_border_pos_bug {
            let cy = hy.clamp(0.0, (m.pos_h - 1) as f32);
            let cx = wx.clamp(0.0, (m.pos_w - 1) as f32);
            let y0 = (cy.floor() as usize).min(m.pos_h - 1);
            let y1 = (y0 + 1).min(m.pos_h - 1);
            let x0 = (cx.floor() as usize).min(m.pos_w - 1);
            let x1 = (x0 + 1).min(m.pos_w - 1);
            let dy = cy - y0 as f32;
            let dx = cx - x0 as f32;
            for c in 0..m.d {
                x[p * m.d + c] += (1.0 - dy) * (1.0 - dx) * m.pos_table[(y0 * m.pos_w + x0) * m.d + c]
                    + (1.0 - dy) * dx * m.pos_table[(y0 * m.pos_w + x1) * m.d + c]
                    + dy * (1.0 - dx) * m.pos_table[(y1 * m.pos_w + x0) * m.d + c]
                    + dy * dx * m.pos_table[(y1 * m.pos_w + x1) * m.d + c];
            }
        } else {
            let yf = hy.floor() as isize;
            let yc = yf + 1;
            let xf = wx.floor() as isize;
            let xc = xf + 1;
            let dy = hy - yf as f32;
            let dx = wx - xf as f32;
            let yf_ok = yf >= 0 && (yf as usize) < m.pos_h;
            let yc_ok = yc >= 0 && (yc as usize) < m.pos_h;
            let xf_ok = xf >= 0 && (xf as usize) < m.pos_w;
            let xc_ok = xc >= 0 && (xc as usize) < m.pos_w;
            let yfu = yf.clamp(0, m.pos_h as isize - 1) as usize;
            let ycu = yc.clamp(0, m.pos_h as isize - 1) as usize;
            let xfu = xf.clamp(0, m.pos_w as isize - 1) as usize;
            let xcu = xc.clamp(0, m.pos_w as isize - 1) as usize;
            let w00 = if yf_ok && xf_ok { (1.0 - dy) * (1.0 - dx) } else { 0.0 };
            let w01 = if yf_ok && xc_ok { (1.0 - dy) * dx } else { 0.0 };
            let w10 = if yc_ok && xf_ok { dy * (1.0 - dx) } else { 0.0 };
            let w11 = if yc_ok && xc_ok { dy * dx } else { 0.0 };
            for c in 0..m.d {
                x[p * m.d + c] += w00 * m.pos_table[(yfu * m.pos_w + xfu) * m.d + c]
                    + w01 * m.pos_table[(yfu * m.pos_w + xcu) * m.d + c]
                    + w10 * m.pos_table[(ycu * m.pos_w + xfu) * m.d + c]
                    + w11 * m.pos_table[(ycu * m.pos_w + xcu) * m.d + c];
            }
        }
    }

    // 4. `ln_pre` + window-tile permutation (`pos_h x pos_w` tiles).
    for p in 0..n_patches {
        let normed = layernorm_row(&x[p * m.d..(p + 1) * m.d], &m.ln_pre_w, &m.ln_pre_b, m.ln_eps);
        x[p * m.d..(p + 1) * m.d].copy_from_slice(&normed);
    }
    let mut perm = Vec::with_capacity(n_patches);
    let mut seg_bounds = Vec::with_capacity(n_patches);
    for wr in (0..gh).step_by(m.pos_h) {
        for wc in (0..gw).step_by(m.pos_w) {
            let seg_start = perm.len();
            for r in wr..(wr + m.pos_h).min(gh) {
                for c in wc..(wc + m.pos_w).min(gw) {
                    perm.push(r * gw + c);
                }
            }
            let seg_end = perm.len();
            for _ in seg_start..seg_end {
                seg_bounds.push((seg_start, seg_end));
            }
        }
    }
    assert_eq!(perm.len(), n_patches);
    let mut inv_perm = vec![0usize; n_patches];
    for (p, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = p;
    }
    let mut h = vec![0.0f32; n_patches * m.d];
    for (p, &orig) in perm.iter().enumerate() {
        h[p * m.d..(p + 1) * m.d].copy_from_slice(&x[orig * m.d..(orig + 1) * m.d]);
    }

    // Precompute 1-indexed 2D NeoX RoPE frequencies per permuted row.
    let half_d = m.d_head / 2; // 48
    let qtr_d = m.d_head / 4; // 24
    let inv_freq: Vec<f32> = (0..qtr_d)
        .map(|j| 1.0 / m.rope_theta.powf((2 * j) as f32 / half_d as f32))
        .collect();

    // 5. ViT Transformer blocks.
    let scale = 1.0 / (m.d_head as f32).sqrt();
    for lyr in &m.layers {
        let mut xn = vec![0.0f32; n_patches * m.d];
        for p in 0..n_patches {
            let r = layernorm_row(&h[p * m.d..(p + 1) * m.d], &lyr.ln1_w, &lyr.ln1_b, m.ln_eps);
            xn[p * m.d..(p + 1) * m.d].copy_from_slice(&r);
        }
        let mut q = matmul_nt(&xn, n_patches, m.d, &lyr.wq, m.d, Some(&lyr.bq));
        let mut k = matmul_nt(&xn, n_patches, m.d, &lyr.wk, m.d, Some(&lyr.bk));
        let v = matmul_nt(&xn, n_patches, m.d, &lyr.wv, m.d, Some(&lyr.bv));

        for p in 0..n_patches {
            let orig = perm[p];
            let h_1idx = (orig / gw + 1) as f32;
            let w_1idx = (orig % gw + 1) as f32;
            for hd in 0..m.n_head {
                let base = p * m.d + hd * m.d_head;
                for d in 0..half_d {
                    let ang = if d < qtr_d {
                        w_1idx * inv_freq[d]
                    } else {
                        h_1idx * inv_freq[d - qtr_d]
                    };
                    let (sin_a, cos_a) = ang.sin_cos();
                    let (q0, q1) = (q[base + d], q[base + d + half_d]);
                    q[base + d] = q0 * cos_a - q1 * sin_a;
                    q[base + d + half_d] = q1 * cos_a + q0 * sin_a;
                    let (k0, k1) = (k[base + d], k[base + d + half_d]);
                    k[base + d] = k0 * cos_a - k1 * sin_a;
                    k[base + d + half_d] = k1 * cos_a + k0 * sin_a;
                }
            }
        }

        let mut attn_out = vec![0.0f32; n_patches * m.d];
        for hd in 0..m.n_head {
            for qi in 0..n_patches {
                let (ks, ke) = if lyr.is_full { (0, n_patches) } else { seg_bounds[qi] };
                let qh = &q[qi * m.d + hd * m.d_head..qi * m.d + (hd + 1) * m.d_head];
                let mut scores = Vec::with_capacity(ke - ks);
                let mut max_s = f32::NEG_INFINITY;
                for ki in ks..ke {
                    let kh = &k[ki * m.d + hd * m.d_head..ki * m.d + (hd + 1) * m.d_head];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    max_s = max_s.max(dot);
                    scores.push(dot);
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let oh = &mut attn_out[qi * m.d + hd * m.d_head..qi * m.d + (hd + 1) * m.d_head];
                for (idx, ki) in (ks..ke).enumerate() {
                    let p_w = scores[idx] / sum_e;
                    let vh = &v[ki * m.d + hd * m.d_head..ki * m.d + (hd + 1) * m.d_head];
                    for d in 0..m.d_head {
                        oh[d] += p_w * vh[d];
                    }
                }
            }
        }

        let proj_out = matmul_nt(&attn_out, n_patches, m.d, &lyr.wo, m.d, Some(&lyr.bo));
        for i in 0..h.len() {
            h[i] += proj_out[i];
        }

        for p in 0..n_patches {
            let r = layernorm_row(&h[p * m.d..(p + 1) * m.d], &lyr.ln2_w, &lyr.ln2_b, m.ln_eps);
            xn[p * m.d..(p + 1) * m.d].copy_from_slice(&r);
        }
        let mut up = matmul_nt(&xn, n_patches, m.d, &lyr.fc1_w, m.n_ff, Some(&lyr.fc1_b));
        for v in &mut up {
            *v = gelu_erf_f32(*v);
        }
        let dn = matmul_nt(&up, n_patches, m.n_ff, &lyr.fc2_w, m.d, Some(&lyr.fc2_b));
        for i in 0..h.len() {
            h[i] += dn[i];
        }
    }

    // 6. Unpermute back to raster `(gh, gw)` + `ln_post`.
    let mut raster = vec![0.0f32; n_patches * m.d];
    for orig in 0..n_patches {
        let p = inv_perm[orig];
        let normed = layernorm_row(&h[p * m.d..(p + 1) * m.d], &m.ln_post_w, &m.ln_post_b, m.ln_eps);
        raster[orig * m.d..(orig + 1) * m.d].copy_from_slice(&normed);
    }

    // 7. Channel-major `2x2` pixel shuffle: `dst[y, c * 4 + s]`.
    let out_h = gh / m.merge_size;
    let out_w = gw / m.merge_size;
    let n_out = out_h * out_w;
    let m_dim = m.d * 4;
    let mut shuf = vec![0.0f32; n_out * m_dim];
    for ty in 0..out_h {
        for tx in 0..out_w {
            let y = ty * out_w + tx;
            let p00 = (2 * ty) * gw + (2 * tx);
            let p01 = (2 * ty) * gw + (2 * tx + 1);
            let p10 = (2 * ty + 1) * gw + (2 * tx);
            let p11 = (2 * ty + 1) * gw + (2 * tx + 1);
            for c in 0..m.d {
                shuf[y * m_dim + c * 4] = raster[p00 * m.d + c];
                shuf[y * m_dim + c * 4 + 1] = raster[p01 * m.d + c];
                shuf[y * m_dim + c * 4 + 2] = raster[p10 * m.d + c];
                shuf[y * m_dim + c * 4 + 3] = raster[p11 * m.d + c];
            }
        }
    }

    // 8. 2-layer `gelu_erf` `vision_adapter` + linear `vision_projection` + weightless `perception_emb_norm`.
    let mut a1 = matmul_nt(&shuf, n_out, m_dim, &m.fc1_w, m.adapter_dim, None);
    for v in &mut a1 {
        *v = gelu_erf_f32(*v);
    }
    let mut a2 = matmul_nt(&a1, n_out, m.adapter_dim, &m.fc2_w, m.adapter_dim, None);
    for v in &mut a2 {
        *v = gelu_erf_f32(*v);
    }
    let mut proj = matmul_nt(&a2, n_out, m.adapter_dim, &m.proj_w, m.proj_dim, None);
    for y in 0..n_out {
        let row = &mut proj[y * m.proj_dim..(y + 1) * m.proj_dim];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (m.proj_dim as f32);
        let inv = 1.0 / (mean_sq + m.rms_eps).sqrt();
        for v in row {
            *v *= inv;
        }
    }
    proj
}

// Minimal GGUF v3 writer (`F32` = type 0, `F16` = type 1) for synthetic `muse-glimmer-1.5` `mmproj`.
struct GgufBuilder {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self { kv: Vec::new(), n_kv: 0, tensors: Vec::new() }
    }
    fn put_str_raw(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn add_str(&mut self, k: &str, v: &str) {
        Self::put_str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        Self::put_str_raw(&mut self.kv, v);
        self.n_kv += 1;
    }
    fn add_u32(&mut self, k: &str, v: u32) {
        Self::put_str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&4u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }
    fn add_f32(&mut self, k: &str, v: f32) {
        Self::put_str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&6u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }
    fn add_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::put_str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
        self.kv.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL
        self.kv.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            self.kv.push(u8::from(b));
        }
        self.n_kv += 1;
    }
    fn add_f32_tensor(&mut self, name: &str, dims: &[u64], data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), 0u32, bytes));
    }
    fn add_f16_tensor(&mut self, name: &str, dims: &[u64], data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), 1u32, bytes));
    }
    fn write(&self, path: &Path) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&self.n_kv.to_le_bytes());
        hdr.extend_from_slice(&self.kv);

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur = 0usize;
        for (_, _, _, bytes) in &self.tensors {
            cur = (cur + 31) & !31;
            offsets.push(cur as u64);
            cur += bytes.len();
        }
        for ((name, dims, ty, _), &off) in self.tensors.iter().zip(&offsets) {
            Self::put_str_raw(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while !hdr.len().is_multiple_of(32) {
            hdr.push(0);
        }
        let base_len = hdr.len();
        let mut out = hdr;
        out.resize(base_len + cur, 0);
        for ((_, _, _, bytes), &off) in self.tensors.iter().zip(&offsets) {
            let s = base_len + off as usize;
            out[s..s + bytes.len()].copy_from_slice(bytes);
        }
        std::fs::write(path, out).expect("write synthetic mmproj gguf");
    }
}

fn make_test_png(height: u32, width: u32, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let img = ImageBuffer::from_fn(width, height, |x, y| {
        let n0 = ((lcg(&mut st) >> 56) as u8) / 4;
        let r = (((x * 19 + y * 7) & 0xBF) as u8).saturating_add(n0);
        let g = (((x * 11 + y * 23 + 40) & 0xBF) as u8).saturating_add(n0 / 2);
        let b = (((x * 5 + y * 29 + 90) & 0xBF) as u8).saturating_add(n0 / 3);
        Rgb([r, g, b])
    });
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .expect("encode test png");
    png
}

fn compare_slices(got: &[f32], want: &[f32]) -> (f64, f32) {
    assert_eq!(got.len(), want.len());
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nw = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite GPU output value {g}");
        dot += (g as f64) * (w as f64);
        ng += (g as f64) * (g as f64);
        nw += (w as f64) * (w as f64);
        max_abs = max_abs.max((g - w).abs());
    }
    let cos = dot / (ng.sqrt() * nw.sqrt() + 1e-12);
    (cos, max_abs)
}

#[test]
fn glimmer_vision_hf_and_gguf_oracle_parity() {
    let d = 192usize;
    let n_head = 2usize;
    let d_head = 96usize;
    let n_ff = 512usize;
    let patch_size = 14usize;
    let merge_size = 2usize;
    let pos_h = 8usize;
    let pos_w = 8usize;
    let n_layer = 4usize;
    let is_full_layers = [false, false, true, true];
    let m_dim = d * 4; // 768
    let adapter_dim = 256usize;
    let proj_dim = 320usize;
    let k_patch = 3 * patch_size * patch_size; // 588

    // Build deterministic synthetic checkpoint using BF16 + ModelOpt MXFP8 + ModelOpt W4A16_NVFP4.
    let (patch_bf16, patch_f32) = rand_bf16_vec(101, d * 2 * k_patch, 0.04, 0.0);
    let (pos_bf16, pos_f32) = rand_bf16_vec(102, pos_h * pos_w * d, 0.25, 0.0);
    let (ln_pre_w_bf16, ln_pre_w) = rand_bf16_vec(103, d, 0.15, 1.0);
    let (ln_pre_b_bf16, ln_pre_b) = rand_bf16_vec(104, d, 0.05, 0.0);
    let (ln_post_w_bf16, ln_post_w) = rand_bf16_vec(105, d, 0.15, 1.0);
    let (ln_post_b_bf16, ln_post_b) = rand_bf16_vec(106, d, 0.05, 0.0);
    let (fc1_a_bf16, fc1_a_f32) = rand_bf16_vec(107, adapter_dim * m_dim, 0.05, 0.0);
    let (fc2_a_bf16, fc2_a_f32) = rand_bf16_vec(108, adapter_dim * adapter_dim, 0.06, 0.0);
    let (proj_bf16, proj_f32) = rand_bf16_vec(109, proj_dim * adapter_dim, 0.06, 0.0);

    // Round BF16 matrix weights through F16 so HF and F16-GGUF share identical matrix entries.
    let round_f16_vec = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| f16::from_f32(x).to_f32()).collect() };

    struct LayerBlobs {
        ln1_w: Vec<u8>,
        ln1_b: Vec<u8>,
        ln2_w: Vec<u8>,
        ln2_b: Vec<u8>,
        wq: (Vec<u8>, Vec<u8>),
        bq: Vec<u8>,
        wk: (Vec<u8>, Vec<u8>),
        bk: Vec<u8>,
        wv: (Vec<u8>, Vec<u8>),
        bv: Vec<u8>,
        wo: (Vec<u8>, Vec<u8>),
        bo: Vec<u8>,
        fc1: (Vec<u8>, Vec<u8>, [u8; 4]),
        fc1_b: Vec<u8>,
        fc2: (Vec<u8>, Vec<u8>),
        fc2_b: Vec<u8>,
    }

    let mut layer_blobs = Vec::with_capacity(n_layer);
    let mut oracle_layers = Vec::with_capacity(n_layer);
    for l in 0..n_layer {
        let base = 1000 + (l as u64) * 50;
        let (ln1_wb, ln1_w) = rand_bf16_vec(base + 1, d, 0.15, 1.0);
        let (ln1_bb, ln1_b) = rand_bf16_vec(base + 2, d, 0.04, 0.0);
        let (ln2_wb, ln2_w) = rand_bf16_vec(base + 3, d, 0.15, 1.0);
        let (ln2_bb, ln2_b) = rand_bf16_vec(base + 4, d, 0.04, 0.0);

        let (wq_u8, wq_si, wq_f32) = make_mxfp8_matrix(base + 5, d, d, 121);
        let (bq_b, bq_f32) = rand_bf16_vec(base + 6, d, 0.04, 0.0);
        let (wk_u8, wk_si, wk_f32) = make_mxfp8_matrix(base + 7, d, d, 121);
        let (bk_b, bk_f32) = rand_bf16_vec(base + 8, d, 0.04, 0.0);
        let (wv_u8, wv_si, wv_f32) = make_mxfp8_matrix(base + 9, d, d, 121);
        let (bv_b, bv_f32) = rand_bf16_vec(base + 10, d, 0.04, 0.0);
        let (wo_u8, wo_si, wo_f32) = make_mxfp8_matrix(base + 11, d, d, 121);
        let (bo_b, bo_f32) = rand_bf16_vec(base + 12, d, 0.04, 0.0);

        let (fc1_u8, fc1_ws, fc1_ws2, fc1_f32) = make_nvfp4_matrix(base + 13, n_ff, d, 0.0125);
        let (fc1_bb, fc1_bf32) = rand_bf16_vec(base + 14, n_ff, 0.03, 0.0);
        let (fc2_u8, fc2_si, fc2_f32) = make_mxfp8_matrix(base + 15, d, n_ff, 120);
        let (fc2_bb, fc2_bf32) = rand_bf16_vec(base + 16, d, 0.03, 0.0);

        layer_blobs.push(LayerBlobs {
            ln1_w: ln1_wb,
            ln1_b: ln1_bb,
            ln2_w: ln2_wb,
            ln2_b: ln2_bb,
            wq: (wq_u8, wq_si),
            bq: bq_b,
            wk: (wk_u8, wk_si),
            bk: bk_b,
            wv: (wv_u8, wv_si),
            bv: bv_b,
            wo: (wo_u8, wo_si),
            bo: bo_b,
            fc1: (fc1_u8, fc1_ws, fc1_ws2),
            fc1_b: fc1_bb,
            fc2: (fc2_u8, fc2_si),
            fc2_b: fc2_bb,
        });
        oracle_layers.push(OracleLayer {
            ln1_w,
            ln1_b,
            wq: wq_f32,
            bq: bq_f32,
            wk: wk_f32,
            bk: bk_f32,
            wv: wv_f32,
            bv: bv_f32,
            wo: wo_f32,
            bo: bo_f32,
            ln2_w,
            ln2_b,
            fc1_w: fc1_f32,
            fc1_b: fc1_bf32,
            fc2_w: fc2_f32,
            fc2_b: fc2_bf32,
            is_full: is_full_layers[l],
        });
    }

    // Effective still-image patch weight after folding `[d, 2, k_patch]` -> `slab0 + slab1`, rounded to F16.
    let mut patch_folded_f16 = vec![0.0f32; d * k_patch];
    let mut patch_full_rounded = vec![0.0f32; d * 2 * k_patch];
    for r in 0..d {
        for j in 0..k_patch {
            let s0 = patch_f32[r * 2 * k_patch + j];
            let s1 = patch_f32[r * 2 * k_patch + k_patch + j];
            let sum_f16 = f16::from_f32(s0 + s1).to_f32();
            patch_folded_f16[r * k_patch + j] = sum_f16;
            patch_full_rounded[r * 2 * k_patch + j] = s0;
            patch_full_rounded[r * 2 * k_patch + k_patch + j] = sum_f16 - s0;
        }
    }

    let oracle = OracleModel {
        d,
        n_head,
        d_head,
        n_ff,
        patch_size,
        merge_size,
        pos_h,
        pos_w,
        use_ij: true,
        adapter_dim,
        proj_dim,
        ln_eps: 1e-5,
        rms_eps: 1e-5,
        rope_theta: 10_000.0,
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
        patch_w_full: patch_full_rounded,
        pos_table: pos_f32.clone(),
        ln_pre_w: ln_pre_w.clone(),
        ln_pre_b: ln_pre_b.clone(),
        layers: oracle_layers.clone(),
        ln_post_w: ln_post_w.clone(),
        ln_post_b: ln_post_b.clone(),
        fc1_w: round_f16_vec(&fc1_a_f32),
        fc2_w: round_f16_vec(&fc2_a_f32),
        proj_w: round_f16_vec(&proj_f32),
    };

    // 1. Export HF checkpoint directory (`config.json`, `processor_config.json`, `model.safetensors`).
    let tmp = tempfile::tempdir().expect("tempdir");
    let hf_dir = tmp.path().join("hf_glimmer_vis");
    std::fs::create_dir_all(&hf_dir).unwrap();
    let cfg_json = serde_json::json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "out_hidden_size": m_dim,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": adapter_dim,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": proj_dim,
            "rms_norm_eps": 1e-5
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_act": "gelu",
            "hidden_size": d,
            "intermediate_size": n_ff,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "window_attention", "full_attention", "full_attention"],
            "merge_size": merge_size,
            "num_attention_heads": n_head,
            "num_hidden_layers": n_layer,
            "patch_size": patch_size,
            "patch_temporal": 2,
            "pos_emb_height": pos_h,
            "pos_emb_width": pos_w,
            "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
            "use_ij_pos_encoding": true
        }
    });
    std::fs::write(hf_dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
    let proc_json = serde_json::json!({
        "image_processor": {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "max_image_tokens": 4096,
            "merge_size": merge_size,
            "patch_size": patch_size,
            "temporal_patch_size": 2
        }
    });
    std::fs::write(hf_dir.join("processor_config.json"), serde_json::to_vec_pretty(&proc_json).unwrap()).unwrap();

    // Verify `glimmer_hf_vision_proj_dim` returns None BEFORE safetensors exist, and Some(proj_dim) AFTER!
    assert_eq!(glimmer_hf_vision_proj_dim(&hf_dir).unwrap(), None);

    let shape_patch = [d, 2 * k_patch];
    let shape_pos = [pos_h * pos_w, d];
    let shape_d = [d];
    let shape_dd = [d, d];
    let shape_d_si = [d, d / 32];
    let shape_fc1_w = [n_ff, d / 2];
    let shape_fc1_ws = [n_ff, d / 16];
    let shape_1 = [1usize];
    let shape_ff = [n_ff];
    let shape_fc2_w = [d, n_ff];
    let shape_fc2_si = [d, n_ff / 32];
    let shape_a1 = [adapter_dim, m_dim];
    let shape_a2 = [adapter_dim, adapter_dim];
    let shape_pr = [proj_dim, adapter_dim];

    let mut st_entries: Vec<(String, &'static str, Vec<usize>, &[u8])> = vec![
        ("model.vision_tower.patch_embedder.patch_embedding.weight".into(), "BF16", shape_patch.to_vec(), &patch_bf16),
        ("model.vision_tower.patch_embedder.position_embedding_table.weight".into(), "BF16", shape_pos.to_vec(), &pos_bf16),
        ("model.vision_tower.ln_pre.weight".into(), "BF16", shape_d.to_vec(), &ln_pre_w_bf16),
        ("model.vision_tower.ln_pre.bias".into(), "BF16", shape_d.to_vec(), &ln_pre_b_bf16),
        ("model.vision_tower.ln_post.weight".into(), "BF16", shape_d.to_vec(), &ln_post_w_bf16),
        ("model.vision_tower.ln_post.bias".into(), "BF16", shape_d.to_vec(), &ln_post_b_bf16),
        ("model.vision_adapter.fc1.weight".into(), "BF16", shape_a1.to_vec(), &fc1_a_bf16),
        ("model.vision_adapter.fc2.weight".into(), "BF16", shape_a2.to_vec(), &fc2_a_bf16),
        ("model.vision_projection.weight".into(), "BF16", shape_pr.to_vec(), &proj_bf16),
    ];
    for (l, lb) in layer_blobs.iter().enumerate() {
        let p = |s: &str| format!("model.vision_tower.layers.{l}.{s}");
        st_entries.push((p("norm1.weight"), "BF16", shape_d.to_vec(), &lb.ln1_w));
        st_entries.push((p("norm1.bias"), "BF16", shape_d.to_vec(), &lb.ln1_b));
        st_entries.push((p("norm2.weight"), "BF16", shape_d.to_vec(), &lb.ln2_w));
        st_entries.push((p("norm2.bias"), "BF16", shape_d.to_vec(), &lb.ln2_b));
        st_entries.push((p("attn.q_proj.weight"), "F8_E4M3", shape_dd.to_vec(), &lb.wq.0));
        st_entries.push((p("attn.q_proj.weight_scale_inv"), "U8", shape_d_si.to_vec(), &lb.wq.1));
        st_entries.push((p("attn.q_proj.bias"), "BF16", shape_d.to_vec(), &lb.bq));
        st_entries.push((p("attn.k_proj.weight"), "F8_E4M3", shape_dd.to_vec(), &lb.wk.0));
        st_entries.push((p("attn.k_proj.weight_scale_inv"), "U8", shape_d_si.to_vec(), &lb.wk.1));
        st_entries.push((p("attn.k_proj.bias"), "BF16", shape_d.to_vec(), &lb.bk));
        st_entries.push((p("attn.v_proj.weight"), "F8_E4M3", shape_dd.to_vec(), &lb.wv.0));
        st_entries.push((p("attn.v_proj.weight_scale_inv"), "U8", shape_d_si.to_vec(), &lb.wv.1));
        st_entries.push((p("attn.v_proj.bias"), "BF16", shape_d.to_vec(), &lb.bv));
        st_entries.push((p("attn.proj.weight"), "F8_E4M3", shape_dd.to_vec(), &lb.wo.0));
        st_entries.push((p("attn.proj.weight_scale_inv"), "U8", shape_d_si.to_vec(), &lb.wo.1));
        st_entries.push((p("attn.proj.bias"), "BF16", shape_d.to_vec(), &lb.bo));
        st_entries.push((p("mlp.fc1.weight"), "U8", shape_fc1_w.to_vec(), &lb.fc1.0));
        st_entries.push((p("mlp.fc1.weight_scale"), "F8_E4M3", shape_fc1_ws.to_vec(), &lb.fc1.1));
        st_entries.push((p("mlp.fc1.weight_scale_2"), "F32", shape_1.to_vec(), &lb.fc1.2));
        st_entries.push((p("mlp.fc1.bias"), "BF16", shape_ff.to_vec(), &lb.fc1_b));
        st_entries.push((p("mlp.fc2.weight"), "F8_E4M3", shape_fc2_w.to_vec(), &lb.fc2.0));
        st_entries.push((p("mlp.fc2.weight_scale_inv"), "U8", shape_fc2_si.to_vec(), &lb.fc2.1));
        st_entries.push((p("mlp.fc2.bias"), "BF16", shape_d.to_vec(), &lb.fc2_b));
    }
    let st_refs: Vec<(&str, &str, &[usize], &[u8])> = st_entries
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), *b))
        .collect();
    write_safetensors(&hf_dir.join("model.safetensors"), &st_refs).unwrap();
    assert_eq!(glimmer_hf_vision_proj_dim(&hf_dir).unwrap(), Some(proj_dim));

    // Also check real 30B checkpoint fast header discovery (`< 10 ms`, zero weight load) if present on sparky1.
    let real_30b = Path::new("/home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4");
    if real_30b.is_dir() {
        assert_eq!(glimmer_hf_vision_proj_dim(real_30b).unwrap(), Some(6656));
    }

    // 2. Export equivalent GGUF `mmproj` (`clip.projector_type = "muse-glimmer-1.5"`, interleaved Q/K RoPE).
    let gguf_path = tmp.path().join("mmproj-glimmer-test.gguf");
    let mut gb = GgufBuilder::new();
    gb.add_str("clip.projector_type", "muse-glimmer-1.5");
    gb.add_u32("clip.vision.block_count", n_layer as u32);
    gb.add_u32("clip.vision.embedding_length", d as u32);
    gb.add_u32("clip.vision.attention.head_count", n_head as u32);
    gb.add_u32("clip.vision.feed_forward_length", n_ff as u32);
    gb.add_u32("clip.vision.projection_dim", proj_dim as u32);
    gb.add_u32("clip.vision.patch_size", patch_size as u32);
    gb.add_u32("clip.vision.spatial_merge_size", merge_size as u32);
    gb.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-5);
    gb.add_bool_arr("clip.vision.is_full_layer", &is_full_layers);

    let mut slab0 = vec![0.0f32; d * k_patch];
    let mut slab1 = vec![0.0f32; d * k_patch];
    for r in 0..d {
        for j in 0..k_patch {
            slab0[r * k_patch + j] = oracle.patch_w_full[r * 2 * k_patch + j];
            slab1[r * k_patch + j] = oracle.patch_w_full[r * 2 * k_patch + k_patch + j];
        }
    }
    gb.add_f32_tensor("v.patch_embd.weight", &[patch_size as u64, patch_size as u64, 3, d as u64], &slab0);
    gb.add_f32_tensor("v.patch_embd.weight.1", &[patch_size as u64, patch_size as u64, 3, d as u64], &slab1);
    gb.add_f32_tensor("v.position_embd.weight", &[d as u64, (pos_h * pos_w) as u64], &pos_f32);
    gb.add_f32_tensor("v.pre_ln.weight", &[d as u64], &ln_pre_w);
    gb.add_f32_tensor("v.pre_ln.bias", &[d as u64], &ln_pre_b);
    gb.add_f32_tensor("v.post_ln.weight", &[d as u64], &ln_post_w);
    gb.add_f32_tensor("v.post_ln.bias", &[d as u64], &ln_post_b);
    for (l, ol) in oracle_layers.iter().enumerate() {
        let p = |s: &str| format!("v.blk.{l}.{s}");
        gb.add_f32_tensor(&p("ln1.weight"), &[d as u64], &ol.ln1_w);
        gb.add_f32_tensor(&p("ln1.bias"), &[d as u64], &ol.ln1_b);
        gb.add_f32_tensor(&p("ln2.weight"), &[d as u64], &ol.ln2_w);
        gb.add_f32_tensor(&p("ln2.bias"), &[d as u64], &ol.ln2_b);
        let wq_gguf = permute_neox_to_interleaved_rows(&ol.wq, n_head, d_head, d);
        let bq_gguf = permute_neox_to_interleaved_rows(&ol.bq, n_head, d_head, 1);
        let wk_gguf = permute_neox_to_interleaved_rows(&ol.wk, n_head, d_head, d);
        let bk_gguf = permute_neox_to_interleaved_rows(&ol.bk, n_head, d_head, 1);
        gb.add_f16_tensor(&p("attn_q.weight"), &[d as u64, d as u64], &wq_gguf);
        gb.add_f32_tensor(&p("attn_q.bias"), &[d as u64], &bq_gguf);
        gb.add_f16_tensor(&p("attn_k.weight"), &[d as u64, d as u64], &wk_gguf);
        gb.add_f32_tensor(&p("attn_k.bias"), &[d as u64], &bk_gguf);
        gb.add_f16_tensor(&p("attn_v.weight"), &[d as u64, d as u64], &ol.wv);
        gb.add_f32_tensor(&p("attn_v.bias"), &[d as u64], &ol.bv);
        gb.add_f16_tensor(&p("attn_out.weight"), &[d as u64, d as u64], &ol.wo);
        gb.add_f32_tensor(&p("attn_out.bias"), &[d as u64], &ol.bo);
        gb.add_f16_tensor(&p("ffn_up.weight"), &[d as u64, n_ff as u64], &ol.fc1_w);
        gb.add_f32_tensor(&p("ffn_up.bias"), &[n_ff as u64], &ol.fc1_b);
        gb.add_f16_tensor(&p("ffn_down.weight"), &[n_ff as u64, d as u64], &ol.fc2_w);
        gb.add_f32_tensor(&p("ffn_down.bias"), &[d as u64], &ol.fc2_b);
    }
    gb.add_f16_tensor("mm.0.weight", &[m_dim as u64, adapter_dim as u64], &fc1_a_f32);
    gb.add_f16_tensor("mm.1.weight", &[adapter_dim as u64, adapter_dim as u64], &fc2_a_f32);
    gb.add_f16_tensor("mm.2.weight", &[adapter_dim as u64, proj_dim as u64], &proj_f32);
    gb.write(&gguf_path);

    let g = Gguf::open(&gguf_path).unwrap();
    let vcfg = VisionConfig::from_gguf(&g).unwrap();
    assert_eq!(vcfg.arch, VisionArch::MuseGlimmer);
    assert_eq!(vcfg.adapter_dim, adapter_dim);
    assert_eq!(vcfg.proj_dim, proj_dim);
    assert_eq!(vcfg.pos_emb_h, pos_h);
    assert_eq!(vcfg.pos_emb_w, pos_w);
    assert!(vcfg.use_ij_pos_encoding);
    vcfg.validate_contract(&g).unwrap();

    // Verify `glimmer_smart_resize` aspect-ratio & cap behavior.
    assert_eq!(glimmer_smart_resize(84, 140, 14, 2, 4096), (84, 140));
    assert_eq!(glimmer_smart_resize(4000, 3000, 14, 2, 4096), (73 * 28, 55 * 28));

    let mut enc_hf = VisionEncoderCuda::open(&hf_dir, Some(0)).expect("open HF MuseGlimmer vision");
    let mut enc_gguf = VisionEncoderCuda::open(&gguf_path, Some(0)).expect("open GGUF MuseGlimmer mmproj");

    // Test cases:
    // 1. `gh = 6, gw = 10` (84x140 px -> gh < 8 interior + gw > 8 zero-masked border bilinear weights; [6x8, 6x2] windows)
    // 2. `gh = 12, gw = 10` (168x140 px -> 4 unequal 8x8 windows [8x8, 8x2, 4x8, 4x2] + zero-masked border on both axes)
    // 3. Non-multiple raw dims `173x137` -> Lanczos3 resize to `168x140` (`gh = 12, gw = 10`)
    let png_small = make_test_png(6 * 14, 10 * 14, 7001);
    let png_multi_win = make_test_png(12 * 14, 10 * 14, 7002);
    let png_lanczos = make_test_png(173, 137, 7003);
    let png_grow = make_test_png(36 * 14, 34 * 14, 7004); // 1224 > 1024 patches -> dynamic scratch grow!

    for (label, png, exp_gh, exp_gw) in [
        ("gh6_gw10", &png_small, 6usize, 10usize),
        ("gh12_gw10", &png_multi_win, 12usize, 10usize),
        ("lanczos_173x137", &png_lanczos, 12usize, 10usize),
        ("gh6_gw10_graph_replay", &png_small, 6usize, 10usize),
        ("gh36_gw34_scratch_grow", &png_grow, 36usize, 34usize),
        ("gh6_gw10_post_grow", &png_small, 6usize, 10usize),
    ] {
        let (rgb, gh, gw) = preprocess_glimmer_image_rgb8(png, patch_size, merge_size, 4096).unwrap();
        assert_eq!((gh, gw), (exp_gh, exp_gw), "{label}: unexpected patch grid");
        let want = run_glimmer_vision_oracle(&oracle, &rgb, gh, gw, false);
        let clamped_wrong = run_glimmer_vision_oracle(&oracle, &rgb, gh, gw, true);
        let (_, wrong_diff) = compare_slices(&clamped_wrong, &want);
        assert!(
            wrong_diff > 1e-2,
            "{label}: test checkpoint must distinguish zero-masked vs clamped border pos_emb (diff={wrong_diff})"
        );

        let out_hf = enc_hf.encode_image_bytes(png).expect("encode HF");
        let out_gguf = enc_gguf.encode_image_bytes(png).expect("encode GGUF");
        assert_eq!(out_hf.nx, gw / 2);
        assert_eq!(out_hf.ny, gh / 2);
        assert_eq!(out_hf.n_tokens, (gh / 2) * (gw / 2));
        assert!(!out_hf.is_mrope);

        let (cos_hf, max_hf) = compare_slices(&out_hf.embds, &want);
        let (cos_gg, max_gg) = compare_slices(&out_gguf.embds, &want);
        let (cos_hg, max_hg) = compare_slices(&out_hf.embds, &out_gguf.embds);
        eprintln!(
            "  [{label}] HF vs FP32: cos={cos_hf:.7} max_abs={max_hf:.6} | GGUF vs FP32: cos={cos_gg:.7} max_abs={max_gg:.6} | HF vs GGUF: cos={cos_hg:.8} max_abs={max_hg:.7}"
        );
        assert!(cos_hf > 0.9999 && max_hf < 5e-3, "{label} HF parity failed: cos={cos_hf} max_abs={max_hf}");
        assert!(cos_gg > 0.9999 && max_gg < 5e-3, "{label} GGUF parity failed: cos={cos_gg} max_abs={max_gg}");
        assert!(cos_hg > 0.999999 && max_hg < 1e-5, "{label} HF-vs-GGUF mismatch: cos={cos_hg} max_abs={max_hg}");
    }
}
