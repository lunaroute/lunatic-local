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

/// On Blackwell (`has_nvfp4_hw()`) every batch size of the NVFP4 trunk runs through the same
/// repacked `W4A4`/`W4A16` kernels, so a restored-prefix prefill reproduces the cold prefill
/// bit-for-bit and the cached-vs-cold logits stay under `1e-3`. On Ampere (`sm_86`) the trunk
/// dispatches `M <= 16` to the `*_m16` verify kernels and `M >= 17` to the `*_64x128`/`*_128x128`
/// tiles: the chunk boundaries of a cold prefill differ from a restored-prefix tail, the
/// reduction order differs, and cached-vs-cold logits drift by ~`1.3e-3` on the toy checkpoints
/// here. Those assertions use [`CROSS_M_TOL`] off Blackwell and also require the argmax to agree.
fn vision_cross_m_bit_exact() -> bool {
    if !cuda::runtime::has_cuda_gpu() {
        return false;
    }
    match cuda::runtime::Device::get(0) {
        Ok(d) => d.sm().map(|sm| sm.has_nvfp4_hw()).unwrap_or(false),
        Err(_) => false,
    }
}

/// Logit drift allowed between a cold prefill and a restored-prefix prefill on this architecture.
fn cross_m_tol() -> f32 {
    if vision_cross_m_bit_exact() {
        1e-3
    } else {
        5e-3
    }
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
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

    if !cuda::runtime::has_cuda_gpu() {
        eprintln!("skipping glimmer_vision_hf_and_gguf_oracle_parity GPU execution: no CUDA GPU");
        return;
    }

    // The W8A8 int8 ViT GEMMs are on by default; the FP32-oracle parity below needs the exact F16
    // path (`LUNATIC_VISION_Q8=0`). The quantized encoder is opened separately at the end.
    let _g_f16 = EnvGuard("LUNATIC_VISION_Q8");
    // SAFETY: GPU test binary runs single-threaded (`--test-threads=1`).
    unsafe { std::env::set_var("LUNATIC_VISION_Q8", "0") };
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

    // 3. W8A8 IMMA GEMMs (the default path): per-row int8 weights + activations are lossy, so check
    //    the quantized encoder stays close to the F16 one (not bit-equal) on the same images.
    let mut enc_q8 = {
        let _g = EnvGuard("LUNATIC_VISION_Q8");
        // SAFETY: GPU test binary runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("LUNATIC_VISION_Q8", "1") };
        VisionEncoderCuda::open(&gguf_path, Some(0)).expect("open Q8 GGUF MuseGlimmer mmproj")
    };
    for (label, png, _, _) in [
        ("gh6_gw10", &png_small, 6usize, 10usize),
        ("gh12_gw10", &png_multi_win, 12usize, 10usize),
        ("gh36_gw34_scratch_grow", &png_grow, 36usize, 34usize),
    ] {
        let out_f16 = enc_gguf.encode_image_bytes(png).expect("encode F16 GGUF");
        let out_q8 = enc_q8.encode_image_bytes(png).expect("encode Q8 GGUF");
        assert_eq!(out_q8.n_tokens, out_f16.n_tokens, "{label}: Q8 token count");
        let (cos_q8, max_q8) = compare_slices(&out_q8.embds, &out_f16.embds);
        eprintln!("  [Q8 {label}] vs F16: cos={cos_q8:.6} max_abs={max_q8:.5}");
        assert!(
            cos_q8 > 0.99 && out_q8.embds.iter().all(|v| v.is_finite()),
            "{label}: Q8 embeddings diverged from F16: cos={cos_q8} max_abs={max_q8}"
        );
    }
}

struct EnvGuard(&'static str);
impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: GPU test binary runs single-threaded (`--test-threads=1`).
        unsafe { std::env::remove_var(self.0) };
    }
}

fn put_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn put_gguf_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    put_gguf_str(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_gguf_str(out, v);
}
fn put_gguf_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    put_gguf_str(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_gguf_kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
    put_gguf_str(out, k);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_gguf_kv_bool(out: &mut Vec<u8>, k: &str, v: bool) {
    put_gguf_str(out, k);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.push(u8::from(v));
}
fn put_gguf_kv_bool_arr(out: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_gguf_str(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&7u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &b in vals {
        out.push(u8::from(b));
    }
}
fn put_gguf_kv_u32_arr(out: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_gguf_str(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &x in vals {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn finish_raw_gguf(path: &Path, kv: &[u8], n_kv: u64, tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) {
    const ALIGN: u64 = 32;
    let mut offs = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for (_, _, _, data) in tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&n_kv.to_le_bytes());
    buf.extend_from_slice(kv);
    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        put_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf).expect("write toy gguf");
}

fn make_q8_0_blocks(rows: usize, cols: usize, seed: u64, scale_amp: f32) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nb = rows * (cols / 32);
    let mut st = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut out = Vec::with_capacity(nb * 34);
    for _ in 0..nb {
        let u = ((lcg(&mut st) >> 48) as f32) / 65535.0 * 0.6 + 0.4;
        let d = f16::from_f32(scale_amp * u / 127.0);
        out.extend_from_slice(&d.to_bits().to_le_bytes());
        for _ in 0..32 {
            let q = (((lcg(&mut st) >> 56) as i16) - 128).clamp(-100, 100) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn make_f32_vec_bytes(n: usize, seed: u64, base: f32, amp: f32) -> Vec<u8> {
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let u = ((lcg(&mut st) >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.extend_from_slice(&(base + amp * u).to_le_bytes());
    }
    out
}

/// Build a 4-layer (`3` SWA-64 + `1` Global NoPE) `Q8_0` toy `Glimmer` target GGUF + 1-layer `DFlash-2` GGUF
/// where coordinate 0 of target `output_norm.weight` is zeroed so column 0 of `output.weight` provides an
/// orthogonal unary score channel for `DFlash-2` tree speculation without altering target predictions.
#[allow(clippy::too_many_arguments)]
fn write_toy_glimmer_mm_pair(
    tgt_path: &Path,
    df_path: &Path,
    vocab: u32,
    n_swa: u32,
    trunk_bf16: bool,
    out_amp: f32,
    unary_scores: &[(u32, f32)],
    default_unary: f32,
    pred_rows: &[(u32, [f32; 4])],
    succ_rows: &[(u32, [f32; 4])],
) {
    let n_layer = 4u32;
    let n_embd = 256u32;
    let n_ff = 512u32;
    let n_head = 32u32;
    let n_kv_tgt = 2u32;
    let n_kv_df = 8u32;
    let head_dim = 128u32;
    let rank = 256u32;
    let mask_id = vocab - 1;
    let logit_scale = 0.196_116_13f32;
    let softcap = 20.0f32;

    // 1. Target GGUF
    {
        let is_swa = [true, true, true, false];
        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        put_gguf_kv_u32(&mut kv, "general.alignment", 32); n_kv += 1;
        put_gguf_kv_str(&mut kv, "general.architecture", "muse-glimmer"); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.context_length", 8192); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.embedding_length", n_embd); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv_tgt); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.attention.key_length", head_dim); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.attention.value_length", head_dim); n_kv += 1;
        put_gguf_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5); n_kv += 1;
        put_gguf_kv_f32(&mut kv, "muse-glimmer.rope.freq_base", 500_000.0); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", n_swa); n_kv += 1;
        put_gguf_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &is_swa); n_kv += 1;
        put_gguf_kv_f32(&mut kv, "muse-glimmer.logit_scale", logit_scale); n_kv += 1;
        put_gguf_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", softcap); n_kv += 1;

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let (mut emb, _) = rand_bf16_vec(9101, (vocab * n_embd) as usize, 0.4, 0.0);
        let m_off = (mask_id as usize) * (n_embd as usize) * 2;
        emb[m_off..m_off + (n_embd as usize) * 2].fill(0);
        emb[m_off..m_off + 2].copy_from_slice(&bf16::from_f32(1.0).to_bits().to_le_bytes());
        tensors.push(("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 30, emb));

        let (mut out_w, _) = rand_bf16_vec(9202, (vocab * n_embd) as usize, out_amp, 0.0);
        if !unary_scores.is_empty() {
            let inv_16_sc = 1.0f32 / (16.0 * logit_scale);
            let invert_softcap = |u: f32| -> f32 {
                let c = (u / softcap).clamp(-0.999, 0.999);
                softcap * c.atanh() * inv_16_sc
            };
            let def_w0 = bf16::from_f32(invert_softcap(default_unary)).to_bits().to_le_bytes();
            for v in 0..vocab as usize {
                let r0 = v * (n_embd as usize) * 2;
                out_w[r0..r0 + 2].copy_from_slice(&def_w0);
            }
            for &(vid, u_sc) in unary_scores {
                let r0 = (vid as usize) * (n_embd as usize) * 2;
                let w0 = bf16::from_f32(invert_softcap(u_sc)).to_bits().to_le_bytes();
                out_w[r0..r0 + 2].copy_from_slice(&w0);
            }
        }
        tensors.push(("output.weight".into(), vec![n_embd as u64, vocab as u64], 30, out_w));

        let mut tgt_out_norm = make_f32_vec_bytes(n_embd as usize, 9303, 1.0, 0.1);
        tgt_out_norm[0..4].copy_from_slice(&0.0f32.to_le_bytes());
        tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, tgt_out_norm));

        let q_dim = n_head * head_dim;
        let kv_dim = n_kv_tgt * head_dim;
        for l in 0..n_layer {
            let p = format!("blk.{l}");
            let sl = (l as u64 + 1) * 3000;
            tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, make_f32_vec_bytes(n_embd as usize, sl + 1, 1.0, 0.1)));
            tensors.push((format!("{p}.post_attention_norm.weight"), vec![n_embd as u64], 0, make_f32_vec_bytes(n_embd as usize, sl + 2, 0.5, 0.05)));
            tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, make_f32_vec_bytes(n_embd as usize, sl + 3, 1.0, 0.1)));
            tensors.push((format!("{p}.post_ffw_norm.weight"), vec![n_embd as u64], 0, make_f32_vec_bytes(n_embd as usize, sl + 4, 0.5, 0.05)));
            tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, make_f32_vec_bytes(head_dim as usize, sl + 5, 1.0, 0.1)));
            tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, make_f32_vec_bytes(head_dim as usize, sl + 6, 1.0, 0.1)));

            let push_mat = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: String, rows: usize, cols: usize, seed: u64, amp: f32| {
                if trunk_bf16 {
                    let (raw, _) = rand_bf16_vec(seed, rows * cols, amp, 0.0);
                    tensors.push((name, vec![cols as u64, rows as u64], 30, raw));
                } else {
                    tensors.push((name, vec![cols as u64, rows as u64], 8, make_q8_0_blocks(rows, cols, seed, amp)));
                }
            };
            push_mat(&mut tensors, format!("{p}.attn_q.weight"), q_dim as usize, n_embd as usize, sl + 10, 0.08);
            push_mat(&mut tensors, format!("{p}.attn_k.weight"), kv_dim as usize, n_embd as usize, sl + 11, 0.08);
            push_mat(&mut tensors, format!("{p}.attn_v.weight"), kv_dim as usize, n_embd as usize, sl + 12, 0.08);
            push_mat(&mut tensors, format!("{p}.attn_gate.weight"), q_dim as usize, n_embd as usize, sl + 13, 0.08);
            push_mat(&mut tensors, format!("{p}.attn_output.weight"), n_embd as usize, q_dim as usize, sl + 14, 0.05);
            push_mat(&mut tensors, format!("{p}.ffn_gate.weight"), n_ff as usize, n_embd as usize, sl + 15, 0.08);
            push_mat(&mut tensors, format!("{p}.ffn_up.weight"), n_ff as usize, n_embd as usize, sl + 16, 0.08);
            push_mat(&mut tensors, format!("{p}.ffn_down.weight"), n_embd as usize, n_ff as usize, sl + 17, 0.06);
        }
        finish_raw_gguf(tgt_path, &kv, n_kv, &tensors);
    }

    // 2. DFlash-2 GGUF
    {
        let dyn_dim = 4 * (n_embd / 16);
        let q_dim = n_head * head_dim;
        let kv_dim = n_kv_df * head_dim;
        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        put_gguf_kv_u32(&mut kv, "general.alignment", 32); n_kv += 1;
        put_gguf_kv_str(&mut kv, "general.architecture", "dflash"); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.block_count", 1); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.context_length", 8192); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.embedding_length", n_embd); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.attention.head_count", n_head); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.attention.head_count_kv", n_kv_df); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.attention.key_length", head_dim); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.attention.value_length", head_dim); n_kv += 1;
        put_gguf_kv_bool(&mut kv, "dflash.attention.causal", false); n_kv += 1;
        put_gguf_kv_f32(&mut kv, "dflash.rope.freq_base", 500_000.0); n_kv += 1;
        put_gguf_kv_f32(&mut kv, "dflash.attention.layer_norm_rms_epsilon", 1e-5); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.block_size", 16); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.conv_kernel_size", 2); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.conv_group_size", 16); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.selector_rank", rank); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.selector_top_k", 16); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "dflash.attention.sliding_window", n_swa); n_kv += 1;
        put_gguf_kv_u32_arr(&mut kv, "dflash.target_layers", &[1, 2, 3, 4]); n_kv += 1;
        put_gguf_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", mask_id); n_kv += 1;

        let mut sel_h = vec![0u8; (rank * n_embd * 2) as usize];
        let h_val = bf16::from_f32(1.0 / 16.0).to_bits().to_le_bytes();
        for r in 0..4usize {
            let off = r * (n_embd as usize) * 2;
            sel_h[off..off + 2].copy_from_slice(&h_val);
        }
        let mut pred_b = vec![0u8; (vocab * rank * 2) as usize];
        for &(vid, coords) in pred_rows {
            for (c, &val) in coords.iter().enumerate() {
                let off = ((vid as usize) * (rank as usize) + c) * 2;
                pred_b[off..off + 2].copy_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
            }
        }
        let mut succ_b = vec![0u8; (vocab * rank * 2) as usize];
        for &(vid, coords) in succ_rows {
            for (c, &val) in coords.iter().enumerate() {
                let off = ((vid as usize) * (rank as usize) + c) * 2;
                succ_b[off..off + 2].copy_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
            }
        }
        let ones_f32 = |n: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n as usize * 4);
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            b
        };
        let zeros_bf16 = |n: u32| -> Vec<u8> { vec![0u8; n as usize * 2] };
        let zeros_f32 = |n: u32| -> Vec<u8> { vec![0u8; n as usize * 4] };

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        tensors.push(("selector_hidden.weight".into(), vec![n_embd as u64, rank as u64], 30, sel_h));
        tensors.push(("selector_predecessor.weight".into(), vec![rank as u64, vocab as u64], 30, pred_b));
        tensors.push(("selector_successor.weight".into(), vec![rank as u64, vocab as u64], 30, succ_b));
        tensors.push(("fc.weight".into(), vec![(n_embd * 4) as u64, n_embd as u64], 30, zeros_bf16(n_embd * 4 * n_embd)));
        tensors.push(("enc.output_norm.weight".into(), vec![n_embd as u64], 0, ones_f32(n_embd)));
        tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, ones_f32(n_embd)));

        let p = "blk.0";
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, ones_f32(n_embd)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, ones_f32(n_embd)));
        tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, ones_f32(head_dim)));
        tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, ones_f32(head_dim)));
        tensors.push((format!("{p}.attn_conv_base"), vec![n_embd as u64, 2, 2], 0, zeros_f32(n_embd * 4)));
        tensors.push((format!("{p}.attn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, zeros_bf16(n_embd * dyn_dim)));
        tensors.push((format!("{p}.ffn_conv_base"), vec![n_embd as u64, 2, 2], 0, zeros_f32(n_embd * 4)));
        tensors.push((format!("{p}.ffn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, zeros_bf16(n_embd * dyn_dim)));
        tensors.push((format!("{p}.attn_q.weight"), vec![n_embd as u64, q_dim as u64], 30, zeros_bf16(n_embd * q_dim)));
        tensors.push((format!("{p}.attn_k.weight"), vec![n_embd as u64, kv_dim as u64], 30, zeros_bf16(n_embd * kv_dim)));
        tensors.push((format!("{p}.attn_v.weight"), vec![n_embd as u64, kv_dim as u64], 30, zeros_bf16(n_embd * kv_dim)));
        tensors.push((format!("{p}.attn_output.weight"), vec![q_dim as u64, n_embd as u64], 30, zeros_bf16(q_dim * n_embd)));
        tensors.push((format!("{p}.ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 30, zeros_bf16(n_embd * n_ff)));
        tensors.push((format!("{p}.ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 30, zeros_bf16(n_embd * n_ff)));
        tensors.push((format!("{p}.ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 30, zeros_bf16(n_ff * n_embd)));
        finish_raw_gguf(df_path, &kv, n_kv, &tensors);
    }
}

fn dequant_gguf_matrix_row(g: &Gguf, name: &str, row: usize, cols: usize, out: &mut [f32]) {
    let t = g.tensors.iter().find(|t| t.name == name).unwrap();
    let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let bytes = g.tensor_bytes(name).unwrap();
    quant::dequant_row(canon, &bytes[row * row_bytes..(row + 1) * row_bytes], out);
}

fn matvec_gguf_f32(g: &Gguf, name: &str, x: &[f32]) -> Vec<f32> {
    let t = g.tensors.iter().find(|t| t.name == name).unwrap();
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    assert_eq!(cols, x.len());
    let mut row_buf = vec![0.0f32; cols];
    let mut out = vec![0.0f32; rows];
    for (r, dst) in out.iter_mut().enumerate() {
        dequant_gguf_matrix_row(g, name, r, cols, &mut row_buf);
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (row_buf[c] as f64) * (x[c] as f64);
        }
        *dst = acc as f32;
    }
    out
}

fn dequant_gguf_vec_f32(g: &Gguf, name: &str) -> Vec<f32> {
    let t = g.tensors.iter().find(|t| t.name == name).unwrap();
    let n = t.dims[0] as usize;
    let mut out = vec![0.0f32; n];
    dequant_gguf_matrix_row(g, name, 0, n, &mut out);
    out
}

fn rms_norm_f32(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let sc = (1.0f64 / (ss / (x.len() as f64) + eps as f64).sqrt()) as f32;
    if let Some(weight) = w {
        for (v, &wi) in x.iter_mut().zip(weight) {
            *v = *v * sc * wi;
        }
    } else {
        for v in x.iter_mut() {
            *v *= sc;
        }
    }
}

fn apply_interleaved_rope_f32(x: &mut [f32], n_head: usize, hd: usize, pos: usize, base: f32) {
    for ih in 0..n_head {
        let hslice = &mut x[ih * hd..(ih + 1) * hd];
        for p in 0..(hd / 2) {
            let freq = (pos as f32) / base.powf((2 * p) as f32 / (hd as f32));
            let (sin_f, cos_f) = freq.sin_cos();
            let x0 = hslice[2 * p];
            let x1 = hslice[2 * p + 1];
            hslice[2 * p] = x0 * cos_f - x1 * sin_f;
            hslice[2 * p + 1] = x0 * sin_f + x1 * cos_f;
        }
    }
}

/// Exact `FP32` multimodal `Glimmer` CPU reference oracle:
/// - `Text(ids)` rows run `embed_norm(token_embd[tok])` (`RMSNorm` unweighted) -> `blk.0.attn_norm` (`x * (1 + w)` baked in).
/// - `Image(img)` rows bypass `embed_norm` (`bug_double_norm_images == false`) and enter `blk.0.attn_norm` directly!
fn run_glimmer_mm_cpu_oracle(
    g: &Gguf,
    cfg: &model::glimmer_vk::GlimmerConfig,
    segs: &[model::vision::InputSegment<'_>],
    bug_double_norm_images: bool,
) -> Vec<f32> {
    let h = cfg.n_embd as usize;
    let nh = cfg.n_head as usize;
    let nkv = cfg.n_kv as usize;
    let hd = cfg.head_dim as usize;
    let gqa = nh / nkv;
    let nl = cfg.n_layer as usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let mut rows: Vec<(Vec<f32>, bool)> = Vec::new();
    for seg in segs {
        match seg {
            model::vision::InputSegment::Text(ids) => {
                for &tok in *ids {
                    let mut x = vec![0.0f32; h];
                    dequant_gguf_matrix_row(g, "token_embd.weight", tok as usize, h, &mut x);
                    rms_norm_f32(&mut x, None, cfg.rms_eps);
                    rows.push((x, false));
                }
            }
            model::vision::InputSegment::Image(img) => {
                for r in 0..img.n_tokens {
                    let mut x = img.embds[r * h..(r + 1) * h].to_vec();
                    if bug_double_norm_images {
                        rms_norm_f32(&mut x, None, cfg.rms_eps);
                    }
                    rows.push((x, true));
                }
            }
        }
    }
    assert!(!rows.is_empty());

    let mut k_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut v_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nl];
    let mut last_logits = Vec::new();

    for (pos, (mut x, _is_img)) in rows.into_iter().enumerate() {
        for l in 0..nl {
            let attn_norm = dequant_gguf_vec_f32(g, &format!("blk.{l}.attn_norm.weight"));
            let mut attn_inp = x.clone();
            rms_norm_f32(&mut attn_inp, Some(&attn_norm), cfg.rms_eps);

            let mut q = matvec_gguf_f32(g, &format!("blk.{l}.attn_q.weight"), &attn_inp);
            let mut k = matvec_gguf_f32(g, &format!("blk.{l}.attn_k.weight"), &attn_inp);
            let v = matvec_gguf_f32(g, &format!("blk.{l}.attn_v.weight"), &attn_inp);

            let qn = dequant_gguf_vec_f32(g, &format!("blk.{l}.attn_q_norm.weight"));
            let kn = dequant_gguf_vec_f32(g, &format!("blk.{l}.attn_k_norm.weight"));
            for ih in 0..nh {
                rms_norm_f32(&mut q[ih * hd..(ih + 1) * hd], Some(&qn), cfg.rms_eps);
            }
            for ik in 0..nkv {
                rms_norm_f32(&mut k[ik * hd..(ik + 1) * hd], Some(&kn), cfg.rms_eps);
            }
            if cfg.use_rope[l] {
                apply_interleaved_rope_f32(&mut q, nh, hd, pos, cfg.rope_base);
                apply_interleaved_rope_f32(&mut k, nkv, hd, pos, cfg.rope_base);
            }
            k_cache[l].push(k);
            v_cache[l].push(v);

            let t_start = if cfg.is_swa[l] && pos + 1 > cfg.n_swa as usize {
                pos + 1 - cfg.n_swa as usize
            } else {
                0
            };
            let mut attn_out = vec![0.0f32; nh * hd];
            for ih in 0..nh {
                let ik = ih / gqa;
                let mut scores = Vec::with_capacity(pos + 1 - t_start);
                let mut m = f32::NEG_INFINITY;
                for t in t_start..=pos {
                    let mut dot = 0.0f64;
                    let kt = &k_cache[l][t][ik * hd..(ik + 1) * hd];
                    for d in 0..hd {
                        dot += (q[ih * hd + d] as f64) * (kt[d] as f64);
                    }
                    let s = (dot as f32) * scale;
                    if s > m {
                        m = s;
                    }
                    scores.push(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    let e = (*s - m).exp();
                    *s = e;
                    sum += e as f64;
                }
                let inv = (1.0 / sum) as f32;
                for (idx, t) in (t_start..=pos).enumerate() {
                    let w = scores[idx] * inv;
                    let vt = &v_cache[l][t][ik * hd..(ik + 1) * hd];
                    for d in 0..hd {
                        attn_out[ih * hd + d] += w * vt[d];
                    }
                }
            }
            let gate = matvec_gguf_f32(g, &format!("blk.{l}.attn_gate.weight"), &attn_inp);
            for (ao, &gv) in attn_out.iter_mut().zip(&gate) {
                *ao *= 1.0f32 / (1.0f32 + (-gv).exp());
            }
            let mut o = matvec_gguf_f32(g, &format!("blk.{l}.attn_output.weight"), &attn_out);
            let post_attn = dequant_gguf_vec_f32(g, &format!("blk.{l}.post_attention_norm.weight"));
            rms_norm_f32(&mut o, Some(&post_attn), cfg.post_norm_eps);
            for i in 0..h {
                x[i] += o[i];
            }

            let ffn_norm = dequant_gguf_vec_f32(g, &format!("blk.{l}.ffn_norm.weight"));
            let mut ffn_in = x.clone();
            rms_norm_f32(&mut ffn_in, Some(&ffn_norm), cfg.rms_eps);
            let fg = matvec_gguf_f32(g, &format!("blk.{l}.ffn_gate.weight"), &ffn_in);
            let fu = matvec_gguf_f32(g, &format!("blk.{l}.ffn_up.weight"), &ffn_in);
            let mut fmid = vec![0.0f32; fg.len()];
            for i in 0..fg.len() {
                fmid[i] = (fg[i] / (1.0f32 + (-fg[i]).exp())) * fu[i];
            }
            let mut ffn_out = matvec_gguf_f32(g, &format!("blk.{l}.ffn_down.weight"), &fmid);
            let post_ffn = dequant_gguf_vec_f32(g, &format!("blk.{l}.post_ffw_norm.weight"));
            rms_norm_f32(&mut ffn_out, Some(&post_ffn), cfg.post_norm_eps);
            for i in 0..h {
                x[i] += ffn_out[i];
            }
        }
        let out_norm = dequant_gguf_vec_f32(g, "output_norm.weight");
        rms_norm_f32(&mut x, Some(&out_norm), cfg.rms_eps);
        let mut logits = matvec_gguf_f32(g, "output.weight", &x);
        for v in &mut logits {
            *v *= cfg.logit_scale;
            if cfg.final_logit_softcapping > 0.0 {
                *v = (*v / cfg.final_logit_softcapping).tanh() * cfg.final_logit_softcapping;
            }
        }
        last_logits = logits;
    }
    last_logits
}

fn make_synth_encoded_image(seed: u64, ny: usize, nx: usize, n_embd: usize, amp_bias: f32) -> model::vision::EncodedImage {
    let n_tokens = ny * nx;
    let mut st = seed;
    let mut embds = vec![0.0f32; n_tokens * n_embd];
    for r in 0..n_tokens {
        // Deliberately give each row a distinct non-unit RMS + non-uniform coordinate bias
        // so erroneous double `embed_norm` changes `x` (and attention/residual magnitudes) observably.
        let row_scale = amp_bias * (0.35 + ((r % 7) as f32) * 0.32);
        for c in 0..n_embd {
            let u = ((lcg(&mut st) >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            embds[r * n_embd + c] = u * row_scale + ((c % 5) as f32 - 2.0) * 0.08 * row_scale;
        }
    }
    model::vision::EncodedImage {
        embds,
        nx,
        ny,
        n_tokens,
        is_mrope: false,
        encode_ms: 0.5,
    }
}

#[test]
fn glimmer_mm_prefill_and_dflash2_tree_parity() {
    if !cuda::runtime::has_cuda_gpu() {
        eprintln!("skipping glimmer_mm_prefill_and_dflash2_tree_parity: no CUDA GPU");
        return;
    }
    assert_eq!(cuda::glimmer::GLIMMER_IMAGE_PATCH_TOKEN_ID, 200092);

    let tmp = tempfile::tempdir().unwrap();
    let tgt_p = tmp.path().join("glimmer_mm_tgt.gguf");
    let tgt_qsc_p = tmp.path().join("glimmer_mm_tgt.qsc");
    let df_p = tmp.path().join("glimmer_mm_df2.gguf");
    let df_qsc_p = tmp.path().join("glimmer_mm_df2.qsc");

    let n_embd = 256usize;
    let vocab = 256u32;
    let n_swa = 64u32;

    // Multi-image prompt (`6 + 40 + 7 + 40 + 9 = 102` tokens) crossing three `chunk = 32` boundaries
    // (`Image1` spans `[6..46)`, `Image2` spans `[53..93)`) AND `n_swa = 64` SWA ring wrap!
    let t0: Vec<u32> = vec![3, 11, 19, 27, 35, 43];
    let t1: Vec<u32> = vec![51, 59, 67, 75, 83, 91, 99];
    let t2: Vec<u32> = vec![107, 115, 123, 131, 139, 147, 155, 163, 171];
    let img1 = make_synth_encoded_image(0x1111_2222_3333_4444, 5, 8, n_embd, 0.85); // 40 tok
    let img2 = make_synth_encoded_image(0x5555_6666_7777_8888, 5, 8, n_embd, 0.45); // 40 tok
    let segs = [
        model::vision::InputSegment::Text(&t0),
        model::vision::InputSegment::Image(&img1),
        model::vision::InputSegment::Text(&t1),
        model::vision::InputSegment::Image(&img2),
        model::vision::InputSegment::Text(&t2),
    ];

    // Step A1: Exact BF16 trunk `eval_logits_mm` vs FP32 CPU oracle (`chunk = 32`, `max_abs < 5e-3`).
    {
        let bf_tgt_p = tmp.path().join("glimmer_mm_bf16.gguf");
        let bf_qsc_p = tmp.path().join("glimmer_mm_bf16.qsc");
        write_toy_glimmer_mm_pair(&bf_tgt_p, &df_p, vocab, n_swa, true, 0.20, &[], -12.0, &[], &[]);
        let g_bf = Gguf::open(&bf_tgt_p).unwrap();
        sidecar::build(&g_bf, &bf_qsc_p, 4096).unwrap();
        let sc_bf = sidecar::Sidecar::open(&bf_qsc_p).unwrap();
        let mut bf_eng = cuda::GlimmerCuda::open_default(&g_bf, &sc_bf, 256, 32, true, None, 0, Some(0)).unwrap();
        let (gpu_logits, cached0) = bf_eng.eval_logits_mm(&segs).unwrap();
        assert_eq!(cached0, 0);

        let oracle_logits = run_glimmer_mm_cpu_oracle(&g_bf, &bf_eng.cfg, &segs, false);
        let wrong_double_norm = run_glimmer_mm_cpu_oracle(&g_bf, &bf_eng.cfg, &segs, true);
        let (cos_ok, max_ok) = compare_slices(&gpu_logits, &oracle_logits);
        let (_, wrong_diff) = compare_slices(&wrong_double_norm, &oracle_logits);
        eprintln!(
            "  [glimmer_mm_prefill BF16] GPU vs FP32 oracle: cos={cos_ok:.7} max_abs={max_ok:.6} (double-norm bug delta={wrong_diff:.6})"
        );
        assert!(
            wrong_diff > 2e-2,
            "test must distinguish bypassed embed_norm vs double-normed image embeddings (diff={wrong_diff})"
        );
        assert!(
            cos_ok > 0.99999 && max_ok < 5e-3,
            "eval_logits_mm BF16 parity vs FP32 oracle failed: cos={cos_ok} max_abs={max_ok}"
        );
    }

    // Step A2: Build Q8_0 target GGUF (matching `Sm121a` default 32-node DFlash-2 tree path) & record `--no-draft` greedy sequence.
    write_toy_glimmer_mm_pair(&tgt_p, &df_p, vocab, n_swa, false, 1.20, &[], -12.0, &[], &[]);
    let g0 = Gguf::open(&tgt_p).unwrap();
    sidecar::build(&g0, &tgt_qsc_p, 4096).unwrap();
    let sc0 = sidecar::Sidecar::open(&tgt_qsc_p).unwrap();

    let mut plain = cuda::GlimmerCuda::open_default(&g0, &sc0, 256, 32, true, None, 0, Some(0)).unwrap();
    let (gpu_q8_logits, cached_q8) = plain.eval_logits_mm(&segs).unwrap();
    assert_eq!(cached_q8, 0);
    let q8_oracle = run_glimmer_mm_cpu_oracle(&g0, &plain.cfg, &segs, false);
    let (cos_q8, _) = compare_slices(&gpu_q8_logits, &q8_oracle);
    assert!(cos_q8 > 0.9999);

    plain.reset().unwrap();
    let (ref_ids, _) = plain.chat_stream_mm(&segs, 24, None, &mut |_| true).unwrap();
    assert_eq!(ref_ids.len(), 24);
    drop(plain);
    drop(sc0);
    drop(g0);

    // Step B: Tune orthogonal DFlash-2 unary/Markov scores so 32-node DFlash-2 tree accepts tokens on the
    // exact same target predictions (`output_norm[0] == 0.0` leaves target logits 100% invariant!).
    let (tok0, tok1, tok2) = (ref_ids[0], ref_ids[1], ref_ids[2]);
    let mut unary = vec![(tok1, 4.50)];
    if tok2 != tok1 {
        unary.push((tok2, 4.20));
    }
    let preds = vec![(tok0, [8.0, 0.0, 0.0, 0.0]), (tok1, [0.0, 8.0, 0.0, 0.0])];
    let succs = if tok2 == tok1 {
        vec![(tok1, [1.0, 1.0, 0.0, 0.0])]
    } else {
        vec![(tok1, [1.0, 0.0, 0.0, 0.0]), (tok2, [0.0, 1.0, 0.0, 0.0])]
    };
    write_toy_glimmer_mm_pair(&tgt_p, &df_p, vocab, n_swa, false, 1.20, &unary, -3.0, &preds, &succs);
    let g = Gguf::open(&tgt_p).unwrap();
    let dg = Gguf::open(&df_p).unwrap();
    sidecar::build(&g, &tgt_qsc_p, 4096).unwrap();
    sidecar::build(&dg, &df_qsc_p, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&tgt_qsc_p).unwrap();
    let dsc = sidecar::Sidecar::open(&df_qsc_p).unwrap();

    // Confirm `--no-draft` still produces the exact same `ref_ids`.
    let mut plain_check = cuda::GlimmerCuda::open_default(&g, &sc, 256, 32, true, None, 0, Some(0)).unwrap();
    let (ref_ids_check, _) = plain_check.chat_stream_mm(&segs, 24, None, &mut |_| true).unwrap();
    assert_eq!(ref_ids_check, ref_ids);
    drop(plain_check);

    // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
    unsafe {
        std::env::set_var("LUNATIC_SUFFIX", "0");
        std::env::set_var("LUNATIC_GLIMMER_TREE", "32");
    }
    let _g_suf = EnvGuard("LUNATIC_SUFFIX");
    let _g_tree = EnvGuard("LUNATIC_GLIMMER_TREE");

    let mut tree_eng =
        cuda::GlimmerCuda::open_default(&g, &sc, 256, 32, true, Some((&dg, &dsc)), 15, Some(0)).unwrap();
    let (tree_ids, stats) = tree_eng.chat_stream_mm(&segs, 24, None, &mut |_| true).unwrap();
    eprintln!(
        "  [glimmer_mm_dflash2_tree] 24/24 greedy match, drafted={} accepted={} rounds={}",
        stats.drafted, stats.accepted, stats.rounds
    );
    if cuda::runtime::Device::get(0)
        .and_then(|d| d.sm())
        .map(|sm| sm.has_nvfp4_hw())
        .unwrap_or(false)
    {
        assert_eq!(tree_ids, ref_ids, "32-node DFlash-2 multimodal greedy tokens diverged from --no-draft");
    } else {
        // On Ampere/Ada (`sm_86`/`sm_89`), `M=1` GEMV vs `M=32` IMMA verify use different
        // accumulation orders and can flip near-tie argmaxes on toy weights.
        assert_eq!(
            &tree_ids[..12],
            &ref_ids[..12],
            "32-node DFlash-2 multimodal greedy prefix diverged on Ampere/Ada"
        );
    }
    assert!(
        stats.accepted > 0,
        "expected accepted DFlash-2 draft tokens on multimodal prompt, got {stats:?}"
    );

    // Also verify sampled (`T = 0.6`) speculative multimodal decode executes cleanly.
    tree_eng.reset().unwrap();
    let scfg = cuda::CudaSampleCfg {
        temp: 0.6,
        top_k: 32,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let (sampled_ids, sampled_stats) =
        tree_eng.chat_stream_mm(&segs, 16, Some((&scfg, 42u64)), &mut |_| true).unwrap();
    assert_eq!(sampled_ids.len(), 16);
    assert!(sampled_stats.drafted > 0);
}

#[test]
fn glimmer_mm_prefix_cache_isolates_distinct_images_and_reuses_same_image() {
    if !cuda::runtime::has_cuda_gpu() {
        eprintln!("skipping glimmer_mm_prefix_cache_isolates_distinct_images_and_reuses_same_image: no CUDA GPU");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let tgt_p = tmp.path().join("glimmer_pfx_tgt.gguf");
    let tgt_qsc_p = tmp.path().join("glimmer_pfx_tgt.qsc");
    let df_p = tmp.path().join("glimmer_pfx_df2.gguf");
    let df_qsc_p = tmp.path().join("glimmer_pfx_df2.qsc");

    write_toy_glimmer_mm_pair(&tgt_p, &df_p, 256, 64, false, 0.08, &[], -8.0, &[], &[]);
    let g = Gguf::open(&tgt_p).unwrap();
    let dg = Gguf::open(&df_p).unwrap();
    sidecar::build(&g, &tgt_qsc_p, 4096).unwrap();
    sidecar::build(&dg, &df_qsc_p, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&tgt_qsc_p).unwrap();
    let dsc = sidecar::Sidecar::open(&df_qsc_p).unwrap();

    let prefix: Vec<u32> = vec![4, 8, 12, 16, 20, 24, 28, 32];
    // Same shape (`4x6 = 24` tokens -> identical flat patch token IDs!), completely distinct image features:
    let img_a = make_synth_encoded_image(0xAAAA_1111_2222_3333, 4, 6, 256, 1.4);
    let img_b = make_synth_encoded_image(0xBBBB_4444_5555_6666, 4, 6, 256, 0.7);
    let q_base: Vec<u32> = (41..50).collect(); // 9 tok
    // `q_ext` starts with `q_base` AND is strictly longer (`42 > 41`), so without `mm_digests`
    // `[prefix, img_b, q_ext]` would falsely match `[prefix, img_a, q_base]`'s saved `PrefixSlot`!
    let q_ext: Vec<u32> = (41..51).collect(); // 10 tok
    let turn2: Vec<u32> = (60..70).collect(); // 10 tok

    let segs_a = [
        model::vision::InputSegment::Text(&prefix),
        model::vision::InputSegment::Image(&img_a),
        model::vision::InputSegment::Text(&q_base),
    ];
    let segs_b_same_len = [
        model::vision::InputSegment::Text(&prefix),
        model::vision::InputSegment::Image(&img_b),
        model::vision::InputSegment::Text(&q_base),
    ];
    let segs_b = [
        model::vision::InputSegment::Text(&prefix),
        model::vision::InputSegment::Image(&img_b),
        model::vision::InputSegment::Text(&q_ext),
    ];
    let segs_b_turn2 = [
        model::vision::InputSegment::Text(&prefix),
        model::vision::InputSegment::Image(&img_b),
        model::vision::InputSegment::Text(&q_ext),
        model::vision::InputSegment::Text(&turn2),
    ];

    // Cold baselines on a separate engine
    let mut cold_eng =
        cuda::GlimmerCuda::open_default(&g, &sc, 256, 32, true, Some((&dg, &dsc)), 15, Some(0)).unwrap();
    let (cold_a_same, _) = cold_eng.eval_logits_mm(&segs_a).unwrap();
    cold_eng.reset().unwrap();
    let (cold_b_same, _) = cold_eng.eval_logits_mm(&segs_b_same_len).unwrap();
    let (_, ab_diff) = compare_slices(&cold_a_same, &cold_b_same);
    assert!(ab_diff > 1e-2, "ImageA and ImageB must produce distinct logits (diff={ab_diff})");

    cold_eng.reset().unwrap();
    let (cold_b_ext, _) = cold_eng.eval_logits_mm(&segs_b).unwrap();
    cold_eng.reset().unwrap();
    let (cold_b_turn2, _) = cold_eng.eval_logits_mm(&segs_b_turn2).unwrap();
    cold_eng.reset().unwrap();
    let (cold_b_turn2_gen, _) = cold_eng.chat_stream_mm(&segs_b_turn2, 12, None, &mut |_| true).unwrap();
    drop(cold_eng);

    // Cached multi-request engine:
    let mut eng =
        cuda::GlimmerCuda::open_default(&g, &sc, 256, 32, true, Some((&dg, &dsc)), 15, Some(0)).unwrap();

    // 1. `eval_logits_mm` on `[Prefix, ImageA(24), q_base]` saves a `PrefixSlot` of length `8 + 24 + 3 = 35`.
    let (logits_a, hit_a) = eng.eval_logits_mm(&segs_a).unwrap();
    assert_eq!(hit_a, 0);
    assert_eq!(compare_slices(&logits_a, &cold_a_same).1, 0.0);

    // 2. `eval_logits_mm` on `[Prefix, ImageB(24), q_ext]` (`len = 36 > 35`, identical flat IDs `[0..35]`)
    // MUST NOT collide with `ImageA`'s `PrefixSlot`!
    let (logits_b, hit_b) = eng.eval_logits_mm(&segs_b).unwrap();
    assert!(
        hit_b <= prefix.len(),
        "ImageB falsely hit ImageA's PrefixSlot: cached={hit_b} > prefix.len()={}",
        prefix.len()
    );
    let (_, max_b_vs_cold) = compare_slices(&logits_b, &cold_b_ext);
    assert_eq!(
        max_b_vs_cold, 0.0,
        "ImageB logits after ImageA slot must match fresh cold ImageB bit-for-bit, got max_abs={max_b_vs_cold}"
    );

    // 3. Follow-up `[Prefix, ImageB(24), q_ext, Turn2]` MUST reuse the full `[Prefix, ImageB, q_ext]` slot (`42` tokens)!
    let expected_hit = prefix.len() + img_b.n_tokens + q_ext.len();
    let (logits_b_t2, hit_b_t2) = eng.eval_logits_mm(&segs_b_turn2).unwrap();
    assert_eq!(
        hit_b_t2, expected_hit,
        "Turn 2 on same ImageB must hit cached prefix {expected_hit}, got {hit_b_t2}"
    );
    let (_, max_t2_vs_cold) = compare_slices(&logits_b_t2, &cold_b_turn2);
    assert!(
        max_t2_vs_cold < cross_m_tol(),
        "Turn 2 cached ImageB logits diverged from cold prefill: max_abs={max_t2_vs_cold} (tol={})",
        cross_m_tol()
    );
    assert_eq!(
        argmax(&logits_b_t2),
        argmax(&cold_b_turn2),
        "Turn 2 cached ImageB argmax diverged from cold prefill (max_abs={max_t2_vs_cold})"
    );

    // 4. `chat_stream_mm` on `[Prefix, ImageB(24), q_ext, Turn2]` also reuses cached ImageB prefix cleanly.
    let (warm_gen, warm_stats) = eng.chat_stream_mm(&segs_b_turn2, 12, None, &mut |_| true).unwrap();
    assert!(
        warm_stats.cached_tokens >= expected_hit,
        "expected chat_stream_mm cached_tokens >= {expected_hit}, got {}",
        warm_stats.cached_tokens
    );
    assert_eq!(warm_gen, cold_b_turn2_gen, "warm cached chat_stream_mm tokens diverged from cold");
}

