//! Pure-Rust CPU reference oracle for Inkling 2 (`inkling2` & `inkling2_loop`) parity tests.

use anyhow::Result;
use cuda::config::{ExpertPrecision, Inkling2Config, Inkling2QuantConfig};
use cuda::safetensors::{Dtype, Safetensors};
use cuda::toy_ckpt::{e2m1_from_f32, e2m1_to_f32, e4m3_from_f32, e4m3_to_f32, e8m0_from_pow2, e8m0_to_f32, pow2ceil};
use half::bf16;

#[inline]
pub fn bf(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn read_bf16(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let bytes = st.get(name, Dtype::Bf16, shape)?;
    Ok(bytes.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect())
}

fn read_f32(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let bytes = st.get(name, Dtype::F32, shape)?;
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn linear_rows(x: &[f32], w: &[f32], rows: usize, out_dim: usize, in_dim: usize, round_bf16: bool) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let mut sum = 0.0_f64;
            for i in 0..in_dim {
                sum += (xr[i] as f64) * (wo[i] as f64);
            }
            let y = sum as f32;
            out[r * out_dim + o] = if round_bf16 { bf(y) } else { y };
        }
    }
    out
}

pub fn rms_norm_row(x: &[f32], weight: Option<&[f32]>, eps: f32, round_bf16: bool) -> Vec<f32> {
    let n = x.len();
    let sum_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let rstd = (1.0 / (sum_sq / (n as f64) + (eps as f64)).sqrt()) as f32;
    let mut out = Vec::with_capacity(n);
    for (i, &v) in x.iter().enumerate() {
        let mut y = v * rstd;
        if let Some(w) = weight {
            y *= w[i];
        }
        out.push(if round_bf16 { bf(y) } else { y });
    }
    out
}

fn qk_l2_clip_heads(
    x: &[f32],
    num_heads: usize,
    dim: usize,
    scale: Option<&[f32]>,
    threshold: f32,
    eps: f32,
    tau: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_heads * dim];
    for h in 0..num_heads {
        let slice = &x[h * dim..(h + 1) * dim];
        let sum_sq: f64 = slice.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm = if sum_sq > 0.0 { sum_sq.sqrt() as f32 } else { 0.0 };
        let factor = (threshold / (norm + eps)).min(1.0) * tau;
        for d in 0..dim {
            let mut y = slice[d] * factor;
            if let Some(sc) = scale {
                y *= sc[h * dim + d];
            }
            out[h * dim + d] = bf(y);
        }
    }
    out
}

fn block_attn_res(
    sources: &[&[f32]],
    partial_addend: Option<&[f32]>,
    queries_scaled: &[f32],
    n_q: usize,
    tokens: usize,
    hidden: usize,
    normalize_values: bool,
    eps: f32,
) -> Vec<Vec<f32>> {
    let m = sources.len();
    let mut outs = vec![vec![0.0_f32; tokens * hidden]; n_q];
    for t in 0..tokens {
        let mut rstds = vec![1.0_f32; m];
        let mut last_combined = Vec::new();
        if let Some(add) = partial_addend {
            last_combined.resize(hidden, 0.0);
            let base = sources[m - 1];
            for c in 0..hidden {
                last_combined[c] = bf(base[t * hidden + c] + add[t * hidden + c]);
            }
        }
        for s_idx in 0..m {
            let row = if s_idx + 1 == m && !last_combined.is_empty() {
                &last_combined[..]
            } else {
                &sources[s_idx][t * hidden..(t + 1) * hidden]
            };
            if normalize_values {
                let sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                rstds[s_idx] = (1.0 / (sq / (hidden as f64) + (eps as f64)).sqrt()) as f32;
            }
        }
        for qi in 0..n_q {
            let q = &queries_scaled[qi * hidden..(qi + 1) * hidden];
            let mut scores = vec![0.0_f64; m];
            let mut max_s = f64::NEG_INFINITY;
            for s_idx in 0..m {
                let row = if s_idx + 1 == m && !last_combined.is_empty() {
                    &last_combined[..]
                } else {
                    &sources[s_idx][t * hidden..(t + 1) * hidden]
                };
                let rstd = rstds[s_idx] as f64;
                let mut dot = 0.0_f64;
                for c in 0..hidden {
                    dot += (q[c] as f64) * ((row[c] as f64) * rstd);
                }
                scores[s_idx] = dot;
                if dot > max_s {
                    max_s = dot;
                }
            }
            let mut denom = 0.0_f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                denom += *sc;
            }
            let dst = &mut outs[qi][t * hidden..(t + 1) * hidden];
            for s_idx in 0..m {
                let row = if s_idx + 1 == m && !last_combined.is_empty() {
                    &last_combined[..]
                } else {
                    &sources[s_idx][t * hidden..(t + 1) * hidden]
                };
                let prob = (scores[s_idx] / denom) as f32 * rstds[s_idx];
                for c in 0..hidden {
                    dst[c] += prob * row[c];
                }
            }
        }
    }
    outs
}

fn message_controller_mix(
    dest: &[f32],
    msg: &[f32],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    tokens: usize,
    hidden: usize,
    rank: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; tokens * hidden];
    let k2 = 2 * hidden;
    for t in 0..tokens {
        let d_row = &dest[t * hidden..(t + 1) * hidden];
        let m_row = &msg[t * hidden..(t + 1) * hidden];
        let nd = rms_norm_row(d_row, None, eps, true);
        let nm = rms_norm_row(m_row, None, eps, true);
        let mut h_lat = vec![0.0_f32; rank];
        for r in 0..rank {
            let w = &down[r * k2..(r + 1) * k2];
            let mut sum = 0.0_f64;
            for c in 0..hidden {
                sum += (nd[c] as f64) * (w[c] as f64) + (nm[c] as f64) * (w[hidden + c] as f64);
            }
            h_lat[r] = bf(sum as f32);
        }
        let dst = &mut out[t * hidden..(t + 1) * hidden];
        for c in 0..hidden {
            let gw = &gain[c * rank..(c + 1) * rank];
            let fw = &forget[c * rank..(c + 1) * rank];
            let mut g_acc = 0.0_f64;
            let mut f_acc = 0.0_f64;
            for r in 0..rank {
                let hv = h_lat[r] as f64;
                g_acc += hv * (gw[r] as f64);
                f_acc += hv * (fw[r] as f64);
            }
            dst[c] = (1.0 - (f_acc.tanh() as f32)) * d_row[c] + (g_acc.tanh() as f32) * m_row[c];
        }
    }
    out
}

fn short_conv_static(x: &[f32], weight: &[f32], cache: &mut [f32], tokens: usize, dim: usize, kernel: usize) -> Vec<f32> {
    let hist = kernel - 1;
    let scale = (1.0 / ((kernel + 1) as f64).sqrt()) as f32;
    let mut out = vec![0.0_f32; tokens * dim];
    for t in 0..tokens {
        for c in 0..dim {
            let cur = x[t * dim + c];
            let mut acc = 0.0_f64;
            for tap in 0..kernel {
                let lag = kernel - 1 - tap;
                let val = if t >= lag { x[(t - lag) * dim + c] } else { cache[(hist + t - lag) * dim + c] };
                acc += (val as f64) * (weight[c * kernel + tap] as f64);
            }
            out[t * dim + c] = bf(((acc + cur as f64) as f32) * scale);
        }
    }
    if tokens > 0 {
        let mut next = vec![0.0_f32; hist * dim];
        for slot in 0..hist {
            let global_off = tokens + slot;
            for c in 0..dim {
                next[slot * dim + c] = if global_off < hist { cache[global_off * dim + c] } else { x[(global_off - hist) * dim + c] };
            }
        }
        cache.copy_from_slice(&next);
    }
    out
}

fn short_conv_dynamic(
    x: &[f32],
    static_w: &[f32],
    dyn_weights: &[f32],
    cache: &mut [f32],
    tokens: usize,
    dim: usize,
    n_heads: usize,
    kernel: usize,
) -> Vec<f32> {
    let hist = kernel - 1;
    let head_dim = dim / n_heads;
    let scale = (1.0 / ((2 * kernel + 1) as f64).sqrt()) as f32;
    let mut out = vec![0.0_f32; tokens * dim];
    for t in 0..tokens {
        for c in 0..dim {
            let head = c / head_dim;
            let cur = x[t * dim + c];
            let mut acc = 0.0_f64;
            for lag in 0..kernel {
                let val = if t >= lag { x[(t - lag) * dim + c] } else { cache[(hist + t - lag) * dim + c] };
                let w = static_w[lag * dim + c] + dyn_weights[(t * n_heads + head) * kernel + lag];
                acc += (val as f64) * (w as f64);
            }
            out[t * dim + c] = bf(((acc + cur as f64) as f32) * scale);
        }
    }
    if tokens > 0 {
        let mut next = vec![0.0_f32; hist * dim];
        for slot in 0..hist {
            let global_off = tokens + slot;
            for c in 0..dim {
                next[slot * dim + c] = if global_off < hist { cache[global_off * dim + c] } else { x[(global_off - hist) * dim + c] };
            }
        }
        cache.copy_from_slice(&next);
    }
    out
}

#[derive(Clone, Default)]
pub struct VisitKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
}

#[allow(clippy::too_many_arguments)]
fn gqa_rel_sink_forward(
    q_raw: &[f32],
    k_conv: &[f32],
    v_conv: &[f32],
    r_raw: &[f32],
    gate_raw: &[f32],
    sink_raw: &[f32],
    q_clip_scale: &[f32],
    rel_clip_scale: &[f32],
    rel_proj: &[f32],
    kv_cache: &mut VisitKvCache,
    start_pos: usize,
    tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    qk_clip: f32,
    rel_clip: f32,
    rms_eps: f32,
    is_local: bool,
    sliding_window: usize,
    log_floor: Option<usize>,
    log_alpha: f32,
) -> Vec<f32> {
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let r_dim = n_heads * d_rel;
    let group = n_heads / n_kv_heads;
    let sm_scale = 1.0 / (head_dim as f64).sqrt();

    let mut step_k = Vec::with_capacity(tokens * kv_dim);
    let mut step_v = Vec::with_capacity(tokens * kv_dim);
    for t in 0..tokens {
        step_k.extend_from_slice(&qk_l2_clip_heads(&k_conv[t * kv_dim..(t + 1) * kv_dim], n_kv_heads, head_dim, None, qk_clip, 1e-6, 1.0));
        for kh in 0..n_kv_heads {
            step_v.extend_from_slice(&rms_norm_row(
                &v_conv[t * kv_dim + kh * head_dim..t * kv_dim + (kh + 1) * head_dim],
                None,
                rms_eps,
                true,
            ));
        }
    }
    let prev_len = kv_cache.len;
    let mut out = vec![0.0_f32; tokens * q_dim];
    for t in 0..tokens {
        let q_pos = start_pos + t;
        let tau = if !is_local {
            if let Some(floor) = log_floor {
                let ratio = ((q_pos + 1) as f64 / (floor as f64)).max(1.0);
                (1.0 + (log_alpha as f64) * ratio.ln()) as f32
            } else {
                1.0
            }
        } else {
            1.0
        };
        let q_t = qk_l2_clip_heads(&q_raw[t * q_dim..(t + 1) * q_dim], n_heads, head_dim, Some(q_clip_scale), qk_clip, 1e-6, tau);
        let r_t = qk_l2_clip_heads(&r_raw[t * r_dim..(t + 1) * r_dim], n_heads, d_rel, Some(rel_clip_scale), rel_clip, 1e-6, tau);
        let k_min = if is_local { (q_pos + 1).saturating_sub(sliding_window) } else { 0 };

        for h in 0..n_heads {
            let kh = h / group;
            let q_h = &q_t[h * head_dim..(h + 1) * head_dim];
            let r_h = &r_t[h * d_rel..(h + 1) * d_rel];
            let mut scores = Vec::with_capacity(q_pos - k_min + 1);
            let mut max_s = f64::NEG_INFINITY;
            for kp in k_min..=q_pos {
                let k_slice = if kp < prev_len {
                    &kv_cache.k[kp * kv_dim + kh * head_dim..kp * kv_dim + (kh + 1) * head_dim]
                } else {
                    let st = kp - prev_len;
                    &step_k[st * kv_dim + kh * head_dim..st * kv_dim + (kh + 1) * head_dim]
                };
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += (q_h[d] as f64) * (k_slice[d] as f64);
                }
                let dist = q_pos - kp;
                let rb = if dist < rel_extent {
                    let mut rsum = 0.0_f64;
                    for dr in 0..d_rel {
                        rsum += (r_h[dr] as f64) * (rel_proj[dr * rel_extent + dist] as f64);
                    }
                    bf(rsum as f32) as f64
                } else {
                    0.0
                };
                let s = dot * sm_scale + rb;
                scores.push(s);
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            let lse = max_s + sum_exp.ln();
            let sink = sink_raw[t * n_heads + h] as f64;
            let sink_scale = 1.0 / (1.0 + (-(lse - sink)).exp());

            let mut acc = vec![0.0_f64; head_dim];
            for (idx, kp) in (k_min..=q_pos).enumerate() {
                let v_slice = if kp < prev_len {
                    &kv_cache.v[kp * kv_dim + kh * head_dim..kp * kv_dim + (kh + 1) * head_dim]
                } else {
                    let st = kp - prev_len;
                    &step_v[st * kv_dim + kh * head_dim..st * kv_dim + (kh + 1) * head_dim]
                };
                let p = scores[idx] / sum_exp;
                for d in 0..head_dim {
                    acc[d] += p * (v_slice[d] as f64);
                }
            }
            for d in 0..head_dim {
                let col = h * head_dim + d;
                let g = gate_raw[t * q_dim + col] as f64;
                let gate_sig = 1.0 / (1.0 + (-g).exp());
                out[t * q_dim + col] = bf((acc[d] * gate_sig * sink_scale) as f32);
            }
        }
    }
    kv_cache.k.extend_from_slice(&step_k);
    kv_cache.v.extend_from_slice(&step_v);
    kv_cache.len += tokens;
    out
}

fn route_topk(logits: &[f32], bias: Option<&[f32]>, top_k: usize, route_scale: f32) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    let mut cands: Vec<(f32, usize)> = (0..n)
        .map(|i| {
            let sig = (1.0 / (1.0 + (-(logits[i] as f64)).exp())) as f32;
            (sig + bias.map_or(0.0, |b| b[i]), i)
        })
        .collect();
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let ids: Vec<usize> = cands[..top_k].iter().map(|&(_, i)| i).collect();
    let mut log_probs = Vec::with_capacity(top_k);
    let mut max_lp = f64::NEG_INFINITY;
    for &id in &ids {
        let x = logits[id] as f64;
        let lp = x.min(0.0) - (-x.abs()).exp().ln_1p();
        max_lp = max_lp.max(lp);
        log_probs.push(lp);
    }
    let shifted: Vec<f64> = log_probs.into_iter().map(|lp| (lp - max_lp).exp()).collect();
    let sum: f64 = shifted.iter().sum();
    let weights = shifted.into_iter().map(|e| ((e / sum) * (route_scale as f64)) as f32).collect();
    (ids, weights)
}

fn capped_swiglu(gate: f32, up: f32, gamma: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let g = gate as f64;
    let u = up as f64;
    let sig = 1.0 / (1.0 + (-g).exp());
    let gc = if gate_cap > 0.0 { (gate_cap as f64) * (g / (gate_cap as f64)).tanh() } else { g };
    let uc = if up_cap > 0.0 { (up_cap as f64) * (u / (up_cap as f64)).tanh() } else { u };
    (gc * sig * uc * (gamma as f64)) as f32
}

fn nvfp4_quantize_row_fouroversix(row: &[f32]) -> (Vec<u8>, Vec<u8>, f32) {
    let row_amax = row.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let mut packed = Vec::with_capacity(row.len() / 2);
    let mut scales = Vec::with_capacity(row.len() / 16);
    for chunk in row.chunks_exact(16) {
        if row_amax <= 0.0 {
            packed.extend_from_slice(&0u64.to_le_bytes());
            scales.push(0);
            continue;
        }
        let encoder = (1536.0_f32 / row_amax).min(f32::MAX);
        let decoder = 1.0_f32 / encoder;
        let outer = row_amax * (1.0_f32 / 1536.0_f32);
        let bmax = chunk.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let bits6 = e4m3_from_f32((bmax * (encoder * (1.0_f32 / 6.0_f32))).min(448.0));
        let bits4 = e4m3_from_f32((bmax * (encoder * 0.25_f32)).min(448.0));
        let s6 = e4m3_to_f32(bits6);
        let s4 = e4m3_to_f32(bits4);
        let inv6 = if s6 * decoder > 0.0 { (1.0_f32 / (s6 * decoder)).min(f32::MAX) } else { 0.0 };
        let inv4 = if s4 * decoder > 0.0 { (1.0_f32 / (s4 * decoder)).min(f32::MAX) } else { 0.0 };
        let (mut p6, mut p4, mut err6, mut err4) = (0u64, 0u64, 0.0_f32, 0.0_f32);
        for (i, &x) in chunk.iter().enumerate() {
            let c6 = e2m1_from_f32(x * inv6) & 0xF;
            err6 += ((e2m1_to_f32(c6) * s6) * outer - x).abs();
            p6 |= (c6 as u64) << (4 * i);
            let c4 = e2m1_from_f32(x * inv4) & 0xF;
            err4 += ((e2m1_to_f32(c4) * s4) * outer - x).abs();
            p4 |= (c4 as u64) << (4 * i);
        }
        if err4 < err6 {
            packed.extend_from_slice(&p4.to_le_bytes());
            scales.push(bits4);
        } else {
            packed.extend_from_slice(&p6.to_le_bytes());
            scales.push(bits6);
        }
    }
    (packed, scales, row_amax)
}

fn nvfp4_dot_row(xp: &[u8], xs: &[u8], wp: &[u8], ws: &[u8], k: usize) -> f32 {
    let mut acc = 0.0_f64;
    for blk in 0..(k / 16) {
        let sx = e4m3_to_f32(xs[blk]) as f64;
        let sw = e4m3_to_f32(ws[blk]) as f64;
        let mut d = 0.0_f64;
        for j in 0..8 {
            let xb = xp[blk * 8 + j];
            let wb = wp[blk * 8 + j];
            d += (e2m1_to_f32(xb & 0xF) as f64) * (e2m1_to_f32(wb & 0xF) as f64)
                + (e2m1_to_f32(xb >> 4) as f64) * (e2m1_to_f32(wb >> 4) as f64);
        }
        acc += d * sx * sw;
    }
    bf(acc as f32)
}

fn mxfp8_quantize_row(row: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let mut q = Vec::with_capacity(row.len());
    let mut scales = Vec::with_capacity(row.len() / 32);
    for chunk in row.chunks_exact(32) {
        let bmax = chunk.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        let (ue, inv) = if bmax == 0.0 {
            (0u8, 0.0_f32)
        } else {
            let p2 = pow2ceil((bmax / 448.0).max(2.0_f32.powi(-126)));
            (e8m0_from_pow2(p2), 1.0 / p2)
        };
        scales.push(ue);
        for &v in chunk {
            q.push(e4m3_from_f32(v * inv));
        }
    }
    (q, scales)
}

fn mxfp8_dot_row(xq: &[u8], xs: &[u8], wq: &[u8], ws: &[u8], k: usize) -> f32 {
    let mut acc = 0.0_f64;
    for blk in 0..(k / 32) {
        let sx = if xs[blk] == 0 && xq[blk * 32..blk * 32 + 32].iter().all(|&b| (b & 0x7F) == 0) {
            0.0
        } else {
            e8m0_to_f32(xs[blk]) as f64
        };
        let sw = e8m0_to_f32(ws[blk]) as f64;
        let mut d = 0.0_f64;
        for j in 0..32 {
            d += (e4m3_to_f32(xq[blk * 32 + j]) as f64) * (e4m3_to_f32(wq[blk * 32 + j]) as f64);
        }
        acc += d * sx * sw;
    }
    bf(acc as f32)
}

struct ControllerWeights {
    down: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
}

enum ExpertWeights {
    Nvfp4 {
        w13: Vec<u8>,
        w13_scale: Vec<u8>,
        w13_amax: Vec<f32>,
        w13_denom: f32,
        w2: Vec<u8>,
        w2_scale: Vec<u8>,
        w2_amax: Vec<f32>,
        w2_denom: f32,
    },
    Mxfp8 {
        w13: Vec<u8>,
        w13_scale: Vec<u8>,
        w2: Vec<u8>,
        w2_scale: Vec<u8>,
    },
}

struct LayerWeights {
    is_local: bool,
    attn_norm: Vec<f32>,
    q_input_norm: Vec<f32>,
    k_input_norm: Vec<f32>,
    v_input_norm: Vec<f32>,
    mlp_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wr: Vec<f32>,
    gate_attn: Vec<f32>,
    sink_proj: Vec<f32>,
    wo: Vec<f32>,
    q_clip_scale: Vec<f32>,
    rel_clip_scale: Vec<f32>,
    rel_proj: Vec<f32>,
    rel_extent: usize,
    k_sconv_static: Vec<f32>,
    k_sconv_proj: Vec<f32>,
    v_sconv_static: Vec<f32>,
    v_sconv_proj: Vec<f32>,
    attn_sconv: Vec<f32>,
    mlp_sconv: Vec<f32>,
    controllers: Option<[ControllerWeights; 4]>,
    gate_w: Vec<f32>,
    gate_b: Option<Vec<f32>>,
    experts: ExpertWeights,
}

pub struct VisitState {
    pub kv: VisitKvCache,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_conv: Vec<f32>,
    pub mlp_conv: Vec<f32>,
}

pub struct CpuInkling2State {
    pub visits: Vec<VisitState>,
    pub pos: usize,
}

pub struct CpuInkling2 {
    pub cfg: Inkling2Config,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    norm: Vec<f32>,
    unembed: Vec<f32>,
    attn_queries_scaled: Vec<Vec<f32>>,
    mlp_queries_scaled: Vec<Vec<f32>>,
    output_query_scaled: Vec<f32>,
    loop_queries_scaled: Vec<[Vec<f32>; 4]>,
    layers: Vec<LayerWeights>,
}

impl CpuInkling2 {
    pub fn load(st: &Safetensors, cfg: &Inkling2Config, quant: Option<&Inkling2QuantConfig>) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let q_dim = t.num_attention_heads * t.head_dim;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let r_dim = t.num_attention_heads * t.d_rel;
        let sc = t.sconv_kernel_size;
        let inv_sqrt_h = (1.0 / (h as f64).sqrt()) as f32;

        let unembed_name = if st.has("model.llm.unembed.weight") { "model.llm.unembed.weight" } else { "lm_head.weight" };
        let embed = read_bf16(st, "model.llm.embed.weight", &[t.vocab_size, h])?;
        let embed_norm = read_bf16(st, "model.llm.embed_norm.weight", &[h])?;
        let norm = read_bf16(st, "model.llm.norm.weight", &[h])?;
        let unembed = read_bf16(st, unembed_name, &[t.vocab_size, h])?;

        let mut attn_queries_scaled = Vec::with_capacity(t.num_hidden_layers - 1);
        for l in 1..t.num_hidden_layers {
            let shape: &[usize] = if t.is_local_layer(l) { &[h] } else { &[3, h] };
            let raw = read_f32(st, &format!("model.llm.attn_res.attn_queries.{}", l - 1), shape)?;
            attn_queries_scaled.push(raw.into_iter().map(|v| v * inv_sqrt_h).collect());
        }
        let mut mlp_queries_scaled = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let raw = read_f32(st, &format!("model.llm.attn_res.mlp_queries.{l}"), &[h])?;
            mlp_queries_scaled.push(raw.into_iter().map(|v| v * inv_sqrt_h).collect());
        }
        let output_query_scaled = read_f32(st, "model.llm.attn_res.output_query", &[h])?
            .into_iter()
            .map(|v| v * inv_sqrt_h)
            .collect();

        let mut loop_queries_scaled = Vec::new();
        if let Some(lc) = &t.loop_config {
            let core = lc.core_end - lc.core_start;
            let q = read_f32(st, "model.llm.middle_cycle_cross_pass_queries", &[2 * core, h])?;
            let kvq = read_f32(st, "model.llm.middle_cycle_cross_pass_kv_queries", &[2 * core, h])?;
            for c in 0..core {
                let sl = |src: &[f32], row: usize| -> Vec<f32> { src[row * h..(row + 1) * h].iter().map(|&v| v * inv_sqrt_h).collect() };
                loop_queries_scaled.push([sl(&q, 2 * c), sl(&kvq, 2 * c), sl(&kvq, 2 * c + 1), sl(&q, 2 * c + 1)]);
            }
        }

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let is_local = t.is_local_layer(l);
            let (attn_norm, q_input_norm, k_input_norm, v_input_norm, k_sconv_static, k_sconv_proj, v_sconv_static, v_sconv_proj) =
                if is_local {
                    (
                        read_bf16(st, &format!("{p}.attn_norm.weight"), &[h])?,
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        read_bf16(st, &format!("{p}.attn.k_sconv.weight"), &[kv_dim, 1, sc])?,
                        Vec::new(),
                        read_bf16(st, &format!("{p}.attn.v_sconv.weight"), &[kv_dim, 1, sc])?,
                        Vec::new(),
                    )
                } else {
                    (
                        Vec::new(),
                        read_bf16(st, &format!("{p}.q_input_norm.weight"), &[h])?,
                        read_bf16(st, &format!("{p}.k_input_norm.weight"), &[h])?,
                        read_bf16(st, &format!("{p}.v_input_norm.weight"), &[h])?,
                        read_bf16(st, &format!("{p}.attn.k_sconv.static_w"), &[sc, kv_dim])?,
                        read_bf16(st, &format!("{p}.attn.k_sconv.weight_proj"), &[t.num_key_value_heads * sc, h])?,
                        read_bf16(st, &format!("{p}.attn.v_sconv.static_w"), &[sc, kv_dim])?,
                        read_bf16(st, &format!("{p}.attn.v_sconv.weight_proj"), &[t.num_key_value_heads * sc, h])?,
                    )
                };
            let rel_extent = if is_local { t.sliding_window_size } else { t.rel_extent };
            let controllers = if let Some(lc) = &t.loop_config {
                if t.is_core_layer(l) {
                    let lc_fn = |m: &str| -> Result<ControllerWeights> {
                        Ok(ControllerWeights {
                            down: read_bf16(st, &format!("{p}.controllers.{m}.down_weight"), &[lc.gate_rank, 2 * h])?,
                            gain: read_bf16(st, &format!("{p}.controllers.{m}.gain_weight"), &[h, lc.gate_rank])?,
                            forget: read_bf16(st, &format!("{p}.controllers.{m}.forget_weight"), &[h, lc.gate_rank])?,
                        })
                    };
                    Some([lc_fn("attn")?, lc_fn("k")?, lc_fn("v")?, lc_fn("mlp")?])
                } else {
                    None
                }
            } else {
                None
            };
            let e = t.n_routed_experts;
            let inter = t.intermediate_size;
            let prec = quant.map_or(ExpertPrecision::Nvfp4, |q| q.expert_precision(l));
            let experts = match prec {
                ExpertPrecision::Nvfp4 => ExpertWeights::Nvfp4 {
                    w13: st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::U8, &[e, 2 * inter, h / 2])?.to_vec(),
                    w13_scale: st.get(&format!("{p}.mlp.experts.w13_weight_scale"), Dtype::F8E4M3, &[e, 2 * inter, h / 16])?.to_vec(),
                    w13_amax: read_f32(st, &format!("{p}.mlp.experts.w13_weight_amax"), &[e])?,
                    w13_denom: read_f32(st, &format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"), &[1])?[0],
                    w2: st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::U8, &[e, h, inter / 2])?.to_vec(),
                    w2_scale: st.get(&format!("{p}.mlp.experts.w2_weight_scale"), Dtype::F8E4M3, &[e, h, inter / 16])?.to_vec(),
                    w2_amax: read_f32(st, &format!("{p}.mlp.experts.w2_weight_amax"), &[e])?,
                    w2_denom: read_f32(st, &format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"), &[1])?[0],
                },
                ExpertPrecision::Mxfp8 => ExpertWeights::Mxfp8 {
                    w13: st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::F8E4M3, &[e, 2 * inter, h])?.to_vec(),
                    w13_scale: st.get(&format!("{p}.mlp.experts.w13_weight_scale"), Dtype::U8, &[e, 2 * inter, h / 32])?.to_vec(),
                    w2: st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::F8E4M3, &[e, h, inter])?.to_vec(),
                    w2_scale: st.get(&format!("{p}.mlp.experts.w2_weight_scale"), Dtype::U8, &[e, h, inter / 32])?.to_vec(),
                },
                ExpertPrecision::Bf16 => anyhow::bail!("toy oracle expects quantized experts"),
            };

            layers.push(LayerWeights {
                is_local,
                attn_norm,
                q_input_norm,
                k_input_norm,
                v_input_norm,
                mlp_norm: read_bf16(st, &format!("{p}.mlp_norm.weight"), &[h])?,
                wq: read_bf16(st, &format!("{p}.attn.wq_du.weight"), &[q_dim, h])?,
                wk: read_bf16(st, &format!("{p}.attn.wk_dv.weight"), &[kv_dim, h])?,
                wv: read_bf16(st, &format!("{p}.attn.wv_dv.weight"), &[kv_dim, h])?,
                wr: read_bf16(st, &format!("{p}.attn.wr_du.weight"), &[r_dim, h])?,
                gate_attn: read_bf16(st, &format!("{p}.attn.gate_attn.weight"), &[q_dim, h])?,
                sink_proj: read_bf16(st, &format!("{p}.attn.attn_sink_proj.weight"), &[t.num_attention_heads, h])?,
                wo: read_bf16(st, &format!("{p}.attn.wo_ud.weight"), &[h, q_dim])?,
                q_clip_scale: read_bf16(st, &format!("{p}.attn.q_l2_clip.scale"), &[t.num_attention_heads, t.head_dim])?,
                rel_clip_scale: read_bf16(st, &format!("{p}.attn.rel_l2_clip.scale"), &[t.num_attention_heads, t.d_rel])?,
                rel_proj: read_bf16(st, &format!("{p}.attn.rel_logits_proj.proj"), &[t.d_rel, rel_extent])?,
                rel_extent,
                k_sconv_static,
                k_sconv_proj,
                v_sconv_static,
                v_sconv_proj,
                attn_sconv: read_bf16(st, &format!("{p}.attn_sconv.weight"), &[h, 1, sc])?,
                mlp_sconv: read_bf16(st, &format!("{p}.mlp_sconv.weight"), &[h, 1, sc])?,
                controllers,
                gate_w: read_bf16(st, &format!("{p}.mlp.gate.weight"), &[e, h])?,
                gate_b: if t.use_gate_bias { Some(read_f32(st, &format!("{p}.mlp.gate.bias"), &[e])?) } else { None },
                experts,
            });
        }

        Ok(Self {
            cfg: cfg.clone(),
            embed,
            embed_norm,
            norm,
            unembed,
            attn_queries_scaled,
            mlp_queries_scaled,
            output_query_scaled,
            loop_queries_scaled,
            layers,
        })
    }

    pub fn new_state(&self) -> CpuInkling2State {
        let t = &self.cfg.text;
        let hist = t.sconv_kernel_size - 1;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let h = t.hidden_size;
        let visits = (0..t.num_visits())
            .map(|_| VisitState {
                kv: VisitKvCache::default(),
                k_conv: vec![0.0; hist * kv_dim],
                v_conv: vec![0.0; hist * kv_dim],
                attn_conv: vec![0.0; hist * h],
                mlp_conv: vec![0.0; hist * h],
            })
            .collect();
        CpuInkling2State { visits, pos: 0 }
    }

    pub fn forward_tokens(&self, tokens: &[u32], state: &mut CpuInkling2State) -> Vec<f32> {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let n = tokens.len();
        let mut partial = Vec::with_capacity(n * h);
        for &tok in tokens {
            let idx = tok as usize;
            partial.extend_from_slice(&rms_norm_row(&self.embed[idx * h..(idx + 1) * h], Some(&self.embed_norm), t_cfg.rms_norm_eps, true));
        }

        let start_pos = state.pos;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        if let Some(lc) = &t_cfg.loop_config {
            for l in 0..lc.core_start {
                self.run_layer(l, l, n, start_pos, &mut blocks, &mut partial, None, state);
            }
            let prelude_partial = partial.clone();
            let prelude_blocks = blocks.clone();
            let mut prev_bank: Option<Vec<Vec<f32>>> = None;
            for pass_idx in 0..lc.num_passes {
                if pass_idx > 0 {
                    let mut bank: Vec<Vec<f32>> = blocks[prelude_blocks.len() + 1..].to_vec();
                    bank.push(partial.clone());
                    prev_bank = Some(bank);
                    blocks = prelude_blocks.clone();
                    partial = prelude_partial.clone();
                }
                for l in lc.core_start..lc.core_end {
                    let visit = t_cfg.visit_index(l, pass_idx);
                    self.run_layer(l, visit, n, start_pos, &mut blocks, &mut partial, prev_bank.as_deref(), state);
                }
            }
            for l in lc.core_end..t_cfg.num_hidden_layers {
                let visit = t_cfg.visit_index(l, 0);
                self.run_layer(l, visit, n, start_pos, &mut blocks, &mut partial, None, state);
            }
        } else {
            for l in 0..t_cfg.num_hidden_layers {
                self.run_layer(l, l, n, start_pos, &mut blocks, &mut partial, None, state);
            }
        }

        let mut sources: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        sources.push(&partial);
        let pre_final = block_attn_res(&sources, None, &self.output_query_scaled, 1, n, h, t_cfg.attn_res_normalize_values, t_cfg.rms_norm_eps).pop().unwrap();
        let last_norm = rms_norm_row(&pre_final[(n - 1) * h..n * h], Some(&self.norm), t_cfg.rms_norm_eps, true);
        let raw_logits = linear_rows(&last_norm, &self.unembed, 1, t_cfg.vocab_size, h, false);
        let cap = t_cfg.final_logit_softcapping;
        let mut logits = vec![f32::NEG_INFINITY; t_cfg.unpadded_vocab_size];
        for v in 0..t_cfg.unpadded_vocab_size {
            let val = raw_logits[v];
            logits[v] = if cap > 0.0 { cap * ((val / cap) as f64).tanh() as f32 } else { val };
        }
        state.pos += n;
        logits
    }

    fn norm_rows(&self, x: &[f32], w: &[f32], tokens: usize) -> Vec<f32> {
        let h = self.cfg.text.hidden_size;
        let mut out = vec![0.0_f32; tokens * h];
        for t in 0..tokens {
            out[t * h..(t + 1) * h].copy_from_slice(&rms_norm_row(&x[t * h..(t + 1) * h], Some(w), self.cfg.text.rms_norm_eps, true));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        layer_id: usize,
        visit: usize,
        tokens: usize,
        start_pos: usize,
        blocks: &mut Vec<Vec<f32>>,
        partial: &mut Vec<f32>,
        message_bank: Option<&[Vec<f32>]>,
        state: &mut CpuInkling2State,
    ) {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let q_dim = t_cfg.num_attention_heads * t_cfg.head_dim;
        let kv_dim = t_cfg.num_key_value_heads * t_cfg.head_dim;
        let r_dim = t_cfg.num_attention_heads * t_cfg.d_rel;
        let lw = &self.layers[layer_id];

        let mut attn_streams: Vec<Vec<f32>> = if blocks.is_empty() {
            vec![partial.clone(); if lw.is_local { 1 } else { 3 }]
        } else {
            let mut srcs: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
            srcs.push(partial.as_slice());
            block_attn_res(&srcs, None, &self.attn_queries_scaled[layer_id - 1], if lw.is_local { 1 } else { 3 }, tokens, h, t_cfg.attn_res_normalize_values, t_cfg.rms_norm_eps)
        };

        let (q_src, k_src, v_src) = if let (Some(bank), Some(ctrls), Some(lc)) = (message_bank, &lw.controllers, &t_cfg.loop_config) {
            let c_idx = layer_id - lc.core_start;
            let bank_refs: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();
            let q3 = [
                self.loop_queries_scaled[c_idx][0].as_slice(),
                self.loop_queries_scaled[c_idx][1].as_slice(),
                self.loop_queries_scaled[c_idx][2].as_slice(),
            ]
            .concat();
            let msgs = block_attn_res(&bank_refs, None, &q3, 3, tokens, h, true, t_cfg.rms_norm_eps);
            if lw.is_local {
                let base = &attn_streams[0];
                let mq = message_controller_mix(base, &msgs[0], &ctrls[0].down, &ctrls[0].gain, &ctrls[0].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
                let mk = message_controller_mix(base, &msgs[1], &ctrls[1].down, &ctrls[1].gain, &ctrls[1].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
                let mv = message_controller_mix(base, &msgs[2], &ctrls[2].down, &ctrls[2].gain, &ctrls[2].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
                (self.norm_rows(&mq, &lw.attn_norm, tokens), self.norm_rows(&mk, &lw.attn_norm, tokens), self.norm_rows(&mv, &lw.attn_norm, tokens))
            } else {
                let mq = message_controller_mix(&attn_streams[0], &msgs[0], &ctrls[0].down, &ctrls[0].gain, &ctrls[0].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
                let mk = message_controller_mix(&attn_streams[1], &msgs[1], &ctrls[1].down, &ctrls[1].gain, &ctrls[1].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
                let mv = message_controller_mix(&attn_streams[2], &msgs[2], &ctrls[2].down, &ctrls[2].gain, &ctrls[2].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
                (self.norm_rows(&mq, &lw.q_input_norm, tokens), self.norm_rows(&mk, &lw.k_input_norm, tokens), self.norm_rows(&mv, &lw.v_input_norm, tokens))
            }
        } else if lw.is_local {
            let n = self.norm_rows(&attn_streams.pop().unwrap(), &lw.attn_norm, tokens);
            (n.clone(), n.clone(), n)
        } else {
            let v_s = attn_streams.pop().unwrap();
            let k_s = attn_streams.pop().unwrap();
            let q_s = attn_streams.pop().unwrap();
            (self.norm_rows(&q_s, &lw.q_input_norm, tokens), self.norm_rows(&k_s, &lw.k_input_norm, tokens), self.norm_rows(&v_s, &lw.v_input_norm, tokens))
        };

        let q_raw = linear_rows(&q_src, &lw.wq, tokens, q_dim, h, true);
        let k_raw = linear_rows(&k_src, &lw.wk, tokens, kv_dim, h, true);
        let v_raw = linear_rows(&v_src, &lw.wv, tokens, kv_dim, h, true);
        let r_raw = linear_rows(&q_src, &lw.wr, tokens, r_dim, h, true);
        let gate_raw = linear_rows(&q_src, &lw.gate_attn, tokens, q_dim, h, true);
        let sink_raw = linear_rows(&q_src, &lw.sink_proj, tokens, t_cfg.num_attention_heads, h, true);

        let vs = &mut state.visits[visit];
        let (k_conv, v_conv) = if lw.is_local {
            (
                short_conv_static(&k_raw, &lw.k_sconv_static, &mut vs.k_conv, tokens, kv_dim, t_cfg.sconv_kernel_size),
                short_conv_static(&v_raw, &lw.v_sconv_static, &mut vs.v_conv, tokens, kv_dim, t_cfg.sconv_kernel_size),
            )
        } else {
            let k_dyn = linear_rows(&k_src, &lw.k_sconv_proj, tokens, t_cfg.num_key_value_heads * t_cfg.sconv_kernel_size, h, true);
            let v_dyn = linear_rows(&v_src, &lw.v_sconv_proj, tokens, t_cfg.num_key_value_heads * t_cfg.sconv_kernel_size, h, true);
            (
                short_conv_dynamic(&k_raw, &lw.k_sconv_static, &k_dyn, &mut vs.k_conv, tokens, kv_dim, t_cfg.num_key_value_heads, t_cfg.sconv_kernel_size),
                short_conv_dynamic(&v_raw, &lw.v_sconv_static, &v_dyn, &mut vs.v_conv, tokens, kv_dim, t_cfg.num_key_value_heads, t_cfg.sconv_kernel_size),
            )
        };

        let attn_ctx = gqa_rel_sink_forward(
            &q_raw, &k_conv, &v_conv, &r_raw, &gate_raw, &sink_raw,
            &lw.q_clip_scale, &lw.rel_clip_scale, &lw.rel_proj,
            &mut vs.kv, start_pos, tokens,
            t_cfg.num_attention_heads, t_cfg.num_key_value_heads, t_cfg.head_dim, t_cfg.d_rel, lw.rel_extent,
            t_cfg.qk_l2_clip_threshold, t_cfg.rel_l2_clip_threshold, t_cfg.rms_norm_eps,
            lw.is_local, t_cfg.sliding_window_size, t_cfg.log_scaling_n_floor, t_cfg.log_scaling_alpha,
        );
        let attn_proj = linear_rows(&attn_ctx, &lw.wo, tokens, h, q_dim, true);
        let attn_out = short_conv_static(&attn_proj, &lw.attn_sconv, &mut vs.attn_conv, tokens, h, t_cfg.sconv_kernel_size);

        let is_boundary = layer_id.is_multiple_of(t_cfg.n_layers_per_attn_res_block);
        let mut mlp_in = if is_boundary {
            let mut srcs: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
            srcs.push(partial.as_slice());
            srcs.push(attn_out.as_slice());
            block_attn_res(&srcs, None, &self.mlp_queries_scaled[layer_id], 1, tokens, h, t_cfg.attn_res_normalize_values, t_cfg.rms_norm_eps).pop().unwrap()
        } else {
            let mut srcs: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
            srcs.push(partial.as_slice());
            block_attn_res(&srcs, Some(&attn_out), &self.mlp_queries_scaled[layer_id], 1, tokens, h, t_cfg.attn_res_normalize_values, t_cfg.rms_norm_eps).pop().unwrap()
        };

        if let (Some(bank), Some(ctrls), Some(lc)) = (message_bank, &lw.controllers, &t_cfg.loop_config) {
            let c_idx = layer_id - lc.core_start;
            let bank_refs: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();
            let msg = block_attn_res(&bank_refs, None, &self.loop_queries_scaled[c_idx][3], 1, tokens, h, true, t_cfg.rms_norm_eps).pop().unwrap();
            mlp_in = message_controller_mix(&mlp_in, &msg, &ctrls[3].down, &ctrls[3].gain, &ctrls[3].forget, tokens, h, lc.gate_rank, t_cfg.rms_norm_eps);
        }
        let mlp_normed = self.norm_rows(&mlp_in, &lw.mlp_norm, tokens);

        let moe_out = self.run_moe(lw, &mlp_normed, tokens);
        let mlp_out = short_conv_static(&moe_out, &lw.mlp_sconv, &mut state.visits[visit].mlp_conv, tokens, h, t_cfg.sconv_kernel_size);

        if is_boundary {
            blocks.push(partial.clone());
            for i in 0..(tokens * h) {
                partial[i] = bf(attn_out[i] + mlp_out[i]);
            }
        } else {
            for i in 0..(tokens * h) {
                partial[i] = bf(bf(partial[i] + attn_out[i]) + mlp_out[i]);
            }
        }
    }

    fn run_moe(&self, lw: &LayerWeights, x: &[f32], tokens: usize) -> Vec<f32> {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let inter = t_cfg.intermediate_size;
        let top_k = t_cfg.num_experts_per_tok;
        let gate_logits = linear_rows(x, &lw.gate_w, tokens, t_cfg.n_routed_experts, h, false);
        let mut out = vec![0.0_f32; tokens * h];
        for tok in 0..tokens {
            let x_row = &x[tok * h..(tok + 1) * h];
            let g_row = &gate_logits[tok * t_cfg.n_routed_experts..(tok + 1) * t_cfg.n_routed_experts];
            let (ids, weights) = route_topk(g_row, lw.gate_b.as_deref(), top_k, t_cfg.route_scale);
            let mut tok_sum = vec![0.0_f32; h];
            match &lw.experts {
                ExpertWeights::Nvfp4 { w13, w13_scale, w13_amax, w13_denom, w2, w2_scale, w2_amax, w2_denom } => {
                    let (xp, xs, x_amax) = nvfp4_quantize_row_fouroversix(x_row);
                    let rcp13 = 1.0_f32 / (1536.0_f32 * *w13_denom);
                    let rcp2 = 1.0_f32 / (1536.0_f32 * *w2_denom);
                    for (&eid, &gamma) in ids.iter().zip(&weights) {
                        let outer13 = x_amax * w13_amax[eid] * rcp13;
                        let mut act = vec![0.0_f32; inter];
                        for i in 0..inter {
                            let gr = (eid * 2 * inter) + 2 * i;
                            let ur = gr + 1;
                            let g = bf(nvfp4_dot_row(&xp, &xs, &w13[gr * (h / 2)..(gr + 1) * (h / 2)], &w13_scale[gr * (h / 16)..(gr + 1) * (h / 16)], h) * outer13);
                            let u = bf(nvfp4_dot_row(&xp, &xs, &w13[ur * (h / 2)..(ur + 1) * (h / 2)], &w13_scale[ur * (h / 16)..(ur + 1) * (h / 16)], h) * outer13);
                            act[i] = bf(capped_swiglu(g, u, gamma, t_cfg.mlp_gate_softcap, t_cfg.mlp_up_softcap));
                        }
                        let (ap, asc, a_amax) = nvfp4_quantize_row_fouroversix(&act);
                        let outer2 = a_amax * w2_amax[eid] * rcp2;
                        for c in 0..h {
                            let r2 = eid * h + c;
                            tok_sum[c] += nvfp4_dot_row(&ap, &asc, &w2[r2 * (inter / 2)..(r2 + 1) * (inter / 2)], &w2_scale[r2 * (inter / 16)..(r2 + 1) * (inter / 16)], inter) * outer2;
                        }
                    }
                }
                ExpertWeights::Mxfp8 { w13, w13_scale, w2, w2_scale } => {
                    let (xq, xs) = mxfp8_quantize_row(x_row);
                    for (&eid, &gamma) in ids.iter().zip(&weights) {
                        let mut act = vec![0.0_f32; inter];
                        for i in 0..inter {
                            let gr = (eid * 2 * inter) + 2 * i;
                            let ur = gr + 1;
                            let g = mxfp8_dot_row(&xq, &xs, &w13[gr * h..(gr + 1) * h], &w13_scale[gr * (h / 32)..(gr + 1) * (h / 32)], h);
                            let u = mxfp8_dot_row(&xq, &xs, &w13[ur * h..(ur + 1) * h], &w13_scale[ur * (h / 32)..(ur + 1) * (h / 32)], h);
                            act[i] = bf(capped_swiglu(g, u, gamma, t_cfg.mlp_gate_softcap, t_cfg.mlp_up_softcap));
                        }
                        let (aq, asc) = mxfp8_quantize_row(&act);
                        for c in 0..h {
                            let r2 = eid * h + c;
                            tok_sum[c] += mxfp8_dot_row(&aq, &asc, &w2[r2 * inter..(r2 + 1) * inter], &w2_scale[r2 * (inter / 32)..(r2 + 1) * (inter / 32)], inter);
                        }
                    }
                }
            }
            for c in 0..h {
                out[tok * h + c] = bf(tok_sum[c]);
            }
        }
        out
    }

    #[allow(dead_code)]
    pub fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }
}
