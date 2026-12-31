//! Muse Glimmer 50L-style ViT on Vulkan (`VisionEncoder` + `vit_ops.comp` windowed WMMA attention)
//! against a pure-Rust FP32 oracle of `muse_glimmer.py`'s vision forward pass, on a synthetic
//! `muse-glimmer-1.5` `mmproj` GGUF with a non-square position table and partial border windows.

use model::vision::{EncodedImage, VisionArch, VisionConfig, VisionEncoder};
use std::path::Path;

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn rand_vec(seed: u64, n: usize, scale: f32, offset: f32) -> Vec<f32> {
    let mut st = seed;
    (0..n)
        .map(|_| {
            let u = ((lcg(&mut st) >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            half::f16::from_f32(u * scale + offset).to_f32()
        })
        .collect()
}

fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-a * a).exp())
}

fn layernorm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().enumerate().map(|(i, &v)| (v - mean) * inv * w[i] + b[i]).collect()
}

/// `x[n_tok, k] @ w[m_out, k]^T + bias`
fn matmul_nt(x: &[f32], n_tok: usize, k: usize, w: &[f32], m_out: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * m_out];
    for t in 0..n_tok {
        let xr = &x[t * k..(t + 1) * k];
        let yr = &mut out[t * m_out..(t + 1) * m_out];
        for m in 0..m_out {
            let wr = &w[m * k..(m + 1) * k];
            let mut acc = bias.map_or(0.0, |b| b[m]);
            for j in 0..k {
                acc += xr[j] * wr[j];
            }
            yr[m] = acc;
        }
    }
    out
}

/// GGUF stores MuseGlimmer Q/K rows in interleaved RoPE order `(2k, 2k+1)`; the oracle keeps NeoX half-split.
fn permute_neox_to_interleaved_rows(src: &[f32], n_head: usize, d_head: usize, cols: usize) -> Vec<f32> {
    let half = d_head / 2;
    let mut dst = vec![0.0f32; n_head * d_head * cols];
    for h in 0..n_head {
        for k in 0..half {
            let (s0, s1) = ((h * d_head + k) * cols, (h * d_head + k + half) * cols);
            let (d0, d1) = ((h * d_head + 2 * k) * cols, (h * d_head + 2 * k + 1) * cols);
            dst[d0..d0 + cols].copy_from_slice(&src[s0..s0 + cols]);
            dst[d1..d1 + cols].copy_from_slice(&src[s1..s1 + cols]);
        }
    }
    dst
}

struct Layer {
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
}

struct Model {
    d: usize,
    n_head: usize,
    n_ff: usize,
    patch_size: usize,
    merge: usize,
    pos_h: usize,
    pos_w: usize,
    adapter_dim: usize,
    proj_dim: usize,
    eps: f32,
    rms_eps: f32,
    rope_theta: f32,
    patch_w: Vec<f32>,
    pos_table: Vec<f32>,
    ln_pre_w: Vec<f32>,
    ln_pre_b: Vec<f32>,
    layers: Vec<Layer>,
    is_full: Vec<bool>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    fc_a1: Vec<f32>,
    fc_a2: Vec<f32>,
    proj: Vec<f32>,
}

/// FP32 reference of the Glimmer ViT forward pass on a normalized `[gh * ps, gw * ps, 3]` image.
fn oracle(m: &Model, rgb_norm: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let (d, ps, n_head) = (m.d, m.patch_size, m.n_head);
    let d_head = d / n_head;
    let img_w = gw * ps;
    let p_area = ps * ps;
    let k_patch = 3 * p_area;
    let n = gh * gw;
    let mut patches = vec![0.0f32; n * k_patch];
    for gy in 0..gh {
        for gx in 0..gw {
            for ch in 0..3 {
                for py in 0..ps {
                    for px in 0..ps {
                        let src = ((gy * ps + py) * img_w + gx * ps + px) * 3 + ch;
                        patches[(gy * gw + gx) * k_patch + (ch * ps + py) * ps + px] = rgb_norm[src];
                    }
                }
            }
        }
    }
    let mut x = matmul_nt(&patches, n, k_patch, &m.patch_w, d, None);
    // Zero-masked border bilinear position table.
    for p in 0..n {
        let (ri, ci) = (p / gw, p % gw);
        let hy = (ri as f32 + 0.5) * (m.pos_h as f32 / gh as f32) - 0.5;
        let wx = (ci as f32 + 0.5) * (m.pos_w as f32 / gw as f32) - 0.5;
        let (yf, xf) = (hy.floor() as isize, wx.floor() as isize);
        let (dy, dx) = (hy - yf as f32, wx - xf as f32);
        let ok = |v: isize, lim: usize| v >= 0 && (v as usize) < lim;
        let cl = |v: isize, lim: usize| v.clamp(0, lim as isize - 1) as usize;
        let ws = [
            if ok(yf, m.pos_h) && ok(xf, m.pos_w) { (1.0 - dy) * (1.0 - dx) } else { 0.0 },
            if ok(yf, m.pos_h) && ok(xf + 1, m.pos_w) { (1.0 - dy) * dx } else { 0.0 },
            if ok(yf + 1, m.pos_h) && ok(xf, m.pos_w) { dy * (1.0 - dx) } else { 0.0 },
            if ok(yf + 1, m.pos_h) && ok(xf + 1, m.pos_w) { dy * dx } else { 0.0 },
        ];
        let rows = [
            cl(yf, m.pos_h) * m.pos_w + cl(xf, m.pos_w),
            cl(yf, m.pos_h) * m.pos_w + cl(xf + 1, m.pos_w),
            cl(yf + 1, m.pos_h) * m.pos_w + cl(xf, m.pos_w),
            cl(yf + 1, m.pos_h) * m.pos_w + cl(xf + 1, m.pos_w),
        ];
        for c in 0..d {
            x[p * d + c] += (0..4).map(|s| ws[s] * m.pos_table[rows[s] * d + c]).sum::<f32>();
        }
    }
    for p in 0..n {
        let normed = layernorm_row(&x[p * d..(p + 1) * d], &m.ln_pre_w, &m.ln_pre_b, m.eps);
        x[p * d..(p + 1) * d].copy_from_slice(&normed);
    }
    // Window-tile permutation + `[seg_start, seg_end)`.
    let mut perm = Vec::new();
    let mut seg = vec![(0usize, 0usize); n];
    for wr in (0..gh).step_by(m.pos_h) {
        for wc in (0..gw).step_by(m.pos_w) {
            let start = perm.len();
            for r in wr..(wr + m.pos_h).min(gh) {
                for c in wc..(wc + m.pos_w).min(gw) {
                    perm.push(r * gw + c);
                }
            }
            for s in &mut seg[start..perm.len()] {
                *s = (start, perm.len());
            }
        }
    }
    let mut h = vec![0.0f32; n * d];
    for (p, &orig) in perm.iter().enumerate() {
        h[p * d..(p + 1) * d].copy_from_slice(&x[orig * d..(orig + 1) * d]);
    }
    let (half_d, qtr_d) = (d_head / 2, d_head / 4);
    let inv_freq: Vec<f32> = (0..qtr_d).map(|j| 1.0 / m.rope_theta.powf((2 * j) as f32 / half_d as f32)).collect();
    let scale = 1.0 / (d_head as f32).sqrt();
    for (il, lyr) in m.layers.iter().enumerate() {
        let mut xn = vec![0.0f32; n * d];
        for p in 0..n {
            xn[p * d..(p + 1) * d].copy_from_slice(&layernorm_row(&h[p * d..(p + 1) * d], &lyr.ln1_w, &lyr.ln1_b, m.eps));
        }
        let mut q = matmul_nt(&xn, n, d, &lyr.wq, d, Some(&lyr.bq));
        let mut k = matmul_nt(&xn, n, d, &lyr.wk, d, Some(&lyr.bk));
        let v = matmul_nt(&xn, n, d, &lyr.wv, d, Some(&lyr.bv));
        for p in 0..n {
            let orig = perm[p];
            let (h_1, w_1) = ((orig / gw + 1) as f32, (orig % gw + 1) as f32);
            for hd in 0..n_head {
                let base = p * d + hd * d_head;
                for dd in 0..half_d {
                    let ang = if dd < qtr_d { w_1 * inv_freq[dd] } else { h_1 * inv_freq[dd - qtr_d] };
                    let (s, c) = ang.sin_cos();
                    for vec_ in [&mut q, &mut k] {
                        let (a, b) = (vec_[base + dd], vec_[base + dd + half_d]);
                        vec_[base + dd] = a * c - b * s;
                        vec_[base + dd + half_d] = b * c + a * s;
                    }
                }
            }
        }
        let mut attn_out = vec![0.0f32; n * d];
        for hd in 0..n_head {
            for qi in 0..n {
                let (ks, ke) = if m.is_full[il] { (0, n) } else { seg[qi] };
                let qh = &q[qi * d + hd * d_head..qi * d + (hd + 1) * d_head];
                let mut scores = Vec::with_capacity(ke - ks);
                let mut max_s = f32::NEG_INFINITY;
                for ki in ks..ke {
                    let kh = &k[ki * d + hd * d_head..ki * d + (hd + 1) * d_head];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    max_s = max_s.max(dot);
                    scores.push(dot);
                }
                let mut sum_e = 0.0;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let oh = &mut attn_out[qi * d + hd * d_head..qi * d + (hd + 1) * d_head];
                for (idx, ki) in (ks..ke).enumerate() {
                    let vh = &v[ki * d + hd * d_head..ki * d + (hd + 1) * d_head];
                    for dd in 0..d_head {
                        oh[dd] += scores[idx] / sum_e * vh[dd];
                    }
                }
            }
        }
        let proj = matmul_nt(&attn_out, n, d, &lyr.wo, d, Some(&lyr.bo));
        for i in 0..h.len() {
            h[i] += proj[i];
        }
        for p in 0..n {
            xn[p * d..(p + 1) * d].copy_from_slice(&layernorm_row(&h[p * d..(p + 1) * d], &lyr.ln2_w, &lyr.ln2_b, m.eps));
        }
        let mut up = matmul_nt(&xn, n, d, &lyr.fc1_w, m.n_ff, Some(&lyr.fc1_b));
        for v_ in &mut up {
            *v_ = 0.5 * *v_ * (1.0 + erf_f32(*v_ * std::f32::consts::FRAC_1_SQRT_2));
        }
        let dn = matmul_nt(&up, n, m.n_ff, &lyr.fc2_w, d, Some(&lyr.fc2_b));
        for i in 0..h.len() {
            h[i] += dn[i];
        }
    }
    let mut raster = vec![0.0f32; n * d];
    let mut inv_perm = vec![0usize; n];
    for (p, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = p;
    }
    for orig in 0..n {
        raster[orig * d..(orig + 1) * d]
            .copy_from_slice(&layernorm_row(&h[inv_perm[orig] * d..(inv_perm[orig] + 1) * d], &m.ln_post_w, &m.ln_post_b, m.eps));
    }
    let (out_h, out_w) = (gh / m.merge, gw / m.merge);
    let (n_out, m_dim) = (out_h * out_w, d * m.merge * m.merge);
    let mut shuf = vec![0.0f32; n_out * m_dim];
    for ty in 0..out_h {
        for tx in 0..out_w {
            let y = ty * out_w + tx;
            for c in 0..d {
                for (s, (dy, dx)) in [(0, 0), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
                    shuf[y * m_dim + c * 4 + s] = raster[((2 * ty + dy) * gw + 2 * tx + dx) * d + c];
                }
            }
        }
    }
    let mut a1 = matmul_nt(&shuf, n_out, m_dim, &m.fc_a1, m.adapter_dim, None);
    for v_ in &mut a1 {
        *v_ = 0.5 * *v_ * (1.0 + erf_f32(*v_ * std::f32::consts::FRAC_1_SQRT_2));
    }
    let mut a2 = matmul_nt(&a1, n_out, m.adapter_dim, &m.fc_a2, m.adapter_dim, None);
    for v_ in &mut a2 {
        *v_ = 0.5 * *v_ * (1.0 + erf_f32(*v_ * std::f32::consts::FRAC_1_SQRT_2));
    }
    let mut proj = matmul_nt(&a2, n_out, m.adapter_dim, &m.proj, m.proj_dim, None);
    for row in proj.chunks_mut(m.proj_dim) {
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / m.proj_dim as f32;
        let inv = 1.0 / (mean_sq + m.rms_eps).sqrt();
        for v_ in row {
            *v_ *= inv;
        }
    }
    proj
}

// Minimal GGUF v3 writer (F32 tensors).
struct GgufBuilder {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
}

impl GgufBuilder {
    fn str_raw(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn new() -> Self {
        Self { kv: Vec::new(), n_kv: 0, tensors: Vec::new() }
    }
    fn add_str(&mut self, k: &str, v: &str) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        Self::str_raw(&mut self.kv, v);
        self.n_kv += 1;
    }
    fn add_u32(&mut self, k: &str, v: u32) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&4u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }
    fn add_f32(&mut self, k: &str, v: f32) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&6u32.to_le_bytes());
        self.kv.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
    }
    fn add_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::str_raw(&mut self.kv, k);
        self.kv.extend_from_slice(&9u32.to_le_bytes());
        self.kv.extend_from_slice(&7u32.to_le_bytes());
        self.kv.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        self.kv.extend(vals.iter().map(|&b| u8::from(b)));
        self.n_kv += 1;
    }
    /// GGUF dims are `[k, rows]` (fastest axis first), data row-major `[rows, k]`.
    fn add_f32_tensor(&mut self, name: &str, dims: &[u64], data: &[f32]) {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensors.push((name.to_string(), dims.to_vec(), bytes));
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
        for (_, _, bytes) in &self.tensors {
            cur = (cur + 31) & !31;
            offsets.push(cur as u64);
            cur += bytes.len();
        }
        for ((name, dims, _), &off) in self.tensors.iter().zip(&offsets) {
            Self::str_raw(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while !hdr.len().is_multiple_of(32) {
            hdr.push(0);
        }
        let base = hdr.len();
        let mut out = hdr;
        out.resize(base + cur, 0);
        for ((_, _, bytes), &off) in self.tensors.iter().zip(&offsets) {
            let s = base + off as usize;
            out[s..s + bytes.len()].copy_from_slice(bytes);
        }
        std::fs::write(path, out).expect("write synthetic mmproj gguf");
    }
}

fn build_model() -> (Model, GgufBuilder) {
    build_model_with(&Dims { d: 192, n_head: 2, n_ff: 128, ps: 2, merge: 2, n_layer: 5, pos_h: 3, pos_w: 4, adapter_dim: 64, proj_dim: 32, is_full_from: 3 })
}

struct Dims {
    d: usize,
    n_head: usize,
    n_ff: usize,
    ps: usize,
    merge: usize,
    n_layer: usize,
    pos_h: usize,
    pos_w: usize,
    adapter_dim: usize,
    proj_dim: usize,
    is_full_from: usize,
}

fn build_model_with(dm: &Dims) -> (Model, GgufBuilder) {
    let Dims { d, n_head, n_ff, ps: patch, merge, n_layer, pos_h, pos_w, adapter_dim, proj_dim, is_full_from } = *dm;
    let ps = patch;
    let d_head = d / n_head;
    let m_dim = d * merge * merge;
    let is_full: Vec<bool> = (0..n_layer).map(|l| l >= is_full_from).collect();
    let mut gb = GgufBuilder::new();
    gb.add_str("clip.projector_type", "muse-glimmer-1.5");
    gb.add_u32("clip.vision.block_count", n_layer as u32);
    gb.add_u32("clip.vision.embedding_length", d as u32);
    gb.add_u32("clip.vision.attention.head_count", n_head as u32);
    gb.add_u32("clip.vision.feed_forward_length", n_ff as u32);
    gb.add_u32("clip.vision.projection_dim", proj_dim as u32);
    gb.add_u32("clip.vision.patch_size", ps as u32);
    gb.add_u32("clip.vision.spatial_merge_size", merge as u32);
    gb.add_u32("clip.vision.pos_emb_height", pos_h as u32);
    gb.add_u32("clip.vision.pos_emb_width", pos_w as u32);
    gb.add_f32("clip.vision.rope.freq_base", 10000.0);
    gb.add_f32("clip.vision.text_rms_norm_epsilon", 1e-6);
    gb.add_bool_arr("clip.vision.is_full_layer", &is_full);

    let patch_w = rand_vec(1, d * 3 * ps * ps, 0.5, 0.0);
    gb.add_f32_tensor("v.patch_embd.weight", &[ps as u64, ps as u64, 3, d as u64], &patch_w);
    let pos_table = rand_vec(2, pos_h * pos_w * d, 0.25, 0.0);
    gb.add_f32_tensor("v.position_embd.weight", &[d as u64, (pos_h * pos_w) as u64], &pos_table);
    let (ln_pre_w, ln_pre_b) = (rand_vec(3, d, 0.15, 1.0), rand_vec(4, d, 0.05, 0.0));
    let (ln_post_w, ln_post_b) = (rand_vec(5, d, 0.15, 1.0), rand_vec(6, d, 0.05, 0.0));
    for (n, v) in [("v.pre_ln.weight", &ln_pre_w), ("v.pre_ln.bias", &ln_pre_b), ("v.post_ln.weight", &ln_post_w), ("v.post_ln.bias", &ln_post_b)] {
        gb.add_f32_tensor(n, &[d as u64], v);
    }
    let mut layers = Vec::new();
    for l in 0..n_layer {
        let base = 100 + (l as u64) * 20;
        let lyr = Layer {
            ln1_w: rand_vec(base, d, 0.15, 1.0),
            ln1_b: rand_vec(base + 1, d, 0.04, 0.0),
            wq: rand_vec(base + 2, d * d, 0.08, 0.0),
            bq: rand_vec(base + 3, d, 0.04, 0.0),
            wk: rand_vec(base + 4, d * d, 0.08, 0.0),
            bk: rand_vec(base + 5, d, 0.04, 0.0),
            wv: rand_vec(base + 6, d * d, 0.08, 0.0),
            bv: rand_vec(base + 7, d, 0.04, 0.0),
            wo: rand_vec(base + 8, d * d, 0.08, 0.0),
            bo: rand_vec(base + 9, d, 0.04, 0.0),
            ln2_w: rand_vec(base + 10, d, 0.15, 1.0),
            ln2_b: rand_vec(base + 11, d, 0.04, 0.0),
            fc1_w: rand_vec(base + 12, n_ff * d, 0.08, 0.0),
            fc1_b: rand_vec(base + 13, n_ff, 0.04, 0.0),
            fc2_w: rand_vec(base + 14, d * n_ff, 0.08, 0.0),
            fc2_b: rand_vec(base + 15, d, 0.04, 0.0),
        };
        let p = |s: &str| format!("v.blk.{l}.{s}");
        for (n, dims, v) in [
            (p("ln1.weight"), vec![d as u64], &lyr.ln1_w),
            (p("ln1.bias"), vec![d as u64], &lyr.ln1_b),
            (p("ln2.weight"), vec![d as u64], &lyr.ln2_w),
            (p("ln2.bias"), vec![d as u64], &lyr.ln2_b),
            (p("attn_v.bias"), vec![d as u64], &lyr.bv),
            (p("attn_out.bias"), vec![d as u64], &lyr.bo),
            (p("attn_out.weight"), vec![d as u64, d as u64], &lyr.wo),
            (p("attn_v.weight"), vec![d as u64, d as u64], &lyr.wv),
            (p("ffn_up.weight"), vec![d as u64, n_ff as u64], &lyr.fc1_w),
            (p("ffn_up.bias"), vec![n_ff as u64], &lyr.fc1_b),
            (p("ffn_down.weight"), vec![n_ff as u64, d as u64], &lyr.fc2_w),
            (p("ffn_down.bias"), vec![d as u64], &lyr.fc2_b),
        ] {
            gb.add_f32_tensor(&n, &dims, v);
        }
        // Q/K weights and biases leave in the GGUF's interleaved row order (the loader un-permutes them).
        for (name, src, cols) in [("attn_q.weight", &lyr.wq, d), ("attn_q.bias", &lyr.bq, 1), ("attn_k.weight", &lyr.wk, d), ("attn_k.bias", &lyr.bk, 1)] {
            let dims: Vec<u64> = if cols == d { vec![d as u64, d as u64] } else { vec![d as u64] };
            gb.add_f32_tensor(&p(name), &dims, &permute_neox_to_interleaved_rows(src, n_head, d_head, cols));
        }
        layers.push(lyr);
    }
    let (fc_a1, fc_a2, proj) = (
        rand_vec(900, adapter_dim * m_dim, 0.05, 0.0),
        rand_vec(901, adapter_dim * adapter_dim, 0.06, 0.0),
        rand_vec(902, proj_dim * adapter_dim, 0.06, 0.0),
    );
    gb.add_f32_tensor("mm.0.weight", &[m_dim as u64, adapter_dim as u64], &fc_a1);
    gb.add_f32_tensor("mm.2.weight", &[adapter_dim as u64, adapter_dim as u64], &fc_a2);
    gb.add_f32_tensor("mm.4.weight", &[adapter_dim as u64, proj_dim as u64], &proj);
    let model = Model {
        d, n_head, n_ff, patch_size: ps, merge, pos_h, pos_w, adapter_dim, proj_dim,
        eps: 1e-5, rms_eps: 1e-6, rope_theta: 10000.0,
        patch_w, pos_table, ln_pre_w, ln_pre_b, layers, is_full, ln_post_w, ln_post_b, fc_a1, fc_a2, proj,
    };
    (model, gb)
}

fn make_test_png(height: u32, width: u32, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let img = image::ImageBuffer::from_fn(width, height, |x, y| {
        let noise = ((lcg(&mut st) >> 56) as u8) / 4;
        let r = (((x * 19 + y * 7) & 0xBF) as u8).saturating_add(noise);
        let g = (((x * 11 + y * 23 + 40) & 0xBF) as u8).saturating_add(noise / 2);
        let b = (((x * 5 + y * 29 + 90) & 0xBF) as u8).saturating_add(noise / 3);
        image::Rgb([r, g, b])
    });
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img).write_to(&mut png, image::ImageFormat::Png).expect("encode test png");
    png.into_inner()
}

fn check_parity(dm: &Dims, force_int8: bool) {
    let Ok(gpu) = vk::Gpu::new() else { return };
    if !gpu.coopmat.supported && !cfg!(target_os = "macos") {
        eprintln!("skipping: MuseGlimmer vision on Vulkan needs cooperative matrices (RDNA WMMA or Intel XMX)");
        return;
    }
    if force_int8 && !kernels::vision::use_vit_wmma(&gpu) {
        eprintln!("skipping: W8A8 int8 ViT GEMMs need RDNA WMMA");
        return;
    }
    if force_int8 {
        model::vision::set_int8_min_tokens_override(1);
    }
    let (m, gb) = build_model_with(dm);
    // Distinct per test case: `check_parity` runs multi-window / W8A8 variants in parallel.
    static CASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let case = CASE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "lunatic-glimmer-vision-vk-{}-{case}-{}-{}x{}-{}",
        std::process::id(), dm.d, dm.pos_h, dm.pos_w, force_int8
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mmproj-glimmer-test.gguf");
    gb.write(&path);
    let g = gguf::Gguf::open(&path).unwrap();
    let cfg = VisionConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.arch, VisionArch::MuseGlimmer);
    cfg.validate_contract(&g).unwrap();
    let enc = VisionEncoder::open(&path, &gpu).expect("open MuseGlimmer ViT on Vulkan");

    // 12x20 px, patch 2 -> gh=6, gw=10 (60 patches); windows 3x4 -> 2x3 tiles incl. a partial 3x2 one.
    let (gw, gh) = (10usize, 6usize);
    let png = make_test_png((gh * m.patch_size) as u32, (gw * m.patch_size) as u32, 7);
    let EncodedImage { embds, nx, ny, n_tokens, is_mrope, encode_ms } = enc.encode_image_bytes(&gpu, &png).unwrap();
    assert_eq!((nx, ny, n_tokens), (5, 3, 15));
    assert!(!is_mrope);
    assert_eq!(embds.len(), 15 * m.proj_dim);

    // Oracle input: the image is already at target size, normalized `(px/255 - mean) / std`.
    let img = image::load_from_memory(&png).unwrap().to_rgb8();
    let (mean, std) = ([0.5f32; 3], [0.5f32; 3]);
    let rgb_norm: Vec<f32> = img
        .pixels()
        .flat_map(|p| std::array::from_fn::<f32, 3, _>(|c| (p[c] as f32 / 255.0 - mean[c]) / std[c]))
        .collect();
    let want = oracle(&m, &rgb_norm, gh, gw);
    assert_eq!(want.len(), embds.len());
    let (dot, wa, ga) = want.iter().zip(&embds).fold((0.0f32, 0.0f32, 0.0f32), |(d, a, b), (w, g)| (d + w * g, a + w * w, b + g * g));
    let cos = dot / (wa.sqrt() * ga.sqrt());
    let max_abs = want.iter().zip(&embds).map(|(w, g)| (w - g).abs()).fold(0.0f32, f32::max);
    eprintln!("glimmer vision vk vs fp32 oracle ({}, int8={}): cos={cos:.6} max_abs={max_abs:.6} encode={encode_ms:.1}ms", dm.d, force_int8);
    // Q8_0 weights add ~0.4% per-weight error and int8 activations a per-32-block ~0.4%; the F16 path
    // (`LUNATIC_VISION_Q8=0`) is held to the tight bound.
    let f16 = matches!(std::env::var("LUNATIC_VISION_Q8").as_deref(), Ok("0") | Ok("false"));
    let (min_cos, max_abs_tol) = if f16 { (0.9999, 5e-3) } else if force_int8 { (0.998, 0.08) } else { (0.9999, 0.03) };
    assert!(cos > min_cos && max_abs < max_abs_tol, "Glimmer ViT parity failed: cos={cos} max_abs={max_abs}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glimmer_vision_vk_matches_fp32_oracle() {
    check_parity(&Dims { d: 192, n_head: 2, n_ff: 128, ps: 2, merge: 2, n_layer: 5, pos_h: 3, pos_w: 4, adapter_dim: 64, proj_dim: 32, is_full_from: 3 }, false);
}

/// Many small windows (2x3 patches -> 12 windows incl. 2-token partial ones) so a 16-query subgroup
/// mixes several windows and their key ranges: exercises the window bounds in the coopmat attention
/// (`COHERE_OP_ENC_ATTN`, RDNA WMMA and Intel XMX) beyond the 6-window 3x4 case above.
#[test]
fn glimmer_vision_vk_matches_fp32_oracle_multi_window() {
    check_parity(&Dims { d: 192, n_head: 2, n_ff: 128, ps: 2, merge: 2, n_layer: 5, pos_h: 2, pos_w: 3, adapter_dim: 64, proj_dim: 32, is_full_from: 3 }, false);
}

/// W8A8 int8 GEMMs need `K % 256 == 0` (hidden 768 = 8H x 96D, FFN 512); forced on for the 60-patch image.
#[test]
fn glimmer_vision_vk_w8a8_matches_fp32_oracle() {
    check_parity(&Dims { d: 768, n_head: 8, n_ff: 512, ps: 2, merge: 2, n_layer: 3, pos_h: 3, pos_w: 4, adapter_dim: 64, proj_dim: 32, is_full_from: 2 }, true);
}

/// Real-shape (`E=1536, 16H×96D`, FFN 8960, patch 14, 32x32 table, 4096/6656 adapter) per-op cost on this GPU.
/// `LUNATIC_PROFILE_VISION=1` prints the layer-0 breakdown. Ignored: generates ~1.2 GB of synthetic weights.
#[test]
#[ignore]
fn glimmer_vision_vk_bench_real_dims() {
    let Ok(gpu) = vk::Gpu::new() else { return };
    if !gpu.coopmat.supported {
        return;
    }
    let n_layer = std::env::var("GL_BENCH_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize);
    let (_m, gb) = build_model_with(&Dims { d: 1536, n_head: 16, n_ff: 8960, ps: 14, merge: 2, n_layer, pos_h: 32, pos_w: 32, adapter_dim: 4096, proj_dim: 6656, is_full_from: 3 });
    let dir = std::env::temp_dir().join(format!("lunatic-glimmer-vision-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mmproj-glimmer-bench.gguf");
    gb.write(&path);
    let t0 = std::time::Instant::now();
    let enc = VisionEncoder::open(&path, &gpu).expect("open");
    eprintln!("open {}L: {:.0} ms", n_layer, t0.elapsed().as_secs_f64() * 1e3);
    for (w, h) in [(224usize, 224usize), (448, 448), (784, 560), (1120, 840)] {
        let png = make_test_png(h as u32, w as u32, 11);
        let img = image::load_from_memory(&png).unwrap();
        let t = std::time::Instant::now();
        let (pw, ph, _, _, _) = model::vision::preprocess_image_rgb8(&enc.cfg, &png).unwrap();
        eprintln!("  resize {w}x{h} -> {pw}x{ph} ({} patches): {:.1} ms", pw / 14 * (ph / 14), t.elapsed().as_secs_f64() * 1e3);
        let _ = img;
        for run in 0..3 {
            let out = enc.encode_image_bytes(&gpu, &png).unwrap();
            eprintln!("{w}x{h} run {run}: {} tokens, encode {:.1} ms (incl. {:.1} ms preprocessing)", out.n_tokens, out.encode_ms, {
                // encode_ms includes CPU decode+resize; approximate GPU+pack as the rest below
                0.0
            });
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "set GLIMMER_MMPROJ=/abs/path/to/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"]
fn glimmer_vision_vk_real_checkpoint_bench() {
    let Ok(gpu) = vk::Gpu::new() else { return };
    if !gpu.coopmat.supported {
        return;
    }
    let path = std::path::PathBuf::from(std::env::var("GLIMMER_MMPROJ").expect("GLIMMER_MMPROJ"));
    let t0 = std::time::Instant::now();
    let enc = VisionEncoder::open(&path, &gpu).expect("open real mmproj");
    eprintln!(
        "open real {}L ({}): {:.0} ms, gpu_alloc {:.1} MiB",
        enc.cfg.n_layer,
        path.display(),
        t0.elapsed().as_secs_f64() * 1e3,
        gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 20) as f64
    );
    for (w, h) in [(224usize, 224usize), (448, 448), (784, 560), (1120, 840)] {
        let png = make_test_png(h as u32, w as u32, 11);
        let mut times = Vec::new();
        let mut n_tok = 0usize;
        for run in 0..3 {
            let out = enc.encode_image_bytes(&gpu, &png).unwrap();
            assert!(out.embds.iter().all(|v| v.is_finite()), "{w}x{h} non-finite embeddings");
            n_tok = out.n_tokens;
            if run > 0 {
                times.push(out.encode_ms);
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = times[times.len() / 2];
        let patches = (w / 14) * (h / 14);
        eprintln!("  {w:4}x{h:<4} ({patches:4} patches -> {n_tok:4} tokens): warm {:.1} ms (runs: {:.1}, {:.1})", med, times[0], times[1]);
    }
}
