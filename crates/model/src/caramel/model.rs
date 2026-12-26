//! Caramel-2 model math in FP32 on the CPU (the oracle), reading BF16 weights zero-copy.
//! Follows `caramel.py` operation by operation; see the design spec, section "Model, exactly".

use crate::caramel::{config::CaramelConfig, tables, weights::CaramelWeights};
use anyhow::{ensure, Context, Result};

pub struct CaramelModel {
    weights: std::sync::Arc<CaramelWeights>,
    taps: std::cell::RefCell<Option<PrefillTaps>>,
}

/// `[rows][2048]` intermediates of the last [`CaramelModel::prefill`].
#[derive(Default, Clone)]
pub struct PrefillTaps {
    pub enc_out: Vec<f32>,
    pub res_in: Vec<f32>,
    pub res_layer0: Vec<f32>,
}

/// Per-request state after the text prefill (one take).
#[derive(Clone)]
pub struct PrefillState {
    pub lm_h: Vec<f32>,
    pub res_h: Vec<f32>,
    /// Per layer, `[cache_len][2][128]` keys and values for `base_lm`, then `residual_lm`.
    pub base_k: Vec<Vec<f32>>,
    pub base_v: Vec<Vec<f32>>,
    pub res_k: Vec<Vec<f32>>,
    pub res_v: Vec<Vec<f32>>,
    pub prefix_len: usize,
    pub cache_len: usize,
}

pub struct ArStep {
    pub stop_logits: Vec<f32>,
    pub lm_h: Vec<f32>,
    pub res_h: Vec<f32>,
    pub emb: Vec<f32>,
    pub nlm_q: Vec<f32>,
}

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HD: usize = 128;
const Q_DIM: usize = HEADS * HD;
const KV_DIM: usize = KV_HEADS * HD;

#[inline]
fn bf16_at(w: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]) as u32) << 16)
}

/// Run `f(row_start, rows)` over disjoint row ranges of `v` (rows of `row_len`), on up to
/// `available_parallelism` threads. Each thread owns its rows exclusively.
fn par_rows<T: Send>(v: &mut [T], row_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = v.len() / row_len;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let per = (rows + threads - 1) / threads;
    if per >= rows || threads == 1 {
        f(0, v);
        return;
    }
    std::thread::scope(|s| {
        let mut rest: &mut [T] = v;
        let mut start = 0usize;
        while !rest.is_empty() {
            let take = (per * row_len).min(rest.len());
            let (chunk, tail) = rest.split_at_mut(take);
            rest = tail;
            let f = &f;
            s.spawn(move || f(start / row_len, chunk));
            start += take;
        }
    });
}

impl CaramelModel {
    pub fn new(weights: std::sync::Arc<CaramelWeights>) -> Self {
        Self { weights, taps: std::cell::RefCell::new(None) }
    }

    pub fn cfg(&self) -> &CaramelConfig {
        &self.weights.cfg
    }

    /// Intermediates of the last prefill (parity tests).
    pub fn prefill_taps(&self) -> Option<PrefillTaps> {
        self.taps.borrow().clone()
    }

    /// BF16 bytes of a model tensor (zero-copy view into the safetensors mmap).
    fn bf16(&self, name: &str) -> Result<&[u8]> {
        Ok(self.weights.tensor(name)?.as_bf16()?)
    }

    fn rows(&self, name: &str) -> Result<usize> {
        Ok(self.weights.tensor(name)?.shape[0])
    }

    /// BF16 bias vector as F32.
    fn bias(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.bf16(name)?.chunks_exact(2).map(|c| bf16_at(c, 0)).collect())
    }

    /// `out[M][N] = x[M][K] · W[N][K]^T (+ bias)`, weights and optional bias named.
    fn linear(&self, out: &mut [f32], m: usize, x: &[f32], k: usize, wname: &str, bias: Option<&str>) -> Result<()> {
        let w = self.bf16(wname)?;
        let n = self.rows(wname)?;
        ensure!(out.len() >= m * n, "{wname}: output too small ({} < {m}*{n})", out.len());
        let bias = match bias {
            Some(b) => Some(self.bias(b)?),
            None => None,
        };
        // Column-major scratch `[N][M]` so threads own whole rows; transposed at the end.
        let mut col = vec![0.0; m * n];
        par_rows(&mut col, m, |row0, rows| {
            for (r, chunk) in rows.chunks_exact_mut(m).enumerate() {
                let row = row0 + r;
                let wr = &w[row * k * 2..row * k * 2 + k * 2];
                let bias_v = bias.as_ref().map(|bb| bb[row]).unwrap_or(0.0);
                for (mi, o) in chunk.iter_mut().enumerate() {
                    let xr = &x[mi * k..mi * k + k];
                    let mut acc = bias_v;
                    for (j, &xv) in xr.iter().enumerate() {
                        acc += xv * bf16_at(wr, j);
                    }
                    *o = acc;
                }
            }
        });
        for mi in 0..m {
            for row in 0..n {
                out[mi * n + row] = col[row * m + mi];
            }
        }
        Ok(())
    }

    fn linear1(&self, x: &[f32], k: usize, wname: &str, bias: &str) -> Result<Vec<f32>> {
        let n = self.rows(wname)?;
        let mut out = vec![0.0; n];
        self.linear(&mut out, 1, x, k, wname, Some(bias))?;
        Ok(out)
    }

    /// RMSNorm each row of `x[M][h]` in place with the BF16 weight `wname`.
    fn rmsnorm(&self, x: &mut [f32], h: usize, wname: &str, eps: f32) -> Result<()> {
        let w = self.bf16(wname)?;
        for row in x.chunks_exact_mut(h) {
            let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            for (v, i) in row.iter_mut().zip(0..h) {
                *v = *v * inv * bf16_at(w, i);
            }
        }
        Ok(())
    }

    /// GPT-NeoX rotate-half RoPE on one head vector, using table rows `cos[pos][128]`, `sin[pos][128]`.
    fn rope_row(q: &mut [f32; HD], cos: &[f32], sin: &[f32], pos: usize) {
        for i in 0..HD / 2 {
            let (a, b) = (q[i], q[i + HD / 2]);
            let (c, s) = (cos[pos * HD + i], sin[pos * HD + i]);
            q[i] = a * c - b * s;
            q[i + HD / 2] = b * c + a * s;
        }
    }

    /// Attention over a KV cache. `q[M][2048]` holds `M` rows of 16 heads; row `i` writes its own
    /// k/v (computed here from `qkv[M][256..]`) at slot `slots[i]` and attends keys `0..=pos[i]`.
    fn attention(
        &self,
        q: &[f32],
        k_new: &[f32],
        v_new: &[f32],
        m: usize,
        slots: &[usize],
        pos: &[usize],
        kc: &mut [f32],
        vc: &mut [f32],
        out: &mut [f32],
    ) {
        for i in 0..m {
            let s = slots[i];
            kc[s * KV_DIM..(s + 1) * KV_DIM].copy_from_slice(&k_new[i * KV_DIM..(i + 1) * KV_DIM]);
            vc[s * KV_DIM..(s + 1) * KV_DIM].copy_from_slice(&v_new[i * KV_DIM..(i + 1) * KV_DIM]);
        }
        let scale = 1.0 / (HD as f32).sqrt();
        par_rows(out, HD, |a, rows| {
            for (rr, o) in rows.chunks_exact_mut(HD).enumerate() {
                let r = a + rr;
                let (i, h) = (r / HEADS, r % HEADS);
                let kh = h / (HEADS / KV_HEADS);
                let qr = &q[i * Q_DIM + h * HD..i * Q_DIM + h * HD + HD];
                let max_j = pos[i];
                let mut scores = vec![0f32; max_j + 1];
                let mut best = f32::NEG_INFINITY;
                for j in 0..=max_j {
                    let kr = &kc[j * KV_DIM + kh * HD..j * KV_DIM + kh * HD + HD];
                    let mut d = 0.0;
                    for t in 0..HD {
                        d += qr[t] * kr[t];
                    }
                    let s = d * scale;
                    scores[j] = s;
                    if s > best {
                        best = s;
                    }
                }
                let mut total = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - best).exp();
                    total += *s;
                }
                let inv = 1.0 / total;
                o.fill(0.0);
                for j in 0..=max_j {
                    let w = scores[j] * inv;
                    if w == 0.0 {
                        continue;
                    }
                    let vr = &vc[j * KV_DIM + kh * HD..j * KV_DIM + kh * HD + HD];
                    for t in 0..HD {
                        o[t] += w * vr[t];
                    }
                }
            }
        });
    }

    /// One transformer block for `m` rows; `x[m][hidden]` in place. Row `i` writes its K/V at
    /// cache slot `slots[i]` and attends keys `0..=pos[i]` (`causal`) or `0..m-1` (non-causal).
    /// `rope` applies `(cos, sin)` rows `slots[i]` to q and k.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        prefix: &str,
        x: &mut [f32],
        m: usize,
        hidden: usize,
        inter: usize,
        eps: f32,
        rope: Option<(&[f32], &[f32])>,
        slots: &[usize],
        causal: bool,
        kc: &mut [f32],
        vc: &mut [f32],
    ) -> Result<()> {
        let pos: Vec<usize> = (0..m).map(|i| if causal { slots[i] } else { m - 1 }).collect();
        let mut h = x.to_vec();
        self.rmsnorm(&mut h, hidden, &format!("{prefix}.input_layernorm.weight"), eps)?;
        let mut q = vec![0.0; m * Q_DIM];
        let mut k = vec![0.0; m * KV_DIM];
        let mut v = vec![0.0; m * KV_DIM];
        self.linear(&mut q, m, &h, hidden, &format!("{prefix}.self_attn.q_proj.weight"), None)?;
        self.linear(&mut k, m, &h, hidden, &format!("{prefix}.self_attn.k_proj.weight"), None)?;
        self.linear(&mut v, m, &h, hidden, &format!("{prefix}.self_attn.v_proj.weight"), None)?;
        if let Some((cos, sin)) = rope {
            for i in 0..m {
                let p = slots[i];
                for head in 0..HEADS {
                    let mut qr = [0f32; HD];
                    qr.copy_from_slice(&q[i * Q_DIM + head * HD..i * Q_DIM + head * HD + HD]);
                    Self::rope_row(&mut qr, cos, sin, p);
                    q[i * Q_DIM + head * HD..i * Q_DIM + head * HD + HD].copy_from_slice(&qr);
                }
                for head in 0..KV_HEADS {
                    let mut kr = [0f32; HD];
                    kr.copy_from_slice(&k[i * KV_DIM + head * HD..i * KV_DIM + head * HD + HD]);
                    Self::rope_row(&mut kr, cos, sin, p);
                    k[i * KV_DIM + head * HD..i * KV_DIM + head * HD + HD].copy_from_slice(&kr);
                }
            }
        }
        let mut attn_out = vec![0.0; m * Q_DIM];
        self.attention(&q, &k, &v, m, slots, &pos, kc, vc, &mut attn_out);
        let mut o = vec![0.0; m * hidden];
        self.linear(&mut o, m, &attn_out, Q_DIM, &format!("{prefix}.self_attn.o_proj.weight"), None)?;
        for (a, b) in x.iter_mut().zip(o) {
            *a += b;
        }
        let mut h = x.to_vec();
        self.rmsnorm(&mut h, hidden, &format!("{prefix}.post_attention_layernorm.weight"), eps)?;
        let mut gate = vec![0.0; m * inter];
        let mut up = vec![0.0; m * inter];
        self.linear(&mut gate, m, &h, hidden, &format!("{prefix}.mlp.gate_proj.weight"), None)?;
        self.linear(&mut up, m, &h, hidden, &format!("{prefix}.mlp.up_proj.weight"), None)?;
        for (g, u) in gate.iter_mut().zip(&up) {
            *g = *g / (1.0 + (-*g).exp()) * u; // silu(gate) * up
        }
        let mut down = vec![0.0; m * hidden];
        self.linear(&mut down, m, &gate, inter, &format!("{prefix}.mlp.down_proj.weight"), None)?;
        for (a, b) in x.iter_mut().zip(down) {
            *a += b;
        }
        Ok(())
    }

    fn final_norm(&self, x: &mut [f32], m: usize, hidden: usize, name: &str, eps: f32) -> Result<()> {
        let n = x.len() / hidden;
        ensure!(n == m, "final_norm: {n} rows, expected {m}");
        self.rmsnorm(x, hidden, name, eps)
    }

    /// Text prefill for one voice, mirroring `_prepare_prefix`. Intermediate activations of the
    /// last call are kept in [`Self::taps`] for parity tests.
    pub fn prefill(&self, text_ids: &[u32], voice: usize) -> Result<PrefillState> {
        self.prefill_with_cap(text_ids, voice, 0)
    }

    /// Prefill sized for a patch cap (`0` = automatic cap); the KV cache must hold `cap` patches.
    pub fn prefill_with_cap(&self, text_ids: &[u32], voice: usize, requested_cap: usize) -> Result<PrefillState> {
        let mut taps: Vec<Vec<f32>> = Vec::new();
        let cfg = &self.weights.cfg;
        let b = &cfg.backbone;
        let ref_len = self.weights.voice_len(voice)?;
        let plan = crate::caramel::config::plan(text_ids.len(), ref_len, requested_cap, cfg.max_length)?;
        let (l, prefix_len, cache_len) = (text_ids.len(), plan.prefix_len, plan.cache_len);
        let cap = plan.cap;
        let _ = cap;
        let embed = self.bf16("base_lm.embed_tokens.weight")?;
        let hidden = b.hidden_size;
        let mut x = vec![0.0; l * hidden];
        for (i, &id) in text_ids.iter().enumerate() {
            let row = &embed[id as usize * hidden * 2..(id as usize + 1) * hidden * 2];
            for t in 0..hidden {
                x[i * hidden + t] = bf16_at(row, t);
            }
        }
        // Voice prefix K/V go to the front of the cache; text follows at `ref_len..prefix_len`.
        let voice_kv = |part: &str| -> Result<Vec<f32>> {
            let t = self.weights.voice_tensor(voice, part)?;
            let bytes = t.as_bf16()?;
            Ok((0..t.len()).map(|i| bf16_at(bytes, i)).collect())
        };
        let (bk, bv, rk, rv) = (voice_kv("bk")?, voice_kv("bv")?, voice_kv("rk")?, voice_kv("rv")?);
        // Voice tensors are `[layers][kv_heads][ref_len][128]` (head-major); the cache is
        // `[slot][kv_head][128]` (slot-major), so transpose while copying.
        let fill = |layers: usize, src: &[f32], out: &mut Vec<Vec<f32>>| {
            let per_layer = KV_HEADS * ref_len * HD;
            for layer in 0..layers {
                let l = &src[layer * per_layer..(layer + 1) * per_layer];
                let mut cache = vec![0.0; cache_len * KV_DIM];
                for h in 0..KV_HEADS {
                    for s in 0..ref_len {
                        cache[s * KV_DIM + h * HD..s * KV_DIM + (h + 1) * HD]
                            .copy_from_slice(&l[h * ref_len * HD + s * HD..h * ref_len * HD + (s + 1) * HD]);
                    }
                }
                out.push(cache);
            }
        };
        let mut base_k = Vec::new();
        let mut base_v = Vec::new();
        fill(b.num_layers, &bk, &mut base_k);
        fill(b.num_layers, &bv, &mut base_v);
        let mut res_k = Vec::new();
        let mut res_v = Vec::new();
        fill(b.residual_layers, &rk, &mut res_k);
        fill(b.residual_layers, &rv, &mut res_v);
        // LM RoPE rows for the text: positions `ref_len + i`.
        let (cos, sin) = tables::rope_table(cache_len, HD, b.rope_theta, &b.rope_short_factor)?;
        let positions: Vec<usize> = (ref_len..ref_len + l).collect();
        for layer in 0..b.num_layers {
            self.block(&format!("base_lm.layers.{layer}"), &mut x, l, hidden, b.intermediate_size, cfg.eps(b),
                       Some((&cos, &sin)), &positions, true, &mut base_k[layer], &mut base_v[layer])?;
        }
        self.final_norm(&mut x, l, hidden, "base_lm.norm.weight", cfg.eps(b))?;
        let lm_h = x[(l - 1) * hidden..l * hidden].to_vec();
        let enc_out = x.clone();
        // Residual LM on [enc_out, zeros] through the fusion projection, continuing the voice prefix.
        // Row-wise concat `[enc_out_row, zeros]` (axis=-1 in the reference).
        let mut rin = vec![0.0; l * hidden * 2];
        for r in 0..l {
            rin[r * hidden * 2..r * hidden * 2 + hidden].copy_from_slice(&x[r * hidden..(r + 1) * hidden]);
        }
        let mut res_in = vec![0.0; l * hidden];
        self.linear(&mut res_in, l, &rin, hidden * 2, "fusion_concat_proj.weight", Some("fusion_concat_proj.bias"))?;
        let mut r = res_in.clone();
        for layer in 0..b.residual_layers {
            self.block(&format!("residual_lm.layers.{layer}"), &mut r, l, hidden, b.intermediate_size, cfg.eps(b),
                       None, &positions, true, &mut res_k[layer], &mut res_v[layer])?;
            if layer == 0 {
                taps.push(r.clone());
            }
        }
        self.final_norm(&mut r, l, hidden, "residual_lm.norm.weight", cfg.eps(b))?;
        let res_h = r[(l - 1) * hidden..l * hidden].to_vec();
        *self.taps.borrow_mut() = Some(PrefillTaps { enc_out, res_in, res_layer0: taps.pop().unwrap_or_default() });
        Ok(PrefillState { lm_h, res_h, base_k, base_v, res_k, res_v, prefix_len, cache_len })
    }

    /// `mu = concat(lm_to_dit_proj(lm_h), res_to_dit_proj(res_h))`, shape `[2 * 1024]`.
    pub fn mu(&self, lm_h: &[f32], res_h: &[f32]) -> Result<Vec<f32>> {
        let mut mu = Vec::with_capacity(2 * self.weights.cfg.flow.hidden_size);
        mu.extend(self.linear1(lm_h, self.weights.cfg.backbone.hidden_size, "lm_to_dit_proj.weight", "lm_to_dit_proj.bias")?);
        mu.extend(self.linear1(res_h, self.weights.cfg.backbone.hidden_size, "res_to_dit_proj.weight", "res_to_dit_proj.bias")?);
        Ok(mu)
    }

    /// Voice prefix length in tokens (number of cached reference tokens).
    pub fn voice_len(&self, voice: usize) -> Result<usize> {
        self.weights.voice_len(voice)
    }

    /// `estimator.cond_proj` on one patch: `[4*1024]`.
    pub fn cond_projection(&self, cond: &[f32]) -> Result<Vec<f32>> {
        let h = self.weights.cfg.flow.hidden_size;
        let mut out = vec![0.0; 4 * h];
        self.linear(&mut out, 4, cond, 64, "estimator.cond_proj.weight", Some("estimator.cond_proj.bias"))?;
        Ok(out)
    }

    /// Flow-time embeddings for every step of the schedule (`t_embs[j]`, each `[hidden]`).
    pub fn time_table(&self, steps: usize, schedule: &str) -> Result<Vec<Vec<f32>>> {
        let h = self.weights.cfg.flow.hidden_size;
        let mlp = |x: &[f32], p: &str| -> Result<Vec<f32>> {
            let mut a = vec![0.0; h];
            self.linear(&mut a, 1, x, h, &format!("{p}.linear_1.weight"), Some(&format!("{p}.linear_1.bias")))?;
            for v in a.iter_mut() {
                *v = *v / (1.0 + (-*v).exp());
            }
            self.linear1(&a, h, &format!("{p}.linear_2.weight"), &format!("{p}.linear_2.bias"))
        };
        let t = tables::guidance_schedule(steps, schedule)?;
        let dt0 = mlp(&tables::sin_embedding(0.0, h), "estimator.delta_time_mlp")?;
        let mut out = Vec::with_capacity(steps);
        for j in 0..steps {
            // Time value at step j: t_j = sum of remaining dt's (the reference's `t_span[j]`).
            let tj: f32 = t.dts[j..].iter().sum();
            let te = mlp(&tables::sin_embedding(tj, h), "estimator.time_mlp")?;
            out.push(te.iter().zip(&dt0).map(|(a, b)| a + b).collect());
        }
        Ok(out)
    }

    /// Positive-branch flow velocity for one noisy patch (the negative branch shares `x`).
    pub fn velocity(&self, x: &[f32], mu: &[f32], t_emb: &[f32], cond: &[f32]) -> Result<Vec<f32>> {
        let f = &self.weights.cfg.flow;
        let h = f.hidden_size;
        let p = 4 * 64;
        let mut xp = vec![0.0; 4 * h];
        self.linear(&mut xp, 4, x, 64, "estimator.in_proj.weight", Some("estimator.in_proj.bias"))?;
        let mut seq = vec![0.0; 11 * h];
        seq[..2 * h].copy_from_slice(mu);
        seq[2 * h..3 * h].copy_from_slice(t_emb);
        seq[3 * h..7 * h].copy_from_slice(cond);
        seq[7 * h..11 * h].copy_from_slice(&xp);
        let mut kc = vec![0.0; 11 * KV_DIM];
        let mut vc = vec![0.0; 11 * KV_DIM];
        let (cos, sin) = tables::rope_table(64, HD, self.weights.cfg.backbone.rope_theta, &self.weights.cfg.backbone.rope_short_factor)?;
        let slots: Vec<usize> = (0..11).collect();
        for layer in 0..f.num_layers {
            self.block(&format!("estimator.decoder.layers.{layer}"), &mut seq, 11, h, f.intermediate_size, self.weights.cfg.eps(f),
                       Some((&cos, &sin)), &slots, false, &mut kc, &mut vc)?;
        }
        self.final_norm(&mut seq, 11, h, "estimator.decoder.norm.weight", self.weights.cfg.eps(f))?;
        let mut vel = vec![0.0; p];
        self.linear(&mut vel, 4, &seq[7 * h..11 * h], h, "estimator.out_proj.weight", Some("estimator.out_proj.bias"))?;
        Ok(vel)
    }

    /// Test hook: one block of `prefix` on caller-supplied rows with fresh caches; returns

    /// Test hook: a bias linear on caller-supplied rows.
    #[doc(hidden)]
    pub fn linear1_dbg(&self, x: &[f32], k: usize, wname: &str, bias: &str) -> Result<Vec<f32>> {
        self.linear1(x, k, wname, bias)
    }

    /// Patch encoder + `enc_to_lm_proj`: the LM input embedding for one predicted patch `[4*64]`.
    pub fn patch_embedding(&self, pred: &[f32]) -> Result<Vec<f32>> {
        let e = &self.weights.cfg.encoder;
        let h = e.hidden_size;
        let mut feat = vec![0.0; 4 * h];
        self.linear(&mut feat, 4, pred, 64, "feat_encoder.in_proj.weight", Some("feat_encoder.in_proj.bias"))?;
        let cls = self.bf16("feat_encoder.special_token")?;
        let mut seq = vec![0.0; 5 * h];
        for t in 0..h {
            seq[t] = bf16_at(cls, t);
        }
        seq[h..].copy_from_slice(&feat);
        let mut kc = vec![0.0; 5 * KV_DIM];
        let mut vc = vec![0.0; 5 * KV_DIM];
        let (cos, sin) = tables::rope_table(64, HD, self.weights.cfg.backbone.rope_theta, &self.weights.cfg.backbone.rope_short_factor)?;
        let slots: Vec<usize> = (0..5).collect();
        for layer in 0..e.num_layers {
            self.block(&format!("feat_encoder.encoder.layers.{layer}"), &mut seq, 5, h, e.intermediate_size, self.weights.cfg.eps(e),
                       Some((&cos, &sin)), &slots, false, &mut kc, &mut vc)?;
        }
        self.final_norm(&mut seq, 5, h, "feat_encoder.encoder.norm.weight", self.weights.cfg.eps(e))?;
        self.linear1(&seq[..h], h, "enc_to_lm_proj.weight", "enc_to_lm_proj.bias")
    }

    fn fsq(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut h = vec![0.0; self.weights.cfg.fsq_dim];
        self.linear(&mut h, 1, x, self.weights.cfg.backbone.hidden_size, "fsq_layer.in_proj.weight", Some("fsq_layer.in_proj.bias"))?;
        // Codes are BF16 in the reference (`round(tanh(h)*9)/9` computed in BF16).
        let s = self.weights.cfg.fsq_scale;
        for v in h.iter_mut() {
            *v = tables::rounds_to_bf16((((*v).tanh() * s).round() / s).clamp(-1.0, 1.0));
        }
        let mut out = vec![0.0; self.weights.cfg.backbone.hidden_size];
        self.linear(&mut out, 1, &h, self.weights.cfg.fsq_dim, "fsq_layer.out_proj.weight", Some("fsq_layer.out_proj.bias"))?;
        Ok(out)
    }

    fn stop_logits(&self, lm_h: &[f32]) -> Result<Vec<f32>> {
        let mut h = vec![0.0; self.weights.cfg.backbone.hidden_size];
        self.linear(&mut h, 1, lm_h, self.weights.cfg.backbone.hidden_size, "stop_proj.weight", Some("stop_proj.bias"))?;
        for v in h.iter_mut() {
            *v = *v / (1.0 + (-*v).exp());
        }
        let mut out = vec![0.0; 2];
        self.linear(&mut out, 1, &h, self.weights.cfg.backbone.hidden_size, "stop_head.weight", None)?;
        Ok(out)
    }

    /// One autoregressive step at `pos = prefix_len + i` for one take.
    pub fn ar_step(&self, st: &mut PrefillState, pred: &[f32], pos: usize) -> Result<ArStep> {
        let cfg = &self.weights.cfg;
        let b = &cfg.backbone;
        let hidden = b.hidden_size;
        let stop_logits = self.stop_logits(&st.lm_h)?;
        let emb = self.patch_embedding(pred)?;
        let (cos, sin) = tables::rope_table(st.cache_len, HD, b.rope_theta, &b.rope_short_factor)?;
        let mut x = vec![0.0; hidden];
        x.copy_from_slice(&emb);
        let positions = vec![pos];
        for layer in 0..b.num_layers {
            let mut kc = std::mem::take(&mut st.base_k[layer]);
            let mut vc = std::mem::take(&mut st.base_v[layer]);
            self.block(&format!("base_lm.layers.{layer}"), &mut x, 1, hidden, b.intermediate_size, cfg.eps(b),
                       Some((&cos, &sin)), &positions, true, &mut kc, &mut vc)?;
            st.base_k[layer] = kc;
            st.base_v[layer] = vc;
        }
        self.final_norm(&mut x, 1, hidden, "base_lm.norm.weight", cfg.eps(b))?;
        let nlm_q = self.fsq(&x)?;
        let mut rin = vec![0.0; hidden * 2];
        rin[..hidden].copy_from_slice(&nlm_q);
        rin[hidden..].copy_from_slice(&emb);
        let mut r = vec![0.0; hidden];
        self.linear(&mut r, 1, &rin, hidden * 2, "fusion_concat_proj.weight", Some("fusion_concat_proj.bias"))?;
        for layer in 0..b.residual_layers {
            let mut kc = std::mem::take(&mut st.res_k[layer]);
            let mut vc = std::mem::take(&mut st.res_v[layer]);
            self.block(&format!("residual_lm.layers.{layer}"), &mut r, 1, hidden, b.intermediate_size, cfg.eps(b),
                       None, &positions, true, &mut kc, &mut vc)?;
            st.res_k[layer] = kc;
            st.res_v[layer] = vc;
        }
        self.final_norm(&mut r, 1, hidden, "residual_lm.norm.weight", cfg.eps(b))?;
        Ok(ArStep { stop_logits, lm_h: nlm_q.clone(), res_h: r, emb, nlm_q })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_rows_gives_disjoint_complete_ranges() {
        let m = 15;
        let n = 2048;
        let mut col = vec![0f32; m * n];
        par_rows(&mut col, m, |row0, rows| {
            for (r, chunk) in rows.chunks_exact_mut(m).enumerate() {
                for (mi, o) in chunk.iter_mut().enumerate() {
                    *o = ((row0 + r) * 1000 + mi) as f32;
                }
            }
        });
        for row in 0..n {
            for mi in 0..m {
                assert_eq!(col[row * m + mi], (row * 1000 + mi) as f32, "row {row} mi {mi}");
            }
        }
    }
}
