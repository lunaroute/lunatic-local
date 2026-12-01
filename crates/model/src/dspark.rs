//! DSpark (DFlash + Markov RNN head) CPU reference oracle for Inkling 2 Mini.
//! Matches `llama.cpp/src/models/{dflash,dspark}.cpp` (`779b413`, PR #32218) verbatim.
use crate::inkling::{rms_norm_w, sigmoid};
use anyhow::{anyhow, ensure, Context, Result};
use gguf::Gguf;
use quant::Canonical;

#[derive(Debug, Clone)]
pub struct DsparkConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub markov_rank: usize,
    pub vocab_unpadded: usize,
    pub softcap: f32,
    pub sample_from_anchor: bool,
    pub has_markov_context: bool,
}

impl DsparkConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        ensure!(arch == "dflash", "expected general.architecture=dflash, got {arch:?}");
        let n_layer = m.get_u32("dflash.block_count").context("block_count")? as usize;
        let n_embd = m.get_u32("dflash.embedding_length").context("embedding_length")? as usize;
        let n_ff = m.get_u32("dflash.feed_forward_length").context("feed_forward_length")? as usize;
        let n_head = m.get_u32("dflash.attention.head_count").context("head_count")? as usize;
        let n_head_kv = m.get_u32("dflash.attention.head_count_kv").context("head_count_kv")? as usize;
        let head_dim = m.get_u32("dflash.attention.key_length").unwrap_or(128) as usize;
        let rope_dim = m.get_u32("dflash.rope.dimension_count").unwrap_or(head_dim as u32) as usize;
        let rope_freq_base = m.get_f32("dflash.rope.freq_base").unwrap_or(1_000_000.0);
        let rms_eps = m.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let n_swa = m.get_u32("dflash.attention.sliding_window").unwrap_or(0) as usize;
        let is_swa = m
            .get_bool_array("dflash.attention.sliding_window_pattern")
            .unwrap_or_else(|| vec![false; n_layer]);
        let block_size = m.get_u32("dflash.block_size").unwrap_or(8) as usize;
        let target_layers: Vec<usize> = m
            .get_u32_array("dflash.target_layers")
            .context("dflash.target_layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let w1 = g.tensors.iter().find(|t| t.name == "markov_w1.weight").context("missing markov_w1.weight")?;
        let markov_rank = w1.dims[0] as usize;
        let vocab_unpadded = w1.dims[1] as usize;
        let softcap = m.get_f32("dflash.final_logit_softcapping").unwrap_or(30.0);
        let sample_from_anchor = m.get_bool("dflash.sample_from_anchor").unwrap_or(true);
        let has_markov_context = m.get_bool("dflash.has_markov_context").unwrap_or(false);
        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_eps,
            n_swa,
            is_swa,
            block_size,
            target_layers,
            markov_rank,
            vocab_unpadded,
            softcap,
            sample_from_anchor,
            has_markov_context,
        })
    }
}

/// CPU KV + `f_rnn` state for DSpark (indexed by absolute token position).
pub struct DsparkCpuState {
    pub k_cache: Vec<Vec<Vec<f32>>>, // [layer][pos][n_head_kv * head_dim]
    pub v_cache: Vec<Vec<Vec<f32>>>,
    pub f_rnn: Vec<Vec<f32>>,        // [pos][n_embd]
}

impl DsparkCpuState {
    pub fn new(cfg: &DsparkConfig) -> Self {
        Self {
            k_cache: vec![Vec::new(); cfg.n_layer],
            v_cache: vec![Vec::new(); cfg.n_layer],
            f_rnn: Vec::new(),
        }
    }
}

/// NeoX-style RoPE rotation in-place across `n_heads` heads of dimension `head_dim` (pairs `(i, i + half)`).
pub fn apply_rope_neox(v: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let theta = p * freq_base.powf(-(2.0 * i as f32) / head_dim as f32);
            let (s, c) = theta.sin_cos();
            let x0 = v[base + i];
            let x1 = v[base + i + half];
            v[base + i] = x0 * c - x1 * s;
            v[base + i + half] = x0 * s + x1 * c;
        }
    }
}

/// Bounds-checked BF16 row lookup into `markov_w1.weight` (`[rank, vocab_unpadded]`).
/// Returns `Err` instead of panicking if target emits a special token ID `>= vocab_unpadded` (e.g. 200058..200063).
pub fn read_markov_w1_row(
    w1_bytes: &[u8],
    rank: usize,
    vocab_unpadded: usize,
    tok: u32,
    out: &mut [f32],
) -> Result<()> {
    let idx = tok as usize;
    ensure!(idx < vocab_unpadded, "markov_w1 token {tok} >= draft vocab_unpadded {vocab_unpadded}");
    let row_bytes = rank * 2;
    let off = idx * row_bytes;
    ensure!(off + row_bytes <= w1_bytes.len(), "markov_w1 byte range out of bounds");
    quant::dequant_row(Canonical::Bf16, &w1_bytes[off..off + row_bytes], out);
    Ok(())
}

/// Single step of the DSpark Markov RNN head (`llama.cpp/src/models/dspark.cpp:360-380`).
/// `joint_w` is row-major `[3*rank, 2*rank + 2*n_embd]`.
pub fn markov_rnn_step(
    state: &[f32],
    w1_prev: &[f32],
    hidden: &[f32],
    f_rnn: &[f32],
    joint_w: &[f32],
    joint_b: &[f32],
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    let k = state.len() + w1_prev.len() + hidden.len() + f_rnn.len();
    let mut joint_in = Vec::with_capacity(k);
    joint_in.extend_from_slice(state);
    joint_in.extend_from_slice(w1_prev);
    joint_in.extend_from_slice(hidden);
    joint_in.extend_from_slice(f_rnn);

    let mut j = vec![0.0f32; 3 * rank];
    for r in 0..3 * rank {
        let row = &joint_w[r * k..(r + 1) * k];
        let mut s = joint_b[r];
        for (&a, &b) in row.iter().zip(&joint_in) {
            s += a * b;
        }
        j[r] = s;
    }

    let mut new_state = vec![0.0f32; rank];
    let mut markov = vec![0.0f32; rank];
    for i in 0..rank {
        let gate = sigmoid(j[i]);
        let cand = j[rank + i].tanh();
        new_state[i] = cand + gate * (state[i] - cand);
        markov[i] = j[2 * rank + i].tanh();
    }
    (new_state, markov)
}

fn tensor_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?)
        .ok_or_else(|| anyhow!("unmapped type for {name}"))?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    quant::dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn row_f32(g: &Gguf, name: &str, row: u32) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?)
        .ok_or_else(|| anyhow!("unmapped type for {name}"))?;
    let k = t.dims[0] as usize;
    let row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let raw = g.tensor_bytes(name)?;
    let off = row as usize * row_bytes;
    let mut out = vec![0.0f32; k];
    quant::dequant_row(canon, &raw[off..off + row_bytes], &mut out);
    Ok(out)
}

fn matvec_gguf(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?)
        .ok_or_else(|| anyhow!("unmapped type for {name}"))?;
    let k = t.dims[0] as usize;
    let m = t.dims[1] as usize;
    ensure!(x.len() == k, "{name}: x len {} != k {}", x.len(), k);
    let row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let raw = g.tensor_bytes(name)?;
    let mut row_buf = vec![0.0f32; k];
    let mut out = vec![0.0f32; m];
    for r in 0..m {
        quant::dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row_buf);
        out[r] = row_buf.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    Ok(out)
}

/// Inject one committed target position `pos` into DSpark's 3-layer KV cache and `f_rnn` buffer.
pub fn dspark_inject_cpu(
    g_dft: &Gguf,
    cfg: &DsparkConfig,
    st: &mut DsparkCpuState,
    pos: usize,
    taps: &[&[f32]; 4],
) -> Result<()> {
    let e = cfg.n_embd;
    let hd = cfg.head_dim;
    let nkv = cfg.n_head_kv;
    let mix_taps = |w: &[f32], norm: &[f32]| -> Vec<f32> {
        let mut acc = vec![0.0f32; e];
        for (ti, &wt) in w.iter().enumerate() {
            for (o, &v) in acc.iter_mut().zip(taps[ti]) {
                *o += wt * v;
            }
        }
        rms_norm_w(&acc, norm, cfg.rms_eps)
    };

    if cfg.has_markov_context {
        let mw = tensor_f32(g_dft, "markov_ctx_mix.weight")?;
        let mn = tensor_f32(g_dft, "markov_ctx_norm.weight")?;
        let f = mix_taps(&mw, &mn);
        if st.f_rnn.len() <= pos {
            st.f_rnn.resize(pos + 1, Vec::new());
        }
        st.f_rnn[pos] = f;
    }

    for il in 0..cfg.n_layer {
        let cw = tensor_f32(g_dft, &format!("blk.{il}.ctx_mix.weight"))?;
        let cn = tensor_f32(g_dft, &format!("blk.{il}.ctx_norm.weight"))?;
        let cur = mix_taps(&cw, &cn);

        let mut kcur = matvec_gguf(g_dft, &format!("blk.{il}.attn_k_ctx.weight"), &cur)?;
        let vcur = matvec_gguf(g_dft, &format!("blk.{il}.attn_v_ctx.weight"), &cur)?;
        let kn = tensor_f32(g_dft, &format!("blk.{il}.attn_k_ctx_norm.weight"))?;
        for h in 0..nkv {
            let normed = rms_norm_w(&kcur[h * hd..(h + 1) * hd], &kn, cfg.rms_eps);
            kcur[h * hd..(h + 1) * hd].copy_from_slice(&normed);
        }
        apply_rope_neox(&mut kcur, nkv, hd, pos, cfg.rope_freq_base);
        // Mirror f16 KV storage precision
        let kf: Vec<f32> = kcur.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
        let vf: Vec<f32> = vcur.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
        if st.k_cache[il].len() <= pos {
            st.k_cache[il].resize(pos + 1, Vec::new());
            st.v_cache[il].resize(pos + 1, Vec::new());
        }
        st.k_cache[il][pos] = kf;
        st.v_cache[il][pos] = vf;
    }
    Ok(())
}

/// Draft `n_draft` greedy tokens in one 3-layer parallel block-diffusion pass + chained Markov RNN head.
pub fn dspark_draft_cpu(
    g_tgt: &Gguf,
    g_dft: &Gguf,
    cfg: &DsparkConfig,
    st: &DsparkCpuState,
    anchor_tok: u32,
    anchor_pos: usize,
    n_draft: usize,
) -> Result<Vec<u32>> {
    ensure!(n_draft >= 1 && n_draft < cfg.block_size, "n_draft must be in 1..{}", cfg.block_size);
    ensure!(anchor_pos > 0 && st.f_rnn.len() >= anchor_pos, "f_rnn missing at anchor_pos-1");

    let e = cfg.n_embd;
    let hd = cfg.head_dim;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let gqa = nh / nkv;
    let kq_scale = 1.0 / (hd as f32).sqrt();
    let block_len = n_draft + 1; // [anchor, mask_0, ..., mask_{n_draft-1}]

    // 1. Build input block: [rms_norm(tok_embd[anchor], tok_norm), mask_embd[0..n_draft]]
    let anchor_raw = row_f32(g_tgt, "token_embd.weight", anchor_tok)?;
    let tok_nw = tensor_f32(g_dft, "token_embd_norm.weight")?;
    let mask_embd = tensor_f32(g_dft, "mask_embd.weight")?;
    let mut hidden: Vec<Vec<f32>> = Vec::with_capacity(block_len);
    hidden.push(rms_norm_w(&anchor_raw, &tok_nw, cfg.rms_eps));
    for i in 0..n_draft {
        hidden.push(mask_embd[i * e..(i + 1) * e].to_vec());
    }

    // 2. Run 3 non-causal transformer layers attending over [injected KV < anchor_pos] + [self block]
    for il in 0..cfg.n_layer {
        let an = tensor_f32(g_dft, &format!("blk.{il}.attn_norm.weight"))?;
        let qn = tensor_f32(g_dft, &format!("blk.{il}.attn_q_norm.weight"))?;
        let kn = tensor_f32(g_dft, &format!("blk.{il}.attn_k_norm.weight"))?;

        let mut qs = Vec::with_capacity(block_len);
        let mut ks = Vec::with_capacity(block_len);
        let mut vs = Vec::with_capacity(block_len);
        for b in 0..block_len {
            let x = rms_norm_w(&hidden[b], &an, cfg.rms_eps);
            let mut q = matvec_gguf(g_dft, &format!("blk.{il}.attn_q.weight"), &x)?;
            let mut k = matvec_gguf(g_dft, &format!("blk.{il}.attn_k.weight"), &x)?;
            let v = matvec_gguf(g_dft, &format!("blk.{il}.attn_v.weight"), &x)?;
            for h in 0..nh {
                let s = rms_norm_w(&q[h * hd..(h + 1) * hd], &qn, cfg.rms_eps);
                q[h * hd..(h + 1) * hd].copy_from_slice(&s);
            }
            for h in 0..nkv {
                let s = rms_norm_w(&k[h * hd..(h + 1) * hd], &kn, cfg.rms_eps);
                k[h * hd..(h + 1) * hd].copy_from_slice(&s);
            }
            apply_rope_neox(&mut q, nh, hd, anchor_pos + b, cfg.rope_freq_base);
            apply_rope_neox(&mut k, nkv, hd, anchor_pos + b, cfg.rope_freq_base);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        // block_uniform SWA window based on anchor_pos
        let ctx_start = if cfg.is_swa[il] && cfg.n_swa > 0 {
            (anchor_pos + 1).saturating_sub(cfg.n_swa)
        } else {
            0
        };
        let n_ctx = anchor_pos - ctx_start;
        let total_k = n_ctx + block_len;

        let mut attn_outs = vec![vec![0.0f32; nh * hd]; block_len];
        for b in 0..block_len {
            for h in 0..nh {
                let kvh = h / gqa;
                let qh = &qs[b][h * hd..(h + 1) * hd];
                let mut scores = Vec::with_capacity(total_k);
                let mut mx = f32::NEG_INFINITY;
                for kp in ctx_start..anchor_pos {
                    let kh = &st.k_cache[il][kp][kvh * hd..(kvh + 1) * hd];
                    let s: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                for kb in 0..block_len {
                    let kh = &ks[kb][kvh * hd..(kvh + 1) * hd];
                    let s: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                let oh = &mut attn_outs[b][h * hd..(h + 1) * hd];
                for (idx, &w) in scores.iter().enumerate() {
                    let p = w / denom;
                    let vh = if idx < n_ctx {
                        &st.v_cache[il][ctx_start + idx][kvh * hd..(kvh + 1) * hd]
                    } else {
                        &vs[idx - n_ctx][kvh * hd..(kvh + 1) * hd]
                    };
                    for (o, &vv) in oh.iter_mut().zip(vh) {
                        *o += p * vv;
                    }
                }
            }
        }

        let fnw = tensor_f32(g_dft, &format!("blk.{il}.ffn_norm.weight"))?;
        for b in 0..block_len {
            let wo = matvec_gguf(g_dft, &format!("blk.{il}.attn_output.weight"), &attn_outs[b])?;
            let ffn_inp: Vec<f32> = hidden[b].iter().zip(&wo).map(|(a, c)| a + c).collect();
            let fx = rms_norm_w(&ffn_inp, &fnw, cfg.rms_eps);
            let fg = matvec_gguf(g_dft, &format!("blk.{il}.ffn_gate.weight"), &fx)?;
            let fu = matvec_gguf(g_dft, &format!("blk.{il}.ffn_up.weight"), &fx)?;
            let mid: Vec<f32> = fg.iter().zip(&fu).map(|(&g, &u)| (g * sigmoid(g)) * u).collect();
            let fd = matvec_gguf(g_dft, &format!("blk.{il}.ffn_down.weight"), &mid)?;
            hidden[b] = ffn_inp.iter().zip(&fd).map(|(a, c)| a + c).collect();
        }
    }

    // 3. Final output_norm -> target lm_head (uncapped!) -> Markov RNN head over mask slots 1..=n_draft
    let onw = tensor_f32(g_dft, "output_norm.weight")?;
    for h in &mut hidden {
        *h = rms_norm_w(h, &onw, cfg.rms_eps);
    }

    let joint_w = tensor_f32(g_dft, "joint_proj.weight")?;
    let joint_b = tensor_f32(g_dft, "joint_proj.bias")?;
    let w2_b = tensor_f32(g_dft, "markov_w2.bias")?;
    let f_rnn = &st.f_rnn[anchor_pos - 1];

    let mut state = vec![0.0f32; cfg.markov_rank];
    let mut prev = anchor_tok;
    let mut drafts = Vec::with_capacity(n_draft);

    for slot in 1..=n_draft {
        let mut base = matvec_gguf(g_tgt, "output.weight", &hidden[slot])?;
        base.truncate(cfg.vocab_unpadded);
        let w1_prev = row_f32(g_dft, "markov_w1.weight", prev)?;
        let (new_st, markov) = markov_rnn_step(&state, &w1_prev, &hidden[slot], f_rnn, &joint_w, &joint_b, cfg.markov_rank);
        state = new_st;
        let bias = matvec_gguf(g_dft, "markov_w2.weight", &markov)?;
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        let cap = cfg.softcap;
        for (i, ((&bv, &mv), &mb)) in base.iter().zip(&bias).zip(&w2_b).enumerate() {
            let mut v = bv + mv + mb;
            if cap > 0.0 {
                v = cap * (v / cap).tanh();
            }
            if v > best_v {
                best_v = v;
                best_id = i as u32;
            }
        }
        drafts.push(best_id);
        prev = best_id;
    }

    Ok(drafts)
}
