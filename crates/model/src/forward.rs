//! Full CPU decode step: embedding -> 64 trunk blocks -> output norm -> lm head.
//! Weights are dequantized on demand, one block at a time, so the whole model
//! never sits in RAM at once (peak = one block + the lm-head scratch).
use crate::cpu::{attn_forward, ffn_forward, gdn_forward, matvec, rms_norm, AttnWeights, FfnWeights, GdnState, GdnWeights, KvCache};
use crate::{BlockKind, Config};
use anyhow::Result;
use gguf::Gguf;
use std::thread;

/// Per-sequence decode state: positions, GDN state, KV per attention block.
pub struct DecodeState {
    pub pos: u32,
    pub gdn: Vec<GdnState>,
    pub kv: Vec<KvCache>,
}

impl DecodeState {
    pub fn new(cfg: &Config, ctx: usize) -> Self {
        let n_attn = (0..cfg.block_count).filter(|i| cfg.block_kind(*i) != BlockKind::Gdn).count();
        DecodeState {
            pos: 0,
            gdn: (0..cfg.block_count)
                .filter(|i| cfg.block_kind(*i) == BlockKind::Gdn)
                .map(|i| {
                    let _ = i;
                    GdnState::zeros(cfg)
                })
                .collect(),
            kv: vec![
                KvCache::new(ctx, cfg.head_count_kv as usize, cfg.head_dim as usize);
                n_attn
            ],
        }
    }
}

/// Parallel dequant of one tensor into `scratch` (resized as needed).
/// Threads split the block range; each writes its own rows.
pub fn dequant_into(g: &Gguf, name: &str, scratch: &mut Vec<f32>) -> Result<()> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("tensor {name} missing"));
    let (ne0, rows) = match t.dims.len() {
        1 => (t.dims[0], 1),
        _ => (t.dims[0], t.dims[1]),
    };
    let total = (ne0 * rows) as usize;
    let canon = quant::Canonical::from_ggml(t.ty.expect("known type")).expect("canonical");
    let bytes = g.tensor_bytes(name)?;
    scratch.resize(total, 0.0);

    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let n_blocks = bytes.len() / bb;
    let threads = 8.min(thread::available_parallelism().map_or(1, |n| n.get()).max(1));
    let chunk = n_blocks.div_ceil(threads);
    // split_at_mut proves the per-thread slices disjoint to the borrow checker
    let mut rest = &mut scratch[..n_blocks * be];
    thread::scope(|s| {
        let mut joins = Vec::new();
        for ti in 0..threads {
            let lo = ti * chunk;
            let hi = n_blocks.min(lo + chunk);
            if lo >= hi {
                continue;
            }
            let n = (hi - lo) * be;
            let (out, tail) = rest.split_at_mut(n);
            rest = tail;
            let bytes = &bytes[lo * bb..hi * bb];
            joins.push(s.spawn(move || {
                for (i, src) in bytes.chunks_exact(bb).enumerate() {
                    quant::dequant_block(canon, src, &mut out[i * be..(i + 1) * be]);
                }
            }));
        }
        for j in joins {
            j.join().expect("dequant thread");
        }
    });
    let _ = (total, ne0);
    Ok(())
}

/// One full trunk step: token in, logits out. Mutates `st`.
pub fn cpu_step(g: &Gguf, cfg: &Config, st: &mut DecodeState, token: u32) -> Result<Vec<f32>> {
    let e = cfg.n_embd as usize;
    let n_layer = cfg.n_layer();

    // embedding row: token_embd is [e, vocab]; row `token` starts at token*e
    let mut emb = vec![0f32; e];
    {
        let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").unwrap();
        let bytes = g.tensor_bytes("token_embd.weight")?;
        let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        // row slice in raw block units
        let blocks_per_row = e.div_ceil(be);
        let start = token as usize * blocks_per_row;
        for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
            .chunks_exact(bb)
            .take(e.div_ceil(be))
            .enumerate()
        {
            quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
        }
    }

    let mut h = emb;
    let mut gdn_i = 0usize;
    let mut kv_i = 0usize;
    let mut scratch: Vec<f32> = Vec::new();

    for il in 0..n_layer as u32 {
        match cfg.block_kind(il) {
            BlockKind::Gdn => {
                let w = GdnWeights::load(g, cfg, il)?;
                let out = gdn_forward(cfg, &w, &mut st.gdn[gdn_i], &h)?;
                for i in 0..e {
                    h[i] += out[i];
                }
                gdn_i += 1;
            }
            BlockKind::Attn => {
                let w = AttnWeights::load(g, il)?;
                let out = attn_forward(cfg, &w, &mut st.kv[kv_i], &h, st.pos);
                for i in 0..e {
                    h[i] += out[i];
                }
                kv_i += 1;
            }
            BlockKind::Mtp => anyhow::bail!("mtp block in trunk range"),
        }
        // FFN (all trunk blocks)
        let fw = FfnWeights::load(g, il)?;
        let out = ffn_forward(cfg, &fw, &h);
        for i in 0..e {
            h[i] += out[i];
        }
    }

    // output norm + lm head
    dequant_into(g, "output_norm.weight", &mut scratch)?;
    let normed = rms_norm(&h, &scratch, cfg.rms_eps);
    dequant_into(g, "output.weight", &mut scratch)?;
    let logits = matvec(&scratch, e, &normed);

    st.pos += 1;
    Ok(logits)
}

/// The hidden state after all trunk blocks, before the final norm —
/// the GPU parity checkpoint.
pub fn cpu_hidden(g: &Gguf, cfg: &Config, st: &mut DecodeState, token: u32) -> Result<Vec<f32>> {
    cpu_hidden_upto(g, cfg, st, token, cfg.n_layer() as usize)
}

pub fn cpu_hidden_upto(g: &Gguf, cfg: &Config, st: &mut DecodeState, token: u32, upto: usize) -> Result<Vec<f32>> {
    let e = cfg.n_embd as usize;
    let n_layer = upto;
    let mut emb = vec![0f32; e];
    {
        let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").unwrap();
        let bytes = g.tensor_bytes("token_embd.weight")?;
        let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let blocks_per_row = e.div_ceil(be);
        let start = token as usize * blocks_per_row;
        for (i, src) in bytes[start * bb..(start + blocks_per_row) * bb]
            .chunks_exact(bb)
            .take(e.div_ceil(be))
            .enumerate()
        {
            quant::dequant_block(canon, src, &mut emb[i * be..(i + 1) * be]);
        }
    }
    let mut h = emb;
    let mut gdn_i = 0usize;
    let mut kv_i = 0usize;
    for il in 0..n_layer as u32 {
        match cfg.block_kind(il) {
            BlockKind::Gdn => {
                let w = crate::cpu::GdnWeights::load(g, cfg, il)?;
                let out = crate::cpu::gdn_forward(cfg, &w, &mut st.gdn[gdn_i], &h)?;
                for i in 0..e { h[i] += out[i]; }
                gdn_i += 1;
            }
            BlockKind::Attn => {
                let w = crate::cpu::AttnWeights::load(g, il)?;
                let out = crate::cpu::attn_forward(cfg, &w, &mut st.kv[kv_i], &h, st.pos);
                for i in 0..e { h[i] += out[i]; }
                kv_i += 1;
            }
            BlockKind::Mtp => anyhow::bail!("mtp in trunk"),
        }
        let fw = crate::cpu::FfnWeights::load(g, il)?;
        let out = crate::cpu::ffn_forward(cfg, &fw, &h);
        for i in 0..e { h[i] += out[i]; }
    }
    st.pos += 1;
    Ok(h)
}

/// Greedy argmax.
pub fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}
