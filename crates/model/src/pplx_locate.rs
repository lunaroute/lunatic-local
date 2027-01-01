//! Perplexity `pplx-decider-v4` Locate verbatim span extraction (`pplx-decider-locate-span-v1`):
//! adapter discovery & config, `SpanHead` v3 scoring, Unicode character offset mapping,
//! GDN V-head LoRA permutation helpers, and pure-Rust F32 CPU reference oracle.

use crate::pplx_decider::{apply_partial_imrope_cpu, PackedPplxBatch, PplxDeciderConfig};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use half::f16;
use quant::{dequant_row, Canonical};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const LOCATE_FORMAT: &str = "pplx-decider-locate-span-v1";
pub const LOCATE_MARKER: &str = "<|locate|>";
pub const LOCATE_PROMPT_PREFIX: &str = "Locate verbatim spans:\n";
pub const LOCATE_MAX_QUESTIONS: usize = 128;

/// Parsed `locate-span/locate_config.json`.
#[derive(Debug, Clone)]
pub struct LocateConfig {
    pub rank: usize,
    pub alpha: f32,
    pub width: usize,
    pub max_span: usize,
    pub proposals: usize,
    pub marker: String,
    pub marker_id: u32,
    pub threshold: f32,
}

impl LocateConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("locate_config.json"))
            .with_context(|| format!("read {}/locate_config.json", dir.display()))?;
        let v: Value = serde_json::from_str(&raw).context("parse locate_config.json")?;
        let fmt = v.get("format").and_then(Value::as_str).unwrap_or("");
        ensure!(fmt == LOCATE_FORMAT, "unsupported locate adapter format {fmt:?} (expected {LOCATE_FORMAT:?})");
        let lora = v.get("lora").context("locate_config.json missing lora")?;
        let layers = lora.get("layers").and_then(Value::as_u64).unwrap_or(0);
        ensure!(layers == 0, "only all-layer Locate adapters (lora.layers == 0) are supported");
        let rank = lora.get("rank").and_then(Value::as_u64).context("missing lora.rank")? as usize;
        let alpha = lora.get("alpha").and_then(Value::as_f64).context("missing lora.alpha")? as f32;
        ensure!(rank > 0 && alpha.is_finite(), "invalid lora rank={rank} alpha={alpha}");
        let head = v.get("head").context("locate_config.json missing head")?;
        let width = head.get("width").and_then(Value::as_u64).unwrap_or(128) as usize;
        let max_span = head.get("max_span").and_then(Value::as_u64).unwrap_or(128) as usize;
        let proposals = head.get("proposals").and_then(Value::as_u64).unwrap_or(128) as usize;
        let marker = v.get("marker").and_then(Value::as_str).unwrap_or(LOCATE_MARKER).to_string();
        let marker_id = v.get("marker_id").and_then(Value::as_u64).unwrap_or(248_077) as u32;
        let threshold = v
            .pointer("/thresholds/default")
            .and_then(Value::as_f64)
            .unwrap_or(0.5) as f32;
        ensure!(
            width > 0 && max_span > 0 && proposals > 0 && threshold.is_finite(),
            "invalid locate head config width={width} max_span={max_span} proposals={proposals} threshold={threshold}"
        );
        Ok(Self { rank, alpha, width, max_span, proposals, marker, marker_id, threshold })
    }

    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }
}

/// Returns `true` when `dir` is a valid `pplx-decider-locate-span-v1` adapter directory.
pub fn is_locate_adapter_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    for name in ["locate_config.json", "adapter.safetensors", "head.safetensors"] {
        if !dir.join(name).is_file() {
            return false;
        }
    }
    LocateConfig::from_dir(dir).is_ok()
}

/// Auto-discover a `locate-span/` directory inside an HF checkpoint directory or beside a GGUF file.
pub fn discover_locate_dir(model_path: &Path) -> Option<PathBuf> {
    let base = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let cand = base.join("locate-span");
    if is_locate_adapter_dir(&cand) {
        return Some(cand);
    }
    None
}

/// Read an unaligned safetensors tensor to F32 safely.
pub fn read_st_f32(st: &Safetensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let (info, raw) = st.raw(name)?;
    let ne: usize = info.shape.iter().product();
    let mut out = vec![0.0f32; ne];
    match info.dtype {
        Dtype::F32 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Dtype::Bf16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                let b = u16::from_le_bytes([c[0], c[1]]);
                *d = f32::from_bits((b as u32) << 16);
            }
        }
        Dtype::F16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                let b = u16::from_le_bytes([c[0], c[1]]);
                *d = f16::from_bits(b).to_f32();
            }
        }
        other => bail!("unsupported safetensors dtype {other:?} for {name}"),
    }
    Ok((info.shape.clone(), out))
}

/// Map GGUF modulo V-head index (`hv % nk`) to HF grouped V-head index (`hk * (nv / nk) + r`).
pub fn gdn_hf_from_gguf(hv_gguf: usize, nk: usize, nv: usize) -> usize {
    let rep = nv / nk;
    let hk = hv_gguf % nk;
    let r = hv_gguf / nk;
    hk * rep + r
}

/// Permute rows of a `[rows, k]` row-major matrix according to `row_map`.
pub fn permute_rows_f32(src: &[f32], k: usize, row_map: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; row_map.len() * k];
    for (dst_r, &src_r) in row_map.iter().enumerate() {
        out[dst_r * k..(dst_r + 1) * k].copy_from_slice(&src[src_r * k..(src_r + 1) * k]);
    }
    out
}

/// Permute `block_w`-wide column blocks of a `[rows, n_blocks * block_w]` row-major matrix.
pub fn permute_col_blocks_f32(
    src: &[f32],
    rows: usize,
    n_blocks: usize,
    block_w: usize,
    block_map: &[usize],
) -> Vec<f32> {
    let k = n_blocks * block_w;
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        let srow = &src[r * k..(r + 1) * k];
        let drow = &mut out[r * k..(r + 1) * k];
        for (db, &sb) in block_map.iter().enumerate() {
            drow[db * block_w..(db + 1) * block_w].copy_from_slice(&srow[sb * block_w..(sb + 1) * block_w]);
        }
    }
    out
}

/// Linear layer `[out_dim, in_dim]` + `bias [out_dim]` in F32 for `SpanHead` v3.
#[derive(Debug, Clone)]
struct LinearF32 {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl LinearF32 {
    fn load(st: &Safetensors, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Self> {
        let (ws, w) = read_st_f32(st, &format!("{prefix}.weight"))?;
        ensure!(ws == [out_dim, in_dim], "{prefix}.weight shape {ws:?} != [{out_dim}, {in_dim}]");
        let (bs, b) = read_st_f32(st, &format!("{prefix}.bias"))?;
        ensure!(bs == [out_dim], "{prefix}.bias shape {bs:?} != [{out_dim}]");
        Ok(Self { weight: w, bias: b, in_dim, out_dim })
    }

    fn forward(&self, xs: &[f32], n_rows: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_rows * self.out_dim];
        for r in 0..n_rows {
            let x = &xs[r * self.in_dim..(r + 1) * self.in_dim];
            let dst = &mut out[r * self.out_dim..(r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = self.bias[o] as f64;
                for j in 0..self.in_dim {
                    acc += x[j] as f64 * w[j] as f64;
                }
                dst[o] = acc as f32;
            }
        }
        out
    }
}

/// Pure-Rust F32 `SpanHead` (recipe v3), matching `locate.py::SpanHead` exactly.
#[derive(Debug, Clone)]
pub struct SpanHead {
    pub hidden: usize,
    pub width: usize,
    pub max_span: usize,
    ts: LinearF32,
    te: LinearF32,
    qs: LinearF32,
    qe: LinearF32,
    qp: LinearF32,
    thresholds: LinearF32,
    width_bias: [f32; 32],
    start_bias: f32,
    end_bias: f32,
}

impl SpanHead {
    pub fn from_safetensors(path: &Path, hidden: usize, width: usize, max_span: usize) -> Result<Self> {
        let st = Safetensors::open_file(path)?;
        let ts = LinearF32::load(&st, "ts", hidden, width)?;
        let te = LinearF32::load(&st, "te", hidden, width)?;
        let qs = LinearF32::load(&st, "qs", hidden, width)?;
        let qe = LinearF32::load(&st, "qe", hidden, width)?;
        let qp = LinearF32::load(&st, "qp", hidden, width)?;
        let thresholds = LinearF32::load(&st, "thresholds", hidden, 3)?;
        let (_, wb_v) = read_st_f32(&st, "width_bias.weight")?;
        ensure!(wb_v.len() == 32, "width_bias.weight len {} != 32", wb_v.len());
        let mut width_bias = [0.0f32; 32];
        width_bias.copy_from_slice(&wb_v);
        let (_, sb) = read_st_f32(&st, "start_bias")?;
        let (_, eb) = read_st_f32(&st, "end_bias")?;
        ensure!(sb.len() == 1 && eb.len() == 1, "start_bias/end_bias must be scalar");
        Ok(Self {
            hidden,
            width,
            max_span,
            ts,
            te,
            qs,
            qe,
            qp,
            thresholds,
            width_bias,
            start_bias: sb[0],
            end_bias: eb[0],
        })
    }

    /// Predict inclusive token spans `(tok_start, tok_end, prob)` with `prob >= threshold`, per label.
    pub fn predict(
        &self,
        document: &[f32],
        n_doc: usize,
        labels: &[f32],
        n_labels: usize,
        threshold: f32,
        proposals: usize,
    ) -> Vec<Vec<(usize, usize, f32)>> {
        if n_doc == 0 || n_labels == 0 {
            return vec![Vec::new(); n_labels];
        }
        let w = self.width;
        let inv_scale = (w as f64).sqrt().recip();
        let ts = self.ts.forward(document, n_doc);
        let te = self.te.forward(document, n_doc);
        let qs = self.qs.forward(labels, n_labels);
        let qe = self.qe.forward(labels, n_labels);
        let qp = self.qp.forward(labels, n_labels);
        let thrs = self.thresholds.forward(labels, n_labels);

        let k = proposals.min(n_doc);
        let mut all_out = Vec::with_capacity(n_labels);

        for li in 0..n_labels {
            let qs_i = &qs[li * w..(li + 1) * w];
            let qe_i = &qe[li * w..(li + 1) * w];
            let qp_tanh: Vec<f64> = qp[li * w..(li + 1) * w].iter().map(|&v| (v as f64).tanh()).collect();
            let thr_2 = thrs[li * 3 + 2] as f64;

            let mut start_scores: Vec<(usize, f64)> = (0..n_doc)
                .map(|t| {
                    let tsv = &ts[t * w..(t + 1) * w];
                    let dot: f64 = qs_i.iter().zip(tsv.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
                    (t, dot * inv_scale + self.start_bias as f64)
                })
                .collect();
            let mut end_scores: Vec<(usize, f64)> = (0..n_doc)
                .map(|t| {
                    let tev = &te[t * w..(t + 1) * w];
                    let dot: f64 = qe_i.iter().zip(tev.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
                    (t, dot * inv_scale + self.end_bias as f64)
                })
                .collect();

            // Top-k starts and top-k ends (descending score, stable by index).
            start_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            start_scores.truncate(k);
            end_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            end_scores.truncate(k);

            let mut spans = Vec::new();
            for &(si, sv) in &start_scores {
                let ts_mod: Vec<f64> = ts[si * w..(si + 1) * w]
                    .iter()
                    .zip(qp_tanh.iter())
                    .map(|(&a, &p)| a as f64 * p)
                    .collect();
                for &(ei, ev) in &end_scores {
                    if ei < si {
                        continue;
                    }
                    let span_w = ei - si + 1;
                    if span_w > self.max_span {
                        continue;
                    }
                    let tev = &te[ei * w..(ei + 1) * w];
                    let pair: f64 = ts_mod.iter().zip(tev.iter()).map(|(&a, &b)| a * b as f64).sum::<f64>() * inv_scale;
                    let bucket = (span_w as f32).log2().floor().clamp(0.0, 31.0) as usize;
                    let logit = pair + sv + ev + self.width_bias[bucket] as f64 - thr_2;
                    let prob = (1.0 / (1.0 + (-logit).exp())) as f32;
                    if prob >= threshold {
                        spans.push((si, ei, prob));
                    }
                }
            }
            all_out.push(spans);
        }
        all_out
    }
}

/// Final Locate span returned in `/v1/systemone` responses.
#[derive(Debug, Clone, PartialEq)]
pub struct LocateSpan {
    /// Inclusive Unicode character start offset into `state`.
    pub start: usize,
    /// Exclusive Unicode character end offset into `state`.
    pub end: usize,
    /// Exact verbatim slice `state.chars()[start..end]`.
    pub text: String,
    pub score: f32,
}

/// Map each token's raw UTF-8 byte piece in `escaped_state` to `(char_start, char_end)` Unicode
/// scalar indices. Handles multi-byte UTF-8 characters split across BPE tokens cleanly.
pub fn map_token_char_offsets(escaped_state: &str, token_bytes: &[&[u8]]) -> Vec<(usize, usize)> {
    let total_bytes = escaped_state.len();
    let total_chars = escaped_state.chars().count();
    // Build byte-offset -> char-index lookup tables:
    // `byte_to_char_start[b]` = char index owning byte `b` (for start of span).
    // `byte_to_char_end[b]` = char index immediately after bytes `0..b` (for exclusive end of span).
    let mut byte_to_char_start = vec![total_chars; total_bytes + 1];
    let mut byte_to_char_end = vec![0usize; total_bytes + 1];
    for (ci, (bi, ch)) in escaped_state.char_indices().enumerate() {
        let len = ch.len_utf8();
        for b in bi..bi + len {
            byte_to_char_start[b] = ci;
            byte_to_char_end[b + 1] = ci + 1;
        }
    }
    byte_to_char_end[total_bytes] = total_chars;

    let mut out = Vec::with_capacity(token_bytes.len());
    let mut cur_byte = 0usize;
    for piece in token_bytes {
        let b0 = cur_byte.min(total_bytes);
        let b1 = (cur_byte + piece.len()).min(total_bytes);
        cur_byte += piece.len();
        let c0 = byte_to_char_start[b0];
        let c1 = if b1 > b0 {
            byte_to_char_end[b1].max(c0)
        } else {
            c0
        };
        out.push((c0, c1));
    }
    out
}

/// Convert raw token spans `(tok_start, tok_end, score)` to trimmed, deduplicated, sorted
/// Unicode character-offset `LocateSpan`s into `state`.
pub fn resolve_spans(
    state: &str,
    token_offsets: &[(usize, usize)],
    raw_spans: &[(usize, usize, f32)],
) -> Vec<LocateSpan> {
    let chars: Vec<char> = state.chars().collect();
    let n_chars = chars.len();
    let mut best: BTreeMap<(usize, usize), f32> = BTreeMap::new();
    for &(first, last, score) in raw_spans {
        if first >= token_offsets.len() || last >= token_offsets.len() || last < first {
            continue;
        }
        let mut a = token_offsets[first].0.min(n_chars);
        let mut b = token_offsets[last].1.min(n_chars);
        while a < b && chars[a].is_whitespace() {
            a += 1;
        }
        while b > a && chars[b - 1].is_whitespace() {
            b -= 1;
        }
        if a < b {
            best.entry((a, b))
                .and_modify(|prev| {
                    if score > *prev {
                        *prev = score;
                    }
                })
                .or_insert(score);
        }
    }
    best.into_iter()
        .map(|((start, end), score)| LocateSpan {
            start,
            end,
            text: chars[start..end].iter().collect(),
            score,
        })
        .collect()
}

/// Pure-Rust F32 CPU reference oracle for `pplx-decider-v4` with Locate LoRA enabled.
pub struct PplxLocateCpu {
    pub cfg: PplxDeciderConfig,
    pub loc_cfg: LocateConfig,
}

impl PplxLocateCpu {
    pub fn new(cfg: PplxDeciderConfig, loc_cfg: LocateConfig) -> Self {
        Self { cfg, loc_cfg }
    }

    /// Evaluate packed embeddings `[batch.n_tokens(), n_embd]` with LoRA from `adapter_path`
    /// and return `[gather_positions.len() * n_embd]` F32 post-`output_norm` hidden states.
    pub fn eval_hidden_with_lora(
        &self,
        g: &Gguf,
        adapter_path: &Path,
        embeds_f32: &[f32],
        batch: &PackedPplxBatch,
        gather_positions: &[u32],
    ) -> Result<Vec<f32>> {
        let st = Safetensors::open_file(adapter_path)?;
        let q = &self.cfg.qwen35;
        let n_tok = batch.n_tokens();
        let e = q.n_embd as usize;
        let rank = self.loc_cfg.rank;
        let scale = self.loc_cfg.scale() as f64;
        ensure!(embeds_f32.len() == n_tok * e, "embeds len mismatch");

        let ds = q.d_state as usize;
        let nk = q.n_group as usize;
        let nv = q.dt_rank as usize;
        let kd = q.key_dim() as usize;
        let vd = q.d_inner as usize;
        let cd = q.conv_dim() as usize;
        let ck = q.conv_kernel as usize;
        let hd = q.head_dim as usize;
        let nh = q.head_count as usize;
        let nkv = q.head_count_kv as usize;

        let v_head_map: Vec<usize> = (0..nv).map(|hv| gdn_hf_from_gguf(hv, nk, nv)).collect();
        let qkv_row_map: Vec<usize> = (0..2 * kd)
            .chain(v_head_map.iter().flat_map(|&src_hv| (0..ds).map(move |j| 2 * kd + src_hv * ds + j)))
            .collect();
        let z_row_map: Vec<usize> = v_head_map
            .iter()
            .flat_map(|&src_hv| (0..ds).map(move |j| src_hv * ds + j))
            .collect();

        let read_1d = |name: &str| -> Result<Vec<f32>> {
            let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
            let ne: usize = t.dims.iter().product::<u64>() as usize;
            let canon = Canonical::from_ggml(t.ty.context("ty")?).context("canon")?;
            let mut out = vec![0.0f32; ne];
            dequant_row(canon, g.tensor_bytes(name)?, &mut out);
            Ok(out)
        };
        let mm_gguf = |name: &str, xs: &[f32]| -> Result<Vec<f32>> {
            let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
            let k = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let canon = Canonical::from_ggml(t.ty.context("ty")?).context("canon")?;
            let rb = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
            let raw = g.tensor_bytes(name)?;
            let mut w = vec![0.0f32; k];
            let mut out = vec![0.0f32; n_tok * rows];
            for r in 0..rows {
                dequant_row(canon, &raw[r * rb..(r + 1) * rb], &mut w);
                for ti in 0..n_tok {
                    let x = &xs[ti * k..(ti + 1) * k];
                    let mut s = 0.0f64;
                    for j in 0..k {
                        s += w[j] as f64 * x[j] as f64;
                    }
                    out[ti * rows + r] = s as f32;
                }
            }
            Ok(out)
        };
        let add_lora = |out: &mut [f32],
                        out_stride: usize,
                        col_off: usize,
                        xs: &[f32],
                        in_dim: usize,
                        hf_base: &str,
                        b_row_map: Option<&[usize]>,
                        a_col_block_map: Option<&[usize]>|
         -> Result<()> {
            let (_, mut la) = read_st_f32(&st, &format!("language_model.{hf_base}.lora_a"))?;
            let (bs, mut lb) = read_st_f32(&st, &format!("language_model.{hf_base}.lora_b"))?;
            let out_dim = bs[0];
            if let Some(cmap) = a_col_block_map {
                la = permute_col_blocks_f32(&la, rank, nv, ds, cmap);
            }
            if let Some(rmap) = b_row_map {
                lb = permute_rows_f32(&lb, rank, rmap);
            }
            // tmp = xs @ A^T -> [n_tok, rank]
            let mut tmp = vec![0.0f64; n_tok * rank];
            for ti in 0..n_tok {
                let x = &xs[ti * in_dim..(ti + 1) * in_dim];
                for r in 0..rank {
                    let arow = &la[r * in_dim..(r + 1) * in_dim];
                    let mut s = 0.0f64;
                    for j in 0..in_dim {
                        s += x[j] as f64 * arow[j] as f64;
                    }
                    tmp[ti * rank + r] = s;
                }
            }
            // out += tmp @ B^T * scale
            for ti in 0..n_tok {
                let tvec = &tmp[ti * rank..(ti + 1) * rank];
                let dst = &mut out[ti * out_stride + col_off..ti * out_stride + col_off + out_dim];
                for o in 0..out_dim {
                    let brow = &lb[o * rank..(o + 1) * rank];
                    let mut s = 0.0f64;
                    for r in 0..rank {
                        s += tvec[r] * brow[r] as f64;
                    }
                    dst[o] += (s * scale) as f32;
                }
            }
            Ok(())
        };

        let rms_norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
            let inv = ((ss / x.len() as f64) + q.rms_eps as f64).sqrt().recip() as f32;
            x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let softplus = |v: f32| if v > 20.0 { v } else { (1.0 + v.exp()).ln() };

        let mut gdn_ranges: Vec<(usize, usize)> = Vec::new();
        for i in 0..batch.gdn_seg_starts.len() {
            let s = batch.gdn_seg_starts[i];
            let end = if i + 1 < batch.gdn_seg_starts.len() { batch.gdn_seg_starts[i + 1] } else { n_tok };
            gdn_ranges.push((s, end));
        }

        let mut h = embeds_f32.to_vec();
        for il in 0..q.n_layer() as usize {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let an_w = read_1d(&pfx("attn_norm.weight"))?;
            let mut xn = vec![0.0f32; n_tok * e];
            for ti in 0..n_tok {
                xn[ti * e..(ti + 1) * e].copy_from_slice(&rms_norm(&h[ti * e..(ti + 1) * e], &an_w));
            }

            let sub = if q.is_recr[il] {
                let (mut qkv_all, mut z_all) = if g.tensors.iter().any(|t| t.name == pfx("attn_qkv_gate.weight")) {
                    let qz = mm_gguf(&pfx("attn_qkv_gate.weight"), &xn)?;
                    let stride = cd + vd;
                    let mut qkv = vec![0.0f32; n_tok * cd];
                    let mut z = vec![0.0f32; n_tok * vd];
                    for ti in 0..n_tok {
                        qkv[ti * cd..(ti + 1) * cd].copy_from_slice(&qz[ti * stride..ti * stride + cd]);
                        z[ti * vd..(ti + 1) * vd].copy_from_slice(&qz[ti * stride + cd..(ti + 1) * stride]);
                    }
                    (qkv, z)
                } else {
                    (mm_gguf(&pfx("attn_qkv.weight"), &xn)?, mm_gguf(&pfx("attn_gate.weight"), &xn)?)
                };
                add_lora(&mut qkv_all, cd, 0, &xn, e, &format!("layers.{il}.linear_attn.in_proj_qkv"), Some(&qkv_row_map), None)?;
                add_lora(&mut z_all, vd, 0, &xn, e, &format!("layers.{il}.linear_attn.in_proj_z"), Some(&z_row_map), None)?;

                let (mut beta_all, mut alpha_all) = if g.tensors.iter().any(|t| t.name == pfx("ssm_beta_alpha.weight")) {
                    let ba = mm_gguf(&pfx("ssm_beta_alpha.weight"), &xn)?;
                    let stride = 2 * nv;
                    let mut beta = vec![0.0f32; n_tok * nv];
                    let mut alpha = vec![0.0f32; n_tok * nv];
                    for ti in 0..n_tok {
                        beta[ti * nv..(ti + 1) * nv].copy_from_slice(&ba[ti * stride..ti * stride + nv]);
                        alpha[ti * nv..(ti + 1) * nv].copy_from_slice(&ba[ti * stride + nv..(ti + 1) * stride]);
                    }
                    (beta, alpha)
                } else {
                    (mm_gguf(&pfx("ssm_beta.weight"), &xn)?, mm_gguf(&pfx("ssm_alpha.weight"), &xn)?)
                };
                add_lora(&mut beta_all, nv, 0, &xn, e, &format!("layers.{il}.linear_attn.in_proj_b"), Some(&v_head_map), None)?;
                add_lora(&mut alpha_all, nv, 0, &xn, e, &format!("layers.{il}.linear_attn.in_proj_a"), Some(&v_head_map), None)?;

                let dt = read_1d(&pfx("ssm_dt.bias"))?;
                let ssm_a = read_1d(&pfx("ssm_a"))?;
                let conv_w = read_1d(&pfx("ssm_conv1d.weight"))?;
                let ssm_norm = read_1d(&pfx("ssm_norm.weight"))?;
                let mut gdn_out_all = vec![0.0f32; n_tok * vd];
                let d_scale = (ds as f32).sqrt().recip();

                let run_range = |start: usize, end: usize, hist: &mut Vec<f32>, state: &mut Vec<f32>, out_all: &mut [f32]| {
                    for ti in start..end {
                        let qkv_raw = &qkv_all[ti * cd..(ti + 1) * cd];
                        let z = &z_all[ti * vd..(ti + 1) * vd];
                        let beta_raw = &beta_all[ti * nv..(ti + 1) * nv];
                        let alpha = &alpha_all[ti * nv..(ti + 1) * nv];
                        let mut conv_out = vec![0.0f32; cd];
                        for ch in 0..cd {
                            let mut acc = 0.0f32;
                            for k in 0..ck - 1 {
                                acc += hist[k * cd + ch] * conv_w[ch * ck + k];
                            }
                            acc += qkv_raw[ch] * conv_w[ch * ck + (ck - 1)];
                            conv_out[ch] = silu(acc);
                        }
                        for k in 0..ck - 2 {
                            let (dst, src) = hist.split_at_mut((k + 1) * cd);
                            dst[k * cd..(k + 1) * cd].copy_from_slice(&src[..cd]);
                        }
                        hist[(ck - 2) * cd..(ck - 1) * cd].copy_from_slice(qkv_raw);
                        for hk in 0..nk {
                            for base in [hk * ds, kd + hk * ds] {
                                let ss: f64 = conv_out[base..base + ds].iter().map(|&v| v as f64 * v as f64).sum();
                                let inv = (ss + q.rms_eps as f64).sqrt().recip() as f32;
                                for d in 0..ds { conv_out[base + d] *= inv; }
                            }
                        }
                        let out_tok = &mut out_all[ti * vd..(ti + 1) * vd];
                        for hv in 0..nv {
                            let hk = hv % nk;
                            let decay = (ssm_a[hv] * softplus(alpha[hv] + dt[hv])).exp();
                            let beta = sigmoid(beta_raw[hv]);
                            let qh = &conv_out[hk * ds..(hk + 1) * ds];
                            let kh = &conv_out[kd + hk * ds..kd + (hk + 1) * ds];
                            let vh = &conv_out[2 * kd + hv * ds..2 * kd + (hv + 1) * ds];
                            let sb = hv * ds * ds;
                            for j in 0..ds {
                                let row = &mut state[sb + j * ds..sb + (j + 1) * ds];
                                let mut dot_k = 0.0f64;
                                for i in 0..ds {
                                    row[i] *= decay;
                                    dot_k += row[i] as f64 * kh[i] as f64;
                                }
                                let delta = (vh[j] - dot_k as f32) * beta;
                                let mut dot_q = 0.0f64;
                                for i in 0..ds {
                                    row[i] += kh[i] * delta;
                                    dot_q += row[i] as f64 * qh[i] as f64;
                                }
                                out_tok[hv * ds + j] = (dot_q as f32) * d_scale;
                            }
                            let normed = rms_norm(&out_tok[hv * ds..(hv + 1) * ds], &ssm_norm);
                            for j in 0..ds {
                                out_tok[hv * ds + j] = normed[j] * silu(z[hv * ds + j]);
                            }
                        }
                    }
                };

                if batch.isolated {
                    let mut ctx_hist = vec![0.0f32; (ck - 1) * cd];
                    let mut ctx_state = vec![0.0f32; nv * ds * ds];
                    if batch.gdn_ctx_len > 0 {
                        run_range(0, batch.gdn_ctx_len, &mut ctx_hist, &mut ctx_state, &mut gdn_out_all);
                    }
                    for &(s, end) in &gdn_ranges {
                        let mut sh = ctx_hist.clone();
                        let mut ss = ctx_state.clone();
                        run_range(s, end, &mut sh, &mut ss, &mut gdn_out_all);
                    }
                } else {
                    for &(s, end) in &gdn_ranges {
                        let mut sh = vec![0.0f32; (ck - 1) * cd];
                        let mut ss = vec![0.0f32; nv * ds * ds];
                        run_range(s, end, &mut sh, &mut ss, &mut gdn_out_all);
                    }
                }
                let mut out = mm_gguf(&pfx("ssm_out.weight"), &gdn_out_all)?;
                add_lora(&mut out, e, 0, &gdn_out_all, vd, &format!("layers.{il}.linear_attn.out_proj"), None, Some(&v_head_map))?;
                out
            } else {
                let mut qg_all = mm_gguf(&pfx("attn_q.weight"), &xn)?;
                let mut k_all = mm_gguf(&pfx("attn_k.weight"), &xn)?;
                let mut v_all = mm_gguf(&pfx("attn_v.weight"), &xn)?;
                add_lora(&mut qg_all, 2 * nh * hd, 0, &xn, e, &format!("layers.{il}.self_attn.q_proj"), None, None)?;
                add_lora(&mut k_all, nkv * hd, 0, &xn, e, &format!("layers.{il}.self_attn.k_proj"), None, None)?;
                add_lora(&mut v_all, nkv * hd, 0, &xn, e, &format!("layers.{il}.self_attn.v_proj"), None, None)?;

                let qnw = read_1d(&pfx("attn_q_norm.weight"))?;
                let knw = read_1d(&pfx("attn_k_norm.weight"))?;
                let mut q_all = vec![0.0f32; n_tok * nh * hd];
                let mut gate_all = vec![0.0f32; n_tok * nh * hd];
                for ti in 0..n_tok {
                    let pos = batch.mrope_pos[ti];
                    for hi in 0..nh {
                        let b = ti * nh * 2 * hd + hi * 2 * hd;
                        let q_dst = &mut q_all[(ti * nh + hi) * hd..(ti * nh + hi + 1) * hd];
                        q_dst.copy_from_slice(&rms_norm(&qg_all[b..b + hd], &qnw));
                        apply_partial_imrope_cpu(q_dst, pos, q.rope_dims as usize, q.rope_sections, q.rope_base);
                        gate_all[(ti * nh + hi) * hd..(ti * nh + hi + 1) * hd]
                            .copy_from_slice(&qg_all[b + hd..b + 2 * hd]);
                    }
                    for kh in 0..nkv {
                        let k_dst = &mut k_all[(ti * nkv + kh) * hd..(ti * nkv + kh + 1) * hd];
                        let kn = rms_norm(k_dst, &knw);
                        k_dst.copy_from_slice(&kn);
                        apply_partial_imrope_cpu(k_dst, pos, q.rope_dims as usize, q.rope_sections, q.rope_base);
                    }
                }
                let gqa = nh / nkv;
                let a_scale = (hd as f64).sqrt().recip();
                let mut attn_out = vec![0.0f32; n_tok * nh * hd];
                for seg in &batch.attn_segments {
                    let spans = [(seg.k0_start as usize, seg.k0_end as usize), (seg.k1_start as usize, seg.k1_end as usize)];
                    for qi in seg.q_start as usize..seg.q_end as usize {
                        for hi in 0..nh {
                            let kh = hi / gqa;
                            let qv = &q_all[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                            let mut scores = Vec::new();
                            let mut mx = f64::NEG_INFINITY;
                            for &(ks, ke) in &spans {
                                for ki in ks..ke {
                                    let kv = &k_all[(ki * nkv + kh) * hd..(ki * nkv + kh + 1) * hd];
                                    let d: f64 = qv.iter().zip(kv.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
                                    let sc = d * a_scale;
                                    mx = mx.max(sc);
                                    scores.push((ki, sc));
                                }
                            }
                            let mut denom = 0.0f64;
                            let mut acc = vec![0.0f64; hd];
                            for &(ki, sc) in &scores {
                                let p = (sc - mx).exp();
                                denom += p;
                                let vv = &v_all[(ki * nkv + kh) * hd..(ki * nkv + kh + 1) * hd];
                                for j in 0..hd { acc[j] += p * vv[j] as f64; }
                            }
                            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                            let dst = &mut attn_out[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                            let gv = &gate_all[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                            for j in 0..hd { dst[j] = (acc[j] * inv) as f32 * sigmoid(gv[j]); }
                        }
                    }
                }
                let mut out = mm_gguf(&pfx("attn_output.weight"), &attn_out)?;
                add_lora(&mut out, e, 0, &attn_out, nh * hd, &format!("layers.{il}.self_attn.o_proj"), None, None)?;
                out
            };

            for i in 0..n_tok * e { h[i] += sub[i]; }

            let pn_w = read_1d(&pfx("post_attention_norm.weight"))?;
            let mut x2 = vec![0.0f32; n_tok * e];
            for ti in 0..n_tok {
                x2[ti * e..(ti + 1) * e].copy_from_slice(&rms_norm(&h[ti * e..(ti + 1) * e], &pn_w));
            }
            let n_ff = match q.ffn {
                crate::qwen35::Qwen35Ffn::Dense { n_ff } => n_ff as usize,
                _ => bail!("pplx-decider-v4 requires dense FFN"),
            };
            let mut fg = mm_gguf(&pfx("ffn_gate.weight"), &x2)?;
            let mut fu = mm_gguf(&pfx("ffn_up.weight"), &x2)?;
            add_lora(&mut fg, n_ff, 0, &x2, e, &format!("layers.{il}.mlp.gate_proj"), None, None)?;
            add_lora(&mut fu, n_ff, 0, &x2, e, &format!("layers.{il}.mlp.up_proj"), None, None)?;
            let mut ffn_mid = vec![0.0f32; fg.len()];
            for i in 0..fg.len() { ffn_mid[i] = silu(fg[i]) * fu[i]; }
            let mut ffn_out = mm_gguf(&pfx("ffn_down.weight"), &ffn_mid)?;
            add_lora(&mut ffn_out, e, 0, &ffn_mid, n_ff, &format!("layers.{il}.mlp.down_proj"), None, None)?;
            for i in 0..n_tok * e { h[i] += ffn_out[i]; }
        }

        let out_nw = read_1d("output_norm.weight")?;
        let mut out = Vec::with_capacity(gather_positions.len() * e);
        for &pos in gather_positions {
            let pi = pos as usize;
            out.extend_from_slice(&rms_norm(&h[pi * e..(pi + 1) * e], &out_nw));
        }
        Ok(out)
    }
}
