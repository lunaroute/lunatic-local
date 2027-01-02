//! Cross-request exact F16 K/V cache for Nemotron Decision's `StateSeesNoQuestions` packing.
//!
//! The state segment in that packing attends only to itself, so its per-layer K/V rows are
//! independent of the question suffixes. This module owns the cache storage and the exact
//! packing-metadata parser; the GPU graph hooks live in `nemotron_decision_gpu`.

use crate::nemotron_decision::{DecisionSegment, NemotronDecisionConfig};
use anyhow::Result;
use gguf::Gguf;
use sidecar::Sidecar;
use vk::{Buf, Gpu};

/// Bump when the cached tensor layout, kernel math, or packing interpretation changes.
pub(crate) const STATE_CACHE_KERNEL_VERSION: u32 = 2;
pub(crate) const STATE_CACHE_LAYOUT_SHARED: u8 = 1;

/// Exact identity of a cached state. State token IDs and positions must match verbatim; the model
/// fingerprint covers checkpoint/sidecar identity, config, precision and kernel version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StateCacheKey {
    pub(crate) fingerprint: u64,
    pub(crate) kernel_version: u32,
    pub(crate) layout: u8,
    pub(crate) state_ids: Vec<u32>,
    pub(crate) state_positions: Vec<u32>,
}

/// Single-entry cache of exact F16 K/V rows for one state under the shared layout.
pub(crate) struct DecisionStateKvCache {
    key: Option<StateCacheKey>,
    k: Vec<Buf>,
    v: Vec<Buf>,
    state_len: usize,
    bytes: u64,
    generation: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
}

impl DecisionStateKvCache {
    pub(crate) fn new() -> Self {
        Self {
            key: None,
            k: Vec::new(),
            v: Vec::new(),
            state_len: 0,
            bytes: 0,
            generation: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn state_len(&self) -> usize {
        self.state_len
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.k.len()
    }

    pub(crate) fn has_entry(&self) -> bool {
        self.key.is_some()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn matches_parts(
        &self,
        fingerprint: u64,
        kernel_version: u32,
        layout: u8,
        state_ids: &[u32],
        state_positions: &[u32],
    ) -> bool {
        match &self.key {
            Some(key) => {
                key.fingerprint == fingerprint
                    && key.kernel_version == kernel_version
                    && key.layout == layout
                    && key.state_ids == state_ids
                    && key.state_positions == state_positions
            }
            None => false,
        }
    }

    pub(crate) fn layer_k(&self, layer: usize) -> &Buf {
        &self.k[layer]
    }

    pub(crate) fn layer_v(&self, layer: usize) -> &Buf {
        &self.v[layer]
    }

    pub(crate) fn record_hit(&mut self) {
        self.hits = self.hits.saturating_add(1);
    }

    /// Exact bytes for all per-layer K/V buffers of `state_len` tokens.
    pub(crate) fn cache_bytes(cfg: &NemotronDecisionConfig, state_len: usize) -> u64 {
        let kvd = cfg.kv_dim() as u64;
        let k_bytes = (state_len as u64).saturating_mul(kvd / 2).saturating_mul(4);
        k_bytes
            .max(4)
            .saturating_mul(2)
            .saturating_mul(cfg.n_layer as u64)
    }

    /// Drop the cached state and bump generation so any recorded command referencing its buffers
    /// is rebuilt before use.
    pub(crate) fn clear(&mut self) {
        if self.key.is_some() || !self.k.is_empty() || !self.v.is_empty() {
            self.generation = self.generation.wrapping_add(1);
        }
        self.key = None;
        self.k.clear();
        self.v.clear();
        self.state_len = 0;
        self.bytes = 0;
    }

    /// Replace the cache with exact per-layer K/V buffers for `state_len`. The old buffers are
    /// released first; the caller must have passed the 95% fit guard before calling.
    pub(crate) fn allocate(
        &mut self,
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        key: StateCacheKey,
        state_len: usize,
    ) -> Result<()> {
        self.clear();
        let kvd = cfg.kv_dim() as usize;
        // `i_k16`/`i_v16` rows are `kvd / 2` u32 words = `kvd * 2` bytes.
        let per_layer_bytes = ((state_len * (kvd / 2)) * 4).max(4) as u64;
        let n_layer = cfg.n_layer as usize;
        let mut k = Vec::with_capacity(n_layer);
        let mut v = Vec::with_capacity(n_layer);
        let mut bytes = 0u64;
        for _ in 0..n_layer {
            let kb = gpu.alloc(per_layer_bytes)?;
            let vb = gpu.alloc(per_layer_bytes)?;
            bytes = bytes.saturating_add(kb.size).saturating_add(vb.size);
            k.push(kb);
            v.push(vb);
        }
        self.k = k;
        self.v = v;
        self.state_len = state_len;
        self.bytes = bytes;
        self.key = Some(key);
        self.generation = self.generation.wrapping_add(1);
        self.misses = self.misses.saturating_add(1);
        Ok(())
    }
}

/// Stable fingerprint of model/sidecar identity, config, precision and cache kernel version.
/// It is captured once when the engine is constructed and included in every cache key.
pub(crate) fn state_cache_fingerprint(g: &Gguf, cfg: &NemotronDecisionConfig, sc: &Sidecar) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    mix(format!("{}", g.path.display()).as_bytes());
    let hdr = sc.header();
    mix(&hdr.src_sha256);
    mix(&hdr.src_size.to_le_bytes());
    mix(&hdr.src_mtime_ns.to_le_bytes());
    mix(&STATE_CACHE_KERNEL_VERSION.to_le_bytes());
    mix(&cfg.n_layer.to_le_bytes());
    mix(&cfg.n_embd.to_le_bytes());
    mix(&cfg.n_ff.to_le_bytes());
    mix(&cfg.n_head.to_le_bytes());
    mix(&cfg.n_kv.to_le_bytes());
    mix(&cfg.head_dim.to_le_bytes());
    mix(&cfg.vocab_size.to_le_bytes());
    mix(&cfg.ctx_len.to_le_bytes());
    mix(&cfg.rms_eps.to_bits().to_le_bytes());
    mix(&[u8::from(cfg.is_causal)]);
    mix(&cfg.rope_dims.to_le_bytes());
    mix(&cfg.rope_base.to_bits().to_le_bytes());
    mix(&[u8::from(cfg.is_yarn)]);
    mix(&cfg.rope_scaling_factor.to_bits().to_le_bytes());
    mix(&cfg.rope_orig_ctx.to_le_bytes());
    mix(&cfg.yarn_beta_fast.to_bits().to_le_bytes());
    mix(&cfg.yarn_beta_slow.to_bits().to_le_bytes());
    mix(&cfg.yarn_log_mul.to_bits().to_le_bytes());
    mix(&cfg.attn_temp_scale.to_bits().to_le_bytes());
    match cfg.state_end_token_id {
        Some(id) => {
            mix(&[1]);
            mix(&id.to_le_bytes());
        }
        None => mix(&[0]),
    }
    mix(&cfg.readout_token_id.to_le_bytes());
    mix(&cfg.temp_choice.to_bits().to_le_bytes());
    mix(&cfg.temp_score.to_bits().to_le_bytes());
    mix(&cfg.temp_noul.to_bits().to_le_bytes());
    for label in &cfg.labels {
        mix(label.as_bytes());
        mix(&[0]);
    }
    h
}

/// Parsed canonical packing metadata for a `StateSeesNoQuestions` batched request.
#[derive(Debug, Clone)]
pub(crate) struct SharedStatePlan {
    pub(crate) state_len: usize,
    pub(crate) suffix_len: usize,
    /// Question-only segments with local q and split-source k indices: state K/V rows are
    /// `0..state_len` in the cache buffers and each segment's suffix rows are `q_start..q_end` in
    /// the suffix-local K/V buffers.
    pub(crate) suffix_segments: Vec<DecisionSegment>,
    pub(crate) suffix_readouts: Vec<u32>,
}

/// Parse the exact segment descriptors produced by `pack_decision_batch` for
/// `DecisionAttnLayoutKind::StateSeesNoQuestions`. Returns `None` for the default layout,
/// `StateSeesAllQuestions`, or any non-canonical segment geometry.
///
/// This reads the packing metadata only:
/// - segment 0 is the state self-attention segment `q=[0,s), k0=[0,s), k1=empty`;
/// - segments 1.. are sequential question segments `q=[s+off, s+off+len)`,
///   `k0=[0,s)`, `k1=q`.
pub(crate) fn detect_shared_state_plan(
    input_ids: &[u32],
    position_ids: &[u32],
    segments: &[DecisionSegment],
    readout_positions: &[u32],
) -> Option<SharedStatePlan> {
    let n_tok = input_ids.len();
    if n_tok == 0 || position_ids.len() != n_tok || segments.len() < 2 || readout_positions.is_empty() {
        return None;
    }
    let state = segments[0];
    let state_len = state.q_end as usize;
    if state.q_start != 0
        || state_len == 0
        || state_len >= n_tok
        || state.k0_start != 0
        || state.k0_end as usize != state_len
        || state.k1_start != 0
        || state.k1_end != 0
    {
        return None;
    }
    let mut cursor = state_len;
    let mut suffix_segments = Vec::with_capacity(segments.len() - 1);
    for seg in &segments[1..] {
        let qs = seg.q_start as usize;
        let qe = seg.q_end as usize;
        if qs != cursor || qe <= qs || qe > n_tok {
            return None;
        }
        if seg.k0_start != 0 || seg.k0_end as usize != state_len || seg.k1_start != seg.q_start || seg.k1_end != seg.q_end {
            return None;
        }
        suffix_segments.push(DecisionSegment::new(
            (qs - state_len) as u32,
            (qe - state_len) as u32,
            0,
            state_len as u32,
            (qs - state_len) as u32,
            (qe - state_len) as u32,
        ));
        cursor = qe;
    }
    if cursor != n_tok {
        return None;
    }
    let mut suffix_readouts = Vec::with_capacity(readout_positions.len());
    for &ro in readout_positions {
        let r = ro as usize;
        if r < state_len || r >= n_tok {
            return None;
        }
        suffix_readouts.push(ro - state_len as u32);
    }
    Some(SharedStatePlan {
        state_len,
        suffix_len: n_tok - state_len,
        suffix_segments,
        suffix_readouts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemotron_decision::pack_decision_batch;
    use crate::nemotron_decision::DecisionAttnLayoutKind;

    #[test]
    fn shared_plan_matches_only_shared_layout() {
        let state: Vec<u32> = (1..=16).collect();
        let qa: Vec<u32> = vec![101, 102, 103];
        let qb: Vec<u32> = vec![201, 202, 203, 204];
        let qs = [qa.as_slice(), qb.as_slice()];

        let (ids, pos, segs, ros) =
            pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state, &qs);
        let plan = detect_shared_state_plan(&ids, &pos, &segs, &ros).expect("shared plan");
        assert_eq!(plan.state_len, state.len());
        assert_eq!(plan.suffix_len, 7);
        assert_eq!(plan.suffix_segments.len(), 2);
        assert_eq!(plan.suffix_segments[0].q_start, 0);
        assert_eq!(plan.suffix_segments[0].q_end, 3);
        assert_eq!(plan.suffix_segments[0].k0_start, 0);
        assert_eq!(plan.suffix_segments[0].k0_end, state.len() as u32);
        assert_eq!(plan.suffix_segments[0].k1_start, 0);
        assert_eq!(plan.suffix_segments[0].k1_end, 3);
        assert_eq!(plan.suffix_segments[1].k1_start, 3);
        assert_eq!(plan.suffix_segments[1].k1_end, 7);
        assert_eq!(plan.suffix_segments[1].q_start, 3);
        assert_eq!(plan.suffix_segments[1].q_end, 7);
        assert_eq!(plan.suffix_readouts, vec![2, 6]);

        for layout in [
            DecisionAttnLayoutKind::StateSeesOwnQuestion,
            DecisionAttnLayoutKind::StateSeesAllQuestions,
        ] {
            let (ids, pos, segs, ros) = pack_decision_batch(layout, &state, &qs);
            assert!(detect_shared_state_plan(&ids, &pos, &segs, &ros).is_none());
        }

        // Non-canonical segment geometry and state-readout readouts must not cache.
        let mut bad_k = segs.clone();
        bad_k[1].k0_end -= 1;
        assert!(detect_shared_state_plan(&ids, &pos, &bad_k, &ros).is_none());
        let mut bad_q = segs.clone();
        bad_q[2].q_start += 1;
        assert!(detect_shared_state_plan(&ids, &pos, &bad_q, &ros).is_none());
        let mut bad_state_k1 = segs.clone();
        bad_state_k1[0].k1_start = 0;
        bad_state_k1[0].k1_end = 1;
        assert!(detect_shared_state_plan(&ids, &pos, &bad_state_k1, &ros).is_none());
        assert!(detect_shared_state_plan(&ids, &pos, &segs, &[1]).is_none());
        assert!(detect_shared_state_plan(&ids, &pos, &segs, &[(state.len() + 3) as u32]).is_some());
    }

    #[test]
    fn decision_state_cache_byte_formula() {
        let cfg = NemotronDecisionConfig {
            n_layer: 34,
            n_embd: 4096,
            n_ff: 14336,
            n_head: 32,
            n_kv: 8,
            head_dim: 128,
            vocab_size: 131072,
            ctx_len: 131072,
            rms_eps: 1e-5,
            is_causal: false,
            rope_dims: 128,
            rope_base: 1000000.0,
            is_yarn: true,
            rope_scaling_factor: 1.0,
            rope_orig_ctx: 32768,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_log_mul: 1.0,
            attn_temp_scale: 0.1,
            state_end_token_id: None,
            readout_token_id: 100,
            labels: Vec::new(),
            temp_choice: 1.0,
            temp_score: 1.0,
            temp_noul: 1.0,
        };
        assert_eq!(cfg.kv_dim(), 1024);
        // 32K state: 34 layers * 2 (K,V) * 32512 * (1024/2) * 4 bytes = 4.22 GiB.
        assert_eq!(DecisionStateKvCache::cache_bytes(&cfg, 32512), 4_527_751_168);
        assert_eq!(DecisionStateKvCache::cache_bytes(&cfg, 0), 34 * 2 * 4);
    }
}
