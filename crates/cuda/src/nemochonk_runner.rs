//! Native `sm_120a` Blackwell (`RTX PRO 6000`) CUDA inference engine for
//! `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 / ML5):
//!   - 40 folded hybrid blocks (`32` 3-Householder `GDP` + `8` `DSA` `fp8_ds_mla` Sparse-MQA,
//!     `4` Dense `ClampedReLU2` FFNs + `28` `512`-expert `MXFP4` Latent `ShortcutMoE`s)
//!   - Dual-stream `ShortcutMoE || Mixer` overlap (`stream_main` + `stream_moe` via `CU_EVENT_DISABLE_TIMING`)
//!   - CUDA-Graphed `M = 1` decode (bucketed by `2048`-token DSA indexer horizon)
//!   - Depth-3 `MTP` (`mtp_layers.0`) speculative decoding (`M = 4` target verify + zero-recompute
//!     register-checkpoint `DtoD` `GDP` rollback + teacher-forced MTP KV refresh)
//!   - Draft-free `SuffixHashTable` / OpenAI `"prediction"` burst drafting & single-entry GPU prefix cache
//!   - Reproducible position-seeded on-GPU `T > 0` (`top_k`, `top_p`, `min_p`) sampling

use crate::host::inkling_sample_seed;
use crate::nemochonk_config::{NemoChonkConfig, NemoMixerKind};
use crate::nemochonk_tp::NemoTpShard;
use crate::nemochonk_weights::{
    NemoChonkWeights, NemoDsaGpu, NemoFfnGpu, NemoGdpGpu, NemoLatentMoEGpu, NemoLinear, NemoMixerGpu,
    NemoMtpGpu, NemoRoutedExpertsGpu,
};
use crate::params::*;
use crate::runner::{align256, env_flag, CudaOpts, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, Context as CudaContext, Device, DeviceBuffer, Event, Graph, GraphExec,
    Kernels, LaunchConfig, Sm, Stream,
};
use crate::tp::TpRankEndpoints;
use anyhow::{ensure, Context, Result};
use std::path::Path;

const MAX_SPEC_W: usize = 4; // cur_tok + 3 MTP / burst draft tokens
/// Rows up to this bound reduce the sharded shared-expert output and the routed latent in ONE fused
/// AllReduce (latency-bound regime); wider prefill rows use two separate collectives instead.
const MOE_FUSED_AR_MAX_M: usize = 64;
/// Minimum scored-key count before the TP ranks split the DSA indexer sequence.
const DSA_SHARD_MIN_SEQ: usize = 8192;
const DSA_SCORE_STRIP_M: usize = 128; // strip-mines `ws.dsa_scores` (`256 MiB` vs `8.00 GiB` @ 1M ctx!)
const DSA_PAR_TOPK_M: usize = 16; // 64-SM parallel `u16` top-k batch width (`4 MiB` L2-resident `hist16`)


/// `M == 1` down-projection kernel + rows/CTA for a routed-expert `.qsc` format (mirrors the
/// `nemotron_h` dispatch table). `None` falls back to CSR + the `dp4a` kernels.
fn qsc_moe_down_m1_kernel(c: quant::Canonical, inter: usize) -> Option<(&'static str, u32)> {
    use quant::Canonical::*;
    match c {
        Iq4Nl => Some(("qsc_moe_w2_iq4nl_m1_8l", 32)),
        Iq4Xs if (inter & 255) == 0 => Some(("qsc_moe_w2_iq4xs_m1_8l", 32)),
        Q5K if (inter & 255) == 0 => Some(("qsc_moe_w2_q5k_m1_8l", 32)),
        Q8 => Some(("qsc_moe_w2_q8_m1_8l", 32)),
        Q4_0 => Some(("qsc_moe_w2_q4_0_m1", 8)),
        Q5_0 => Some(("qsc_moe_w2_q5_0_m1", 8)),
        Q5_1 => Some(("qsc_moe_w2_q5_1_m1", 8)),
        Iq3S if (inter & 255) == 0 => Some(("qsc_moe_w2_iq3s_m1_8l", 32)),
        Iq3Xxs if (inter & 255) == 0 => Some(("qsc_moe_w2_iq3xxs_m1_8l", 32)),
        Iq2S if (inter & 255) == 0 => Some(("qsc_moe_w2_iq2s_m1_8l", 32)),
        Iq2Xs if (inter & 255) == 0 => Some(("qsc_moe_w2_iq2xs_m1_8l", 32)),
        Iq2Xxs if (inter & 255) == 0 => Some(("qsc_moe_w2_iq2xxs_m1_8l", 32)),
        Iq1S if (inter & 255) == 0 => Some(("qsc_moe_w2_iq1s_m1_8l", 32)),
        Iq1M if (inter & 255) == 0 => Some(("qsc_moe_w2_iq1m_m1_8l", 32)),
        Nvfp4 if (inter & 63) == 0 => Some(("qsc_moe_w2_nvfp4_m1_8l", 32)),
        Nvfp4 => Some(("qsc_moe_w2_nvfp4_m1", 8)),
        Q4K if (inter & 255) == 0 => Some(("qsc_moe_w2_q4k_m1", 8)),
        Q6K if (inter & 255) == 0 => Some(("qsc_moe_w2_q6k_m1", 8)),
        _ => None,
    }
}

/// Generic `dp4a` down-projection kernel (CSR layout, all formats via `qsc_unpack_sub16_s8`).
fn qsc_moe_down_dp4a_kernel(c: quant::Canonical, inter: usize) -> &'static str {
    use quant::Canonical::*;
    match c {
        Nvfp4 => "qsc_moe_w2_nvfp4_dp4a",
        Q4K if (inter & 255) == 0 => "qsc_moe_w2_q4k_dp4a",
        Q2K if (inter & 255) == 0 => "qsc_moe_w2_q2k_dp4a",
        Q3K if (inter & 255) == 0 => "qsc_moe_w2_q3k_dp4a",
        _ => "qsc_moe_w2_dp4a",
    }
}

/// Bit-identical 8-lane LPT down-projection for `<= 128` pairs (MTP / small prefills).
fn qsc_moe_down_lpt_kernel(c: quant::Canonical, inter: usize) -> Option<&'static str> {
    use quant::Canonical::*;
    Some(match c {
        Iq4Nl => "qsc_moe_w2_iq4nl_o1_8l_lpt",
        Iq4Xs if (inter & 255) == 0 => "qsc_moe_w2_iq4xs_o1_8l_lpt",
        Q5K if (inter & 255) == 0 => "qsc_moe_w2_q5k_o1_8l_lpt",
        Q8 => "qsc_moe_w2_q8_o1_8l_lpt",
        Iq3S if (inter & 255) == 0 => "qsc_moe_w2_iq3s_o1_8l_lpt",
        Iq3Xxs if (inter & 255) == 0 => "qsc_moe_w2_iq3xxs_o1_8l_lpt",
        Iq2S if (inter & 255) == 0 => "qsc_moe_w2_iq2s_o1_8l_lpt",
        Iq2Xs if (inter & 255) == 0 => "qsc_moe_w2_iq2xs_o1_8l_lpt",
        Iq2Xxs if (inter & 255) == 0 => "qsc_moe_w2_iq2xxs_o1_8l_lpt",
        Iq1S if (inter & 255) == 0 => "qsc_moe_w2_iq1s_o1_8l_lpt",
        Iq1M if (inter & 255) == 0 => "qsc_moe_w2_iq1m_o1_8l_lpt",
        Nvfp4 if (inter & 63) == 0 => "qsc_moe_w2_nvfp4_o1_8l_lpt",
        _ => return None,
    })
}

/// Where `NemoChonkCuda` loads its weights from: the consolidated HF checkpoint directory or a
/// `nemochonk` GGUF + resident `.qsc` sidecar.
enum NemoWeightSource<'a> {
    Dir(&'a Path),
    Gguf { path: &'a Path, mtp: Option<&'a Path> },
}

#[inline]
fn graph_seq_bucket(target_len: usize, max_ctx: usize) -> usize {
    let step = if target_len <= 32_768 {
        2048
    } else if target_len <= 262_144 {
        8192
    } else {
        32_768
    };
    (target_len.div_ceil(step) * step).min(max_ctx).max(1)
}

struct GdpStateSlot {
    state: DeviceBuffer,      // F32 [H, 64, 128]
    conv_state: DeviceBuffer, // BF16 [conv_dim, 3]
    /// Register-direct post-token checkpoints `[MAX_SPEC_W - 1, H, 64, 128]` written during `M in 2..=4` verify!
    state_ckpts: DeviceBuffer,
    /// Post-token conv checkpoints `[MAX_SPEC_W - 1, conv_dim, 3]` written during `M in 2..=4` verify!
    conv_ckpts: DeviceBuffer,
}

struct DsaCacheSlot {
    kv_cache: DeviceBuffer,  // [max_ctx, 528] u8 (fp8_ds_mla) or [max_ctx, 512] bf16
    idx_cache: DeviceBuffer, // [max_ctx, 132] u8
    fp8_kv: bool,
}

struct NemoGpuPrefixSlot {
    tokens: Vec<u32>,
    mtp_ready_pos: usize,
    pinned: bool,
    stamp: u64,
    gdp_states: Vec<DeviceBuffer>,
    gdp_convs: Vec<DeviceBuffer>,
    last_normed_h: DeviceBuffer, // BF16 [dim]
}

struct NemoPrefixRing {
    slots: Vec<NemoGpuPrefixSlot>,
    clock: u64,
    /// Exact token sequence currently occupying `dsa_slots[0..dsa_lineage.len()]` in VRAM.
    dsa_lineage: Vec<u32>,
}

impl NemoPrefixRing {
    fn alloc(ctx: &CudaContext, cfg: &NemoChonkConfig, gdp_slots: &[GdpStateSlot], num_slots: usize) -> Result<Self> {
        let mut slots = Vec::with_capacity(num_slots);
        let dim_bytes = (cfg.dim * 2).max(16);
        for _ in 0..num_slots {
            let mut gs = Vec::with_capacity(gdp_slots.len());
            let mut gc = Vec::with_capacity(gdp_slots.len());
            for g in gdp_slots {
                gs.push(DeviceBuffer::alloc(ctx, g.state.len())?);
                gc.push(DeviceBuffer::alloc(ctx, g.conv_state.len())?);
            }
            slots.push(NemoGpuPrefixSlot {
                tokens: Vec::new(),
                mtp_ready_pos: 0,
                pinned: false,
                stamp: 0,
                gdp_states: gs,
                gdp_convs: gc,
                last_normed_h: DeviceBuffer::alloc(ctx, dim_bytes)?,
            });
        }
        Ok(Self {
            slots,
            clock: 0,
            dsa_lineage: Vec::new(),
        })
    }

    fn clear(&mut self) {
        self.dsa_lineage.clear();
        for s in &mut self.slots {
            s.tokens.clear();
            s.mtp_ready_pos = 0;
            s.pinned = false;
            s.stamp = 0;
        }
    }

    fn unpin_all(&mut self) {
        for s in &mut self.slots {
            s.pinned = false;
        }
    }

    /// Truncate `dsa_lineage` before writing new tokens at `start..` and invalidate any slot
    /// whose positional `DSA` KV rows `>= start` are about to be overwritten.
    fn will_overwrite_from(&mut self, start: usize, new_tail: &[u32]) {
        let common = self
            .dsa_lineage
            .get(start..)
            .map_or(0, |old| old.iter().zip(new_tail.iter()).take_while(|(a, b)| a == b).count());
        let valid_until = start + common;
        if valid_until < self.dsa_lineage.len() {
            self.dsa_lineage.truncate(valid_until);
            for s in &mut self.slots {
                if s.tokens.len() > valid_until {
                    s.tokens.clear();
                    s.pinned = false;
                }
            }
        }
        if self.dsa_lineage.len() < start + new_tail.len() {
            let have = self.dsa_lineage.len() - start;
            self.dsa_lineage.extend_from_slice(&new_tail[have..]);
        }
    }

    /// Find the longest valid GPU ring slot that is a prefix of `prompt`.
    fn best_match(&mut self, prompt: &[u32]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None; // (len, idx)
        for (i, s) in self.slots.iter().enumerate() {
            let slen = s.tokens.len();
            if slen == 0 || slen > prompt.len() || slen > self.dsa_lineage.len() {
                continue;
            }
            if prompt[..slen] == s.tokens[..] && self.dsa_lineage[..slen] == s.tokens[..] {
                if best.is_none_or(|(bl, _)| slen > bl) {
                    best = Some((slen, i));
                }
            }
        }
        if let Some((_, idx)) = best {
            self.clock += 1;
            self.slots[idx].stamp = self.clock;
            Some(idx)
        } else {
            None
        }
    }

    fn pick_victim(&mut self, exact_tokens: &[u32]) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        if let Some(i) = self.slots.iter().position(|s| s.tokens == exact_tokens) {
            return Some(i);
        }
        if let Some(i) = self.slots.iter().position(|s| s.tokens.is_empty()) {
            return Some(i);
        }
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.pinned)
            .min_by_key(|(_, s)| s.stamp)
            .map(|(i, _)| i)
    }
}

/// Compact 2-way associative n-gram (`5`-gram + `4`-gram + `3`-gram) suffix table (`512 KiB`, L2-resident)
/// with exact token-span verification for zero-collision agentic context & `"prediction"` bursts.
struct NemoSuffixTable {
    buckets: Vec<[(u64, u32); 2]>,
    hist: Vec<u32>,
}

impl NemoSuffixTable {
    const MASK: usize = 16383;

    fn new() -> Self {
        Self {
            buckets: vec![[(0, 0); 2]; Self::MASK + 1],
            hist: Vec::with_capacity(16384),
        }
    }

    fn clear(&mut self) {
        self.hist.clear();
        for b in &mut self.buckets {
            *b = [(0, 0); 2];
        }
    }

    #[inline]
    fn h5(a: u32, b: u32, c: u32, d: u32, e: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(19).wrapping_add((c as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        h ^= (d as u64).rotate_left(31);
        h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93).wrapping_add(e as u64);
        (h ^ (h >> 32)) | 1
    }

    #[inline]
    fn h4(a: u32, b: u32, c: u32, d: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_add(c as u64);
        h ^= (d as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 31)) | 1
    }

    #[inline]
    fn h3(a: u32, b: u32, c: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (b as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = h.rotate_left(23).wrapping_add(c as u64);
        (h ^ (h >> 29)) | 1
    }

    #[inline]
    fn put(&mut self, key: u64, next_idx: u32) {
        let slot = &mut self.buckets[(key as usize) & Self::MASK];
        if slot[0].0 == key {
            slot[0].1 = next_idx;
        } else {
            slot[1] = slot[0];
            slot[0] = (key, next_idx);
        }
    }

    #[inline]
    fn get_verified(&self, key: u64, pat: &[u32]) -> Option<usize> {
        let slot = &self.buckets[(key as usize) & Self::MASK];
        for &(k, idx_u32) in slot {
            if k == key {
                let idx = idx_u32 as usize;
                let plen = pat.len();
                if idx >= plen && idx < self.hist.len() && self.hist[idx - plen..idx] == *pat {
                    return Some(idx);
                }
            }
        }
        None
    }

    fn ingest(&mut self, toks: &[u32]) {
        for &t in toks {
            let idx = self.hist.len() as u32;
            let n = self.hist.len();
            if n >= 5 {
                self.put(
                    Self::h5(
                        self.hist[n - 5],
                        self.hist[n - 4],
                        self.hist[n - 3],
                        self.hist[n - 2],
                        self.hist[n - 1],
                    ),
                    idx,
                );
            }
            if n >= 4 {
                self.put(
                    Self::h4(self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]),
                    idx,
                );
            }
            if n >= 3 {
                self.put(Self::h3(self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]), idx);
            }
            self.hist.push(t);
        }
    }

    /// Strict collision-verified `5`-gram lookup for automatic zero-cost agentic context bursting.
    fn propose_5gram(&self, cur_tok: u32, max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || self.hist.len() < 4 {
            return Vec::new();
        }
        let n = self.hist.len();
        let pat = [self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1], cur_tok];
        let Some(start) = self.get_verified(Self::h5(pat[0], pat[1], pat[2], pat[3], pat[4]), &pat) else {
            return Vec::new();
        };
        let end = (start + max_draft).min(self.hist.len());
        self.hist[start..end].to_vec()
    }

    fn propose(&self, cur_tok: u32, max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || self.hist.len() < 2 {
            return Vec::new();
        }
        let n = self.hist.len();
        let hit = self
            .propose_5gram_idx(cur_tok)
            .or_else(|| {
                (n >= 3).then(|| {
                    let p4 = [self.hist[n - 3], self.hist[n - 2], self.hist[n - 1], cur_tok];
                    self.get_verified(Self::h4(p4[0], p4[1], p4[2], p4[3]), &p4)
                })?
            })
            .or_else(|| {
                let p3 = [self.hist[n - 2], self.hist[n - 1], cur_tok];
                self.get_verified(Self::h3(p3[0], p3[1], p3[2]), &p3)
            });
        let Some(start) = hit else {
            return Vec::new();
        };
        let end = (start + max_draft).min(self.hist.len());
        self.hist[start..end].to_vec()
    }

    #[inline]
    fn propose_5gram_idx(&self, cur_tok: u32) -> Option<usize> {
        if self.hist.len() < 4 {
            return None;
        }
        let n = self.hist.len();
        let pat = [self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1], cur_tok];
        self.get_verified(Self::h5(pat[0], pat[1], pat[2], pat[3], pat[4]), &pat)
    }
}

struct NemoWorkspace {
    max_batch: usize,
    argmax_tiles: usize,         // local-vocab tiles per row for the fused argmax stage 1
    tok_ids: DeviceBuffer,       // i32 [max_batch]
    d_pos: DeviceBuffer,         // i32 [1]
    streams: DeviceBuffer,       // bf16 [max_batch, 3, dim]
    x_mixer: DeviceBuffer,       // bf16 [max_batch, dim]
    x_shortcut: DeviceBuffer,    // bf16 [max_batch, dim]
    x_ffn: DeviceBuffer,         // bf16 [max_batch, dim]
    mixer_out: DeviceBuffer,     // bf16 [max_batch, dim]
    routed_out: DeviceBuffer,    // bf16 [max_batch, dim]
    shared_out: DeviceBuffer,    // bf16 [max_batch, dim]
    normed_out: DeviceBuffer,    // bf16 [max_batch, dim]
    // GDP workspace
    gdp_proj: DeviceBuffer,      // bf16 [max_batch, gdp_proj_stride]
    gdp_qkv_conv: DeviceBuffer,  // bf16 [max_batch, gdp_conv_dim]
    gdp_prep_qk: DeviceBuffer,   // f32  [max_batch, gdp_v_heads, 4, 128]
    gdp_prep_gb: DeviceBuffer,   // f32  [max_batch, gdp_v_heads, 4]
    gdp_o_raw: DeviceBuffer,     // f32  [max_batch, gdp_o_dim]
    gdp_o: DeviceBuffer,         // bf16 [max_batch, gdp_o_dim]
    // DSA workspace
    dsa_qkv: DeviceBuffer,       // bf16 [max_batch, (n_heads + 2) * hd]
    dsa_q_in: DeviceBuffer,      // bf16 [max_batch, dim]
    dsa_iq_bf16: DeviceBuffer,   // bf16 [max_batch, dsa_h * dsa_hd]
    dsa_ikw_bf16: DeviceBuffer,  // bf16 [max_batch, dsa_hd + dsa_h]
    dsa_iq_fp8: DeviceBuffer,    // u8   [max_batch, dsa_h * dsa_hd]
    dsa_iw_scaled: DeviceBuffer, // f32  [max_batch, dsa_h]
    dsa_scores: DeviceBuffer,    // f32  [max_batch, max_ctx]
    dsa_scores_local: DeviceBuffer, // u16 [MAX_SPEC_W, local stride] TP sequence-sharded indexer scores
    dsa_topk: DeviceBuffer,      // i32  [max_batch, topk]
    dsa_hist16: DeviceBuffer,    // u32  [DSA_PAR_TOPK_M, 65536] (self-resetting 64-SM long-ctx top-k histogram)
    dsa_b16_state: DeviceBuffer, // i32  [DSA_PAR_TOPK_M, 4]
    dsa_tie_ords: DeviceBuffer,  // i32  [DSA_PAR_TOPK_M, 64] (per-CTA tie counts)
    dsa_split_acc: DeviceBuffer, // f32  [MAX_SPEC_W, n_heads, 8, head_dim]
    dsa_split_lse: DeviceBuffer, // f32  [MAX_SPEC_W, n_heads, 8, 2]
    dsa_attn_out: DeviceBuffer,  // bf16 [max_batch, n_heads * hd]
    // Dense & Shared FFN workspace
    dense_h1: DeviceBuffer,      // bf16 [max_batch, max(hidden_dim, moe_hidden * n_shared)]
    // Latent MoE workspace (dedicated to `stream_moe` so it never collides with `stream_main`!)
    moe_gate_down: DeviceBuffer, // bf16 [max_batch, E + latent_dim]
    moe_z: DeviceBuffer,         // f32  [max_batch, latent_dim]
    moe_top_ids: DeviceBuffer,   // i32  [max_batch * top_k]
    moe_top_wts: DeviceBuffer,   // f32  [max_batch * top_k]
    moe_inter: DeviceBuffer,     // f32  [max_batch * top_k, moe_hidden]
    moe_partials: DeviceBuffer,  // f32  [max_batch * top_k, latent_dim]
    moe_lat_norm: DeviceBuffer,  // bf16 [max_batch, latent_dim]
    moe_lat_red: DeviceBuffer,   // bf16 [max_batch, latent_dim] (TP reduced pre-norm latent sum)
    moe_fused: DeviceBuffer,     // bf16 [max_batch, dim + latent_dim] (fused shared + latent TP AllReduce)
    moe_offsets: DeviceBuffer,   // i32  [E + 1]
    moe_sorted: DeviceBuffer,    // i32  [max_batch * top_k]
    moe_tiles: DeviceBuffer,     // int2 [max_batch * top_k + E]
    moe_ntiles: DeviceBuffer,    // i32  [1]
    moe_uniq_eids: DeviceBuffer, // i32  [64]
    moe_uniq_cnts: DeviceBuffer, // i32  [64]
    moe_uniq_pairs: DeviceBuffer,// i32  [64 * 4]
    moe_nuniq: DeviceBuffer,     // i32  [1]
    moe_act_q: DeviceBuffer,     // u8   [max_batch * top_k, max(moe_hidden, latent_dim)]
    moe_act_s: DeviceBuffer,     // u8   [max_batch * top_k, max(moe_hidden, latent_dim) / 32]
    // MXFP8 prefill dynamic-quant scratch (separate for main & moe streams)
    mxfp8_q_main: DeviceBuffer,
    mxfp8_s_main: DeviceBuffer,
    mxfp8_q_moe: DeviceBuffer,
    mxfp8_s_moe: DeviceBuffer,
    // QSC (GGUF) activation quant scratch (`qsc_quant_x_q8_1_16`, separate for main & moe streams)
    qsc_xq_main: DeviceBuffer,
    qsc_xds_main: DeviceBuffer,
    qsc_xq_moe: DeviceBuffer,
    qsc_xds_moe: DeviceBuffer,
    // QSC routed-expert scratch (`ReLU^2` mid activations per top-k pair, `[pairs, local_moe_hid]`)
    moe_mid_q8: DeviceBuffer,
    moe_mid_ds: DeviceBuffer,
    moe_router_f32: DeviceBuffer, // f32 [max_batch, E] (GGUF router logits)
    moe_qsc_lat: DeviceBuffer,    // bf16 [max_batch, latent_dim] (`ffn_latent_down` output)
    qsc_part_tmp: DeviceBuffer,   // bf16 [max_batch, max stacked `.qsc` part rows]
    // Router top-k side channel (`[E + 1 + top_k]`, slot `E+1+k` holds the `m == 1` expert id)
    moe_eoff: DeviceBuffer,
    moe_dst2src: DeviceBuffer,
    // MTP workspace
    d_mtp_pos: DeviceBuffer,     // i32 [1]
    mtp_cat: DeviceBuffer,       // bf16 [max_batch, 2 * dim]
    mtp_res: DeviceBuffer,       // bf16 [max_batch, dim]
    mtp_prev_h: DeviceBuffer,    // bf16 [dim] (last verified target normed hidden state)
    mtp_step_h: DeviceBuffer,    // bf16 [max_batch, dim]
    // Logits & argmax/sampling workspace
    argmax_scratch: DeviceBuffer,
    out_toks: DeviceBuffer,      // i32 [MAX_SPEC_W + 4]
    logits_f32: DeviceBuffer,    // f32 [MAX_SPEC_W, vocab_size]
    sample_params: DeviceBuffer, // f32 [MAX_SPEC_W * 4]
    sample_seeds: DeviceBuffer,  // u64 [MAX_SPEC_W]
    tp_sample_cfg: DeviceBuffer, // Tp2SampleCfg / Tp2SampleVerifyCfg [MAX_SPEC_W]
}

struct CapturedDecodeGraph {
    seq_bucket: usize,
    exec: GraphExec,
}

pub struct NemoChonkCuda {
    ctx: CudaContext,
    dev_name: String,
    sm: Sm,
    tp_shard: NemoTpShard,
    tp_ep: Option<TpRankEndpoints>,
    stream_main: Stream,
    stream_moe: Stream,
    ev_fork: Event,
    ev_join: Event,
    kernels: Kernels,
    pub cfg: NemoChonkConfig,
    weights: NemoChonkWeights,
    max_ctx: usize,
    chunk_size: usize,
    gdp_slots: Vec<GdpStateSlot>,
    block_to_gdp: Vec<Option<usize>>,
    dsa_slots: Vec<DsaCacheSlot>,
    block_to_dsa: Vec<Option<usize>>,
    mtp_dsa_slot: Option<DsaCacheSlot>,
    ws: NemoWorkspace,
    pos: usize,
    mtp_pos: usize,
    has_prev_h: bool,
    m_graphs: [Option<CapturedDecodeGraph>; MAX_SPEC_W],
    mtp_step_graph: Option<CapturedDecodeGraph>,
    mtp_draft_vocab: usize,
    fixed_mtp_depth: Option<usize>,
    adaptive_mtp: bool,
    primed_prefix_len: Option<usize>,
    prefix_ring: NemoPrefixRing,
    /// Exact tokens `[0..self.pos]` currently committed in live `gdp_slots` + `dsa_slots`.
    active_tokens: Vec<u32>,
    last_hit: usize,
    last_stats: CudaSpecStats,
    suffix: NemoSuffixTable,
    allow_overlap: bool,
    allow_cuda_graph: bool,
    allow_pdl: bool,
}

/// Optional cluster-synced overrides for [`NemoChonkCuda::open_rank_with_overrides`] and
/// [`NemoChonkCuda::open_rank_gguf_with_overrides`], keeping both RDMA `TP=2` nodes locked to
/// identical prefix-ring capacity and MTP batch/vocab parameters regardless of local env or VRAM.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NemoRankOverrides {
    pub ring_slots: Option<usize>,
    pub fixed_mtp_depth: Option<Option<usize>>,
    pub mtp_draft_vocab: Option<usize>,
}

impl NemoChonkCuda {
    pub fn open(dir: &Path, max_ctx: usize, chunk_size: usize, opts: CudaOpts) -> Result<Self> {
        Self::open_with_device(dir, max_ctx, chunk_size, opts, None)
    }

    pub fn open_with_device(
        dir: &Path,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        crate::runtime::init()?;
        let dev_ordinal = devices_spec
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let dev = Device::get(dev_ordinal)?;
        Self::open_rank(dir, max_ctx, chunk_size, opts, dev, NemoTpShard::single(), None)
    }

    /// Open a `nemochonk` GGUF + `.qsc` sidecar on one GPU (`--tp 1`).
    pub fn open_gguf(
        path: &Path,
        mtp: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
    ) -> Result<Self> {
        Self::open_gguf_with_device(path, mtp, max_ctx, chunk_size, opts, None)
    }

    pub fn open_gguf_with_device(
        path: &Path,
        mtp: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        crate::runtime::init()?;
        let dev_ordinal = devices_spec
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let dev = Device::get(dev_ordinal)?;
        Self::open_rank_gguf(path, mtp, max_ctx, chunk_size, opts, dev, NemoTpShard::single(), None)
    }

    pub fn open_rank(
        dir: &Path,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        dev: Device,
        shard: NemoTpShard,
        tp_ep: Option<TpRankEndpoints>,
    ) -> Result<Self> {
        Self::open_rank_source(
            NemoWeightSource::Dir(dir),
            max_ctx,
            chunk_size,
            opts,
            dev,
            shard,
            tp_ep,
            NemoRankOverrides::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_rank_with_overrides(
        dir: &Path,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        dev: Device,
        shard: NemoTpShard,
        tp_ep: Option<TpRankEndpoints>,
        overrides: NemoRankOverrides,
    ) -> Result<Self> {
        Self::open_rank_source(
            NemoWeightSource::Dir(dir),
            max_ctx,
            chunk_size,
            opts,
            dev,
            shard,
            tp_ep,
            overrides,
        )
    }

    /// Open a `nemochonk` GGUF + resident `.qsc` sidecar (all GGUF quants) on one CUDA rank.
    #[allow(clippy::too_many_arguments)]
    pub fn open_rank_gguf(
        gguf_path: &Path,
        mtp_path: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        dev: Device,
        shard: NemoTpShard,
        tp_ep: Option<TpRankEndpoints>,
    ) -> Result<Self> {
        Self::open_rank_source(
            NemoWeightSource::Gguf { path: gguf_path, mtp: mtp_path },
            max_ctx,
            chunk_size,
            opts,
            dev,
            shard,
            tp_ep,
            NemoRankOverrides::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_rank_gguf_with_overrides(
        gguf_path: &Path,
        mtp_path: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        dev: Device,
        shard: NemoTpShard,
        tp_ep: Option<TpRankEndpoints>,
        overrides: NemoRankOverrides,
    ) -> Result<Self> {
        Self::open_rank_source(
            NemoWeightSource::Gguf { path: gguf_path, mtp: mtp_path },
            max_ctx,
            chunk_size,
            opts,
            dev,
            shard,
            tp_ep,
            overrides,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_rank_source(
        src: NemoWeightSource<'_>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        dev: Device,
        shard: NemoTpShard,
        tp_ep: Option<TpRankEndpoints>,
        overrides: NemoRankOverrides,
    ) -> Result<Self> {
        crate::runtime::init()?;
        let dev_name = dev.name().unwrap_or_else(|_| format!("CUDA:{}", dev.ordinal()));
        let sm = Sm::from_cc(dev.compute_capability()?);
        let is_integrated = dev.is_integrated().unwrap_or(false);
        let ctx = CudaContext::primary(&dev)?;
        ctx.bind()?;
        let stream_main = Stream::new(&ctx, 0)?;
        let stream_moe = Stream::new(&ctx, -1)?;
        let ev_fork = Event::new_disable_timing(&ctx)?;
        let ev_join = Event::new_disable_timing(&ctx)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = match &src {
            NemoWeightSource::Dir(dir) => NemoChonkConfig::from_dir(dir)?,
            NemoWeightSource::Gguf { path, .. } => {
                let g = gguf::Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
                NemoChonkConfig::from_gguf(&g)?
            }
        };
        let shard = if shard.n_ranks == 1 && shard.gdp_heads == 0 {
            NemoTpShard::new(&cfg, 0, 1)?
        } else {
            shard.validate(&cfg)?;
            shard
        };
        match (&tp_ep, shard.is_tp()) {
            (Some(ep), true) => ensure!(
                ep.rank == shard.rank && ep.n_ranks == shard.n_ranks,
                "TP endpoint rank {}/{} does not match shard {}/{}",
                ep.rank,
                ep.n_ranks,
                shard.rank,
                shard.n_ranks
            ),
            (None, false) => {}
            (Some(_), false) => ensure!(false, "TP endpoint supplied for a TP=1 NemoChonk shard"),
            (None, true) => ensure!(false, "TP shard {} without a TP communication endpoint", shard.rank),
        }
        let max_ctx = max_ctx.max(64).min(cfg.max_position_embeddings);
        let chunk_size = chunk_size.max(16).min(max_ctx).max(MAX_SPEC_W);

        let weights = match &src {
            NemoWeightSource::Dir(dir) => {
                NemoChonkWeights::load(&ctx, &stream_main, &kernels, dir, &cfg, opts, &shard)
                    .with_context(|| format!("load NemoChonk weights from {}", dir.display()))?
            }
            NemoWeightSource::Gguf { path, mtp } => {
                let g = gguf::Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
                let sc_path = path.with_extension("qsc");
                let sc = sidecar::Sidecar::open(&sc_path).with_context(|| {
                    format!(
                        "open .qsc sidecar {} (it is built on first load; run `lunatic-local info {}` to create it)",
                        sc_path.display(),
                        path.display()
                    )
                })?;
                ensure!(
                    !sc.needs_rebuild(&g),
                    ".qsc sidecar {} is stale for {}; rebuild it by deleting the .qsc file and reloading",
                    sc_path.display(),
                    path.display()
                );
                let mtp_src = match mtp {
                    Some(mp) => {
                        let mg = gguf::Gguf::open(mp).with_context(|| format!("open MTP GGUF {}", mp.display()))?;
                        let msc_path = mp.with_extension("qsc");
                        let msc = sidecar::Sidecar::open(&msc_path)
                            .with_context(|| format!("open MTP .qsc sidecar {}", msc_path.display()))?;
                        Some((mg, msc))
                    }
                    None => None,
                };
                let mtp_ref = mtp_src.as_ref().map(|(mg, msc)| (mg, msc));
                NemoChonkWeights::load_gguf(
                    &ctx,
                    &stream_main,
                    &g,
                    &sc,
                    &cfg,
                    &shard,
                    mtp_ref,
                    opts.load_mtp,
                )
                .with_context(|| format!("load NemoChonk GGUF weights from {}", path.display()))?
            }
        };

        // Allocate GDP state slots with this rank's local head count.
        let mut gdp_slots = Vec::with_capacity(cfg.num_gdp_blocks());
        let mut block_to_gdp = vec![None; cfg.blocks.len()];
        let gdp_state_bytes = shard.gdp_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4;
        let (_, local_conv_dim) = shard.gdp_conv_dims(&cfg);
        let gdp_conv_bytes = local_conv_dim * 3 * 2;
        for blk in &cfg.blocks {
            if blk.mixer == NemoMixerKind::Gdp {
                let idx = gdp_slots.len();
                block_to_gdp[blk.block_idx] = Some(idx);
                let state = DeviceBuffer::alloc(&ctx, gdp_state_bytes)?;
                state.zero_async(&stream_main)?;
                let conv_state = DeviceBuffer::alloc(&ctx, gdp_conv_bytes)?;
                conv_state.zero_async(&stream_main)?;
                let state_ckpts = DeviceBuffer::alloc(&ctx, (MAX_SPEC_W - 1) * gdp_state_bytes)?;
                let conv_ckpts = DeviceBuffer::alloc(&ctx, (MAX_SPEC_W - 1) * gdp_conv_bytes)?;
                gdp_slots.push(GdpStateSlot {
                    state,
                    conv_state,
                    state_ckpts,
                    conv_ckpts,
                });
            }
        }

        // Allocate 8 DSA KV + FP8 Indexer cache slots (`(528 + 132) * 8 = 5,280 B/tok` = `660 MiB @ 128K`!)
        let mut dsa_slots = Vec::with_capacity(cfg.num_dsa_blocks());
        let mut block_to_dsa = vec![None; cfg.blocks.len()];
        let use_fp8_kv = cfg.dsa_fp8_kv_cache && opts.kv_fp8;
        let kv_row_bytes = if use_fp8_kv { 528 } else { 2 * cfg.head_dim * 2 };
        for blk in &cfg.blocks {
            if matches!(blk.mixer, NemoMixerKind::Dsa { .. }) {
                let idx = dsa_slots.len();
                block_to_dsa[blk.block_idx] = Some(idx);
                let kv_cache = DeviceBuffer::alloc(&ctx, max_ctx * kv_row_bytes)?;
                let idx_cache = DeviceBuffer::alloc(&ctx, max_ctx * 132)?;
                dsa_slots.push(DsaCacheSlot {
                    kv_cache,
                    idx_cache,
                    fp8_kv: use_fp8_kv,
                });
            }
        }

        let mtp_dsa_slot = if weights.mtp.is_some() {
            let mtp_fp8 = cfg.mtp_fp8_kv_cache && opts.kv_fp8;
            let m_row = if mtp_fp8 { 528 } else { 2 * cfg.head_dim * 2 };
            Some(DsaCacheSlot {
                kv_cache: DeviceBuffer::alloc(&ctx, max_ctx * m_row)?,
                idx_cache: DeviceBuffer::alloc(&ctx, max_ctx * 132)?,
                fp8_kv: mtp_fp8,
            })
        } else {
            None
        };

        let ws = Self::alloc_workspace(&ctx, &cfg, &shard, max_ctx, chunk_size)?;
        ws.dsa_hist16.zero_async(&stream_main)?;
        let free_vram = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let per_ring_slot = gdp_slots
            .iter()
            .map(|g| g.state.len() + g.conv_state.len())
            .sum::<usize>()
            + cfg.dim * 2;
        let ring_slots = overrides.ring_slots.unwrap_or_else(|| {
            if free_vram >= 4 * (1usize << 30) {
                16
            } else if per_ring_slot > 0 && free_vram >= 512 * (1usize << 20) {
                8
            } else {
                4
            }
        });
        let prefix_ring = NemoPrefixRing::alloc(&ctx, &cfg, &gdp_slots, ring_slots)?;
        stream_main.synchronize()?;

        let allow_overlap = !is_integrated && !env_flag("LUNATIC_NO_MOE_OVERLAP");
        let allow_cuda_graph = !env_flag("LUNATIC_NO_CUDA_GRAPH");
        let allow_pdl = sm.has_clusters() && !env_flag("INK_NO_PDL");
        // Tekken v15 orders BPE tokens 1000..262143 strictly by merge frequency rank; rows 0..65536
        // hold all 1000 control tokens + top 64536 BPE merges (`4x` faster MTP draft argmax!).
        let mtp_draft_vocab = overrides.mtp_draft_vocab.unwrap_or_else(|| {
            if env_flag("LUNATIC_MTP_FULL_VOCAB") {
                cfg.vocab_size
            } else {
                cfg.vocab_size.min(65_536)
            }
        });
        let fixed_mtp_depth = match overrides.fixed_mtp_depth {
            Some(v) => v,
            None => std::env::var("LUNATIC_MTP_DEPTH")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&d| (1..=3).contains(&d)),
        };
        let adaptive_mtp = opts.adaptive_spec && fixed_mtp_depth.is_none();

        Ok(Self {
            ctx,
            dev_name,
            sm,
            tp_shard: shard,
            tp_ep,
            stream_main,
            stream_moe,
            ev_fork,
            ev_join,
            kernels,
            cfg,
            weights,
            max_ctx,
            chunk_size,
            gdp_slots,
            block_to_gdp,
            dsa_slots,
            block_to_dsa,
            mtp_dsa_slot,
            ws,
            pos: 0,
            mtp_pos: 0,
            has_prev_h: false,
            m_graphs: [None, None, None, None],
            mtp_step_graph: None,
            mtp_draft_vocab,
            fixed_mtp_depth,
            adaptive_mtp,
            primed_prefix_len: None,
            prefix_ring,
            active_tokens: Vec::with_capacity(4096),
            last_hit: 0,
            last_stats: CudaSpecStats::default(),
            suffix: NemoSuffixTable::new(),
            allow_overlap,
            allow_cuda_graph,
            allow_pdl,
        })
    }

    fn alloc_workspace(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        shard: &NemoTpShard,
        max_ctx: usize,
        max_batch: usize,
    ) -> Result<NemoWorkspace> {
        let dim = cfg.dim;
        let (local_o_dim, local_conv_dim) = shard.gdp_conv_dims(cfg);
        let local_gdp_heads = shard.gdp_heads.max(1);
        let gdp_proj_stride = local_conv_dim
            + local_o_dim
            + local_gdp_heads
            + local_gdp_heads * cfg.gdp_num_householder;
        let local_dsa_heads = shard.dsa_heads.max(1);
        let qkv_stride = (local_dsa_heads + 2) * cfg.head_dim;
        let max_ffn_h = shard
            .local_inter(cfg.hidden_dim)
            .max(shard.shared_inter(cfg))
            .max(64);
        let max_k_mxfp8 = dim
            .max(cfg.hidden_dim)
            .max(cfg.n_heads * cfg.head_dim)
            .max(2 * dim);
        let max_k_qsc = max_k_mxfp8
            .max(max_ffn_h)
            .max(cfg.moe_latent_dim)
            .max(shard.moe_hidden)
            .max(cfg.gdp_o_dim())
            .max(cfg.dsa_n_heads * cfg.dsa_head_dim)
            .max(cfg.dsa_head_dim + cfg.dsa_n_heads)
            .max(cfg.hidden_dim);
        let max_topk = cfg.dsa_topk.max(cfg.mtp_dsa_topk).max(1);
        let local_vocab_rows = shard.lm_head_rows(cfg).1.max(16);
        let num_tiles_vocab = local_vocab_rows.div_ceil(16);
        let argmax_bytes = align256(MAX_SPEC_W * num_tiles_vocab * 4) * 2;
        // Packed stage-1 sampler buffers (`512` u32 per row) live after the argmax parts.
        let argmax_bytes = argmax_bytes + align256(MAX_SPEC_W * 512 * 4) + MAX_SPEC_W * 64;
        let max_stacked_part = if shard.is_tp() && shard.replicate_shared {
            cfg.gdp_k_dim()
        } else {
            cfg.gdp_k_dim()
                .max(cfg.gdp_q_dim())
                .max(cfg.gdp_v_dim())
                .max(cfg.gdp_o_dim())
                .max(shard.dsa_heads.max(1) * cfg.head_dim)
                .max(cfg.dsa_n_heads * cfg.dsa_head_dim)
                .max(cfg.dsa_head_dim + cfg.dsa_n_heads)
        };
        let max_pairs = (max_batch * cfg.moe_top_k).max(1);
        let local_moe_hid = shard.moe_hidden.max(1);

        let a = |bytes: usize| -> Result<DeviceBuffer> { DeviceBuffer::alloc(ctx, align256(bytes.max(64))) };

        Ok(NemoWorkspace {
            max_batch,
            argmax_tiles: num_tiles_vocab,
            tok_ids: a(max_batch * 4)?,
            d_pos: a(16)?,
            streams: a(max_batch * cfg.num_residuals * dim * 2)?,
            x_mixer: a(max_batch * dim * 2)?,
            x_shortcut: a(max_batch * dim * 2)?,
            x_ffn: a(max_batch * dim * 2)?,
            mixer_out: a(max_batch * dim * 2)?,
            routed_out: a(max_batch * dim * 2)?,
            shared_out: a(max_batch * dim * 2)?,
            normed_out: a(max_batch * dim * 2)?,
            gdp_proj: a(max_batch * gdp_proj_stride.max(1) * 2)?,
            gdp_qkv_conv: a(max_batch * local_conv_dim.max(1) * 2)?,
            gdp_prep_qk: a(max_batch * local_gdp_heads * 4 * 128 * 4)?,
            gdp_prep_gb: a(max_batch * local_gdp_heads * 4 * 4)?,
            gdp_o_raw: a(max_batch * local_o_dim.max(1) * 4)?,
            gdp_o: a(max_batch * local_o_dim.max(1) * 2)?,
            dsa_qkv: a(max_batch * qkv_stride * 2)?,
            dsa_q_in: a(max_batch * dim * 2)?,
            dsa_iq_bf16: a(max_batch * cfg.dsa_n_heads * cfg.dsa_head_dim * 2)?,
            dsa_ikw_bf16: a(max_batch * (cfg.dsa_head_dim + cfg.dsa_n_heads) * 2)?,
            dsa_iq_fp8: a(max_batch * cfg.dsa_n_heads * cfg.dsa_head_dim)?,
            dsa_iw_scaled: a(max_batch * cfg.dsa_n_heads * 4)?,
            dsa_scores: a(max_batch.min(DSA_SCORE_STRIP_M) * max_ctx * 2)?,
            dsa_scores_local: a(MAX_SPEC_W * shard.dsa_seq_shard(max_ctx, max_ctx).2.max(64) * 2)?,
            dsa_topk: a(max_batch * max_topk * 4)?,
            dsa_hist16: a(DSA_PAR_TOPK_M * 65536 * 4)?,
            dsa_b16_state: a(DSA_PAR_TOPK_M * 16)?,
            dsa_tie_ords: a(DSA_PAR_TOPK_M * 64 * 4)?,
            dsa_split_acc: a(MAX_SPEC_W * local_dsa_heads * 32 * cfg.head_dim * 4)?,
            dsa_split_lse: a(MAX_SPEC_W * local_dsa_heads * 32 * 2 * 4)?,
            dsa_attn_out: a(max_batch * local_dsa_heads * cfg.head_dim * 2)?,
            dense_h1: a(max_batch * max_ffn_h * 2)?,
            moe_gate_down: a(max_batch * (cfg.moe_num_experts + cfg.moe_latent_dim).max(1) * 2)?,
            moe_z: a(max_batch * cfg.moe_latent_dim.max(1) * 4)?,
            moe_top_ids: a(max_pairs * 4)?,
            moe_top_wts: a(max_pairs * 4)?,
            moe_inter: a(max_pairs * local_moe_hid * 4)?,
            moe_partials: a(max_pairs * cfg.moe_latent_dim.max(1) * 4)?,
            moe_lat_norm: a(max_batch * cfg.moe_latent_dim.max(1) * 2)?,
            moe_lat_red: a(max_batch * cfg.moe_latent_dim.max(1) * 2)?,
            moe_fused: a(max_batch * (cfg.dim + cfg.moe_latent_dim) * 2)?,
            moe_offsets: a((cfg.moe_num_experts + 1) * 4)?,
            moe_sorted: a(max_pairs * 4)?,
            moe_tiles: a((max_pairs + cfg.moe_num_experts + 4) * 8)?,
            moe_ntiles: a(16)?,
            moe_uniq_eids: a(64 * 4)?,
            moe_uniq_cnts: a(64 * 4)?,
            moe_uniq_pairs: a(64 * 4 * 4)?,
            moe_nuniq: a(16)?,
            moe_act_q: a(max_pairs * local_moe_hid.max(cfg.moe_latent_dim).max(32))?,
            moe_act_s: a(max_pairs * (local_moe_hid.max(cfg.moe_latent_dim).max(32) / 32).max(1))?,
            mxfp8_q_main: a(max_batch * max_k_mxfp8)?,
            mxfp8_s_main: a(max_batch * (max_k_mxfp8 / 32).max(1))?,
            mxfp8_q_moe: a(max_batch * max_k_mxfp8)?,
            mxfp8_s_moe: a(max_batch * (max_k_mxfp8 / 32).max(1))?,
            qsc_xq_main: a(max_batch * max_k_qsc)?,
            qsc_xds_main: a(max_batch * (max_k_qsc / 16).max(1) * 8)?,
            qsc_xq_moe: a(max_batch * max_k_qsc)?,
            qsc_xds_moe: a(max_batch * (max_k_qsc / 16).max(1) * 8)?,
            moe_mid_q8: a(max_pairs * local_moe_hid)?,
            moe_mid_ds: a(max_pairs * (local_moe_hid / 16).max(1) * 8)?,
            moe_router_f32: a(max_batch * cfg.moe_num_experts * 4)?,
            moe_qsc_lat: a(max_batch * cfg.moe_latent_dim.max(1) * 2)?,
            qsc_part_tmp: a(max_batch * max_stacked_part * 2)?,
            moe_eoff: a((cfg.moe_num_experts + 2 + cfg.moe_top_k.max(16)) * 4)?,
            moe_dst2src: a(max_pairs * 4)?,
            d_mtp_pos: a(16)?,
            mtp_cat: a(max_batch * 2 * dim * 2)?,
            mtp_res: a(max_batch * dim * 2)?,
            mtp_prev_h: a(dim * 2)?,
            mtp_step_h: a(max_batch * dim * 2)?,
            argmax_scratch: a(argmax_bytes)?,
            out_toks: a((MAX_SPEC_W + 4) * 4)?,
            logits_f32: a(MAX_SPEC_W * local_vocab_rows * 4)?,
            sample_params: a(MAX_SPEC_W * 16)?,
            sample_seeds: a(MAX_SPEC_W * 8)?,
            tp_sample_cfg: a(MAX_SPEC_W * 64)?,
        })
    }

    #[inline]
    fn tp_packed(&self, r: usize) -> u64 {
        let vals = align256(MAX_SPEC_W * self.ws.argmax_tiles * 4);
        self.ws.argmax_scratch.ptr() + 2 * vals as u64 + (r * 512 * 4) as u64
    }

    /// `(offset, len)` of `output.weight` rows stored on this rank.
    pub fn lm_head_rows(&self) -> (usize, usize) {
        self.tp_shard.lm_head_rows(&self.cfg)
    }

    #[inline]
    fn tp_cfg(&self, r: usize) -> u64 {
        self.ws.tp_sample_cfg.ptr() + (r * 32) as u64
    }

    pub fn device_name(&self) -> &str {
        &self.dev_name
    }

    pub fn bind_context(&self) -> Result<()> {
        self.ctx.bind()
    }

    pub fn sm(&self) -> Sm {
        self.sm
    }

    pub fn weights_vram_bytes(&self) -> usize {
        self.weights.total_vram_bytes
    }

    pub fn vram_used_and_total_bytes(&self) -> Result<(usize, usize)> {
        let (raw_free, total) = self.ctx.mem_info()?;
        let free = self.ctx.memory_for_slots().unwrap_or(raw_free);
        Ok((total.saturating_sub(free), total))
    }

    /// Populate `0..active_len` across all trunk & MTP `DSA` KV (`528 B`) + Indexer (`132 B`) caches
    /// directly on GPU in `< 20 ms` and anchor `NemoPrefixRing` at `active_len` (`[1, 16, 16, ...]`),
    /// enabling fast hardware benchmarking of warm append-hit TTFT and MTP decode at `128K -> 1M` active tokens!
    pub fn seed_synthetic_active_context(&mut self, active_len: usize, seed_tok: u32) -> Result<Vec<u32>> {
        ensure!(
            active_len >= 16 && active_len < self.max_ctx,
            "active_len {active_len} out of range 16..{}",
            self.max_ctx
        );
        self.clear_prefix_cache();
        self.reset()?;

        // Warm GDP recurrent/conv states + normed_out with 16 real prefix tokens first
        let mut prefix = vec![seed_tok; active_len];
        prefix[0] = 1;
        let _ = self.prefill_internal(&prefix[..16], None, true)?;

        // Fill `0..active_len` of all trunk + MTP DSA KV & Indexer caches with valid non-NaN E4M3 rows on GPU!
        for slot in self.dsa_slots.iter().chain(self.mtp_dsa_slot.iter()) {
            let mut kw = NcDsaKvWriteArgs {
                qkv: 0,
                iq_bf16: 0,
                ik_weights_bf16: 0,
                k_norm_w: 0,
                k_norm_b: 0,
                kv_cache: slot.kv_cache.ptr(),
                idx_cache: slot.idx_cache.ptr(),
                iq_fp8_out: 0,
                iw_scaled_out: 0,
                pos_ptr: 0,
                base_pos: 0,
                num_tokens: active_len as i32,
                n_heads: self.cfg.n_heads as i32,
                head_dim: self.cfg.head_dim as i32,
                dsa_n_heads: self.cfg.dsa_n_heads as i32,
                dsa_head_dim: self.cfg.dsa_head_dim as i32,
                fp8_kv_cache: i32::from(slot.fp8_kv),
                eps: self.cfg.dsa_norm_eps,
            };
            unsafe {
                self.kernels.launch(
                    "nc_seed_synthetic_dsa_cache",
                    &LaunchConfig::new([active_len as u32, 1, 1], [128, 1, 1], &self.stream_main),
                    &mut kw,
                )?;
            }
        }

        self.pos = active_len;
        self.mtp_pos = active_len.saturating_sub(1);
        self.active_tokens.clone_from(&prefix);
        self.prefix_ring.dsa_lineage.clone_from(&prefix);
        self.save_gpu_prefix_slot(&prefix, self.ws.mtp_prev_h.ptr(), true)?;
        self.stream_main.synchronize()?;
        Ok(prefix)
    }

    pub fn has_draft(&self) -> bool {
        self.weights.mtp.is_some()
    }

    pub fn kv_fp8(&self) -> bool {
        self.dsa_slots.first().is_some_and(|s| s.fp8_kv)
    }

    pub fn num_slots(&self) -> usize {
        1
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.max_ctx
    }

    pub fn last_prefix_hit(&self) -> usize {
        self.last_hit
    }

    pub fn set_mtp_depth(&mut self, depth: Option<usize>) {
        self.fixed_mtp_depth = depth.filter(|&d| (1..=3).contains(&d));
        self.adaptive_mtp = self.fixed_mtp_depth.is_none() && !env_flag("INK_NO_ADAPTIVE_SPEC");
    }

    pub fn last_spec_stats(&self) -> CudaSpecStats {
        self.last_stats
    }

    pub fn clear_prefix_cache(&mut self) {
        self.primed_prefix_len = None;
        self.prefix_ring.clear();
        self.active_tokens.clear();
        self.last_hit = 0;
    }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        for s in &self.gdp_slots {
            s.state.zero_async(&self.stream_main)?;
            s.conv_state.zero_async(&self.stream_main)?;
        }
        self.stream_main.synchronize()?;
        self.pos = 0;
        self.mtp_pos = 0;
        self.has_prev_h = false;
        self.active_tokens.clear();
        self.suffix.clear();
        Ok(())
    }

    pub fn reset_seq_slot(&mut self, _slot: usize) -> Result<()> {
        self.reset()
    }

    // ========================================================================
    // Core Sub-Operator Launchers
    // ========================================================================

    #[inline]
    fn mxfp8_main_scratch(&self) -> Option<(u64, u64)> {
        Some((self.ws.mxfp8_q_main.ptr(), self.ws.mxfp8_s_main.ptr()))
    }

    #[inline]
    fn mxfp8_moe_scratch(&self) -> Option<(u64, u64)> {
        Some((self.ws.mxfp8_q_moe.ptr(), self.ws.mxfp8_s_moe.ptr()))
    }

    #[inline]
    fn tp_is_tp(&self) -> bool {
        self.tp_ep.is_some()
    }

    fn tp_begin_step(&self) -> Result<()> {
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream_main)?;
        }
        Ok(())
    }

    /// Exact BF16 sum AllReduce across all TP ranks on `stream`.
    fn tp_allreduce_stream(
        &self,
        stream: &Stream,
        sync_idx: i32,
        local_in: u64,
        sum_out: u64,
        rows: usize,
        hidden: usize,
    ) -> Result<()> {
        if let Some(ep) = &self.tp_ep {
            ep.launch_allreduce_bf16(
                &self.kernels,
                stream,
                sync_idx,
                local_in,
                0,
                0,
                sum_out,
                0,
                0,
                0,
                rows,
                hidden,
                0.0,
            )?;
        }
        Ok(())
    }

    fn tp_allreduce(&self, sync_idx: i32, local_in: u64, sum_out: u64, rows: usize, hidden: usize) -> Result<()> {
        self.tp_allreduce_stream(&self.stream_main, sync_idx, local_in, sum_out, rows, hidden)
    }

    /// TP can overlap routed Shortcut-MoE (on `stream_moe`) with the mixer only when shared experts are
    /// replicated (no extra shared AllReduce) and the routed latent AllReduce stays on the exact
    /// per-slot DirectPush path (DMA staging buffers are single-buffered).
    fn tp_overlap_ok(&self, m: usize) -> bool {
        if !self.tp_is_tp() {
            return true;
        }
        // The forked routed-expert work runs no collective; every AllReduce of the block is issued
        // on `stream_main` after the join, so DMA staging stays single-stream.
        let _ = m;
        true
    }

    fn qsc_x_scratch(&self, on_moe_stream: bool) -> (u64, u64) {
        if on_moe_stream {
            (self.ws.qsc_xq_moe.ptr(), self.ws.qsc_xds_moe.ptr())
        } else {
            (self.ws.qsc_xq_main.ptr(), self.ws.qsc_xds_main.ptr())
        }
    }

    /// Project `x [m, k]` (BF16) through a `NemoLinear` writing BF16 rows (`mode = 0`).
    /// `Dev` keeps the MXFP8/BF16 kernels; `Qsc` quantizes `x` to `q8/ds` and runs the
    /// all-format `QscLinear` path (M=1 GEMV, IMMA32/HMMA prefill).
    #[allow(clippy::too_many_arguments)]
    fn launch_linear_bf16(
        &self,
        w: &NemoLinear,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        on_moe_stream: bool,
    ) -> Result<()> {
        match w {
            NemoLinear::Qsc(q) => {
                ensure!(
                    q.rows == n && q.cols == k,
                    "QscLinear shape {}x{} != requested {n}x{k}",
                    q.rows,
                    q.cols
                );
                return q.launch(
                    &self.kernels,
                    stream,
                    x_ptr,
                    self.qsc_x_scratch(on_moe_stream),
                    out_ptr,
                    m,
                    0,
                    0.0,
                    0,
                );
            }
            NemoLinear::QscMulti { parts, rows, cols } => {
                ensure!(
                    *rows == n && *cols == k,
                    "QscMulti shape {rows}x{cols} != requested {n}x{k}"
                );
                let tmp = self.ws.qsc_part_tmp.ptr();
                // Quantize the activation `q8/ds` ONCE and share it across every part (scalar
                // `F32`/`F16`/`BF16` parts still read `x_ptr` directly inside `launch_prequant`).
                let (xq, xds) = self.qsc_x_scratch(on_moe_stream);
                let need_q8 = parts
                    .iter()
                    .any(|p| !matches!(p.linear.canonical, quant::Canonical::F32 | quant::Canonical::F16 | quant::Canonical::Bf16));
                if need_q8 {
                    let mut qa = QscQuantXArgs {
                        x_bf16: x_ptr,
                        x_q8: xq,
                        x_ds: xds,
                        rows: m as i32,
                        cols: k as i32,
                    };
                    unsafe {
                        self.kernels.launch(
                            "qsc_quant_x_q8_1_16",
                            &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], stream),
                            &mut qa,
                        )?;
                    }
                }
                let mut off = 0usize;
                for p in parts {
                    p.linear.launch_prequant(
                        &self.kernels,
                        stream,
                        x_ptr,
                        if need_q8 { xq } else { 0 },
                        if need_q8 { xds } else { 0 },
                        tmp,
                        m,
                        0,
                        0.0,
                        0,
                    )?;
                    let mut pk = NcPackRowsArgs {
                        src: tmp,
                        dst: out_ptr,
                        m: m as i32,
                        cols: p.rows as i32,
                        dst_stride: n as i32,
                        dst_off: off as i32,
                    };
                    let total = (m * p.rows).max(1) as u32;
                    unsafe {
                        self.kernels.launch(
                            "nc_pack_bf16_rows",
                            &LaunchConfig::new([total.div_ceil(256).min(1024), 1, 1], [256, 1, 1], stream),
                            &mut pk,
                        )?;
                    }
                    off += p.rows;
                }
                return Ok(());
            }
            NemoLinear::Dev(_) => {}
        }
        let w = match w {
            NemoLinear::Dev(w) => w,
            _ => unreachable!(),
        };
        let scratch = if on_moe_stream {
            self.mxfp8_moe_scratch()
        } else {
            self.mxfp8_main_scratch()
        };
        // MXFP8 projections for decode/verify rows: one output row per warp (16 B weight loads per
        // lane) instead of the 128-row HMMA tile, whose fixed per-CTA cost dominated small `k`.
        // The 128-row HMMA tile kernel slows down at high split-K counts (`>= 8` planes, 48 KiB
        // smem ring); the warp GEMV streams those matrices at full bandwidth instead.
        if m <= 4
            && n >= 8
            && k.is_multiple_of(32)
            && k <= 1024
            && crate::weights::LinearWeightRef::rows_gemm_splits(n, k, false) >= 8
            && !env_flag("LUNATIC_NO_NCGEMV")
        {
            if let crate::weights::LinearWeightRef::Mxfp8 { codes_ptr, scales_ptr, .. } = w.as_ref() {
                let mut ga = Ink2W8A16GemmArgs {
                    x_bf16: x_ptr,
                    w_codes: codes_ptr,
                    w_scales: scales_ptr,
                    out: out_ptr,
                    scratch: 0,
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    mode: 0,
                    softcap: 0.0,
                    _pad: 0,
                };
                let mut lcfg = LaunchConfig::new([(n as u32).div_ceil(8), 1, 1], [256, 1, 1], stream);
                lcfg.pdl = !env_flag("INK_NO_PDL");
                unsafe {
                    self.kernels.launch("nc_mxfp8_gemv_rows", &lcfg, &mut ga)?;
                }
                return Ok(());
            }
        }
        // BF16 rows (`gate_and_down`, indexer projections) at `m = 1`: the 4-row warp GEMV streams
        // `uint4` per lane and reaches ~2x the bandwidth of the padded 16-row HMMA tile.
        if m == 1 && n >= 4 {
            if let crate::weights::LinearWeightRef::Bf16 { ptr, .. } = w.as_ref() {
                let mut ga = Ink2W8A16GemmArgs {
                    x_bf16: x_ptr,
                    w_codes: ptr,
                    w_scales: 0,
                    out: out_ptr,
                    scratch: 0,
                    m: 1,
                    n: n as i32,
                    k: k as i32,
                    mode: 0,
                    softcap: 0.0,
                    _pad: 0,
                };
                let mut lcfg = LaunchConfig::new([(n as u32).div_ceil(4), 1, 1], [128, 1, 1], stream);
                lcfg.pdl = !env_flag("INK_NO_PDL");
                unsafe {
                    self.kernels.launch("ink2_bf16_gemv_m1", &lcfg, &mut ga)?;
                }
                return Ok(());
            }
        }
        if m <= 8 {
            w.as_ref().gemm_bf16_verify(&self.kernels, stream, x_ptr, out_ptr, m, n, k, scratch)
        } else {
            w.as_ref().gemm_bf16_ex(&self.kernels, stream, x_ptr, out_ptr, m, n, k, scratch)
        }
    }

    /// Wide-residual kernel for the hyper-connection sublayer boundary. GGUF needs the
    /// `_mix3` variant (pre-activated F32 coefficients + full `3x3` mix); the consolidated HF
    /// path keeps the tighter `_w` kernel (`31` registers -> 2 CTAs/SM at 1024 threads).
    #[inline]
    fn wide_res_kernel(&self) -> &'static str {
        if self.cfg.dim <= 4096 {
            if self.weights.is_gguf {
                "nc_wide_write_read_rmsnorm_w_mix3"
            } else {
                "nc_wide_write_read_rmsnorm_w"
            }
        } else {
            "nc_wide_write_read_rmsnorm"
        }
    }

    #[inline]
    fn cfg_pdl<'a>(&self, grid: [u32; 3], block: [u32; 3], stream: &'a Stream, m: usize) -> LaunchConfig<'a> {
        let mut lc = LaunchConfig::new(grid, block, stream);
        lc.pdl = self.allow_pdl && m <= 8;
        lc
    }

    fn launch_gdp_mixer(
        &self,
        gdp: &NemoGdpGpu,
        slot: &GdpStateSlot,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        save_spec_ckpts: bool,
        sync_idx: i32,
    ) -> Result<()> {
        let local_o_dim;
        let conv_dim;
        let local_heads;
        let (o_dim, c_dim) = self.tp_shard.gdp_conv_dims(&self.cfg);
        local_o_dim = o_dim;
        conv_dim = c_dim;
        local_heads = self.tp_shard.gdp_heads;
        let proj_stride = conv_dim
            + local_o_dim
            + local_heads
            + local_heads * self.cfg.gdp_num_householder;

        self.launch_linear_bf16(
            &gdp.w_proj_all,
            &self.stream_main,
            x_ptr,
            self.ws.gdp_proj.ptr(),
            m,
            proj_stride,
            self.cfg.dim,
            false,
        )?;

        let mut c_args = NcGdpConvArgs {
            proj_all: self.ws.gdp_proj.ptr(),
            conv_w: gdp.conv_w.ptr(),
            conv_state: slot.conv_state.ptr(),
            qkv_out: self.ws.gdp_qkv_conv.ptr(),
            conv_ckpts: if save_spec_ckpts && m > 1 { slot.conv_ckpts.ptr() } else { 0 },
            num_tokens: m as i32,
            conv_dim: conv_dim as i32,
            proj_stride: proj_stride as i32,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "nc_gdp_causal_conv1d",
                &self.cfg_pdl([(conv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream_main, m),
                &mut c_args,
            )?;
        }

        let gdp_flags: i32 = if self.weights.is_gguf { 3 } else { 0 };
        let gdp_decay_min: f32 = if self.weights.is_gguf { self.cfg.gdp_decay_min } else { 0.0 };
        let mut p_args = NcGdpPrepArgs {
            qkv_conv: self.ws.gdp_qkv_conv.ptr(),
            proj_all: self.ws.gdp_proj.ptr(),
            a_log: gdp.a_log.ptr(),
            dt_bias: gdp.dt_bias.ptr(),
            prep_qk_out: self.ws.gdp_prep_qk.ptr(),
            prep_gb_out: self.ws.gdp_prep_gb.ptr(),
            num_tokens: m as i32,
            n_heads: local_heads as i32,
            proj_stride: proj_stride as i32,
            flags: gdp_flags,
            decay_min: gdp_decay_min,
            _pad2: 0,
        };
        let mut r_args = NcGdpRecurArgs {
            qkv_conv: self.ws.gdp_qkv_conv.ptr(),
            proj_all: self.ws.gdp_proj.ptr(),
            a_log: gdp.a_log.ptr(),
            dt_bias: gdp.dt_bias.ptr(),
            o_norm_w: gdp.o_norm_w.ptr(),
            gdp_state: slot.state.ptr(),
            o_raw_f32: self.ws.gdp_o_raw.ptr(),
            out: self.ws.gdp_o.ptr(),
            state_ckpts: if save_spec_ckpts && m > 1 { slot.state_ckpts.ptr() } else { 0 },
            prep_qk: self.ws.gdp_prep_qk.ptr(),
            prep_gb: self.ws.gdp_prep_gb.ptr(),
            num_tokens: m as i32,
            n_heads: local_heads as i32,
            proj_stride: proj_stride as i32,
            eps: self.cfg.norm_eps,
            flags: gdp_flags,
            decay_min: gdp_decay_min,
        };
        unsafe {
            self.kernels.launch(
                "nc_gdp_prep_tokens",
                &self.cfg_pdl([local_heads as u32, m as u32, 1], [128, 1, 1], &self.stream_main, m),
                &mut p_args,
            )?;
            // Use `s32` consistently across all `m` on `Sm121a` (`s8` and `s32` store `gdp_state` in different
            // per-lane layouts, so prefill and decode must use the same kernel).
            if self.tp_is_tp() || self.sm == Sm::Sm121a {
                self.kernels.launch(
                    "nc_gdp_h3_recur_s32",
                    &self.cfg_pdl([local_heads as u32, 32, 1], [32, 1, 1], &self.stream_main, m),
                    &mut r_args,
                )?;
            } else {
                self.kernels.launch(
                    "nc_gdp_h3_recur_s8",
                    &self.cfg_pdl([local_heads as u32, 8, 1], [32, 1, 1], &self.stream_main, m),
                    &mut r_args,
                )?;
            }
            self.kernels.launch(
                "nc_gdp_gated_rmsnorm",
                &self.cfg_pdl([m as u32, 1, 1], [256, 1, 1], &self.stream_main, m),
                &mut r_args,
            )?;
        }

        self.launch_linear_bf16(&gdp.wo, &self.stream_main, self.ws.gdp_o.ptr(), out_ptr, m, self.cfg.dim, local_o_dim, false)?;
        if self.tp_is_tp() {
            self.tp_allreduce(sync_idx, out_ptr, out_ptr, m, self.cfg.dim)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_mixer(
        &self,
        dsa: &NemoDsaGpu,
        cache: &DsaCacheSlot,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        base_pos: usize,
        pos_ptr: u64,
        max_seq_kv: usize,
        topk: usize,
        sync_idx: i32,
    ) -> Result<()> {
        let local_heads = self.tp_shard.dsa_heads;
        let qkv_rows = (local_heads + 2) * self.cfg.head_dim;
        let local_q_dim = local_heads * self.cfg.head_dim;
        self.launch_linear_bf16(&dsa.wqkv, &self.stream_main, x_ptr, self.ws.dsa_qkv.ptr(), m, qkv_rows, self.cfg.dim, false)?;

        // Indexer q_input_norm + wq_b + [wk, weights_proj]
        let mut ln = NcLayerNormArgs {
            inp: x_ptr,
            weight: dsa.q_input_norm_w.ptr(),
            bias: dsa.q_input_norm_b.ptr(),
            out: self.ws.dsa_q_in.ptr(),
            rows: m as i32,
            dim: self.cfg.dim as i32,
            eps: self.cfg.dsa_norm_eps,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "nc_layernorm_bf16",
                &self.cfg_pdl([m as u32, 1, 1], [256, 1, 1], &self.stream_main, m),
                &mut ln,
            )?;
        }
        self.launch_linear_bf16(
            &dsa.indexer_wq_b,
            &self.stream_main,
            self.ws.dsa_q_in.ptr(),
            self.ws.dsa_iq_bf16.ptr(),
            m,
            self.cfg.dsa_n_heads * self.cfg.dsa_head_dim,
            self.cfg.dim,
            false,
        )?;
        self.launch_linear_bf16(
            &dsa.indexer_wk_weights,
            &self.stream_main,
            x_ptr,
            self.ws.dsa_ikw_bf16.ptr(),
            m,
            self.cfg.dsa_head_dim + self.cfg.dsa_n_heads,
            self.cfg.dim,
            false,
        )?;

        let mut kw = NcDsaKvWriteArgs {
            qkv: self.ws.dsa_qkv.ptr(),
            iq_bf16: self.ws.dsa_iq_bf16.ptr(),
            ik_weights_bf16: self.ws.dsa_ikw_bf16.ptr(),
            k_norm_w: dsa.indexer_k_norm_w.ptr(),
            k_norm_b: dsa.indexer_k_norm_b.ptr(),
            kv_cache: cache.kv_cache.ptr(),
            idx_cache: cache.idx_cache.ptr(),
            iq_fp8_out: self.ws.dsa_iq_fp8.ptr(),
            iw_scaled_out: self.ws.dsa_iw_scaled.ptr(),
            pos_ptr,
            base_pos: base_pos as i32,
            num_tokens: m as i32,
            n_heads: local_heads as i32,
            head_dim: self.cfg.head_dim as i32,
            dsa_n_heads: self.cfg.dsa_n_heads as i32,
            dsa_head_dim: self.cfg.dsa_head_dim as i32,
            fp8_kv_cache: i32::from(cache.fp8_kv),
            eps: self.cfg.dsa_norm_eps,
        };
        unsafe {
            self.kernels.launch(
                "nc_dsa_kv_indexer_write",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                &mut kw,
            )?;
        }

        let raw_seq_cap = max_seq_kv.max(1).min(self.max_ctx);
        let seq_cap = if raw_seq_cap.div_ceil(8) * 8 <= self.max_ctx {
            raw_seq_cap.div_ceil(8) * 8
        } else {
            raw_seq_cap
        };
        let iq_row_bytes = self.cfg.dsa_n_heads * self.cfg.dsa_head_dim;
        let iw_row_bytes = self.cfg.dsa_n_heads * 4;
        let tk_row_bytes = topk * 4;
        let use_amp_h4 = seq_cap >= 128
            && m <= MAX_SPEC_W
            && !self.sm.has_nvfp4_hw()
            && self.cfg.dsa_n_heads == 4
            && self.cfg.dsa_head_dim == 128
            && !env_flag("LUNATIC_NO_AMP_INDEXER");
        let use_tc_u16 = seq_cap >= 128
            && !use_amp_h4
            && self.cfg.dsa_n_heads == 4
            && self.cfg.dsa_head_dim == 128
            && !env_flag("LUNATIC_NO_TC_INDEXER");
        let use_par_topk = seq_cap > 4096
            && (m <= MAX_SPEC_W || seq_cap >= 32_768)
            && !env_flag("LUNATIC_NO_PAR_TOPK");
        // TP sequence sharding (decode / verify rows): each rank scores and selects over its
        // 1/n_ranks slice of the keys, then one exchange merges the local top-K lists identically
        // on every rank. Prefill rows keep the replicated full-range path.
        let shard = if use_amp_h4
            && use_par_topk
            && m <= MAX_SPEC_W
            && seq_cap >= DSA_SHARD_MIN_SEQ
            && !env_flag("LUNATIC_NO_DSA_SHARD")
        {
            self.tp_ep.as_ref().map(|ep| {
                let (off, len, stride) = self.tp_shard.dsa_seq_shard(seq_cap, self.max_ctx);
                (ep.clone(), off, len, stride)
            })
        } else {
            None
        };

        for m_off in (0..m).step_by(DSA_SCORE_STRIP_M) {
            let m_cur = (m - m_off).min(DSA_SCORE_STRIP_M);
            let strip_base = base_pos + m_off;
            let (scores_ptr, seq_kv, key_off, base_adj) = match &shard {
                Some((_, off, len, _)) => (self.ws.dsa_scores_local.ptr(), *len as i32, *off as i32, *off),
                None => (self.ws.dsa_scores.ptr(), seq_cap as i32, 0, 0),
            };
            let mut sc = NcDsaIndexerScoreArgs {
                iq_fp8: self.ws.dsa_iq_fp8.ptr() + (m_off * iq_row_bytes) as u64,
                iw_scaled: self.ws.dsa_iw_scaled.ptr() + (m_off * iw_row_bytes) as u64,
                idx_cache: cache.idx_cache.ptr(),
                scores_out: scores_ptr,
                pos_ptr: if m_off == 0 { pos_ptr } else { 0 },
                base_pos: strip_base as i32,
                num_tokens: m_cur as i32,
                max_seq_kv: seq_kv,
                dsa_n_heads: self.cfg.dsa_n_heads as i32,
                dsa_head_dim: self.cfg.dsa_head_dim as i32,
                _pad: key_off,
            };
            if use_amp_h4 {
                unsafe {
                    self.kernels.launch(
                        "nc_dsa_indexer_scores_u16_h4",
                        &LaunchConfig::new(
                            [(seq_kv.max(0) as u32).div_ceil(128), (m_cur as u32).div_ceil(4), 1],
                            [128, 1, 1],
                            &self.stream_main,
                        ),
                        &mut sc,
                    )?;
                }
            } else if use_tc_u16 {
                unsafe {
                    self.kernels.launch(
                        "nc_dsa_indexer_scores_tc_u16",
                        &self.cfg_pdl(
                            [(seq_cap as u32).div_ceil(128), (m_cur as u32).div_ceil(4), 1],
                            [128, 1, 1],
                            &self.stream_main,
                            m,
                        ),
                        &mut sc,
                    )?;
                }
            } else {
                unsafe {
                    self.kernels.launch(
                        "nc_dsa_indexer_scores_u16",
                        &LaunchConfig::new(
                            [(seq_cap as u32).div_ceil(128), m_cur as u32, 1],
                            [128, 1, 1],
                            &self.stream_main,
                        ),
                        &mut sc,
                    )?;
                }
            }

            if use_par_topk && shard.is_none() {
                for p_off in (0..m_cur).step_by(DSA_PAR_TOPK_M) {
                    let p_cur = (m_cur - p_off).min(DSA_PAR_TOPK_M);
                    let mut pk = NcDsaTopkParArgs {
                        scores: scores_ptr + (p_off * seq_kv.max(1) as usize * 2) as u64,
                        hist16: self.ws.dsa_hist16.ptr(),
                        b16_state: self.ws.dsa_b16_state.ptr(),
                        tie_ords: self.ws.dsa_tie_ords.ptr(),
                        tie_idxs: 0,
                        topk_out: self.ws.dsa_topk.ptr() + ((m_off + p_off) * tk_row_bytes) as u64,
                        pos_ptr: if m_off == 0 && p_off == 0 && shard.is_none() { pos_ptr } else { 0 },
                        base_pos: (strip_base + p_off) as i32 - base_adj as i32,
                        num_tokens: p_cur as i32,
                        score_stride: seq_kv.max(1),
                        topk: topk as i32,
                        max_ties: 64,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "nc_dsa_topk_par_u16_hist",
                            &self.cfg_pdl([64, p_cur as u32, 1], [256, 1, 1], &self.stream_main, m),
                            &mut pk,
                        )?;
                        self.kernels.launch(
                            "nc_dsa_topk_par_u16_pick",
                            &self.cfg_pdl([p_cur as u32, 1, 1], [256, 1, 1], &self.stream_main, m),
                            &mut pk,
                        )?;
                        self.kernels.launch(
                            "nc_dsa_topk_par_u16_emit",
                            &self.cfg_pdl([64, p_cur as u32, 1], [256, 1, 1], &self.stream_main, m),
                            &mut pk,
                        )?;
                        self.kernels.launch(
                            "nc_dsa_topk_par_u16_ties",
                            &self.cfg_pdl([64, p_cur as u32, 1], [256, 1, 1], &self.stream_main, m),
                            &mut pk,
                        )?;
                    }
                }
            } else if shard.is_none() {
                let mut tk = NcDsaTopkArgs {
                    scores: self.ws.dsa_scores.ptr(),
                    topk_out: self.ws.dsa_topk.ptr() + (m_off * tk_row_bytes) as u64,
                    pos_ptr: if m_off == 0 { pos_ptr } else { 0 },
                    base_pos: strip_base as i32,
                    num_tokens: m_cur as i32,
                    score_stride: seq_cap as i32,
                    topk: topk as i32,
                };
                unsafe {
                    self.kernels.launch(
                        "nc_dsa_topk_select_u16",
                        &LaunchConfig::new([m_cur as u32, 1, 1], [256, 1, 1], &self.stream_main),
                        &mut tk,
                    )?;
                }
            }
        }

        if let Some((ep, off, len, stride)) = shard {
            // The gather kernel derives row `r`'s valid local key count as
            // `clamp(pos + 1 - key_offset + r, 0, shard_len)` from the *device* position (so
            // CUDA-graph replays stay exact) — reading `sc[0..valid_len + r]` from a
            // `score_stride`-wide u16 row. Without the `shard_len` clamp the radix scan runs past
            // the local shard (and past `dsa_scores_local`) at long contexts.
            // Exchange the local top-K lists and merge them into the identical global top-K.
            let mut ga = NcDsaTopkGatherArgs {
                state: ep.state_ptr,
                local_topk: self.ws.dsa_topk.ptr(),
                local_scores: self.ws.dsa_scores_local.ptr(),
                remote_inbox_base: ep.remote_inbox_base,
                local_inbox_base: ep.local_inbox_base,
                remote_flags: ep.remote_flags,
                local_flags: ep.local_flags,
                rank: ep.rank as i32,
                n_ranks: ep.n_ranks as i32,
                rows: m as i32,
                k_local: topk as i32,
                score_stride: stride as i32,
                key_offset: off as i32,
                valid_len: (base_pos as i64 + 1 - off as i64) as i32,
                slot_stride_elems: ep.slot_stride_elems as i32,
                sync_idx,
                syncs_per_step: ep.syncs_per_step,
                shard_len: len as i32,
                pos_ptr,
                base_pos: base_pos as i32,
                _pad_vl: 0,
            };
            unsafe {
                self.kernels.launch(
                    "nc_dsa_topk_gather",
                    &self.cfg_pdl([m as u32, 1, 1], [1024, 1, 1], &self.stream_main, m),
                    &mut ga,
                )?;
            }
            let n = ep.n_ranks * topk;
            let mut p2 = 1usize;
            while p2 < n {
                p2 <<= 1;
            }
            let _ = p2;
            let smem = (ep.n_ranks + 2) * topk * 8;
            ensure!(topk.is_power_of_two() && smem <= 98_304, "DSA top-k merge needs {} B smem", smem);
            let mut ma = NcDsaTopkMergeArgs {
                state: ep.state_ptr,
                remote_inbox_base: ep.remote_inbox_base,
                local_inbox_base: ep.local_inbox_base,
                remote_flags: ep.remote_flags,
                local_flags: ep.local_flags,
                topk_out: self.ws.dsa_topk.ptr(),
                rank: ep.rank as i32,
                n_ranks: ep.n_ranks as i32,
                rows: m as i32,
                k_local: topk as i32,
                topk: topk as i32,
                slot_stride_elems: ep.slot_stride_elems as i32,
                sync_idx,
                syncs_per_step: ep.syncs_per_step,
            };
            let mut lcfg = self.cfg_pdl([m as u32, 1, 1], [256, 1, 1], &self.stream_main, m);
            lcfg.smem = smem as u32;
            unsafe {
                self.kernels.launch("nc_dsa_topk_merge", &lcfg, &mut ma)?;
            }
        }

        let use_tc16_mqa = (m > MAX_SPEC_W || seq_cap > 2048)
            && local_heads <= 16
            && self.cfg.head_dim == 256
            && (self.tp_is_tp() || self.cfg.n_heads == 16)
            && !env_flag("LUNATIC_SCALAR_MQA");
        let num_splits = if m <= MAX_SPEC_W && seq_cap > 256 && !env_flag("LUNATIC_NO_MQA_SPLITK") {
            if use_tc16_mqa {
                if self.tp_is_tp() { 32usize } else { 16usize }
            } else {
                8usize
            }
        } else {
            1usize
        };
        let mut mq = NcDsaMqaArgs {
            qkv: self.ws.dsa_qkv.ptr(),
            kv_cache: cache.kv_cache.ptr(),
            topk_indices: self.ws.dsa_topk.ptr(),
            attn_out: self.ws.dsa_attn_out.ptr(),
            split_acc: self.ws.dsa_split_acc.ptr(),
            split_lse: self.ws.dsa_split_lse.ptr(),
            pos_ptr,
            base_pos: base_pos as i32,
            num_tokens: m as i32,
            n_heads: local_heads as i32,
            head_dim: self.cfg.head_dim as i32,
            qkv_stride: qkv_rows as i32,
            topk: topk as i32,
            fp8_kv_cache: i32::from(cache.fp8_kv),
            num_splits: num_splits as i32,
            _pad: 0,
        };
        unsafe {
            if use_tc16_mqa {
                self.kernels.launch(
                    "nc_dsa_sparse_mqa_tc16",
                    &self.cfg_pdl([1, m as u32, num_splits as u32], [128, 1, 1], &self.stream_main, m),
                    &mut mq,
                )?;
            } else {
                self.kernels.launch(
                    "nc_dsa_sparse_mqa",
                    &LaunchConfig::new([local_heads as u32, m as u32, num_splits as u32], [128, 1, 1], &self.stream_main),
                    &mut mq,
                )?;
            }
            if num_splits > 1 {
                self.kernels.launch(
                    "nc_dsa_sparse_mqa_merge",
                    &self.cfg_pdl([local_heads as u32, m as u32, 1], [128, 1, 1], &self.stream_main, m),
                    &mut mq,
                )?;
            }
        }

        self.launch_linear_bf16(
            &dsa.wo,
            &self.stream_main,
            self.ws.dsa_attn_out.ptr(),
            out_ptr,
            m,
            self.cfg.dim,
            local_q_dim,
            false,
        )?;
        if self.tp_is_tp() {
            // The DSA gather exchange owns `sync_idx`; the output AllReduce uses the next slot.
            self.tp_allreduce(sync_idx + 1, out_ptr, out_ptr, m, self.cfg.dim)?;
        }
        Ok(())
    }

    fn launch_routed_moe(
        &self,
        moe: &NemoLatentMoEGpu,
        stream: &Stream,
        routed_in_ptr: u64,
        routed_out_ptr: u64,
        m: usize,
        on_moe_stream: bool,
        sync_idx: i32,
    ) -> Result<()> {
        self.launch_routed_moe_experts(moe, stream, routed_in_ptr, self.ws.moe_lat_norm.ptr(), m, on_moe_stream)?;
        self.launch_routed_moe_tail(moe, &self.stream_main, self.ws.moe_lat_norm.ptr(), self.ws.shared_out.ptr(), routed_out_ptr, m, sync_idx, false)?;
        Ok(())
    }

    /// Router + routed experts + weighted latent reduction (pre-norm under TP) into `lat_out`.
    fn launch_routed_moe_experts(
        &self,
        moe: &NemoLatentMoEGpu,
        stream: &Stream,
        routed_in_ptr: u64,
        lat_out_ptr: u64,
        m: usize,
        on_moe_stream: bool,
    ) -> Result<()> {
        match &moe.experts {
            NemoRoutedExpertsGpu::Mxfp4 { .. } => {
                self.launch_routed_moe_experts_mxfp4(moe, stream, routed_in_ptr, lat_out_ptr, m, on_moe_stream)
            }
            NemoRoutedExpertsGpu::Qsc { up, down, up_exp_scales, down_exp_scales } => {
                self.launch_routed_moe_experts_qsc(
                    moe,
                    up,
                    down,
                    up_exp_scales.as_ref(),
                    down_exp_scales.as_ref(),
                    stream,
                    routed_in_ptr,
                    lat_out_ptr,
                    m,
                    on_moe_stream,
                )
            }
        }
    }

    /// Consolidated HF `MXFP4` (`E2M1` + `UE8M0`) routed experts.
    fn launch_routed_moe_experts_mxfp4(
        &self,
        moe: &NemoLatentMoEGpu,
        stream: &Stream,
        routed_in_ptr: u64,
        lat_out_ptr: u64,
        m: usize,
        on_moe_stream: bool,
    ) -> Result<()> {
        let e_cnt = self.cfg.moe_num_experts;
        let lat = self.cfg.moe_latent_dim;
        let hid = self.tp_shard.moe_hidden;
        let top_k = self.cfg.moe_top_k;
        let (experts_w1, experts_w1_scale, experts_w2, experts_w2_scale) = match &moe.experts {
            NemoRoutedExpertsGpu::Mxfp4 { w1, w1_scale, w2, w2_scale } => (w1, w1_scale, w2, w2_scale),
            NemoRoutedExpertsGpu::Qsc { .. } => unreachable!(),
        };
        let gate_and_down = moe
            .gate_and_down
            .as_ref()
            .context("consolidated NemoChonk MoE is missing `gate_and_down`")?;

        self.launch_linear_bf16(
            gate_and_down,
            stream,
            routed_in_ptr,
            self.ws.moe_gate_down.ptr(),
            m,
            e_cnt + lat,
            self.cfg.dim,
            on_moe_stream,
        )?;

        let mut r_args = NcMoeRouterArgs {
            gate_and_down: self.ws.moe_gate_down.ptr(),
            router_biases: moe.router_biases.ptr(),
            z_out: self.ws.moe_z.ptr(),
            top_ids: self.ws.moe_top_ids.ptr(),
            top_weights: self.ws.moe_top_wts.ptr(),
            num_tokens: m as i32,
            num_experts: e_cnt as i32,
            latent_dim: lat as i32,
            top_k: top_k as i32,
            routed_scale: self.cfg.moe_routed_scale,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "nc_moe_router_topk",
                &self.cfg_pdl([m as u32, 1, 1], [256, 1, 1], stream, m),
                &mut r_args,
            )?;
        }

        if m <= 8 && !env_flag("LUNATIC_MOE_DEDUP") {
            let mut m1 = NcMoeMxfp4Args {
                inp_f32: self.ws.moe_z.ptr(),
                weights_u8: experts_w1.ptr(),
                scales_u8: experts_w1_scale.ptr(),
                top_ids: self.ws.moe_top_ids.ptr(),
                sorted_pairs: 0,
                expert_offsets: 0,
                tile_map: 0,
                num_tiles_ptr: 0,
                out_f32: self.ws.moe_inter.ptr(),
                act_e4m3: 0,
                act_ue8m0: 0,
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: hid as i32,
                in_dim: lat as i32,
                is_w1: 1,
                clamp_scale: self.cfg.clamp_scale,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_mxfp4_decode",
                    &self.cfg_pdl([(hid as u32).div_ceil(16), (m * top_k) as u32, 1], [128, 1, 1], stream, m),
                    &mut m1,
                )?;
            }
            let mut m2 = NcMoeMxfp4Args {
                inp_f32: self.ws.moe_inter.ptr(),
                weights_u8: experts_w2.ptr(),
                scales_u8: experts_w2_scale.ptr(),
                top_ids: self.ws.moe_top_ids.ptr(),
                sorted_pairs: 0,
                expert_offsets: 0,
                tile_map: 0,
                num_tiles_ptr: 0,
                out_f32: self.ws.moe_partials.ptr(),
                act_e4m3: 0,
                act_ue8m0: 0,
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: lat as i32,
                in_dim: hid as i32,
                is_w1: 0,
                clamp_scale: self.cfg.clamp_scale,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_mxfp4_decode",
                    &self.cfg_pdl([(lat as u32).div_ceil(16), (m * top_k) as u32, 1], [128, 1, 1], stream, m),
                    &mut m2,
                )?;
            }
        } else if m <= 4 {
            // Expert-deduplicated `M = 2..4` verify / MTP-refresh path: streams each unique active
            // expert's `3.19 MiB` MXFP4 weight matrix from GDDR7 ONCE across all 1..4 tokens!
            let total_pairs = m * top_k;
            let mut db = NcMoeDedupBuildArgs {
                top_ids: self.ws.moe_top_ids.ptr(),
                unique_eids: self.ws.moe_uniq_eids.ptr(),
                unique_cnts: self.ws.moe_uniq_cnts.ptr(),
                unique_pairs: self.ws.moe_uniq_pairs.ptr(),
                num_unique: self.ws.moe_nuniq.ptr(),
                total_pairs: total_pairs as i32,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_pack_unique_experts",
                    &LaunchConfig::new([1, 1, 1], [32, 1, 1], stream),
                    &mut db,
                )?;
            }
            let mut m1 = NcMoeMxfp4DedupArgs {
                inp_f32: self.ws.moe_z.ptr(),
                weights_u8: experts_w1.ptr(),
                scales_u8: experts_w1_scale.ptr(),
                unique_eids: self.ws.moe_uniq_eids.ptr(),
                unique_cnts: self.ws.moe_uniq_cnts.ptr(),
                unique_pairs: self.ws.moe_uniq_pairs.ptr(),
                num_unique_ptr: self.ws.moe_nuniq.ptr(),
                out_f32: self.ws.moe_inter.ptr(),
                top_k: top_k as i32,
                out_dim: hid as i32,
                in_dim: lat as i32,
                is_w1: 1,
                clamp_scale: self.cfg.clamp_scale,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_mxfp4_verify_dedup",
                    &LaunchConfig::new([(hid as u32).div_ceil(16), total_pairs as u32, 1], [128, 1, 1], stream),
                    &mut m1,
                )?;
            }
            let mut m2 = NcMoeMxfp4DedupArgs {
                inp_f32: self.ws.moe_inter.ptr(),
                weights_u8: experts_w2.ptr(),
                scales_u8: experts_w2_scale.ptr(),
                unique_eids: self.ws.moe_uniq_eids.ptr(),
                unique_cnts: self.ws.moe_uniq_cnts.ptr(),
                unique_pairs: self.ws.moe_uniq_pairs.ptr(),
                num_unique_ptr: self.ws.moe_nuniq.ptr(),
                out_f32: self.ws.moe_partials.ptr(),
                top_k: top_k as i32,
                out_dim: lat as i32,
                in_dim: hid as i32,
                is_w1: 0,
                clamp_scale: self.cfg.clamp_scale,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_mxfp4_verify_dedup",
                    &LaunchConfig::new([(lat as u32).div_ceil(16), total_pairs as u32, 1], [128, 1, 1], stream),
                    &mut m2,
                )?;
            }
        } else {
            let use_m64 = self.sm == Sm::Sm121a && m >= 32 && !env_flag("LUNATIC_NEMO_NO_M64");
            let max_tiles = if use_m64 {
                (m * top_k).div_ceil(64) + e_cnt
            } else {
                (m * top_k).div_ceil(16) + e_cnt
            };
            let tile_builder = if use_m64 {
                "nc_moe_build_expert_tiles_64"
            } else {
                "nc_moe_build_expert_tiles"
            };
            let moe_tc_kernel = if use_m64 {
                "nc_moe_mxfp4_grouped_tc_m64"
            } else {
                "nc_moe_mxfp4_grouped_tc"
            };
            let moe_tc_threads = 128u32;
            let mut gb = NcMoeGroupBuildArgs {
                top_ids: self.ws.moe_top_ids.ptr(),
                expert_offsets: self.ws.moe_offsets.ptr(),
                sorted_pairs: self.ws.moe_sorted.ptr(),
                tile_map: self.ws.moe_tiles.ptr(),
                num_tiles_out: self.ws.moe_ntiles.ptr(),
                total_pairs: (m * top_k) as i32,
                num_experts: e_cnt as i32,
            };
            unsafe {
                self.kernels.launch(
                    tile_builder,
                    &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream),
                    &mut gb,
                )?;
            }
            let mut qa1 = NcMoeActQuantArgs {
                inp_f32: self.ws.moe_z.ptr(),
                out_e4m3: self.ws.moe_act_q.ptr(),
                out_ue8m0: self.ws.moe_act_s.ptr(),
                rows: m as i32,
                cols: lat as i32,
            };
            let mut m1 = NcMoeMxfp4Args {
                inp_f32: self.ws.moe_z.ptr(),
                weights_u8: experts_w1.ptr(),
                scales_u8: experts_w1_scale.ptr(),
                top_ids: self.ws.moe_top_ids.ptr(),
                sorted_pairs: self.ws.moe_sorted.ptr(),
                expert_offsets: self.ws.moe_offsets.ptr(),
                tile_map: self.ws.moe_tiles.ptr(),
                num_tiles_ptr: self.ws.moe_ntiles.ptr(),
                out_f32: self.ws.moe_inter.ptr(),
                act_e4m3: self.ws.moe_act_q.ptr(),
                act_ue8m0: self.ws.moe_act_s.ptr(),
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: hid as i32,
                in_dim: lat as i32,
                is_w1: 1,
                clamp_scale: self.cfg.clamp_scale,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_quant_act_mxfp8",
                    &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], stream),
                    &mut qa1,
                )?;
                self.kernels.launch(
                    moe_tc_kernel,
                    &LaunchConfig::new([(hid as u32).div_ceil(64), max_tiles as u32, 1], [moe_tc_threads, 1, 1], stream),
                    &mut m1,
                )?;
            }
            let mut qa2 = NcMoeActQuantArgs {
                inp_f32: self.ws.moe_inter.ptr(),
                out_e4m3: self.ws.moe_act_q.ptr(),
                out_ue8m0: self.ws.moe_act_s.ptr(),
                rows: (m * top_k) as i32,
                cols: hid as i32,
            };
            let mut m2 = NcMoeMxfp4Args {
                inp_f32: self.ws.moe_inter.ptr(),
                weights_u8: experts_w2.ptr(),
                scales_u8: experts_w2_scale.ptr(),
                top_ids: self.ws.moe_top_ids.ptr(),
                sorted_pairs: self.ws.moe_sorted.ptr(),
                expert_offsets: self.ws.moe_offsets.ptr(),
                tile_map: self.ws.moe_tiles.ptr(),
                num_tiles_ptr: self.ws.moe_ntiles.ptr(),
                out_f32: self.ws.moe_partials.ptr(),
                act_e4m3: self.ws.moe_act_q.ptr(),
                act_ue8m0: self.ws.moe_act_s.ptr(),
                num_tokens: m as i32,
                top_k: top_k as i32,
                out_dim: lat as i32,
                in_dim: hid as i32,
                is_w1: 0,
                clamp_scale: self.cfg.clamp_scale,
            };
            unsafe {
                self.kernels.launch(
                    "nc_moe_quant_act_mxfp8",
                    &LaunchConfig::new([(m * top_k) as u32, 1, 1], [128, 1, 1], stream),
                    &mut qa2,
                )?;
                self.kernels.launch(
                    moe_tc_kernel,
                    &LaunchConfig::new([(lat as u32).div_ceil(64), max_tiles as u32, 1], [moe_tc_threads, 1, 1], stream),
                    &mut m2,
                )?;
            }
        }

        let mut rn = NcMoeReduceNormArgs {
            partials_f32: self.ws.moe_partials.ptr(),
            top_weights: self.ws.moe_top_wts.ptr(),
            norm_w: if self.tp_is_tp() { 0 } else { moe.routed_expert_norm_w.ptr() },
            out_bf16: lat_out_ptr,
            num_tokens: m as i32,
            top_k: top_k as i32,
            latent_dim: lat as i32,
            eps: if self.tp_is_tp() { 0.0 } else { self.cfg.norm_eps },
        };
        unsafe {
            self.kernels.launch(
                "nc_moe_reduce_rmsnorm",
                &self.cfg_pdl([m as u32, 1, 1], [128, 1, 1], stream, m),
                &mut rn,
            )?;
        }
        Ok(())
    }

    /// GGUF (`.qsc`) routed `ReLU^2` experts: separate F32 router (`ffn_gate_inp.weight`),
    /// `ffn_latent_down` projection and all-format grouped expert GEMMs (mirrors `nemotron_h`).
    #[allow(clippy::too_many_arguments)]
    fn launch_routed_moe_experts_qsc(
        &self,
        moe: &NemoLatentMoEGpu,
        up: &crate::qsc_cuda::QscLinear,
        down: &crate::qsc_cuda::QscLinear,
        up_exp_scales: Option<&DeviceBuffer>,
        down_exp_scales: Option<&DeviceBuffer>,
        stream: &Stream,
        routed_in_ptr: u64,
        lat_out_ptr: u64,
        m: usize,
        on_moe_stream: bool,
    ) -> Result<()> {
        let e_cnt = self.cfg.moe_num_experts;
        let lat = self.cfg.moe_latent_dim;
        let hid = self.tp_shard.moe_hidden;
        let top_k = self.cfg.moe_top_k;
        ensure!(
            e_cnt <= 512,
            "GGUF NemoChonk routed MoE requires <= 512 experts (got {e_cnt})"
        );
        ensure!(
            (hid & 31) == 0 && (lat & 15) == 0,
            "GGUF NemoChonk routed MoE requires 32-aligned expert hidden ({hid}) and 16-aligned latent ({lat})"
        );
        let w_router = moe
            .w_router
            .as_ref()
            .context("GGUF NemoChonk MoE is missing `ffn_gate_inp.weight`")?;
        let lat_down = moe
            .lat_down
            .as_ref()
            .context("GGUF NemoChonk MoE is missing `ffn_latent_down.weight`")?;

        // 1. Router logits `[m, E]` F32 (`BF16 x @ F32 w^T`).
        let mut rmm = AsrOpArgs {
            b0: routed_in_ptr,
            b1: w_router.ptr(),
            b2: self.ws.moe_router_f32.ptr(),
            a0: self.cfg.dim as u32,
            a1: e_cnt as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "nt_router_matmul_f32",
                &LaunchConfig::new([m as u32, (e_cnt as u32).div_ceil(8), 1], [256, 1, 1], stream),
                &mut rmm,
            )?;
        }

        // 2. Sigmoid + bias top-k (`m == 1` also writes `eoff[E + 1 + slot] = id`).
        let mut rk = AsrOpArgs {
            b0: self.ws.moe_router_f32.ptr(),
            b1: moe.router_biases.ptr(),
            b2: self.ws.moe_top_ids.ptr(),
            b3: self.ws.moe_top_wts.ptr(),
            b4: if m == 1 { self.ws.moe_eoff.ptr() } else { 0 },
            a0: e_cnt as u32,
            a1: top_k as u32,
            a2: 1,
            f0: self.cfg.moe_routed_scale,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "nh_moe_router_topk",
                &self.cfg_pdl([m as u32, 1, 1], [256, 1, 1], stream, m),
                &mut rk,
            )?;
        }

        // 3. `ffn_latent_down` -> latent BF16 `z`, then `q8/ds` for the expert GEMMs.
        self.launch_linear_bf16(
            lat_down,
            stream,
            routed_in_ptr,
            self.ws.moe_qsc_lat.ptr(),
            m,
            lat,
            self.cfg.dim,
            on_moe_stream,
        )?;
        let (xq, xds) = self.qsc_x_scratch(on_moe_stream);
        let mut qx = QscQuantXArgs {
            x_bf16: self.ws.moe_qsc_lat.ptr(),
            x_q8: xq,
            x_ds: xds,
            rows: m as i32,
            cols: lat as i32,
        };
        unsafe {
            self.kernels.launch(
                "qsc_quant_x_q8_1_16",
                &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], stream),
                &mut qx,
            )?;
        }

        // 4. CSR grouping over the top-k pairs (`m == 1` needs only the offset table).
        let total_pairs = m * top_k;
        let mut csr = AsrOpArgs {
            b0: self.ws.moe_top_ids.ptr(),
            b1: self.ws.moe_eoff.ptr(),
            b2: self.ws.moe_dst2src.ptr(),
            a0: if m == 1 { top_k } else { total_pairs } as u32,
            a1: e_cnt as u32,
            a2: if m == 1 { 0 } else { 1 },
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "nt_moe_sort_csr",
                &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream),
                &mut csr,
            )?;
        }

        let mut ma = QscMoeArgs {
            x_bf16: self.ws.moe_qsc_lat.ptr(),
            x_q8: xq,
            x_ds: xds,
            dst2src: self.ws.moe_dst2src.ptr(),
            expert_offsets: self.ws.moe_eoff.ptr(),
            weights: self.ws.moe_top_wts.ptr(),
            w13_codes: up.codes.ptr(),
            w13_params: up.params.as_ref().map_or(0, DeviceBuffer::ptr),
            w13_exp_scale: up_exp_scales.map_or(0, DeviceBuffer::ptr),
            w2_codes: down.codes.ptr(),
            w2_params: down.params.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_exp_scale: down_exp_scales.map_or(0, DeviceBuffer::ptr),
            mid_q8: self.ws.moe_mid_q8.ptr(),
            mid_ds: self.ws.moe_mid_ds.ptr(),
            partials: self.ws.moe_partials.ptr(),
            tokens: m as i32,
            hidden: lat as i32,
            inter: hid as i32,
            top_k: top_k as i32,
            n_experts: e_cnt as i32,
            w13_fmt: sidecar::canonical_id(up.canonical) as i32,
            w2_fmt: sidecar::canonical_id(down.canonical) as i32,
            act_kind: if m == 1 { 0x100 } else { 0 },
            // Clamped `ReLU^2` (`squared_relu_tanh_clamp_scale`, 0 = plain `ReLU^2`).
            gate_cap: self.cfg.clamp_scale,
            up_cap: 0.0,
            w3_codes: 0,
            w3_params: 0,
            w3_fmt: -1,
            _pad_w3: 0,
        };

        let k_up_m1 = match up.canonical {
            quant::Canonical::Iq4Nl => "nh_moe_up_relu2c_iq4nl_m1",
            quant::Canonical::Q4_0 => "nh_moe_up_relu2c_q4_0_m1",
            quant::Canonical::Q5_0 => "nh_moe_up_relu2c_q5_0_m1",
            quant::Canonical::Q5_1 => "nh_moe_up_relu2c_q5_1_m1",
            quant::Canonical::Nvfp4 => "nh_moe_up_relu2c_nvfp4_m1",
            _ => "nh_moe_up_relu2c_generic_m1",
        };
        let k_up_batch = match up.canonical {
            quant::Canonical::Iq4Nl => "nt_moe_up_relu2c_iq4nl_batch",
            quant::Canonical::Q4_0 => "nt_moe_up_relu2c_q4_0_batch",
            quant::Canonical::Q5_0 => "nt_moe_up_relu2c_q5_0_batch",
            quant::Canonical::Q5_1 => "nt_moe_up_relu2c_q5_1_batch",
            quant::Canonical::Nvfp4 => "nt_moe_up_relu2c_nvfp4_batch",
            _ => "nt_moe_up_relu2c_generic_batch",
        };

        if m == 1 {
            let g_up = [top_k as u32, (hid as u32 / 32).max(1), 1];
            if let Some((k_dn, rows_per_cta)) = qsc_moe_down_m1_kernel(down.canonical, hid) {
                unsafe {
                    self.kernels.launch(k_up_m1, &self.cfg_pdl(g_up, [256, 1, 1], stream, m), &mut ma)?;
                    self.kernels.launch(
                        k_dn,
                        &self.cfg_pdl(
                            [top_k as u32, (lat as u32).div_ceil(rows_per_cta), 1],
                            [256, 1, 1],
                            stream,
                            m,
                        ),
                        &mut ma,
                    )?;
                }
            } else {
                let k_dn = qsc_moe_down_dp4a_kernel(down.canonical, hid);
                let g_dn = [top_k as u32, (lat as u32).div_ceil(8), 1];
                unsafe {
                    self.kernels.launch(k_up_m1, &self.cfg_pdl(g_up, [256, 1, 1], stream, m), &mut ma)?;
                    self.kernels.launch(k_dn, &self.cfg_pdl(g_dn, [256, 1, 1], stream, m), &mut ma)?;
                }
            }
        } else {
            let grid_b = total_pairs.clamp(32, 256) as u32;
            unsafe {
                self.kernels.launch(
                    k_up_batch,
                    &LaunchConfig::new([(hid as u32 / 32).max(1), grid_b, 1], [256, 1, 1], stream),
                    &mut ma,
                )?;
            }
            if total_pairs <= 128 {
                if let Some(k_lpt) = qsc_moe_down_lpt_kernel(down.canonical, hid) {
                    let g_dn = [(lat as u32).div_ceil(32), total_pairs.min(e_cnt) as u32, 1];
                    unsafe {
                        self.kernels.launch(k_lpt, &LaunchConfig::new(g_dn, [256, 1, 1], stream), &mut ma)?;
                    }
                } else {
                    let k_dn = qsc_moe_down_dp4a_kernel(down.canonical, hid);
                    let g_dn = [total_pairs.min(e_cnt) as u32, (lat as u32).div_ceil(8), 1];
                    unsafe {
                        self.kernels.launch(k_dn, &LaunchConfig::new(g_dn, [256, 1, 1], stream), &mut ma)?;
                    }
                }
            } else {
                let g_dn = [grid_b, (lat as u32).div_ceil(64), 1];
                unsafe {
                    self.kernels.launch("qsc_moe_w2_imma", &LaunchConfig::new(g_dn, [128, 1, 1], stream), &mut ma)?;
                }
            }
        }

        // 5. Weighted partial sum + RMSNorm (`routed_expert_norm_w`) -> `lat_out` (BF16).
        let mut rn = NcMoeReduceNormArgs {
            partials_f32: self.ws.moe_partials.ptr(),
            top_weights: self.ws.moe_top_wts.ptr(),
            norm_w: if self.tp_is_tp() { 0 } else { moe.routed_expert_norm_w.ptr() },
            out_bf16: lat_out_ptr,
            num_tokens: m as i32,
            top_k: top_k as i32,
            latent_dim: lat as i32,
            eps: if self.tp_is_tp() { 0.0 } else { self.cfg.norm_eps },
        };
        unsafe {
            self.kernels.launch(
                "nc_moe_reduce_rmsnorm",
                &self.cfg_pdl([m as u32, 1, 1], [128, 1, 1], stream, m),
                &mut rn,
            )?;
        }
        Ok(())
    }

    /// Reduce the (pre-norm) latent across TP ranks, RMSNorm it and project back to `dim`.
    /// `fused_shared`: when `Some(shared_ptr)`, the shared-expert partial (`[m, dim]`) and the
    /// latent are reduced with ONE `[m, dim + latent]` AllReduce; `shared_ptr`/`lat_ptr` then
    /// alias the reduced fused row(s) for `m == 1` (zero-copy) or `shared_out`/`lat_out` after an
    /// unpack for `m > 1`. Returns the `(shared_ptr, latent_ptr)` to consume afterwards.
    #[allow(clippy::too_many_arguments)]
    fn launch_routed_moe_tail(
        &self,
        moe: &NemoLatentMoEGpu,
        stream: &Stream,
        lat_ptr: u64,
        shared_ptr: u64,
        routed_out_ptr: u64,
        m: usize,
        sync_idx: i32,
        fused_shared: bool,
    ) -> Result<(u64, u64)> {
        let lat = self.cfg.moe_latent_dim;
        let dim = self.cfg.dim;
        if !self.tp_is_tp() {
            self.launch_linear_bf16(&moe.routed_expert_up_proj, stream, lat_ptr, routed_out_ptr, m, dim, lat, false)?;
            return Ok((shared_ptr, lat_ptr));
        }
        let mut shared_out = shared_ptr;
        let mut lat_in = lat_ptr;
        if !fused_shared && self.tp_shard.uses_shared_allreduce() {
            // Large prefill rows: the shared partial is bandwidth-bound on its own, so reduce it
            // separately (no pack/unpack, smaller payload) before the latent collective.
            self.tp_allreduce_stream(stream, sync_idx, shared_ptr, shared_ptr, m, dim)?;
            self.tp_allreduce_stream(stream, sync_idx + 1, lat_ptr, self.ws.moe_lat_red.ptr(), m, lat)?;
            let mut rms = NcLayerNormArgs {
                inp: self.ws.moe_lat_red.ptr(),
                weight: moe.routed_expert_norm_w.ptr(),
                bias: 0,
                out: self.ws.moe_lat_red.ptr(),
                rows: m as i32,
                dim: lat as i32,
                eps: self.cfg.norm_eps,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "nc_rmsnorm_bf16",
                    &self.cfg_pdl([m as u32, 1, 1], [128, 1, 1], stream, m),
                    &mut rms,
                )?;
            }
            self.launch_linear_bf16(&moe.routed_expert_up_proj, stream, self.ws.moe_lat_red.ptr(), routed_out_ptr, m, dim, lat, false)?;
            return Ok((shared_ptr, self.ws.moe_lat_red.ptr()));
        }
        if fused_shared {
            let fused = self.ws.moe_fused.ptr();
            if m == 1 {
                // Decode: the shared w2 GEMV and the latent reduce wrote straight into the fused row.
                self.tp_allreduce_stream(stream, sync_idx, fused, fused, 1, dim + lat)?;
            } else {
                let mut pk = NcMoeFusedArgs {
                    shared: shared_ptr,
                    latent: lat_ptr,
                    fused,
                    m: m as i32,
                    dim: dim as i32,
                    latent_dim: lat as i32,
                    pack: 1,
                    _pad: 0,
                };
                unsafe {
                    self.kernels.launch(
                        "nc_moe_fused_pack",
                        &self.cfg_pdl([1, m as u32, 1], [256, 1, 1], stream, m),
                        &mut pk,
                    )?;
                }
                self.tp_allreduce_stream(stream, sync_idx, fused, fused, m, dim + lat)?;
                let mut up = NcMoeFusedArgs {
                    shared: self.ws.shared_out.ptr(),
                    latent: self.ws.moe_lat_red.ptr(),
                    fused,
                    m: m as i32,
                    dim: dim as i32,
                    latent_dim: lat as i32,
                    pack: 0,
                    _pad: 0,
                };
                unsafe {
                    self.kernels.launch(
                        "nc_moe_fused_pack",
                        &self.cfg_pdl([1, m as u32, 1], [256, 1, 1], stream, m),
                        &mut up,
                    )?;
                }
                shared_out = self.ws.shared_out.ptr();
                lat_in = self.ws.moe_lat_red.ptr();
            }
        } else {
            self.tp_allreduce_stream(stream, sync_idx, lat_ptr, self.ws.moe_lat_red.ptr(), m, lat)?;
            lat_in = self.ws.moe_lat_red.ptr();
        }
        let mut rms = NcLayerNormArgs {
            inp: lat_in,
            weight: moe.routed_expert_norm_w.ptr(),
            bias: 0,
            out: lat_in,
            rows: m as i32,
            dim: lat as i32,
            eps: self.cfg.norm_eps,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "nc_rmsnorm_bf16",
                &self.cfg_pdl([m as u32, 1, 1], [128, 1, 1], stream, m),
                &mut rms,
            )?;
        }
        self.launch_linear_bf16(&moe.routed_expert_up_proj, stream, lat_in, routed_out_ptr, m, dim, lat, false)?;
        Ok((shared_out, lat_in))
    }

    fn launch_clamped_mlp(
        &self,
        w1: &NemoLinear,
        w2: &NemoLinear,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        inter_dim: usize,
    ) -> Result<()> {
        self.launch_linear_bf16(w1, &self.stream_main, x_ptr, self.ws.dense_h1.ptr(), m, inter_dim, self.cfg.dim, false)?;
        let n_el = m * inter_dim;
        let mut act = NcClampRelu2Args {
            inp: self.ws.dense_h1.ptr(),
            out: self.ws.dense_h1.ptr(),
            n_elems: n_el as i32,
            clamp_scale: self.cfg.clamp_scale,
        };
        unsafe {
            self.kernels.launch(
                "nc_clamped_relu2_bf16",
                &self.cfg_pdl([(n_el as u32).div_ceil(256).min(1024), 1, 1], [256, 1, 1], &self.stream_main, m),
                &mut act,
            )?;
        }
        self.launch_linear_bf16(w2, &self.stream_main, self.ws.dense_h1.ptr(), out_ptr, m, self.cfg.dim, inter_dim, false)
    }

    // ========================================================================
    // Full 40-Block Trunk Forward DAG (Eager & CUDA-Graph Capturable!)
    // ========================================================================

    /// Enqueues the 40-block `NemoChonk` trunk forward pass for `m` tokens (`1 <= m <= ws.max_batch`)
    /// writing normed final hidden states `[m, dim]` (`BF16`) into `ws.normed_out`.
    fn enqueue_trunk_forward(
        &self,
        m: usize,
        base_pos: usize,
        use_dev_pos: bool,
        max_seq_kv: usize,
        save_spec_ckpts: bool,
    ) -> Result<()> {
        let pos_ptr = if use_dev_pos { self.ws.d_pos.ptr() } else { 0 };
        self.tp_begin_step()?;
        let mut sync_seq: i32 = 0;
        let mut emb = NcEmbedWideArgs {
            tokens: self.ws.tok_ids.ptr(),
            embed_w: self.weights.tok_embeddings.ptr(),
            streams_out: self.ws.streams.ptr(),
            num_tokens: m as i32,
            dim: self.cfg.dim as i32,
            num_residuals: self.cfg.num_residuals as i32,
            vocab_size: self.cfg.vocab_size as i32,
        };
        unsafe {
            self.kernels.launch(
                "nc_embed_init_wide",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                &mut emb,
            )?;
        }

        // Deferred write from preceding sublayer so write + next block's dual read fuse into ONE kernel!
        let mut pending_upd: u64 = 0;
        let mut pending_ext: u64 = 0;
        let mut pending_wl: u64 = 0;
        let mut pending_rl: u64 = 0;
        let mut pending_mx: u64 = 0;

        for (bi, blk) in self.weights.blocks.iter().enumerate() {
            let has_shortcut_moe = matches!(&blk.ffn, NemoFfnGpu::LatentMoE { .. }) && self.cfg.moe_shortcut;
            let (rd2, nw2, out2) = if let (true, NemoFfnGpu::LatentMoE { moe, .. }) = (has_shortcut_moe, &blk.ffn) {
                (
                    moe.shortcut_read_logit.as_ref().unwrap().ptr(),
                    moe.shortcut_pre_norm_w.ptr(),
                    self.ws.x_shortcut.ptr(),
                )
            } else {
                (0, 0, 0)
            };

            // Fused: commit previous block's FFN update + read current block's `x_mixer` (+ `x_shortcut`!)
            let mut w_pre = NcWideResArgs {
                streams: self.ws.streams.ptr(),
                update: pending_upd,
                extra_update: pending_ext,
                write_logit: pending_wl,
                retention_logit: pending_rl,
                mix3: pending_mx,
                read_logit1: blk.attn_conn.read_logit.ptr(),
                norm_w1: blk.attn_norm_w.ptr(),
                out1: self.ws.x_mixer.ptr(),
                read_logit2: rd2,
                norm_w2: nw2,
                out2,
                num_tokens: m as i32,
                dim: self.cfg.dim as i32,
                num_residuals: self.cfg.num_residuals as i32,
                max_forget: self.cfg.max_forget,
                eps: self.cfg.norm_eps,
                flags: if self.weights.is_gguf { 7 } else { 0 },
            };
            unsafe {
                self.kernels.launch(
                    self.wide_res_kernel(),
                    &self.cfg_pdl([m as u32, 1, 1], [if self.cfg.dim <= 4096 { 1024 } else { 256 }, 1, 1], &self.stream_main, m),
                    &mut w_pre,
                )?;
            }

            // Fork routed Shortcut-MoE onto `stream_moe` BEFORE the mixer even runs on `stream_main`!
            let fused_shared = self.tp_shard.uses_fused_shared_ar() && m <= MOE_FUSED_AR_MAX_M;
            let lat_out = if fused_shared && m == 1 {
                self.ws.moe_fused.ptr() + (self.cfg.dim * 2) as u64
            } else {
                self.ws.moe_lat_norm.ptr()
            };
            let overlapped = has_shortcut_moe && self.allow_overlap && self.tp_overlap_ok(m);
            if overlapped {
                if let NemoFfnGpu::LatentMoE { moe, .. } = &blk.ffn {
                    self.ev_fork.record(&self.stream_main)?;
                    self.ev_fork.wait_on(&self.stream_moe)?;
                    self.launch_routed_moe_experts(moe, &self.stream_moe, self.ws.x_shortcut.ptr(), lat_out, m, true)?;
                    self.ev_join.record(&self.stream_moe)?;
                }
            }

            // Run Mixer (`GDP` or `DSA`) on `stream_main`
            match &blk.mixer {
                NemoMixerGpu::Gdp(gdp) => {
                    let g_idx = self.block_to_gdp[bi].unwrap();
                    self.launch_gdp_mixer(
                        gdp,
                        &self.gdp_slots[g_idx],
                        self.ws.x_mixer.ptr(),
                        self.ws.mixer_out.ptr(),
                        m,
                        save_spec_ckpts,
                        sync_seq,
                    )?;
                    sync_seq += 1;
                }
                NemoMixerGpu::Dsa(dsa) => {
                    let d_idx = self.block_to_dsa[bi].unwrap();
                    self.launch_dsa_mixer(
                        dsa,
                        &self.dsa_slots[d_idx],
                        self.ws.x_mixer.ptr(),
                        self.ws.mixer_out.ptr(),
                        m,
                        base_pos,
                        pos_ptr,
                        max_seq_kv,
                        self.cfg.dsa_topk,
                        sync_seq,
                    )?;
                    sync_seq += 2;
                }
            }

            match &blk.ffn {
                NemoFfnGpu::None => {
                    pending_upd = self.ws.mixer_out.ptr();
                    pending_ext = 0;
                    pending_wl = blk.attn_conn.write_logit.ptr();
                    pending_rl = blk.attn_conn.retention_logit.ptr();
                    pending_mx = blk.attn_conn.mix3.as_ref().map_or(0, DeviceBuffer::ptr);
                }
                NemoFfnGpu::Dense { norm_w, conn, mlp } => {
                    let mut w_mid = NcWideResArgs {
                        streams: self.ws.streams.ptr(),
                        update: self.ws.mixer_out.ptr(),
                        extra_update: 0,
                        write_logit: blk.attn_conn.write_logit.ptr(),
                        retention_logit: blk.attn_conn.retention_logit.ptr(),
                        mix3: blk.attn_conn.mix3.as_ref().map_or(0, DeviceBuffer::ptr),
                        read_logit1: conn.read_logit.ptr(),
                        norm_w1: norm_w.ptr(),
                        out1: self.ws.x_ffn.ptr(),
                        read_logit2: 0,
                        norm_w2: 0,
                        out2: 0,
                        num_tokens: m as i32,
                        dim: self.cfg.dim as i32,
                        num_residuals: self.cfg.num_residuals as i32,
                        max_forget: self.cfg.max_forget,
                        eps: self.cfg.norm_eps,
                        flags: if self.weights.is_gguf { 7 } else { 0 },
                    };
                    unsafe {
                        self.kernels.launch(
                            self.wide_res_kernel(),
                            &LaunchConfig::new([m as u32, 1, 1], [if self.cfg.dim <= 4096 { 1024 } else { 256 }, 1, 1], &self.stream_main),
                            &mut w_mid,
                        )?;
                    }
                    let local_h = self.tp_shard.local_inter(self.cfg.hidden_dim);
                    self.launch_clamped_mlp(
                        &mlp.w1,
                        &mlp.w2,
                        self.ws.x_ffn.ptr(),
                        self.ws.shared_out.ptr(),
                        m,
                        local_h,
                    )?;
                    if self.tp_is_tp() {
                        self.tp_allreduce(
                            sync_seq,
                            self.ws.shared_out.ptr(),
                            self.ws.shared_out.ptr(),
                            m,
                            self.cfg.dim,
                        )?;
                        sync_seq += 1;
                    }
                    pending_upd = self.ws.shared_out.ptr();
                    pending_ext = 0;
                    pending_wl = conn.write_logit.ptr();
                    pending_rl = conn.retention_logit.ptr();
                    pending_mx = conn.mix3.as_ref().map_or(0, DeviceBuffer::ptr);
                }
                NemoFfnGpu::LatentMoE { norm_w, conn, moe } => {
                    let mut w_mid = NcWideResArgs {
                        streams: self.ws.streams.ptr(),
                        update: self.ws.mixer_out.ptr(),
                        extra_update: 0,
                        write_logit: blk.attn_conn.write_logit.ptr(),
                        retention_logit: blk.attn_conn.retention_logit.ptr(),
                        mix3: blk.attn_conn.mix3.as_ref().map_or(0, DeviceBuffer::ptr),
                        read_logit1: conn.read_logit.ptr(),
                        norm_w1: norm_w.ptr(),
                        out1: self.ws.x_ffn.ptr(),
                        read_logit2: 0,
                        norm_w2: 0,
                        out2: 0,
                        num_tokens: m as i32,
                        dim: self.cfg.dim as i32,
                        num_residuals: self.cfg.num_residuals as i32,
                        max_forget: self.cfg.max_forget,
                        eps: self.cfg.norm_eps,
                        flags: if self.weights.is_gguf { 7 } else { 0 },
                    };
                    unsafe {
                        self.kernels.launch(
                            self.wide_res_kernel(),
                            &LaunchConfig::new([m as u32, 1, 1], [if self.cfg.dim <= 4096 { 1024 } else { 256 }, 1, 1], &self.stream_main),
                            &mut w_mid,
                        )?;
                    }
                    let sh_local = self.tp_shard.shared_inter(&self.cfg);
                    let shared_dst = if fused_shared && m == 1 { self.ws.moe_fused.ptr() } else { self.ws.shared_out.ptr() };
                    self.launch_clamped_mlp(
                        &moe.shared_w1,
                        &moe.shared_w2,
                        self.ws.x_ffn.ptr(),
                        shared_dst,
                        m,
                        sh_local,
                    )?;
                    if overlapped {
                        self.ev_join.wait_on(&self.stream_main)?;
                    } else {
                        let rin = if has_shortcut_moe {
                            self.ws.x_shortcut.ptr()
                        } else {
                            self.ws.x_ffn.ptr()
                        };
                        self.launch_routed_moe_experts(moe, &self.stream_main, rin, lat_out, m, false)?;
                    }
                    let (shared_ptr, _) = self.launch_routed_moe_tail(
                        moe,
                        &self.stream_main,
                        lat_out,
                        shared_dst,
                        self.ws.routed_out.ptr(),
                        m,
                        sync_seq,
                        fused_shared,
                    )?;
                    sync_seq += if self.tp_shard.uses_shared_allreduce() && !fused_shared { 2 } else { 1 };
                    pending_upd = self.ws.routed_out.ptr();
                    pending_ext = shared_ptr;
                    pending_wl = conn.write_logit.ptr();
                    pending_rl = conn.retention_logit.ptr();
                    pending_mx = conn.mix3.as_ref().map_or(0, DeviceBuffer::ptr);
                }
            }
        }

        // Final wide-residual write + readout + RMSNorm -> `ws.normed_out`
        let mut w_end = NcWideResArgs {
            streams: self.ws.streams.ptr(),
            update: pending_upd,
            extra_update: pending_ext,
            write_logit: pending_wl,
            retention_logit: pending_rl,
            mix3: pending_mx,
            read_logit1: self.weights.final_read_logit.ptr(),
            norm_w1: self.weights.final_norm_w.ptr(),
            out1: self.ws.normed_out.ptr(),
            read_logit2: 0,
            norm_w2: 0,
            out2: 0,
            num_tokens: m as i32,
            dim: self.cfg.dim as i32,
            num_residuals: self.cfg.num_residuals as i32,
            max_forget: self.cfg.max_forget,
            eps: self.cfg.norm_eps,
            flags: if self.weights.is_gguf { 7 } else { 0 },
        };
        unsafe {
            self.kernels.launch(
                self.wide_res_kernel(),
                &self.cfg_pdl([m as u32, 1, 1], [if self.cfg.dim <= 4096 { 1024 } else { 256 }, 1, 1], &self.stream_main, m),
                &mut w_end,
            )
        }
    }

    // ========================================================================
    // Depth-3 MTP (`mtp_layers.0`) Forward Pass
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_forward(
        &self,
        mtp: &NemoMtpGpu,
        mtp_cache: &DsaCacheSlot,
        tok_ids_ptr: u64,
        tok_slot: i32,
        hidden_in_ptr: u64,
        out_h_ptr: u64,
        m: usize,
        base_pos: usize,
        pos_ptr: u64,
        max_seq_override: usize,
    ) -> Result<()> {
        self.tp_begin_step()?;
        let mut sync_seq: i32 = 0;
        let mut fc = NcMtpFuseNormCatArgs {
            tok_ids: tok_ids_ptr,
            embed_w: self.weights.tok_embeddings.ptr(),
            hidden_in: hidden_in_ptr,
            norm_e_w: mtp.norm_e_w.ptr(),
            norm_h_w: mtp.norm_h_w.ptr(),
            cat_out: self.ws.mtp_cat.ptr(),
            num_tokens: m as i32,
            dim: self.cfg.dim as i32,
            tok_slot,
            eps: self.cfg.norm_eps,
        };
        unsafe {
            self.kernels.launch(
                "nc_mtp_fuse_norm_cat",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                &mut fc,
            )?;
        }

        // `mtp_res = mtp_linear([norm_e(e), norm_h(h)])`
        self.launch_linear_bf16(
            &mtp.mtp_linear,
            &self.stream_main,
            self.ws.mtp_cat.ptr(),
            self.ws.mtp_res.ptr(),
            m,
            self.cfg.dim,
            2 * self.cfg.dim,
            false,
        )?;

        // `x_mixer = attention_norm(mtp_res)` and `x_shortcut = shortcut_pre_norm(mtp_res)`
        for &(nw, dst) in &[
            (mtp.attn_norm_w.ptr(), self.ws.x_mixer.ptr()),
            (mtp.moe.shortcut_pre_norm_w.ptr(), self.ws.x_shortcut.ptr()),
        ] {
            let mut rn = NcPlainAddRmsNormArgs {
                residual: self.ws.mtp_res.ptr(),
                add1: 0,
                add2: 0,
                norm_w: nw,
                normed_out: dst,
                num_tokens: m as i32,
                dim: self.cfg.dim as i32,
                eps: self.cfg.norm_eps,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "nc_plain_add_rmsnorm",
                    &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                    &mut rn,
                )?;
            }
        }

        let fused_shared = self.tp_shard.uses_fused_shared_ar() && m <= MOE_FUSED_AR_MAX_M;
        let lat_out = if fused_shared && m == 1 {
            self.ws.moe_fused.ptr() + (self.cfg.dim * 2) as u64
        } else {
            self.ws.moe_lat_norm.ptr()
        };
        let overlapped = self.cfg.mtp_shortcut_moe && self.allow_overlap && self.tp_overlap_ok(m);
        if overlapped {
            self.ev_fork.record(&self.stream_main)?;
            self.ev_fork.wait_on(&self.stream_moe)?;
            self.launch_routed_moe_experts(&mtp.moe, &self.stream_moe, self.ws.x_shortcut.ptr(), lat_out, m, true)?;
            self.ev_join.record(&self.stream_moe)?;
        }

        let max_seq = if max_seq_override > 0 {
            max_seq_override
        } else {
            (base_pos + m).max(1)
        };
        self.launch_dsa_mixer(
            &mtp.dsa,
            mtp_cache,
            self.ws.x_mixer.ptr(),
            self.ws.mixer_out.ptr(),
            m,
            base_pos,
            pos_ptr,
            max_seq,
            self.cfg.mtp_dsa_topk,
            sync_seq,
        )?;
        sync_seq += 2;

        // `mtp_res += attn_out; x_ffn = ffn_norm(mtp_res)`
        let mut post_attn = NcPlainAddRmsNormArgs {
            residual: self.ws.mtp_res.ptr(),
            add1: self.ws.mixer_out.ptr(),
            add2: 0,
            norm_w: mtp.ffn_norm_w.ptr(),
            normed_out: self.ws.x_ffn.ptr(),
            num_tokens: m as i32,
            dim: self.cfg.dim as i32,
            eps: self.cfg.norm_eps,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "nc_plain_add_rmsnorm",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                &mut post_attn,
            )?;
        }

        let sh_local = self.tp_shard.shared_inter(&self.cfg);
        let shared_dst = if fused_shared && m == 1 { self.ws.moe_fused.ptr() } else { self.ws.shared_out.ptr() };
        self.launch_clamped_mlp(
            &mtp.moe.shared_w1,
            &mtp.moe.shared_w2,
            self.ws.x_ffn.ptr(),
            shared_dst,
            m,
            sh_local,
        )?;

        if overlapped {
            self.ev_join.wait_on(&self.stream_main)?;
        } else {
            let rin = if self.cfg.mtp_shortcut_moe {
                self.ws.x_shortcut.ptr()
            } else {
                self.ws.x_ffn.ptr()
            };
            self.launch_routed_moe_experts(&mtp.moe, &self.stream_main, rin, lat_out, m, false)?;
        }
        let (shared_ptr, _) = self.launch_routed_moe_tail(
            &mtp.moe,
            &self.stream_main,
            lat_out,
            shared_dst,
            self.ws.routed_out.ptr(),
            m,
            sync_seq,
            fused_shared,
        )?;

        // `mtp_res += routed_out + shared_out; out_h = mtp_norm(mtp_res)`
        let mut fin = NcPlainAddRmsNormArgs {
            residual: self.ws.mtp_res.ptr(),
            add1: self.ws.routed_out.ptr(),
            add2: shared_ptr,
            norm_w: mtp.final_norm_w.ptr(),
            normed_out: out_h_ptr,
            num_tokens: m as i32,
            dim: self.cfg.dim as i32,
            eps: self.cfg.norm_eps,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "nc_plain_add_rmsnorm",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                &mut fin,
            )
        }
    }

    // ========================================================================
    // LM-Head Argmax / Seeded T > 0 Sampling & GDP Checkpoint Rollback
    // ========================================================================

    /// LM head over `n` rows (`m` tokens) writing F32 logits (`mode = 1` for `.qsc`).
    fn launch_lm_head_f32(
        &self,
        w: &NemoLinear,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match w {
            NemoLinear::Dev(lw) => lw.as_ref().gemm_f32_ex(
                &self.kernels,
                &self.stream_main,
                x_ptr,
                out_ptr,
                m,
                n,
                k,
                self.mxfp8_main_scratch(),
            ),
            NemoLinear::Qsc(q) => {
                ensure!(
                    q.rows == n && q.cols == k,
                    "QscLinear LM head shape {}x{} != {n}x{k}",
                    q.rows,
                    q.cols
                );
                q.launch(
                    &self.kernels,
                    &self.stream_main,
                    x_ptr,
                    self.qsc_x_scratch(false),
                    out_ptr,
                    m,
                    1,
                    0.0,
                    0,
                )
            }
            NemoLinear::QscMulti { .. } => {
                anyhow::bail!("QscMulti LM head is not supported; the output head must be one tensor")
            }
        }
    }

    /// Exact greedy argmax over F32 logits `[m, vocab]` (`q4_argmax_stage1/2`).
    fn launch_f32_argmax(
        &self,
        logits_ptr: u64,
        out_tok_ptr: u64,
        m: usize,
        vocab: usize,
    ) -> Result<()> {
        let num_parts = 64usize.min(vocab.max(1));
        let vals_bytes = align256(m * num_parts.max(1) * 4);
        let part_vals = self.ws.argmax_scratch.ptr();
        let part_idxs = part_vals + vals_bytes as u64;
        let mut aa = Q4ArgmaxArgs {
            logits: logits_ptr,
            part_vals,
            part_idxs,
            out_toks: out_tok_ptr,
            m: m as i32,
            vocab: vocab as i32,
            num_parts: num_parts as i32,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "q4_argmax_stage1",
                &LaunchConfig::new([num_parts as u32, m as u32, 1], [256, 1, 1], &self.stream_main),
                &mut aa,
            )?;
            self.kernels.launch(
                "q4_argmax_stage2",
                &LaunchConfig::new([1, m as u32, 1], [64, 1, 1], &self.stream_main),
                &mut aa,
            )?;
        }
        Ok(())
    }

    fn enqueue_select_tokens_vocab(
        &self,
        h_ptr: u64,
        out_tok_ptr: u64,
        m: usize,
        base_pos: usize,
        vocab_cap: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
    ) -> Result<()> {
        let greedy = sample.is_none_or(|(s, _)| s.temp <= 0.0);
        if let Some(ep) = &self.tp_ep {
            return self.enqueue_select_tokens_tp(ep, h_ptr, out_tok_ptr, m, base_pos, vocab_cap, sample);
        }
        if let NemoLinear::Dev(lw) = &self.weights.lm_head {
            if greedy && self.cfg.dim >= 128 && self.cfg.dim.is_multiple_of(128) {
                return lw.as_ref().launch_greedy_argmax(
                    &self.kernels,
                    &self.stream_main,
                    h_ptr,
                    self.ws.argmax_scratch.ptr(),
                    out_tok_ptr,
                    m,
                    vocab_cap,
                    self.cfg.dim,
                    0.0,
                    vocab_cap,
                );
            }
        }

        let logits_n = if greedy && matches!(self.weights.lm_head, NemoLinear::Qsc(_)) {
            vocab_cap
        } else {
            self.cfg.vocab_size
        };
        self.launch_lm_head_f32(
            &self.weights.lm_head,
            h_ptr,
            self.ws.logits_f32.ptr(),
            m,
            logits_n,
            self.cfg.dim,
        )?;
        if greedy && matches!(self.weights.lm_head, NemoLinear::Qsc(_)) {
            self.launch_f32_argmax(self.ws.logits_f32.ptr(), out_tok_ptr, m, vocab_cap)?;
            return Ok(());
        }

        let mut params = [[0.0f32; 4]; MAX_SPEC_W];
        let mut seeds = [0u64; MAX_SPEC_W];
        if let Some((cfg, seed)) = sample.filter(|(c, _)| c.temp > 0.0) {
            for r in 0..m {
                params[r] = [cfg.temp, cfg.top_p, cfg.min_p, crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k)];
                seeds[r] = inkling_sample_seed(seed, base_pos + r);
            }
        } else {
            for r in 0..m {
                params[r] = [0.0, 1.0, 0.0, 1.0];
            }
        }
        self.ws
            .sample_params
            .write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream_main)?;
        self.ws
            .sample_seeds
            .write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream_main)?;

        let mut sa = Ink2VocabRedArgs {
            logits: self.ws.logits_f32.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: out_tok_ptr,
            temp_ptr: self.ws.sample_params.ptr(),
            rng_ptr: self.ws.sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: self.cfg.vocab_size as i32,
            unpadded_vocab: self.cfg.vocab_size as i32,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream_main),
                &mut sa,
            )
        }
    }

    fn enqueue_select_tokens(
        &self,
        h_ptr: u64,
        out_tok_ptr: u64,
        m: usize,
        base_pos: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
    ) -> Result<()> {
        self.enqueue_select_tokens_vocab(h_ptr, out_tok_ptr, m, base_pos, self.cfg.vocab_size, sample)
    }

    /// Vocabulary-parallel LM head (`local_vocab > 0`): every rank scans only its row slice and the
    /// ranks exchange per-row `(best logit, token)` packets, so each token reads `1/n_ranks` of the
    /// `262,144 x 3072` head. Greedy uses the fused per-tile argmax + `tp{2,4}_vocab_argmax_reduce`;
    /// sampled rows use the exact distributed top-k rejection sampler.
    /// Vocabulary-parallel LM head (`local_vocab > 0`): every rank scans only its row slice and the
    /// ranks exchange per-row `(best logit, token)` packets, so each token reads `1/n_ranks` of the
    /// `262,144 x 3072` head. Greedy uses the fused per-tile argmax + `tp{2,4}_vocab_argmax_reduce`;
    /// sampled rows use the exact distributed top-k rejection sampler.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_select_tokens_tp(
        &self,
        ep: &TpRankEndpoints,
        h_ptr: u64,
        out_tok_ptr: u64,
        m: usize,
        base_pos: usize,
        vocab_cap: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
    ) -> Result<()> {
        let (cap_off, cap_len) = self.tp_shard.lm_head_cap_rows(&self.cfg, vocab_cap);
        let num_tiles = cap_len.div_ceil(16);
        // Vocab exchanges use ring slots `0..4` with a sequence distinct from the trunk collectives.
        const VOCAB_SYNC_BASE: i32 = 200;
        ensure!(
            ep.syncs_per_step > VOCAB_SYNC_BASE + MAX_SPEC_W as i32,
            "TP syncs_per_step {} too small for the vocab exchange",
            ep.syncs_per_step
        );
        let sampling = sample.filter(|(c, _)| c.temp > 0.0);
        if let NemoLinear::Qsc(_) = &self.weights.lm_head {
            // `.qsc` head: this rank holds its vocabulary slice, so always score all local rows
            // (`vocab_cap` only narrows MTP drafting; the full-vocab proposal is lossless).
            let (local_off, local_len) = self.tp_shard.lm_head_rows(&self.cfg);
            ensure!(local_len > 0, "QSC TP LM head requires rows on every rank");
            self.launch_lm_head_f32(
                &self.weights.lm_head,
                h_ptr,
                self.ws.logits_f32.ptr(),
                m,
                local_len,
                self.cfg.dim,
            )?;
            if let Some((sc, seed)) = sampling {
                for r in 0..m {
                    self.write_tp_sample_cfg(sc, inkling_sample_seed(seed, base_pos + r), r)?;
                    ep.launch_vocab_sample(
                        &self.kernels,
                        &self.stream_main,
                        VOCAB_SYNC_BASE + r as i32,
                        self.ws.logits_f32.ptr() + (r * local_len * 4) as u64,
                        self.tp_packed(r),
                        self.tp_cfg(r),
                        out_tok_ptr + (r * 4) as u64,
                        local_len,
                        local_off,
                        self.cfg.vocab_size,
                    )?;
                }
                return Ok(());
            }
            return ep.launch_vocab_argmax_ex(
                &self.kernels,
                &self.stream_main,
                VOCAB_SYNC_BASE,
                self.ws.logits_f32.ptr(),
                0,
                out_tok_ptr,
                m,
                local_len,
                local_off,
                self.cfg.vocab_size,
                0.0,
                0,
            );
        }
        let local_row0 = cap_off.saturating_sub(self.tp_shard.vocab_offset);
        let head = match &self.weights.lm_head {
            NemoLinear::Dev(lw) => lw.slice_rows(local_row0, self.cfg.dim),
            _ => unreachable!(),
        };
        if sampling.is_none() {
            // Greedy: fused GEMV + per-tile argmax over this rank's rows, then exchange.
            let vals_bytes = align256(m * num_tiles.max(1) * 4);
            let part_vals = self.ws.argmax_scratch.ptr();
            let part_idxs = part_vals + vals_bytes as u64;
            if cap_len > 0 && self.cfg.dim >= 128 && self.cfg.dim.is_multiple_of(128) {
                let seg = head.rows_gemm_seg_step(h_ptr, part_vals, cap_len, 0, 16, true);
                crate::weights::LinearWeightRef::launch_rows_gemm_segments(
                    &[seg],
                    &self.kernels,
                    &self.stream_main,
                    m,
                    self.cfg.dim,
                    3,
                    0.0,
                    cap_len as i32,
                    part_idxs,
                )?;
            } else if cap_len > 0 {
                // F32 local logits + exact argmax through the distributed top-k sampler (`top_k = 1`).
                head.gemm_f32_ex(
                    &self.kernels,
                    &self.stream_main,
                    h_ptr,
                    self.ws.logits_f32.ptr(),
                    m,
                    cap_len,
                    self.cfg.dim,
                    self.mxfp8_main_scratch(),
                )?;
                for r in 0..m {
                    self.write_tp_sample_cfg(&CudaSampleCfg { temp: 1.0, top_p: 1.0, min_p: 0.0, top_k: 1, presence_penalty: 0.0 }, 1, r)?;
                    ep.launch_vocab_sample(
                        &self.kernels,
                        &self.stream_main,
                        VOCAB_SYNC_BASE + r as i32,
                        self.ws.logits_f32.ptr() + (r * cap_len * 4) as u64,
                        self.tp_packed(r),
                        self.tp_cfg(r),
                        out_tok_ptr + (r * 4) as u64,
                        cap_len,
                        cap_off,
                        self.cfg.vocab_size,
                    )?;
                }
                return Ok(());
            }
            return ep.launch_vocab_argmax_ex(
                &self.kernels,
                &self.stream_main,
                VOCAB_SYNC_BASE,
                part_vals,
                part_idxs,
                out_tok_ptr,
                m,
                num_tiles,
                cap_off,
                self.cfg.vocab_size,
                0.0,
                2,
            );
        }
        // Sampled (`T > 0`): local F32 logits, exact distributed top-k / top-p / min_p sampling per row.
        let (sc, seed) = sampling.unwrap();
        ensure!(cap_len > 0, "sampled decode requires vocab rows on every rank");
        head.gemm_f32_ex(
            &self.kernels,
            &self.stream_main,
            h_ptr,
            self.ws.logits_f32.ptr(),
            m,
            cap_len,
            self.cfg.dim,
            self.mxfp8_main_scratch(),
        )?;
        for r in 0..m {
            self.write_tp_sample_cfg(sc, inkling_sample_seed(seed, base_pos + r), r)?;
            ep.launch_vocab_sample(
                &self.kernels,
                &self.stream_main,
                VOCAB_SYNC_BASE + r as i32,
                self.ws.logits_f32.ptr() + (r * cap_len * 4) as u64,
                self.tp_packed(r),
                self.tp_cfg(r),
                out_tok_ptr + (r * 4) as u64,
                cap_len,
                cap_off,
                self.cfg.vocab_size,
            )?;
        }
        Ok(())
    }

    /// Write `Tp2SampleCfg { inv_temp, top_p, min_p, top_k, rng, _pad }` for row `r`.
    fn write_tp_sample_cfg(&self, sc: &CudaSampleCfg, rng: u64, r: usize) -> Result<()> {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&(1.0f32 / sc.temp.max(1e-6)).to_le_bytes());
        buf[4..8].copy_from_slice(&sc.top_p.to_le_bytes());
        buf[8..12].copy_from_slice(&sc.min_p.to_le_bytes());
        let top_k = if sc.top_k == 0 { 0 } else { sc.top_k.clamp(1, 256) as i32 };
        buf[12..16].copy_from_slice(&top_k.to_le_bytes());
        buf[16..24].copy_from_slice(&rng.to_le_bytes());
        self.ws
            .tp_sample_cfg
            .write_async(r * 32, &buf, &self.stream_main)
    }

    /// Restore all 32 `GDP` states to the exact post-token `ckpt_idx` (`0..W-1`) snapshot via async `DtoD`!
    fn rollback_gdp_to_ckpt(&self, ckpt_idx: usize) -> Result<()> {
        let st_bytes = self.tp_shard.gdp_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim * 4;
        let cv_bytes = self.tp_shard.gdp_conv_dims(&self.cfg).1 * 3 * 2;
        for slot in &self.gdp_slots {
            copy_dtod_async(
                slot.state.ptr(),
                slot.state_ckpts.ptr() + (ckpt_idx * st_bytes) as u64,
                st_bytes,
                &self.stream_main,
            )?;
            copy_dtod_async(
                slot.conv_state.ptr(),
                slot.conv_ckpts.ptr() + (ckpt_idx * cv_bytes) as u64,
                cv_bytes,
                &self.stream_main,
            )?;
        }
        Ok(())
    }

    /// Snapshot current GPU `gdp_slots` + `last_h_ptr` (`BF16 [dim]`) into `prefix_ring` via async `DtoD` (`~15 us`!).
    fn save_gpu_prefix_slot(&mut self, tokens: &[u32], last_h_ptr: u64, pin: bool) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let Some(idx) = self.prefix_ring.pick_victim(tokens) else {
            return Ok(());
        };
        self.prefix_ring.clock += 1;
        let stamp = self.prefix_ring.clock;
        let slot = &mut self.prefix_ring.slots[idx];
        for (i, g) in self.gdp_slots.iter().enumerate() {
            copy_dtod_async(slot.gdp_states[i].ptr(), g.state.ptr(), g.state.len(), &self.stream_main)?;
            copy_dtod_async(
                slot.gdp_convs[i].ptr(),
                g.conv_state.ptr(),
                g.conv_state.len(),
                &self.stream_main,
            )?;
        }
        copy_dtod_async(
            slot.last_normed_h.ptr(),
            last_h_ptr,
            self.cfg.dim * 2,
            &self.stream_main,
        )?;
        slot.tokens.clear();
        slot.tokens.extend_from_slice(tokens);
        slot.mtp_ready_pos = self.mtp_pos;
        slot.pinned = pin;
        slot.stamp = stamp;
        Ok(())
    }

    /// Snapshot post-token `ckpt_k` (`0..n_advance`) from a just-verified speculative batch
    /// (`ckpt_k + 1 < n_advance` reads `state_ckpts[ckpt_k]`/`conv_ckpts[ckpt_k]`; otherwise live `state`/`conv_state`),
    /// capturing the exact post-`[/THINK]` (`token == 35`) GPU prefix state in `15 us` `DtoD` even mid-batch
    /// so OpenAI/Anthropic multi-turn tool calls with synthetic `tool_call_id`s hit `100%` of `prompt + [THINK]...[/THINK]`!
    fn save_gpu_prefix_slot_at_spec_ckpt(&mut self, prefix_len: usize, ckpt_k: usize, n_advance: usize) -> Result<()> {
        if prefix_len == 0 || prefix_len > self.active_tokens.len() {
            return Ok(());
        }
        let Some(idx) = self.prefix_ring.pick_victim(&self.active_tokens[..prefix_len]) else {
            return Ok(());
        };
        self.prefix_ring.clock += 1;
        let stamp = self.prefix_ring.clock;
        let st_bytes = self.tp_shard.gdp_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim * 4;
        let cv_bytes = self.tp_shard.gdp_conv_dims(&self.cfg).1 * 3 * 2;
        let slot = &mut self.prefix_ring.slots[idx];
        for (i, g) in self.gdp_slots.iter().enumerate() {
            let (src_st, src_cv) = if ckpt_k + 1 < n_advance {
                (
                    g.state_ckpts.ptr() + (ckpt_k * st_bytes) as u64,
                    g.conv_ckpts.ptr() + (ckpt_k * cv_bytes) as u64,
                )
            } else {
                (g.state.ptr(), g.conv_state.ptr())
            };
            copy_dtod_async(slot.gdp_states[i].ptr(), src_st, st_bytes, &self.stream_main)?;
            copy_dtod_async(slot.gdp_convs[i].ptr(), src_cv, cv_bytes, &self.stream_main)?;
        }
        copy_dtod_async(
            slot.last_normed_h.ptr(),
            self.ws.normed_out.ptr() + (ckpt_k * self.cfg.dim * 2) as u64,
            self.cfg.dim * 2,
            &self.stream_main,
        )?;
        slot.tokens.clear();
        slot.tokens.extend_from_slice(&self.active_tokens[..prefix_len]);
        slot.mtp_ready_pos = self.mtp_pos.min(prefix_len.saturating_sub(1));
        slot.pinned = false;
        slot.stamp = stamp;
        Ok(())
    }

    fn restore_gpu_prefix_slot(&mut self, slot_idx: usize) -> Result<()> {
        let slot = &self.prefix_ring.slots[slot_idx];
        let hit_len = slot.tokens.len();
        let mtp_ready = slot.mtp_ready_pos;
        for (i, g) in self.gdp_slots.iter().enumerate() {
            copy_dtod_async(g.state.ptr(), slot.gdp_states[i].ptr(), g.state.len(), &self.stream_main)?;
            copy_dtod_async(
                g.conv_state.ptr(),
                slot.gdp_convs[i].ptr(),
                g.conv_state.len(),
                &self.stream_main,
            )?;
        }
        copy_dtod_async(
            self.ws.mtp_prev_h.ptr(),
            slot.last_normed_h.ptr(),
            self.cfg.dim * 2,
            &self.stream_main,
        )?;
        self.pos = hit_len;
        self.mtp_pos = mtp_ready;
        self.has_prev_h = true;
        self.active_tokens.clear();
        self.active_tokens.extend_from_slice(&slot.tokens);
        Ok(())
    }

    // ========================================================================
    // Prefill, Prefix-Cache & First-Token Generation
    // ========================================================================

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        self.primed_prefix_len = None;
        self.prefix_ring.unpin_all();
        let _ = self.prefill_internal(prefix, None, true)?;
        if let Some(idx) = self.prefix_ring.best_match(prefix) {
            if self.prefix_ring.slots[idx].tokens.len() == prefix.len() {
                self.prefix_ring.slots[idx].pinned = true;
            }
        }
        self.primed_prefix_len = Some(prefix.len());
        Ok(prefix.len())
    }

    fn prefill_internal(
        &mut self,
        prompt: &[u32],
        sample: Option<(&CudaSampleCfg, u64)>,
        save_cache: bool,
    ) -> Result<u32> {
        self.ctx.bind()?;
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        ensure!(
            prompt.len() <= self.max_ctx,
            "prompt len {} exceeds max_ctx {}",
            prompt.len(),
            self.max_ctx
        );

        // 1. Zero-copy in-place continuation when `active_tokens` (`prompt_prev + generated_prev`)
        //    is ALREADY live in `gdp_slots` + `dsa_slots` as a prefix of `prompt`!
        let mut start = 0usize;
        let act_len = self.active_tokens.len();
        let live_match = act_len > 0
            && act_len == self.pos
            && self.has_prev_h
            && act_len <= prompt.len()
            && self.prefix_ring.dsa_lineage.len() >= act_len
            && prompt[..act_len] == self.active_tokens[..]
            && self.prefix_ring.dsa_lineage[..act_len] == self.active_tokens[..];

        if live_match {
            if act_len == prompt.len() {
                self.last_hit = act_len;
                self.suffix.clear();
                self.suffix.ingest(prompt);
                self.enqueue_select_tokens(
                    self.ws.mtp_prev_h.ptr(),
                    self.ws.out_toks.ptr(),
                    1,
                    act_len - 1,
                    sample,
                )?;
                let mut t0 = [0i32; 1];
                self.stream_main.synchronize()?;
                self.ws.out_toks.read(0, bytemuck::cast_slice_mut(&mut t0))?;
                return Ok(t0[0] as u32);
            }
            start = act_len;
        } else if let Some(slot_idx) = self.prefix_ring.best_match(prompt) {
            // 2. GPU-resident `DtoD` LCP snapback (`~15 us`!) to highest valid checkpoint `<= prompt.len()`
            let slen = self.prefix_ring.slots[slot_idx].tokens.len();
            self.restore_gpu_prefix_slot(slot_idx)?;
            if slen == prompt.len() {
                self.last_hit = slen;
                self.suffix.clear();
                self.suffix.ingest(prompt);
                self.enqueue_select_tokens(
                    self.ws.mtp_prev_h.ptr(),
                    self.ws.out_toks.ptr(),
                    1,
                    slen - 1,
                    sample,
                )?;
                let mut t0 = [0i32; 1];
                self.stream_main.synchronize()?;
                self.ws.out_toks.read(0, bytemuck::cast_slice_mut(&mut t0))?;
                return Ok(t0[0] as u32);
            }
            start = slen;
        }

        if start == 0 {
            self.reset()?;
        }
        self.last_hit = start;
        self.prefix_ring.will_overwrite_from(start, &prompt[start..]);
        self.suffix.clear();
        self.suffix.ingest(prompt);

        let dim_bytes = self.cfg.dim * 2;
        // Bridge MTP KV slot `start - 1` using `(prompt[start], mtp_prev_h)` when MTP is warm up to `start - 1`.
        if start > 0 && self.has_prev_h && self.mtp_pos + 1 == start {
            if let (Some(mtp), Some(mcache)) = (&self.weights.mtp, &self.mtp_dsa_slot) {
                let next_t = [prompt[start] as i32];
                self.ws
                    .tok_ids
                    .write_async(0, bytemuck::cast_slice(&next_t), &self.stream_main)?;
                self.enqueue_mtp_forward(
                    mtp,
                    mcache,
                    self.ws.tok_ids.ptr(),
                    0,
                    self.ws.mtp_prev_h.ptr(),
                    self.ws.mtp_step_h.ptr(),
                    1,
                    start - 1,
                    0,
                    0,
                )?;
                self.mtp_pos = start;
            }
        }

        let periodic_step = (prompt.len() / 8).max(self.chunk_size);
        let tail_anchor = prompt.len().saturating_sub(256.min(prompt.len() / 4));
        let mut saved_tail_anchor = tail_anchor <= start || tail_anchor >= prompt.len();
        let mut next_periodic = ((start / periodic_step) + 1) * periodic_step;
        let mut cur = start;
        let mut last_chunk_len = 0usize;
        while cur < prompt.len() {
            let mut end = (cur + self.chunk_size).min(prompt.len());
            if save_cache {
                if !saved_tail_anchor && cur < tail_anchor && end > tail_anchor {
                    end = tail_anchor;
                }
                if next_periodic < prompt.len() && cur < next_periodic && end > next_periodic {
                    end = next_periodic;
                }
            }
            let m = end - cur;
            let chunk_i32: Vec<i32> = prompt[cur..end].iter().map(|&t| t as i32).collect();
            self.ws
                .tok_ids
                .write_async(0, bytemuck::cast_slice(&chunk_i32), &self.stream_main)?;
            self.enqueue_trunk_forward(m, cur, false, end, false)?;

            if let (Some(mtp), Some(mcache)) = (&self.weights.mtp, &self.mtp_dsa_slot) {
                let mtp_m = if end < prompt.len() { m } else { m.saturating_sub(1) };
                if mtp_m > 0 {
                    let next_i32: Vec<i32> = prompt[cur + 1..cur + 1 + mtp_m].iter().map(|&t| t as i32).collect();
                    self.ws
                        .tok_ids
                        .write_async(0, bytemuck::cast_slice(&next_i32), &self.stream_main)?;
                    self.enqueue_mtp_forward(
                        mtp,
                        mcache,
                        self.ws.tok_ids.ptr(),
                        0,
                        self.ws.normed_out.ptr(),
                        self.ws.mtp_step_h.ptr(),
                        mtp_m,
                        cur,
                        0,
                        0,
                    )?;
                    self.mtp_pos = cur + mtp_m;
                }
            }

            if save_cache && end < prompt.len() && (end >= next_periodic || (!saved_tail_anchor && end == tail_anchor)) {
                let ck_h_ptr = self.ws.normed_out.ptr() + ((m - 1) * dim_bytes) as u64;
                let saved_mtp = self.mtp_pos;
                self.mtp_pos = end.saturating_sub(1);
                self.save_gpu_prefix_slot(&prompt[..end], ck_h_ptr, false)?;
                self.mtp_pos = saved_mtp;
                if end == tail_anchor {
                    saved_tail_anchor = true;
                }
                if end >= next_periodic {
                    next_periodic = ((end / periodic_step) + 1) * periodic_step;
                }
            }

            cur = end;
            last_chunk_len = m;
        }

        let last_h_off = (last_chunk_len - 1) * dim_bytes;
        copy_dtod_async(
            self.ws.mtp_prev_h.ptr(),
            self.ws.normed_out.ptr() + last_h_off as u64,
            dim_bytes,
            &self.stream_main,
        )?;
        self.enqueue_select_tokens(
            self.ws.normed_out.ptr() + last_h_off as u64,
            self.ws.out_toks.ptr(),
            1,
            prompt.len() - 1,
            sample,
        )?;

        self.pos = prompt.len();
        self.has_prev_h = true;
        self.active_tokens.truncate(start);
        self.active_tokens.extend_from_slice(&prompt[start..]);

        if save_cache {
            self.save_gpu_prefix_slot(prompt, self.ws.mtp_prev_h.ptr(), false)?;
        }
        self.stream_main.synchronize()?;

        let mut tok0 = [0i32; 1];
        self.ws.out_toks.read(0, bytemuck::cast_slice_mut(&mut tok0))?;
        Ok(tok0[0] as u32)
    }

    pub fn eval_logits(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        let keep_primed = self.primed_prefix_len.is_some_and(|plen| plen < prompt.len());
        let _ = self.prefill_internal(prompt, None, !keep_primed)?;
        let (_, v_len) = self.tp_shard.lm_head_rows(&self.cfg);
        self.launch_lm_head_f32(
            &self.weights.lm_head,
            self.ws.mtp_prev_h.ptr(),
            self.ws.logits_f32.ptr(),
            1,
            v_len,
            self.cfg.dim,
        )?;
        self.stream_main.synchronize()?;
        let mut out = vec![0.0f32; v_len];
        self.ws.logits_f32.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    // ========================================================================
    // M = 1 CUDA-Graphed Decode Step & Depth-3 MTP M = 4 Speculative Step
    // ========================================================================

    fn step_m1_with_presence(
        &mut self,
        cur_tok: u32,
        sample: (&CudaSampleCfg, u64),
        step_idx: usize,
        pp: &model::sample::PresencePenalty,
        d_pp_seen: &mut Option<DeviceBuffer>,
    ) -> Result<u32> {
        ensure!(self.pos < self.max_ctx, "context capacity {} reached", self.max_ctx);
        let seq_bucket = graph_seq_bucket(self.pos + 1, self.max_ctx);
        let tok_arr = [cur_tok as i32];
        let pos_arr = [self.pos as i32];
        self.ws
            .tok_ids
            .write_async(0, bytemuck::cast_slice(&tok_arr), &self.stream_main)?;
        self.ws
            .d_pos
            .write_async(0, bytemuck::cast_slice(&pos_arr), &self.stream_main)?;
        self.enqueue_trunk_forward(1, 0, false, seq_bucket, false)?;

        let (local_off, local_len) = self.tp_shard.lm_head_rows(&self.cfg);
        self.launch_lm_head_f32(
            &self.weights.lm_head,
            self.ws.normed_out.ptr(),
            self.ws.logits_f32.ptr(),
            1,
            local_len,
            self.cfg.dim,
        )?;
        if pp.is_active() {
            let seen = pp.seen_ids();
            let need = (seen.len() * 4).max(16);
            if d_pp_seen.as_ref().is_none_or(|b| b.len() < need) {
                *d_pp_seen = Some(DeviceBuffer::alloc(&self.ctx, need.next_power_of_two())?);
            }
            let buf = d_pp_seen.as_ref().unwrap();
            buf.write(0, bytemuck::cast_slice(seen))?;
            let mut pa = crate::params::QscPresencePenaltyArgs {
                logits: self.ws.logits_f32.ptr(),
                seen_ids: buf.ptr(),
                n_seen: seen.len() as i32,
                vocab_offset: local_off as i32,
                local_vocab: local_len as i32,
                penalty: pp.penalty(),
            };
            unsafe {
                self.kernels.launch(
                    "qsc_apply_presence_penalty_f32",
                    &LaunchConfig::new([(seen.len() as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream_main),
                    &mut pa,
                )?;
            }
        }
        let (sc, seed) = sample;
        if let Some(ep) = &self.tp_ep {
            const VOCAB_SYNC_BASE: i32 = 200;
            if sc.temp > 0.0 {
                self.write_tp_sample_cfg(sc, inkling_sample_seed(seed, step_idx), 0)?;
                ep.launch_vocab_sample(
                    &self.kernels,
                    &self.stream_main,
                    VOCAB_SYNC_BASE,
                    self.ws.logits_f32.ptr(),
                    self.tp_packed(0),
                    self.tp_cfg(0),
                    self.ws.out_toks.ptr(),
                    local_len,
                    local_off,
                    self.cfg.vocab_size,
                )?;
            } else {
                ep.launch_vocab_argmax_ex(
                    &self.kernels,
                    &self.stream_main,
                    VOCAB_SYNC_BASE,
                    self.ws.logits_f32.ptr(),
                    0,
                    self.ws.out_toks.ptr(),
                    1,
                    local_len,
                    local_off,
                    self.cfg.vocab_size,
                    0.0,
                    0,
                )?;
            }
        } else {
            let param = if sc.temp > 0.0 {
                [sc.temp, sc.top_p, sc.min_p, crate::host::clamp_gpu_sample_top_k_f32(sc.top_k)]
            } else {
                [0.0f32, 1.0, 0.0, 1.0]
            };
            let seed_arr = [inkling_sample_seed(seed, step_idx)];
            self.ws
                .sample_params
                .write_async(0, bytemuck::cast_slice(&param), &self.stream_main)?;
            self.ws
                .sample_seeds
                .write_async(0, bytemuck::cast_slice(&seed_arr), &self.stream_main)?;
            let mut sa = Ink2VocabRedArgs {
                logits: self.ws.logits_f32.ptr(),
                draft_logits: 0,
                anchor_tok: 0,
                part_vals: 0,
                part_idxs: 0,
                out_tok: self.ws.out_toks.ptr(),
                temp_ptr: self.ws.sample_params.ptr(),
                rng_ptr: self.ws.sample_seeds.ptr(),
                rows: 1,
                vocab_size: local_len as i32,
                unpadded_vocab: self.cfg.vocab_size as i32,
                num_parts: 0,
            };
            unsafe {
                self.kernels.launch(
                    "ink2_sample_rows_f32",
                    &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream_main),
                    &mut sa,
                )?;
            }
        }
        self.stream_main.synchronize()?;
        let mut out_i32 = [0i32; 1];
        self.ws.out_toks.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        self.pos += 1;
        Ok(out_i32[0] as u32)
    }

    fn step_m1(&mut self, cur_tok: u32, sample: Option<(&CudaSampleCfg, u64)>) -> Result<u32> {
        ensure!(self.pos < self.max_ctx, "context capacity {} reached", self.max_ctx);
        let greedy = sample.is_none_or(|(s, _)| s.temp <= 0.0);
        let seq_bucket = graph_seq_bucket(self.pos + 1, self.max_ctx);

        let tok_arr = [cur_tok as i32];
        let pos_arr = [self.pos as i32];
        self.ws
            .tok_ids
            .write_async(0, bytemuck::cast_slice(&tok_arr), &self.stream_main)?;
        self.ws
            .d_pos
            .write_async(0, bytemuck::cast_slice(&pos_arr), &self.stream_main)?;

        if greedy && self.allow_cuda_graph && self.cfg.dim >= 128 && self.cfg.dim.is_multiple_of(128) {
            let need_capture = self.m_graphs[0].as_ref().is_none_or(|g| g.seq_bucket != seq_bucket);
            if need_capture {
                self.stream_main.synchronize()?;
                let cap = Graph::begin_capture_relaxed(&self.stream_main)?;
                self.enqueue_trunk_forward(1, 0, true, seq_bucket, false)?;
                self.enqueue_select_tokens(self.ws.normed_out.ptr(), self.ws.out_toks.ptr(), 1, 0, None)?;
                let graph = cap.end()?;
                let exec = graph.instantiate(0)?;
                exec.upload(&self.stream_main)?;
                self.m_graphs[0] = Some(CapturedDecodeGraph { seq_bucket, exec });
            }
            self.m_graphs[0].as_ref().unwrap().exec.launch(&self.stream_main)?;
        } else {
            self.enqueue_trunk_forward(1, self.pos, false, self.pos + 1, false)?;
            self.enqueue_select_tokens(
                self.ws.normed_out.ptr(),
                self.ws.out_toks.ptr(),
                1,
                self.pos,
                sample,
            )?;
        }

        let dim_bytes = self.cfg.dim * 2;
        copy_dtod_async(
            self.ws.mtp_prev_h.ptr(),
            self.ws.normed_out.ptr(),
            dim_bytes,
            &self.stream_main,
        )?;
        self.stream_main.synchronize()?;
        self.pos += 1;

        let mut next_tok = [0i32; 1];
        self.ws.out_toks.read(0, bytemuck::cast_slice_mut(&mut next_tok))?;
        Ok(next_tok[0] as u32)
    }

    /// Propose up to `max_draft` (`1..=3`) tokens using `mtp_layers.0` unrolled across depth `1..=3`,
    /// refreshing any previously accepted draft slots with exact teacher-forced target hidden states first.
    /// Propose up to `max_draft` (`1..=3`) tokens using `mtp_layers.0` unrolled across depth `1..=3`,
    /// refreshing any previously accepted draft slots with exact teacher-forced target hidden states first.
    fn draft_mtp_tokens(&mut self, cur_tok: u32, max_draft: usize, refresh_toks: &[u32]) -> Result<Vec<u32>> {
        let (Some(mtp), Some(mcache)) = (&self.weights.mtp, &self.mtp_dsa_slot) else {
            return Ok(Vec::new());
        };
        let depth = max_draft.min(self.cfg.mtp_depth).min(MAX_SPEC_W - 1);
        if depth == 0 || !self.has_prev_h || self.pos + depth >= self.max_ctx {
            return Ok(Vec::new());
        }

        let dim_bytes = self.cfg.dim * 2;
        let refresh_toks = if refresh_toks.len() < MAX_SPEC_W && self.mtp_pos + refresh_toks.len() + 1 == self.pos {
            refresh_toks
        } else {
            &[]
        };
        let n_ref = refresh_toks.len();
        let m_d1 = n_ref + 1;
        let mut d1_toks = Vec::with_capacity(m_d1);
        for &rt in refresh_toks {
            d1_toks.push(rt as i32);
        }
        d1_toks.push(cur_tok as i32);
        self.ws
            .tok_ids
            .write_async(0, bytemuck::cast_slice(&d1_toks), &self.stream_main)?;

        let h_in_ptr = if n_ref > 0 {
            self.ws.normed_out.ptr()
        } else {
            self.ws.mtp_prev_h.ptr()
        };
        let d1_base = self.pos - 1 - n_ref;
        let seq_bucket = graph_seq_bucket(self.pos + depth, self.max_ctx);
        let can_graph_mtp = self.allow_cuda_graph && self.cfg.dim >= 128 && self.cfg.dim.is_multiple_of(128);
        if can_graph_mtp && self.mtp_step_graph.as_ref().is_none_or(|g| g.seq_bucket != seq_bucket) {
            self.stream_main.synchronize()?;
            let cap = Graph::begin_capture_relaxed(&self.stream_main)?;
            self.enqueue_mtp_forward(
                mtp,
                mcache,
                self.ws.tok_ids.ptr(),
                0,
                self.ws.mtp_prev_h.ptr(),
                self.ws.mtp_step_h.ptr(),
                1,
                0,
                self.ws.d_mtp_pos.ptr(),
                seq_bucket,
            )?;
            self.enqueue_select_tokens_vocab(
                self.ws.mtp_step_h.ptr(),
                self.ws.out_toks.ptr(),
                1,
                0,
                self.mtp_draft_vocab,
                None,
            )?;
            let graph = cap.end()?;
            let exec = graph.instantiate(0)?;
            exec.upload(&self.stream_main)?;
            self.mtp_step_graph = Some(CapturedDecodeGraph { seq_bucket, exec });
        }

        let mut prev_h_ptr: u64;
        if m_d1 == 1 && can_graph_mtp {
            let p_arr = [d1_base as i32];
            self.ws
                .d_mtp_pos
                .write_async(0, bytemuck::cast_slice(&p_arr), &self.stream_main)?;
            self.mtp_step_graph.as_ref().unwrap().exec.launch(&self.stream_main)?;
            prev_h_ptr = self.ws.mtp_step_h.ptr();
        } else {
            self.enqueue_mtp_forward(
                mtp,
                mcache,
                self.ws.tok_ids.ptr(),
                0,
                h_in_ptr,
                self.ws.mtp_step_h.ptr(),
                m_d1,
                d1_base,
                0,
                0,
            )?;
            let d1_h_ptr = self.ws.mtp_step_h.ptr() + ((m_d1 - 1) * dim_bytes) as u64;
            self.enqueue_select_tokens_vocab(d1_h_ptr, self.ws.out_toks.ptr(), 1, self.pos, self.mtp_draft_vocab, None)?;
            prev_h_ptr = d1_h_ptr;
        }
        self.mtp_pos = self.pos;

        if can_graph_mtp {
            // Stash depth-1 draft token at `out_toks[MAX_SPEC_W]` so `mtp_step_graph` can reuse `out_toks[0]`
            copy_dtod_async(
                self.ws.out_toks.ptr() + (MAX_SPEC_W * 4) as u64,
                self.ws.out_toks.ptr(),
                4,
                &self.stream_main,
            )?;
        }

        for d in 1..depth {
            copy_dtod_async(self.ws.mtp_prev_h.ptr(), prev_h_ptr, dim_bytes, &self.stream_main)?;
            if can_graph_mtp {
                copy_dtod_async(
                    self.ws.tok_ids.ptr(),
                    self.ws.out_toks.ptr() + ((MAX_SPEC_W + d - 1) * 4) as u64,
                    4,
                    &self.stream_main,
                )?;
                let p_arr = [(self.pos - 1 + d) as i32];
                self.ws
                    .d_mtp_pos
                    .write_async(0, bytemuck::cast_slice(&p_arr), &self.stream_main)?;
                self.mtp_step_graph.as_ref().unwrap().exec.launch(&self.stream_main)?;
                copy_dtod_async(
                    self.ws.out_toks.ptr() + ((MAX_SPEC_W + d) * 4) as u64,
                    self.ws.out_toks.ptr(),
                    4,
                    &self.stream_main,
                )?;
                prev_h_ptr = self.ws.mtp_step_h.ptr();
            } else {
                let next_h_ptr = self.ws.mtp_step_h.ptr() + ((m_d1 - 1 + d) % self.ws.max_batch * dim_bytes) as u64;
                self.enqueue_mtp_forward(
                    mtp,
                    mcache,
                    self.ws.out_toks.ptr(),
                    (d - 1) as i32,
                    self.ws.mtp_prev_h.ptr(),
                    next_h_ptr,
                    1,
                    self.pos - 1 + d,
                    0,
                    0,
                )?;
                self.enqueue_select_tokens_vocab(
                    next_h_ptr,
                    self.ws.out_toks.ptr() + (d * 4) as u64,
                    1,
                    self.pos + d,
                    self.mtp_draft_vocab,
                    None,
                )?;
                prev_h_ptr = next_h_ptr;
            }
        }

        self.stream_main.synchronize()?;
        let mut raw = [0i32; MAX_SPEC_W];
        let read_off = if can_graph_mtp { MAX_SPEC_W * 4 } else { 0 };
        self.ws
            .out_toks
            .read(read_off, bytemuck::cast_slice_mut(&mut raw[..depth]))?;
        Ok(raw[..depth].iter().map(|&t| t as u32).collect())
    }

    /// Verify `[cur_tok, drafts...]` (`w = 1 + drafts.len() <= 4`) in ONE `M = w` target forward pass!
    /// Returns `(accepted_drafts_plus_bonus, num_accepted_drafts)`.
    fn verify_spec_batch(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        sample: Option<(&CudaSampleCfg, u64)>,
    ) -> Result<(Vec<u32>, usize)> {
        let w = 1 + drafts.len();
        let mut batch = [0i32; MAX_SPEC_W];
        batch[0] = cur_tok as i32;
        for (i, &d) in drafts.iter().enumerate() {
            batch[1 + i] = d as i32;
        }
        let pos_arr = [self.pos as i32];
        self.ws
            .tok_ids
            .write_async(0, bytemuck::cast_slice(&batch[..w]), &self.stream_main)?;
        self.ws
            .d_pos
            .write_async(0, bytemuck::cast_slice(&pos_arr), &self.stream_main)?;

        let greedy = sample.is_none_or(|(s, _)| s.temp <= 0.0);
        if (1..=MAX_SPEC_W).contains(&w)
            && greedy
            && self.allow_cuda_graph
            && self.cfg.dim >= 128
            && self.cfg.dim.is_multiple_of(128)
        {
            let g_slot = w - 1;
            let seq_bucket = graph_seq_bucket(self.pos + w, self.max_ctx);
            let need_capture = self.m_graphs[g_slot].as_ref().is_none_or(|g| g.seq_bucket != seq_bucket);
            if need_capture {
                self.stream_main.synchronize()?;
                let cap = Graph::begin_capture_relaxed(&self.stream_main)?;
                self.enqueue_trunk_forward(w, 0, true, seq_bucket, w > 1)?;
                self.enqueue_select_tokens(self.ws.normed_out.ptr(), self.ws.out_toks.ptr(), w, 0, None)?;
                let graph = cap.end()?;
                let exec = graph.instantiate(0)?;
                exec.upload(&self.stream_main)?;
                self.m_graphs[g_slot] = Some(CapturedDecodeGraph { seq_bucket, exec });
            }
            self.m_graphs[g_slot].as_ref().unwrap().exec.launch(&self.stream_main)?;
        } else {
            self.enqueue_trunk_forward(w, self.pos, false, self.pos + w, true)?;
            self.enqueue_select_tokens(
                self.ws.normed_out.ptr(),
                self.ws.out_toks.ptr(),
                w,
                self.pos,
                sample,
            )?;
        }
        self.stream_main.synchronize()?;

        let mut target = [0i32; MAX_SPEC_W];
        self.ws
            .out_toks
            .read(0, bytemuck::cast_slice_mut(&mut target[..w]))?;

        let mut committed = Vec::with_capacity(w);
        let mut n_acc_draft = 0usize;
        for i in 0..drafts.len() {
            let y = target[i] as u32;
            if y == drafts[i] {
                committed.push(y);
                n_acc_draft += 1;
            } else {
                // Draft `i` rejected: `y` is the exact target replacement token!
                committed.push(y);
                break;
            }
        }
        if n_acc_draft == drafts.len() {
            // All drafts accepted -> append bonus token `target[w - 1]`!
            committed.push(target[w - 1] as u32);
        }

        let n_advance = n_acc_draft + 1; // `1..=w` target positions consumed (`pos .. pos + n_advance - 1`)
        if n_advance < w {
            // Roll back all 32 GDP recurrent & conv states to post-token `n_advance - 1` (`15 us` DtoD!)
            self.rollback_gdp_to_ckpt(n_advance - 1)?;
        }
        let dim_bytes = self.cfg.dim * 2;
        copy_dtod_async(
            self.ws.mtp_prev_h.ptr(),
            self.ws.normed_out.ptr() + ((n_advance - 1) * dim_bytes) as u64,
            dim_bytes,
            &self.stream_main,
        )?;
        self.stream_main.synchronize()?;
        self.pos += n_advance;

        Ok((committed, n_acc_draft))
    }

    // ========================================================================
    // Public Streaming Generation API (`serve` + `cli` + `perf_nemochonk`)
    // ========================================================================

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.chat_stream_with_prediction(prompt, max_new, sample, None, sink)
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        if max_new == 0 {
            self.last_stats = stats;
            return Ok(stats);
        }

        let t_pf = std::time::Instant::now();
        let tok0 = self.prefill_internal(prompt, sample, true)?;
        stats.prefill_secs = t_pf.elapsed().as_secs_f64();
        stats.cached_tokens = self.last_hit;

        if let Some(pred) = prediction_tokens {
            self.suffix.ingest(pred);
        }

        if !sink(tok0) || max_new <= 1 {
            self.last_stats = stats;
            return Ok(stats);
        }

        let has_pp = sample.is_some_and(|(c, _)| c.has_presence_penalty());
        let mut pp = model::sample::PresencePenalty::new(
            sample.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size,
        );
        let mut d_pp_seen: Option<DeviceBuffer> = None;
        pp.record(tok0);

        let mut emitted = 1usize;
        let mut cur_tok = tok0;
        let mut pending_mtp_refresh: Vec<u32> = Vec::new();
        let use_mtp = !has_pp && self.weights.mtp.is_some();
        let has_pred = !has_pp && prediction_tokens.is_some_and(|p| !p.is_empty());
        let greedy = sample.is_none_or(|(c, _)| c.is_greedy());
        // Only enable automatic 5-gram context bursting when explicitly requested via `LUNATIC_CTX_BURST=1`
        // (or when `prediction_tokens` is provided via `has_pred`), so GPU MTP keeps its full 1.55-1.80 tok/verify
        // acceptance rate without 0-accept n-gram interruptions and `--no-draft` stays pure `M = 1`!
        let allow_ctx_burst = greedy && env_flag("LUNATIC_CTX_BURST");
        let mut ctx_burst_cooldown = 0usize;
        let mut ema_acc: f32 = 0.8;
        let mut cur_mtp_depth: usize = self
            .fixed_mtp_depth
            .unwrap_or(if self.adaptive_mtp && self.cfg.moe_num_experts >= 128 { 2 } else { self.cfg.mtp_depth });

        while emitted < max_new && self.pos < self.max_ctx {
            let max_draft = crate::host::max_burst_draft_tokens(emitted, max_new, self.pos, self.max_ctx);

            if max_draft > 0 && (use_mtp || has_pred || allow_ctx_burst) {
                let t_d = std::time::Instant::now();
                let mut from_ctx_burst = false;
                let mut drafts = if has_pred {
                    self.suffix.propose(cur_tok, max_draft)
                } else if allow_ctx_burst && ctx_burst_cooldown == 0 {
                    let v = self.suffix.propose_5gram(cur_tok, max_draft);
                    from_ctx_burst = !v.is_empty();
                    v
                } else {
                    ctx_burst_cooldown = ctx_burst_cooldown.saturating_sub(1);
                    Vec::new()
                };
                let used_mtp = if drafts.is_empty() && use_mtp {
                    let eff_d = max_draft.min(cur_mtp_depth);
                    drafts = self.draft_mtp_tokens(cur_tok, eff_d, &pending_mtp_refresh)?;
                    pending_mtp_refresh.clear();
                    true
                } else {
                    false
                };
                stats.draft_secs += t_d.elapsed().as_secs_f64();

                if !drafts.is_empty() {
                    stats.drafted += drafts.len();
                    stats.rounds += 1;
                    let start_pos = self.pos;
                    let mut step_toks = Vec::with_capacity(1 + drafts.len());
                    step_toks.push(cur_tok);
                    step_toks.extend_from_slice(&drafts);
                    self.prefix_ring.will_overwrite_from(start_pos, &step_toks);

                    let t_v = std::time::Instant::now();
                    let (committed, n_acc) = self.verify_spec_batch(cur_tok, &drafts, sample)?;
                    stats.verify_secs += t_v.elapsed().as_secs_f64();
                    stats.accepted += n_acc;

                    // Keep `dsa_lineage` and `active_tokens` aligned with the `1 + n_acc` committed positions!
                    let prev_active_len = self.active_tokens.len();
                    self.prefix_ring.dsa_lineage.truncate(start_pos);
                    self.prefix_ring.dsa_lineage.push(cur_tok);
                    self.prefix_ring.dsa_lineage.extend_from_slice(&committed[..n_acc]);
                    self.active_tokens.push(cur_tok);
                    self.active_tokens.extend_from_slice(&committed[..n_acc]);

                    let n_adv = 1 + n_acc;
                    for ck in 0..n_adv {
                        if self.active_tokens[prev_active_len + ck] == 35 {
                            self.save_gpu_prefix_slot_at_spec_ckpt(prev_active_len + ck + 1, ck, n_adv)?;
                        }
                    }

                    if from_ctx_burst && n_acc == 0 {
                        ctx_burst_cooldown = 6;
                    }
                    if used_mtp && self.adaptive_mtp && self.cfg.moe_num_experts >= 128 {
                        ema_acc = 0.8 * ema_acc + 0.2 * (n_acc as f32);
                        if cur_mtp_depth == 1 && ema_acc >= 0.68 {
                            cur_mtp_depth = 2.min(self.cfg.mtp_depth);
                        } else if cur_mtp_depth == 2 && ema_acc >= 1.55 {
                            cur_mtp_depth = 3.min(self.cfg.mtp_depth);
                        } else if cur_mtp_depth == 3 && ema_acc < 1.35 {
                            cur_mtp_depth = 2;
                        } else if cur_mtp_depth == 2 && ema_acc < 0.58 {
                            cur_mtp_depth = 1;
                        }
                    }

                    self.suffix.ingest(&[cur_tok]);
                    if n_acc > 0 {
                        self.suffix.ingest(&committed[..n_acc]);
                    }
                    if use_mtp {
                        if used_mtp {
                            pending_mtp_refresh.extend_from_slice(&committed[..n_acc]);
                        } else {
                            pending_mtp_refresh.push(cur_tok);
                            pending_mtp_refresh.extend_from_slice(&committed[..n_acc]);
                        }
                    }

                    let mut stop = false;
                    for &tok in &committed {
                        cur_tok = tok;
                        emitted += 1;
                        if !sink(tok) || emitted >= max_new {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        break;
                    }
                    continue;
                }
            }

            let start_pos = self.pos;
            self.prefix_ring.will_overwrite_from(start_pos, &[cur_tok]);
            let t_v = std::time::Instant::now();
            let next = if has_pp {
                let tok = self.step_m1_with_presence(cur_tok, sample.unwrap(), emitted, &pp, &mut d_pp_seen)?;
                pp.record(tok);
                tok
            } else {
                self.step_m1(cur_tok, sample)?
            };
            stats.verify_secs += t_v.elapsed().as_secs_f64();
            self.active_tokens.push(cur_tok);
            if cur_tok == 35 {
                let p_len = self.active_tokens.len();
                self.save_gpu_prefix_slot_at_spec_ckpt(p_len, 0, 1)?;
            }
            self.suffix.ingest(&[cur_tok]);
            if use_mtp {
                pending_mtp_refresh.push(cur_tok);
            }
            cur_tok = next;
            emitted += 1;
            if !sink(next) {
                break;
            }
        }

        // Flush any trailing `pending_mtp_refresh` (`<= 3` tokens whose true target hidden states
        // are still live in `ws.normed_out`) and record a post-turn GPU ring checkpoint so the
        // next multi-turn agentic request resumes in-place in `0.00 ms`!
        if let (Some(mtp), Some(mcache)) = (&self.weights.mtp, &self.mtp_dsa_slot) {
            let n_ref = pending_mtp_refresh.len();
            if n_ref > 0 && n_ref < MAX_SPEC_W && self.mtp_pos + n_ref + 1 == self.pos {
                let ref_i32: Vec<i32> = pending_mtp_refresh.iter().map(|&t| t as i32).collect();
                self.ws
                    .tok_ids
                    .write_async(0, bytemuck::cast_slice(&ref_i32), &self.stream_main)?;
                self.enqueue_mtp_forward(
                    mtp,
                    mcache,
                    self.ws.tok_ids.ptr(),
                    0,
                    self.ws.normed_out.ptr(),
                    self.ws.mtp_step_h.ptr(),
                    n_ref,
                    self.mtp_pos,
                    0,
                    0,
                )?;
                self.mtp_pos += n_ref;
            }
        }
        let act_copy = self.active_tokens.clone();
        self.save_gpu_prefix_slot(&act_copy, self.ws.mtp_prev_h.ptr(), false)?;
        self.stream_main.synchronize()?;

        self.last_stats = stats;
        Ok(stats)
    }
}
