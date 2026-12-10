//! Native zero-`cuBLAS` / zero-`NCCL` CUDA inference engine for **Qwen4 (`qwen4exp`, e.g. Qwen4-35B-A3B)**
//! supporting both single-card (`TP=1`) and dual-card PCIe (`TP=2`) RTX 3090 (`sm_86`) & RTX 5090 (`sm_120a`):
//!
//! - 4-stream Hyper-Connections (`hc_mult = 4, low_rank = 256`)
//! - 30-layer Gated DeltaNet (`D = 128`, modulo K-head pairing preserved cleanly under `TP=2`)
//! - 10-layer Qwen Sparse Attention (`hd = 256`, partial NeoX RoPE-64, 4-head Lightning Indexer + O(N) 3-pass
//!   FP16 radix `top-512` + `F16` / `Q8_0` KV cache up to `128K+` context)
//! - Dual-mode Layer-1 20.5B PLE (`CudaPleStore::HostPread` for `TP=1` / `--ple-cpu`; automatic
//!   `CudaPleStore::VramSharded` sharded across GPUs at `TP=2` for zero NVMe I/O!)
//! - 256-routed top-8 + 1-shared-expert MoE (`QscMoeExperts::upload_split_gate_up`, exact 256-elem superblock split)
//! - Native `blk.40` (`nextn`) MTP speculative decoding (replicated at `TP=2` -> 0 draft PCIe syncs!)
//! - Captured CUDA Graphs for `M=1` decode, `M=2..4` MTP verify, and `blk.40` draft/catch-up, plus GPU-resident
//!   multi-turn `PrefixSlot` recurrent state caching (`~0.5 ms` restore).

use crate::params::{Q4ArgmaxArgs, Q4GdnArgs, Q4HcArgs, Q4MoeArgs, Q4QsaArgs, Q4QscPleArgs, QscQuantXArgs};
use crate::qsc_cuda::{stream_bytes_per_block, QscLinear, QscMoeExperts};
use crate::runner::{align256, env_flag, sample_host_logits, try_capture_graph, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, Context, Device, DeviceBuffer, Event, GraphExec, Kernels, LaunchConfig, MemBuffer, Sm, Stream,
};
use crate::tp::{Tp2Comm, TpRankEndpoints, TP2_DEFAULT_SYNCS_PER_STEP};
use crate::weights::upload_f32s;
use anyhow::{anyhow, bail, ensure, Context as _, Result};
use gguf::Gguf;
use half::{bf16, f16};
use quant::{dequant_row, segments, Canonical, STREAM_CODES};
use sidecar::{canonical_id, Sidecar};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

pub const QWEN4_DEFAULT_CHUNK: usize = 512;
const QSA_SPLIT_K: usize = 8;
const IDX_RAW_RING: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleModePref {
    Auto,
    CpuPread,
    GpuVram,
}

impl PleModePref {
    pub fn from_env() -> Self {
        match std::env::var("LUNATIC_PLE_MODE").ok().as_deref() {
            Some("gpu") | Some("vram") | Some("1") => Self::GpuVram,
            Some("cpu") | Some("pread") | Some("0") => Self::CpuPread,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4CudaConfig {
    pub n_embd: u32,
    pub block_count: u32,
    pub nextn_layers: u32,
    pub n_ff_exp: u32,
    pub n_ff_shexp: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub expert_weights_scale: f32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub rope_dims: u32,
    pub rope_base: f32,
    pub d_inner: u32,
    pub d_state: u32,
    pub conv_kernel: u32,
    pub n_group: u32,
    pub dt_rank: u32,
    pub hc_mult: u32,
    pub hc_low_rank: u32,
    pub idx_n_head: u32,
    pub idx_head_dim: u32,
    pub idx_top_k: u32,
    pub idx_kpool: u32,
    pub is_recr: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub ple_layer: Option<u32>,
    pub ple_ngram_size: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_n_heads: u32,
    pub ple_head_dim: u32,
    pub ple_conv_kernel: u32,
    pub ple_eos_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub vocab_size: u32,
    pub ctx_len: u32,
}

impl Qwen4CudaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g
            .meta
            .get_str("general.architecture")
            .context("missing general.architecture")?;
        if arch != "qwen4exp" {
            bail!("unsupported architecture {arch:?}: expected qwen4exp");
        }
        let m = &g.meta;
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("qwen4exp.{k}"))
                .with_context(|| format!("missing qwen4exp.{k}"))
        };

        let block_count = req("block_count")?;
        let nextn_layers = m.get_u32("qwen4exp.nextn_predict_layers").unwrap_or(0);
        ensure!(block_count >= nextn_layers, "block_count {block_count} < nextn_layers {nextn_layers}");
        let n_layer = block_count - nextn_layers;

        let n_embd = req("embedding_length")?;
        let head_dim = req("attention.key_length")?;
        let value_len = req("attention.value_length")?;
        ensure!(head_dim == value_len, "key_length {head_dim} != value_length {value_len}");
        let d_inner = req("ssm.inner_size")?;
        let d_state = req("ssm.state_size")?;
        let dt_rank = req("ssm.time_step_rank")?;
        ensure!(d_inner == dt_rank * d_state, "ssm.inner_size {d_inner} != dt_rank {dt_rank} * d_state {d_state}");

        let is_recr = if let Some(arr) = m.get_bool_array("qwen4exp.attention.recurrent_layers") {
            let mut v = arr;
            v.resize(block_count as usize, false);
            v
        } else {
            let interval = m.get_u32("qwen4exp.full_attention_interval").unwrap_or(4).max(1);
            (0..block_count).map(|i| i < n_layer && (i + 1) % interval != 0).collect()
        };

        let compress_ratios = m
            .get_u32_array("qwen4exp.attention.compress_ratios")
            .unwrap_or_else(|| vec![0; block_count as usize]);
        let idx_kpool = compress_ratios.iter().copied().find(|&r| r > 0).unwrap_or(4);

        let ple_layers = m.get_u32_array("qwen4exp.ple.layers").unwrap_or_default();
        let ple_layer = ple_layers.first().copied();
        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if ple_layer.is_some() {
            let ngram = req("ple.ngram_size")?;
            let hpn = req("ple.heads_per_ngram")?;
            let n_heads = (ngram - 1) * hpn;
            let hdim = req("embedding_length_per_layer_input")?;
            let ck = req("ple.conv_kernel")?;
            let eos = req("ple.eos_token_id")?;
            let mults = m.get_u64_array("qwen4exp.ple.layer_multipliers").context("missing ple.layer_multipliers")?;
            let offs: Vec<u32> = m
                .get_u64_array("qwen4exp.ple.head_offsets")
                .context("missing ple.head_offsets")?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            let vocabs: Vec<u32> = m
                .get_u64_array("qwen4exp.ple.head_vocab_sizes")
                .context("missing ple.head_vocab_sizes")?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            (ngram, hpn, n_heads, hdim, ck, eos, mults, offs, vocabs)
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        };

        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "output.weight" || t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as u32)
            .context("cannot determine vocab_size")?;

        Ok(Self {
            n_embd,
            block_count,
            nextn_layers,
            n_ff_exp: m.get_u32("qwen4exp.expert_feed_forward_length").unwrap_or(512),
            n_ff_shexp: m.get_u32("qwen4exp.expert_shared_feed_forward_length").unwrap_or(512),
            n_expert: m.get_u32("qwen4exp.expert_count").unwrap_or(256),
            n_expert_used: m.get_u32("qwen4exp.expert_used_count").unwrap_or(8),
            expert_weights_scale: m.get_f32("qwen4exp.expert_weights_scale").unwrap_or(1.0),
            head_count: req("attention.head_count")?,
            head_count_kv: req("attention.head_count_kv")?,
            head_dim,
            rms_eps: m.get_f32("qwen4exp.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_dims: req("rope.dimension_count")?,
            rope_base: m.get_f32("qwen4exp.rope.freq_base").unwrap_or(10_000_000.0),
            d_inner,
            d_state,
            conv_kernel: req("ssm.conv_kernel")?,
            n_group: req("ssm.group_count")?,
            dt_rank,
            hc_mult: req("hyper_connection.count")?,
            hc_low_rank: req("hyper_connection.low_rank")?,
            idx_n_head: req("attention.indexer.head_count")?,
            idx_head_dim: req("attention.indexer.key_length")?,
            idx_top_k: req("attention.indexer.top_k")?,
            idx_kpool,
            is_recr,
            compress_ratios,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            vocab_size,
            ctx_len: m.get_u32("qwen4exp.context_length").unwrap_or(1_048_576),
        })
    }

    pub fn n_layer(&self) -> u32 {
        self.block_count - self.nextn_layers
    }

    pub fn hc_dim(&self) -> u32 {
        self.hc_mult * self.n_embd
    }

    pub fn key_dim(&self) -> u32 {
        self.d_state * self.n_group
    }

    pub fn value_dim(&self) -> u32 {
        self.d_inner
    }

    pub fn conv_dim(&self) -> u32 {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn n_gdn_layers(&self) -> u32 {
        self.is_recr[..self.n_layer() as usize].iter().filter(|&&r| r).count() as u32
    }

    pub fn n_qsa_layers(&self) -> u32 {
        self.n_layer() - self.n_gdn_layers()
    }

    pub fn ple_emb_dim(&self) -> u32 {
        self.ple_n_heads * self.ple_head_dim
    }

    pub fn ple_conv_hist(&self) -> u32 {
        (self.ple_conv_kernel.saturating_sub(1)) * self.ple_ngram_size
    }

    /// Compute the `ple_n_heads` row indices in `per_layer_token_embd.weight`.
    pub fn ple_row_indices(&self, cur_tok: u32, prev_tokens: &[u32]) -> Vec<u32> {
        let n_gram = self.ple_ngram_size as usize;
        let per_gram = self.ple_heads_per_ngram as usize;
        let n_heads = self.ple_n_heads as usize;
        let eos = self.ple_eos_token_id;
        let mut ctx = vec![0u64; n_gram];
        ctx[0] = cur_tok as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut || prev_tokens.len() < s {
                None
            } else {
                Some(prev_tokens[prev_tokens.len() - s])
            };
            match t {
                Some(tok) if tok != eos => ctx[s] = tok as u64,
                _ => {
                    cut = true;
                    ctx[s] = eos as u64;
                }
            }
        }
        let mut out = vec![0u32; n_heads];
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(self.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                out[h_i] = (mixed % self.ple_head_vocab_sizes[h_i] as u64) as u32 + self.ple_head_offsets[h_i];
            }
        }
        out
    }

    /// Per-rank trunk dimensions under `tp_size ∈ {1, 2}` (preserving exact GDN `h % nk` pairing and GQA-8 ratio).
    pub fn sharded(&self, tp_size: usize) -> Result<Self> {
        if tp_size <= 1 {
            return Ok(self.clone());
        }
        ensure!(tp_size == 2, "unsupported Qwen4 tp_size {tp_size} (expected 1 or 2)");
        ensure!(
            self.head_count % 2 == 0
                && self.head_count_kv % 2 == 0
                && self.n_group % 2 == 0
                && self.dt_rank % 2 == 0
                && self.dt_rank % self.n_group == 0
                && self.n_ff_exp % 2 == 0
                && self.n_ff_shexp % 2 == 0,
            "Qwen4 dimensions (nh={}, nkv={}, ng={}, dtr={}, ff={}, shff={}) not divisible for TP=2",
            self.head_count,
            self.head_count_kv,
            self.n_group,
            self.dt_rank,
            self.n_ff_exp,
            self.n_ff_shexp
        );
        let mut s = self.clone();
        s.head_count /= 2;
        s.head_count_kv /= 2;
        s.n_group /= 2;
        s.dt_rank /= 2;
        s.d_inner /= 2;
        s.n_ff_exp /= 2;
        s.n_ff_shexp /= 2;
        Ok(s)
    }
}

pub fn default_ple_path(shard1: &Path) -> Option<PathBuf> {
    for sib in gguf::sibling_split_shards(shard1) {
        if let Ok((_, tensors, _)) = Gguf::open_header_only(&sib) {
            if tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
                return Some(sib);
            }
        }
    }
    let name = shard1.file_name()?.to_str()?;
    if name.contains("-00001-of-") {
        let cand = shard1.with_file_name(name.replace("-00001-of-", "-00002-of-"));
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

// ======================= Dual-Mode PLE Store (HostPread & VramSharded) =======================

struct PreadPool {
    txs: Vec<std::sync::mpsc::Sender<Vec<(u64, usize)>>>,
    done: Arc<(Mutex<usize>, Condvar)>,
    bg_rows: Vec<(u64, usize)>,
    bg_buf: Vec<u8>,
    bg_in_flight: bool,
}

impl PreadPool {
    fn new(file: Arc<File>, data_offset: u64, row_bytes: usize, n_workers: usize) -> Self {
        let done = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut txs = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<(u64, usize)>>();
            txs.push(tx);
            let f_c = Arc::clone(&file);
            let done_c = Arc::clone(&done);
            std::thread::spawn(move || {
                while let Ok(items) = rx.recv() {
                    for (r, addr) in items {
                        let slice = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, row_bytes) };
                        let _ = f_c.read_exact_at(slice, data_offset + r * row_bytes as u64);
                    }
                    let (lock, cv) = &*done_c;
                    let mut rem = lock.lock().unwrap();
                    *rem -= 1;
                    if *rem == 0 {
                        cv.notify_all();
                    }
                }
            });
        }
        Self { txs, done, bg_rows: Vec::new(), bg_buf: Vec::new(), bg_in_flight: false }
    }

    fn dispatch(&self, rows: &[(u64, usize)], buf: &mut [u8], row_bytes: usize) {
        if rows.is_empty() {
            return;
        }
        let nw = rows.len().min(self.txs.len());
        let chunk = rows.len().div_ceil(nw);
        let base_addr = buf.as_mut_ptr() as usize;
        let mut jobs = Vec::with_capacity(nw);
        let mut start = 0usize;
        while start < rows.len() {
            let cnt = chunk.min(rows.len() - start);
            let mut batch = Vec::with_capacity(cnt);
            for k in start..start + cnt {
                batch.push((rows[k].0, base_addr + k * row_bytes));
            }
            jobs.push(batch);
            start += cnt;
        }
        let (lock, _) = &*self.done;
        *lock.lock().unwrap() = jobs.len();
        for (i, j) in jobs.into_iter().enumerate() {
            let _ = self.txs[i].send(j);
        }
    }

    fn wait(&self) {
        let (lock, cv) = &*self.done;
        let mut rem = lock.lock().unwrap();
        while *rem > 0 {
            rem = cv.wait(rem).unwrap();
        }
    }
}

pub struct PlePreadTable {
    file: Arc<File>,
    data_offset: u64,
    row_bytes: usize,
    row_elems: usize,
    n_rows: u64,
    canon: Canonical,
    scale: f32,
    cache_mask: usize,
    tags: Vec<u64>,
    vals: Vec<u8>,
    pool: PreadPool,
    sync_tmp: Vec<u8>,
    pub hits: u64,
    pub misses: u64,
}

impl PlePreadTable {
    pub fn open(path: &Path, cache_mib: usize) -> Result<Self> {
        let (_meta, tensors, data_start) = Gguf::open_header_only(path)?;
        let t = tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("no per_layer_token_embd.weight in {}", path.display()))?;
        let ty = t.ty.ok_or_else(|| anyhow!("unsupported PLE type id {}", t.ty_raw))?;
        let canon = Canonical::from_ggml(ty)
            .ok_or_else(|| anyhow!("unsupported PLE canonical type {}", ty.name()))?;
        let row_elems = *t.dims.first().context("empty PLE dims")? as usize;
        let n_rows = *t.dims.get(1).context("missing PLE row count")?;
        let row_bytes = ty.nbytes(&[row_elems as u64]) as usize;

        let file = Arc::new(File::open(path)?);
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
            }
        }
        let mut scale = 1.0f32;
        if let Some(st) = tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let mut sb = [0u8; 4];
            file.read_exact_at(&mut sb, data_start + st.offset)?;
            scale = f32::from_le_bytes(sb);
        }

        let budget = cache_mib.max(1) * (1024 * 1024);
        let slot_cost = row_bytes + 8;
        let raw_slots = (budget / slot_cost).max(1024);
        let n_slots = (raw_slots.next_power_of_two() >> 1).max(1024);

        let data_offset = data_start + t.offset;
        let pool = PreadPool::new(Arc::clone(&file), data_offset, row_bytes, 16);

        Ok(Self {
            file,
            data_offset,
            row_bytes,
            row_elems,
            n_rows,
            canon,
            scale,
            cache_mask: n_slots - 1,
            tags: vec![u64::MAX; n_slots],
            vals: vec![0u8; n_slots * row_bytes],
            pool,
            sync_tmp: Vec::new(),
            hits: 0,
            misses: 0,
        })
    }

    pub fn finish_prefetch(&mut self) {
        if !self.pool.bg_in_flight {
            return;
        }
        self.pool.wait();
        let rb = self.row_bytes;
        for (k, &(r, slot)) in self.pool.bg_rows.iter().enumerate() {
            let off = slot * rb;
            self.vals[off..off + rb].copy_from_slice(&self.pool.bg_buf[k * rb..(k + 1) * rb]);
            self.tags[slot] = r;
        }
        self.pool.bg_rows.clear();
        self.pool.bg_in_flight = false;
    }

    pub fn start_prefetch(&mut self, rows: &[u32]) {
        self.finish_prefetch();
        self.pool.bg_rows.clear();
        for &r_u32 in rows {
            let r = r_u32 as u64;
            if r >= self.n_rows {
                continue;
            }
            let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
            if self.tags[slot] != r && !self.pool.bg_rows.iter().any(|&(mr, _)| mr == r) {
                self.pool.bg_rows.push((r, slot));
            }
        }
        if self.pool.bg_rows.is_empty() {
            return;
        }
        self.misses += self.pool.bg_rows.len() as u64;
        let need = self.pool.bg_rows.len() * self.row_bytes;
        if self.pool.bg_buf.len() < need {
            self.pool.bg_buf.resize(need, 0);
        }
        let rows_copy = std::mem::take(&mut self.pool.bg_rows);
        let mut buf_copy = std::mem::take(&mut self.pool.bg_buf);
        self.pool.dispatch(&rows_copy, &mut buf_copy, self.row_bytes);
        self.pool.bg_rows = rows_copy;
        self.pool.bg_buf = buf_copy;
        self.pool.bg_in_flight = true;
    }

    pub fn gather_into_bf16(&mut self, rows: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        debug_assert_eq!(out_bf16.len(), rows.len() * self.row_elems);
        self.finish_prefetch();
        let mut misses: Vec<(u64, usize)> = Vec::new();
        for &r_u32 in rows {
            let r = r_u32 as u64;
            ensure!(r < self.n_rows, "PLE row {r} out of range (n_rows={})", self.n_rows);
            let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
            if self.tags[slot] == r {
                self.hits += 1;
            } else {
                self.misses += 1;
                if !misses.iter().any(|&(mr, _)| mr == r) {
                    misses.push((r, slot));
                }
            }
        }
        let rb = self.row_bytes;
        if !misses.is_empty() {
            let need = misses.len() * rb;
            if self.sync_tmp.len() < need {
                self.sync_tmp.resize(need, 0);
            }
            if misses.len() == 1 {
                let (r, _) = misses[0];
                self.file.read_exact_at(&mut self.sync_tmp[..rb], self.data_offset + r * rb as u64)?;
            } else {
                self.pool.dispatch(&misses, &mut self.sync_tmp[..need], rb);
                self.pool.wait();
            }
            for (k, &(r, slot)) in misses.iter().enumerate() {
                let off = slot * rb;
                self.vals[off..off + rb].copy_from_slice(&self.sync_tmp[k * rb..(k + 1) * rb]);
                self.tags[slot] = r;
            }
        }

        let mut frow = vec![0.0f32; self.row_elems];
        let mut scratch = vec![0u8; rb];
        for (i, &r_u32) in rows.iter().enumerate() {
            let r = r_u32 as u64;
            let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
            if self.tags[slot] == r {
                let off = slot * rb;
                dequant_row(self.canon, &self.vals[off..off + rb], &mut frow);
            } else {
                self.file.read_exact_at(&mut scratch[..rb], self.data_offset + r * rb as u64)?;
                dequant_row(self.canon, &scratch[..rb], &mut frow);
            }
            let dst = &mut out_bf16[i * self.row_elems..(i + 1) * self.row_elems];
            if self.scale != 1.0 {
                for (o, &v) in dst.iter_mut().zip(&frow) {
                    *o = bf16::from_f32(v * self.scale).to_bits();
                }
            } else {
                for (o, &v) in dst.iter_mut().zip(&frow) {
                    *o = bf16::from_f32(v).to_bits();
                }
            }
        }
        Ok(())
    }
}

pub enum CudaPleStore {
    HostPread {
        table: Arc<Mutex<PlePreadTable>>,
    },
    VramSharded {
        codes: DeviceBuffer,
        params: Option<DeviceBuffer>,
        fmt: i32,
        scale: f32,
        head_start: usize,
        local_heads: usize,
        row_offset: usize,
        head_dim: usize,
    },
}

impl CudaPleStore {
    pub fn is_vram(&self) -> bool {
        matches!(self, Self::VramSharded { .. })
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            Self::HostPread { .. } => "HostPread",
            Self::VramSharded { .. } => "VramSharded",
        }
    }

    /// Stream-upload rows `[row_start..row_end)` of `per_layer_token_embd.weight` directly into VRAM
    /// in bounded 64 MiB chunks (zero full-file mmap; `POSIX_FADV_DONTNEED` per chunk).
    pub fn upload_vram_shard(
        ctx: &Context,
        path: &Path,
        cfg: &Qwen4CudaConfig,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<Self> {
        let (_meta, tensors, data_start) = Gguf::open_header_only(path)?;
        let t = tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("no per_layer_token_embd.weight in {}", path.display()))?;
        let ty = t.ty.ok_or_else(|| anyhow!("unsupported PLE type id {}", t.ty_raw))?;
        let canon = Canonical::from_ggml(ty)
            .ok_or_else(|| anyhow!("unsupported PLE canonical type {}", ty.name()))?;
        let row_elems = *t.dims.first().context("empty PLE dims")? as usize;
        let total_rows = *t.dims.get(1).context("missing PLE row count")? as usize;
        ensure!(row_elems == cfg.ple_head_dim as usize, "PLE row_elems {row_elems} != head_dim {}", cfg.ple_head_dim);
        ensure!(cfg.ple_n_heads as usize % tp_size == 0, "ple_n_heads {} not divisible by tp_size {tp_size}", cfg.ple_n_heads);

        let local_heads = (cfg.ple_n_heads as usize) / tp_size;
        let head_start = tp_rank * local_heads;
        let row_start = cfg.ple_head_offsets[head_start] as usize;
        let row_end = if head_start + local_heads < cfg.ple_n_heads as usize {
            cfg.ple_head_offsets[head_start + local_heads] as usize
        } else {
            total_rows
        };
        let n_rows = row_end.saturating_sub(row_start);
        ensure!(n_rows > 0, "empty PLE VRAM shard [{row_start}..{row_end})");

        let file = File::open(path)?;
        let mut scale = 1.0f32;
        if let Some(st) = tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let mut sb = [0u8; 4];
            file.read_exact_at(&mut sb, data_start + st.offset)?;
            scale = f32::from_le_bytes(sb);
        }

        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let (cpb, ppb) = stream_bytes_per_block(canon);
        let bpr = row_elems / be;
        let src_row_bytes = bpr * bb;
        let c_row_bytes = bpr * cpb;
        let p_row_bytes = bpr * ppb;

        let d_codes = DeviceBuffer::alloc(ctx, (n_rows * c_row_bytes).max(16))?;
        let d_params = if p_row_bytes > 0 {
            Some(DeviceBuffer::alloc(ctx, (n_rows * p_row_bytes).max(16))?)
        } else {
            None
        };

        let chunk_rows = ((64 * 1024 * 1024) / src_row_bytes.max(1)).clamp(1, n_rows);
        let mut raw_buf = vec![0u8; chunk_rows * src_row_bytes];
        let mut c_buf = vec![0u8; chunk_rows * c_row_bytes];
        let mut p_buf = vec![0u8; chunk_rows * p_row_bytes];
        let segs = segments(canon);
        let base_off = data_start + t.offset;

        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();
        let mut done = 0usize;
        while done < n_rows {
            let take = (n_rows - done).min(chunk_rows);
            let file_off = base_off + ((row_start + done) * src_row_bytes) as u64;
            let raw_sl = &mut raw_buf[..take * src_row_bytes];
            file.read_exact_at(raw_sl, file_off)?;
            unsafe {
                libc::posix_fadvise(fd, file_off as libc::off_t, raw_sl.len() as libc::off_t, libc::POSIX_FADV_DONTNEED);
            }
            let c_sl = &mut c_buf[..take * c_row_bytes];
            let p_sl = &mut p_buf[..take * p_row_bytes];
            let (mut co, mut po) = (0usize, 0usize);
            for blk in raw_sl.chunks_exact(bb) {
                for &(st, start, len) in segs {
                    let s = start as usize;
                    let l = len as usize;
                    if st == STREAM_CODES {
                        c_sl[co..co + l].copy_from_slice(&blk[s..s + l]);
                        co += l;
                    } else {
                        p_sl[po..po + l].copy_from_slice(&blk[s..s + l]);
                        po += l;
                    }
                }
            }
            d_codes.write(done * c_row_bytes, c_sl)?;
            if let Some(ref dp) = d_params {
                dp.write(done * p_row_bytes, p_sl)?;
            }
            done += take;
        }

        Ok(Self::VramSharded {
            codes: d_codes,
            params: d_params,
            fmt: canonical_id(canon) as i32,
            scale,
            head_start,
            local_heads,
            row_offset: row_start,
            head_dim: row_elems,
        })
    }
}

// ======================= Weights =======================

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let src_rb = (cols / be) * bb;
    let raw = g.tensor_bytes(name)?;
    let mut out = vec![0u8; rows * cols * 2];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
    let chunk_r = rows.div_ceil(n_thr).max(1);
    std::thread::scope(|scope| {
        let mut rest = out.as_mut_slice();
        for tid in 0..n_thr {
            let r0 = tid * chunk_r;
            if r0 >= rows {
                break;
            }
            let rc = (rows - r0).min(chunk_r);
            let (dst_chunk, next) = rest.split_at_mut(rc * cols * 2);
            rest = next;
            let src_chunk = &raw[r0 * src_rb..(r0 + rc) * src_rb];
            scope.spawn(move || {
                let mut frow = vec![0.0f32; cols];
                for r in 0..rc {
                    dequant_row(canon, &src_chunk[r * src_rb..(r + 1) * src_rb], &mut frow);
                    let dst_r = &mut dst_chunk[r * cols * 2..(r + 1) * cols * 2];
                    for (c, &v) in frow.iter().enumerate() {
                        let b = bf16::from_f32(v).to_bits().to_le_bytes();
                        dst_r[c * 2] = b[0];
                        dst_r[c * 2 + 1] = b[1];
                    }
                }
            });
        }
    });
    Ok(out)
}

/// Quantize the first `max_rows` rows of `output.weight` into canonical `Q4_K` for fast lossless MTP proposals.
fn upload_mtp_lm_head_q4k(ctx: &Context, g: &Gguf, max_rows: usize) -> Result<QscLinear> {
    let t = g.tensors.iter().find(|t| t.name == "output.weight").context("missing output.weight")?;
    let k = t.dims[0] as usize;
    let total_rows = t.dims[1] as usize;
    let rows = max_rows.min(total_rows);
    let canon = Canonical::from_ggml(t.ty.context("unknown output.weight type")?).context("unmapped output.weight type")?;
    if k % 256 != 0 {
        // Toy checkpoints with `k < 256` use BF16 directly
        let raw_bf = gguf_2d_bf16(g, "output.weight")?;
        return QscLinear::from_host_streams(ctx, Canonical::Bf16, &raw_bf[..rows * k * 2], &[], rows, k, None);
    }
    let src_rb = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src_all = g.tensor_bytes("output.weight")?;
    let n_blk = k / 256;
    let c_rb = n_blk * 128;
    let p_rb = n_blk * 16;

    let mut codes = vec![0u8; rows * c_rb];
    let mut params = vec![0u8; rows * p_rb];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
    let chunk_r = rows.div_ceil(n_thr).max(1);
    std::thread::scope(|scope| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_thr {
            let r0 = tid * chunk_r;
            if r0 >= rows {
                break;
            }
            let rc = (rows - r0).min(chunk_r);
            let (c_ch, c_n) = c_rest.split_at_mut(rc * c_rb);
            let (p_ch, p_n) = p_rest.split_at_mut(rc * p_rb);
            c_rest = c_n;
            p_rest = p_n;
            scope.spawn(move || {
                let mut fbuf = vec![0.0f32; k];
                let mut sc_f = [0.0f32; 8];
                let mut mn_f = [0.0f32; 8];
                let mut sc_u = [0u8; 8];
                let mut mn_u = [0u8; 8];
                let mut qbuf = [0u8; 256];
                for rl in 0..rc {
                    let row = r0 + rl;
                    dequant_row(canon, &src_all[row * src_rb..(row + 1) * src_rb], &mut fbuf);
                    let cd_row = &mut c_ch[rl * c_rb..(rl + 1) * c_rb];
                    let pr_row = &mut p_ch[rl * p_rb..(rl + 1) * p_rb];
                    for b in 0..n_blk {
                        let xb = &fbuf[b * 256..(b + 1) * 256];
                        let mut max_sc = 0.0f32;
                        let mut max_mn = 0.0f32;
                        for j in 0..8 {
                            let mut lo = 0.0f32;
                            let mut hi = 0.0f32;
                            for &v in &xb[j * 32..(j + 1) * 32] {
                                if v < lo { lo = v; }
                                if v > hi { hi = v; }
                            }
                            let mn = -lo;
                            let sc = (hi - lo) * (1.0 / 15.0);
                            sc_f[j] = sc;
                            mn_f[j] = mn;
                            if sc > max_sc { max_sc = sc; }
                            if mn > max_mn { max_mn = mn; }
                        }
                        let d_h = f16::from_f32(max_sc * (1.0 / 63.0));
                        let dm_h = f16::from_f32(max_mn * (1.0 / 63.0));
                        let d_eff = d_h.to_f32();
                        let dm_eff = dm_h.to_f32();
                        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
                        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };
                        for j in 0..8 {
                            sc_u[j] = (sc_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
                            mn_u[j] = (mn_f[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
                            let ds = d_eff * sc_u[j] as f32;
                            let dm = dm_eff * mn_u[j] as f32;
                            let inv_ds = if ds > 0.0 { 1.0 / ds } else { 0.0 };
                            for l in 0..32 {
                                qbuf[j * 32 + l] = ((xb[j * 32 + l] + dm) * inv_ds).round().clamp(0.0, 15.0) as u8;
                            }
                        }
                        let pr = &mut pr_row[b * 16..(b + 1) * 16];
                        pr[0..2].copy_from_slice(&d_h.to_le_bytes());
                        pr[2..4].copy_from_slice(&dm_h.to_le_bytes());
                        for j in 0..4 {
                            pr[4 + j] = sc_u[j] | ((sc_u[j + 4] >> 4) << 6);
                            pr[8 + j] = mn_u[j] | ((mn_u[j + 4] >> 4) << 6);
                            pr[12 + j] = (sc_u[j + 4] & 0x0F) | ((mn_u[j + 4] & 0x0F) << 4);
                        }
                        let cd = &mut cd_row[b * 128..(b + 1) * 128];
                        for pair in 0..4 {
                            let lo_b = (2 * pair) * 32;
                            let hi_b = (2 * pair + 1) * 32;
                            for l in 0..32 {
                                cd[pair * 32 + l] = qbuf[lo_b + l] | (qbuf[hi_b + l] << 4);
                            }
                        }
                    }
                }
            });
        }
    });
    QscLinear::from_host_streams(ctx, Canonical::Q4K, &codes, &params, rows, k, None)
}

struct DevPleWeights {
    w_key: QscLinear,
    w_val: QscLinear,
    norms_cat: DeviceBuffer, // F32 [3 * hc_dim]
    conv_w: DeviceBuffer,    // F32 [hc_dim * 4]
    sharded_k: bool,
}

enum DevMixer {
    Gdn {
        gdn_idx: u32,
        w_qkvz: QscLinear,
        w_ba: QscLinear,
        conv_w: DeviceBuffer,
        ssm_dt: DeviceBuffer,
        ssm_a: DeviceBuffer,
        ssm_norm: DeviceBuffer,
        w_out: QscLinear,
    },
    Qsa {
        qsa_idx: u32,
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
        qk_norms: DeviceBuffer,
        w_idx_q: QscLinear,
        w_idx_k: QscLinear,
        idx_norms: DeviceBuffer,
        w_out: QscLinear,
    },
}

struct DevBlock {
    ple: Option<DevPleWeights>,
    hc_attn_norm: DeviceBuffer,
    w_hc_attn_down: QscLinear,
    w_hc_attn_up: QscLinear,
    mixer: DevMixer,
    hc_ffn_norm: DeviceBuffer,
    w_hc_ffn_down: QscLinear,
    w_hc_ffn_up: QscLinear,
    w_router: QscLinear,
    experts: QscMoeExperts,
    shexp_gate_w: DeviceBuffer,
    w_sh_gate: QscLinear,
    w_sh_up: QscLinear,
    w_sh_down: QscLinear,
}

struct DevMtp {
    enorm_hnorm: DeviceBuffer,
    w_eh_proj: QscLinear,
    block: DevBlock,
    hc_head_norm: DeviceBuffer,
    w_hc_head_down: QscLinear,
    w_hc_head_up: QscLinear,
    w_mtp_output: QscLinear,
}

struct Qwen4Weights {
    embed_w: MemBuffer,
    blocks: Vec<DevBlock>,
    out_hc_norm: DeviceBuffer,
    w_out_hc_down: QscLinear,
    w_out_hc_up: QscLinear,
    w_output: QscLinear,
    vocab_offset: usize,
    local_vocab: usize,
    mtp: Option<DevMtp>,
}

impl Qwen4Weights {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &Context,
        g: &Gguf,
        sc: &Sidecar,
        full_cfg: &Qwen4CudaConfig,
        local_cfg: &Qwen4CudaConfig,
        shared_embed: Option<&MemBuffer>,
        tp_rank: usize,
        tp_size: usize,
        ple_sharded: bool,
        want_mtp: bool,
    ) -> Result<Self> {
        let dontneed = tp_rank + 1 == tp_size;
        let embed_w = if let Some(existing) = shared_embed {
            if existing.is_host_mapped() {
                existing.share_for_context(ctx, &[])?
            } else {
                let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
                existing.share_for_context(ctx, &emb_bf)?
            }
        } else {
            let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
            MemBuffer::upload_host_mapped_or_device(ctx, &emb_bf)?
        };
        if dontneed {
            if let Some(ee) = sc.tensor("token_embd.weight") {
                sc.advise_dontneed(ee);
            }
        }

        let load_block = |il: usize,
                          gdn_idx: &mut u32,
                          qsa_idx: &mut u32,
                          b_rank: usize,
                          b_tp: usize,
                          b_cfg: &Qwen4CudaConfig,
                          b_ple_sharded: bool|
         -> Result<DevBlock> {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let b_dn = dontneed && b_rank + 1 == b_tp;
            let ple = if full_cfg.ple_layer == Some(il as u32) {
                let (w_key, w_val) = if b_ple_sharded && b_tp == 2 {
                    let full_pdim = full_cfg.ple_emb_dim() as usize;
                    let half_pdim = full_pdim / 2;
                    let c0 = b_rank * half_pdim;
                    (
                        QscLinear::upload_submatrix(ctx, sc, &pfx("ple_key.weight"), 0, full_cfg.hc_dim() as usize, c0, half_pdim, None, b_dn)?,
                        QscLinear::upload_submatrix(ctx, sc, &pfx("ple_value.weight"), 0, full_cfg.n_embd as usize, c0, half_pdim, None, b_dn)?,
                    )
                } else {
                    (
                        QscLinear::upload_full(ctx, sc, &pfx("ple_key.weight"), None, b_dn)?,
                        QscLinear::upload_full(ctx, sc, &pfx("ple_value.weight"), None, b_dn)?,
                    )
                };
                let mut norms_cat = gguf_f32(g, &pfx("ple_norm_key.weight"))?;
                norms_cat.extend(gguf_f32(g, &pfx("ple_norm_query.weight"))?);
                norms_cat.extend(gguf_f32(g, &pfx("ple_norm_conv.weight"))?);
                let conv_w = gguf_f32(g, &pfx("ple_conv1d.weight"))?;
                Some(DevPleWeights {
                    w_key,
                    w_val,
                    norms_cat: upload_f32s(ctx, &norms_cat)?,
                    conv_w: upload_f32s(ctx, &conv_w)?,
                    sharded_k: b_ple_sharded && b_tp == 2,
                })
            } else {
                None
            };

            let hc_attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("hc_attn_norm.weight"))?)?;
            let w_hc_attn_down = QscLinear::upload_full(ctx, sc, &pfx("hc_attn_down_inject.weight"), None, b_dn)?;
            let w_hc_attn_up = QscLinear::upload_full(ctx, sc, &pfx("hc_attn_up.weight"), None, b_dn)?;

            let mixer = if full_cfg.is_recr[il] {
                let gi = *gdn_idx;
                *gdn_idx += 1;
                if b_tp == 1 {
                    DevMixer::Gdn {
                        gdn_idx: gi,
                        w_qkvz: QscLinear::upload_full(ctx, sc, &pfx("attn_qkv_gate.weight"), None, b_dn)?,
                        w_ba: QscLinear::upload_full(ctx, sc, &pfx("ssm_beta_alpha.weight"), None, b_dn)?,
                        conv_w: upload_f32s(ctx, &gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?,
                        ssm_dt: upload_f32s(ctx, &gguf_f32(g, &pfx("ssm_dt.bias"))?)?,
                        ssm_a: upload_f32s(ctx, &gguf_f32(g, &pfx("ssm_a"))?)?,
                        ssm_norm: upload_f32s(ctx, &gguf_f32(g, &pfx("ssm_norm.weight"))?)?,
                        w_out: QscLinear::upload_full(ctx, sc, &pfx("ssm_out.weight"), None, b_dn)?,
                    }
                } else {
                    let ds = full_cfg.d_state as usize;
                    let full_nk = full_cfg.n_group as usize;
                    let local_nk = b_cfg.n_group as usize;
                    let full_nv = full_cfg.dt_rank as usize;
                    let gdn_rep = full_nv / full_nk;
                    let full_kd = full_nk * ds;
                    let local_kd = local_nk * ds;
                    let full_vd = full_nv * ds;

                    let mut qkvz_ranges = Vec::with_capacity(2 + 2 * gdn_rep);
                    qkvz_ranges.push((b_rank * local_kd, local_kd)); // Q
                    qkvz_ranges.push((full_kd + b_rank * local_kd, local_kd)); // K
                    for rep in 0..gdn_rep {
                        qkvz_ranges.push((2 * full_kd + (rep * full_nk + b_rank * local_nk) * ds, local_kd)); // V
                    }
                    for rep in 0..gdn_rep {
                        qkvz_ranges.push((2 * full_kd + full_vd + (rep * full_nk + b_rank * local_nk) * ds, local_kd)); // Z
                    }
                    let mut ba_ranges = Vec::with_capacity(2 * gdn_rep);
                    for rep in 0..gdn_rep {
                        ba_ranges.push((rep * full_nk + b_rank * local_nk, local_nk)); // beta
                    }
                    for rep in 0..gdn_rep {
                        ba_ranges.push((full_nv + rep * full_nk + b_rank * local_nk, local_nk)); // alpha
                    }
                    let mut v_col_ranges = Vec::with_capacity(gdn_rep);
                    for rep in 0..gdn_rep {
                        v_col_ranges.push(((rep * full_nk + b_rank * local_nk) * ds, local_kd));
                    }

                    let cw_full = gguf_f32(g, &pfx("ssm_conv1d.weight"))?;
                    let mut cw_local = Vec::with_capacity(b_cfg.conv_dim() as usize * 4);
                    for &(r0, nr) in &qkvz_ranges[..2 + gdn_rep] {
                        cw_local.extend_from_slice(&cw_full[r0 * 4..(r0 + nr) * 4]);
                    }
                    let dt_full = gguf_f32(g, &pfx("ssm_dt.bias"))?;
                    let sa_full = gguf_f32(g, &pfx("ssm_a"))?;
                    let mut dt_local = Vec::with_capacity(b_cfg.dt_rank as usize);
                    let mut sa_local = Vec::with_capacity(b_cfg.dt_rank as usize);
                    for rep in 0..gdn_rep {
                        let h0 = rep * full_nk + b_rank * local_nk;
                        dt_local.extend_from_slice(&dt_full[h0..h0 + local_nk]);
                        sa_local.extend_from_slice(&sa_full[h0..h0 + local_nk]);
                    }

                    DevMixer::Gdn {
                        gdn_idx: gi,
                        w_qkvz: QscLinear::upload_row_ranges(ctx, sc, &pfx("attn_qkv_gate.weight"), &qkvz_ranges, 0, full_cfg.n_embd as usize, None, b_dn)?,
                        w_ba: QscLinear::upload_row_ranges(ctx, sc, &pfx("ssm_beta_alpha.weight"), &ba_ranges, 0, full_cfg.n_embd as usize, None, b_dn)?,
                        conv_w: upload_f32s(ctx, &cw_local)?,
                        ssm_dt: upload_f32s(ctx, &dt_local)?,
                        ssm_a: upload_f32s(ctx, &sa_local)?,
                        ssm_norm: upload_f32s(ctx, &gguf_f32(g, &pfx("ssm_norm.weight"))?)?,
                        w_out: QscLinear::upload_col_ranges(ctx, sc, &pfx("ssm_out.weight"), 0, full_cfg.n_embd as usize, &v_col_ranges, None, b_dn)?,
                    }
                }
            } else {
                let qi = *qsa_idx;
                *qsa_idx += 1;
                let hd = full_cfg.head_dim as usize;
                let h = full_cfg.n_embd as usize;
                let (w_q, w_k, w_v, w_out) = if b_tp == 1 {
                    (
                        QscLinear::upload_full(ctx, sc, &pfx("attn_q.weight"), None, b_dn)?,
                        QscLinear::upload_full(ctx, sc, &pfx("attn_k.weight"), None, b_dn)?,
                        QscLinear::upload_full(ctx, sc, &pfx("attn_v.weight"), None, b_dn)?,
                        QscLinear::upload_full(ctx, sc, &pfx("attn_output.weight"), None, b_dn)?,
                    )
                } else {
                    let lnh = b_cfg.head_count as usize;
                    let lnkv = b_cfg.head_count_kv as usize;
                    (
                        QscLinear::upload_submatrix(ctx, sc, &pfx("attn_q.weight"), b_rank * lnh * 2 * hd, lnh * 2 * hd, 0, h, None, b_dn)?,
                        QscLinear::upload_submatrix(ctx, sc, &pfx("attn_k.weight"), b_rank * lnkv * hd, lnkv * hd, 0, h, None, b_dn)?,
                        QscLinear::upload_submatrix(ctx, sc, &pfx("attn_v.weight"), b_rank * lnkv * hd, lnkv * hd, 0, h, None, b_dn)?,
                        QscLinear::upload_submatrix(ctx, sc, &pfx("attn_output.weight"), 0, h, b_rank * lnh * hd, lnh * hd, None, b_dn)?,
                    )
                };
                let mut qkn = gguf_f32(g, &pfx("attn_q_norm.weight"))?;
                qkn.extend(gguf_f32(g, &pfx("attn_k_norm.weight"))?);
                let mut inorms = gguf_f32(g, &pfx("indexer.q_norm.weight"))?;
                inorms.extend(gguf_f32(g, &pfx("indexer.k_norm.weight"))?);
                // Replicate lightweight Lightning Indexer weights on both ranks -> 0 indexer PCIe syncs!
                DevMixer::Qsa {
                    qsa_idx: qi,
                    w_q,
                    w_k,
                    w_v,
                    qk_norms: upload_f32s(ctx, &qkn)?,
                    w_idx_q: QscLinear::upload_full(ctx, sc, &pfx("indexer.q_proj.weight"), None, b_dn)?,
                    w_idx_k: QscLinear::upload_full(ctx, sc, &pfx("indexer.k_proj.weight"), None, b_dn)?,
                    idx_norms: upload_f32s(ctx, &inorms)?,
                    w_out,
                }
            };

            let hc_ffn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("hc_ffn_norm.weight"))?)?;
            let w_hc_ffn_down = QscLinear::upload_full(ctx, sc, &pfx("hc_ffn_down_inject.weight"), None, b_dn)?;
            let w_hc_ffn_up = QscLinear::upload_full(ctx, sc, &pfx("hc_ffn_up.weight"), None, b_dn)?;
            // Router is replicated (tiny `[n_embd, 256]`) -> identical top-8 selection on both ranks!
            let w_router = QscLinear::upload_full(ctx, sc, &pfx("ffn_gate_inp.weight"), None, b_dn)?;

            let experts = QscMoeExperts::upload_split_gate_up(
                ctx,
                sc,
                &pfx("ffn_gate_exps.weight"),
                &pfx("ffn_up_exps.weight"),
                None,
                None,
                &pfx("ffn_down_exps.weight"),
                None,
                full_cfg.n_expert as usize,
                full_cfg.n_ff_exp as usize,
                full_cfg.n_embd as usize,
                b_rank,
                b_tp,
                b_dn,
            )?;

            let shexp_gate_w = upload_f32s(ctx, &gguf_f32(g, &pfx("ffn_gate_inp_shexp.weight"))?)?;
            let (w_sh_gate, w_sh_up, w_sh_down) = if b_tp == 1 {
                (
                    QscLinear::upload_full(ctx, sc, &pfx("ffn_gate_shexp.weight"), None, b_dn)?,
                    QscLinear::upload_full(ctx, sc, &pfx("ffn_up_shexp.weight"), None, b_dn)?,
                    QscLinear::upload_full(ctx, sc, &pfx("ffn_down_shexp.weight"), None, b_dn)?,
                )
            } else {
                let lsh = b_cfg.n_ff_shexp as usize;
                let h = full_cfg.n_embd as usize;
                (
                    QscLinear::upload_submatrix(ctx, sc, &pfx("ffn_gate_shexp.weight"), b_rank * lsh, lsh, 0, h, None, b_dn)?,
                    QscLinear::upload_submatrix(ctx, sc, &pfx("ffn_up_shexp.weight"), b_rank * lsh, lsh, 0, h, None, b_dn)?,
                    QscLinear::upload_submatrix(ctx, sc, &pfx("ffn_down_shexp.weight"), 0, h, b_rank * lsh, lsh, None, b_dn)?,
                )
            };

            Ok(DevBlock {
                ple,
                hc_attn_norm,
                w_hc_attn_down,
                w_hc_attn_up,
                mixer,
                hc_ffn_norm,
                w_hc_ffn_down,
                w_hc_ffn_up,
                w_router,
                experts,
                shexp_gate_w,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
            })
        };

        let n_layer = full_cfg.n_layer() as usize;
        let mut gdn_idx = 0u32;
        let mut qsa_idx = 0u32;
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            blocks.push(load_block(il, &mut gdn_idx, &mut qsa_idx, tp_rank, tp_size, local_cfg, ple_sharded)?);
        }

        let out_hc_norm = upload_f32s(ctx, &gguf_f32(g, "output_hc_norm.weight")?)?;
        let w_out_hc_down = QscLinear::upload_full(ctx, sc, "output_hc_down.weight", None, dontneed)?;
        let w_out_hc_up = QscLinear::upload_full(ctx, sc, "output_hc_up.weight", None, dontneed)?;

        let vocab = full_cfg.vocab_size as usize;
        let (vocab_offset, local_vocab, w_output) = if tp_size == 2 && vocab >= 32 {
            let half_v = (vocab / 2) & !15;
            let v_off = if tp_rank == 0 { 0 } else { half_v };
            let v_len = if tp_rank == 0 { half_v } else { vocab - half_v };
            let wo = QscLinear::upload_submatrix(ctx, sc, "output.weight", v_off, v_len, 0, full_cfg.n_embd as usize, None, dontneed)?;
            (v_off, v_len, wo)
        } else {
            let wo = QscLinear::upload_full(ctx, sc, "output.weight", None, dontneed)?;
            (0, vocab, wo)
        };

        let mtp = if want_mtp
            && full_cfg.nextn_layers > 0
            && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some()
        {
            let il = n_layer;
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let mut eh_norms = gguf_f32(g, &pfx("nextn.enorm.weight"))?;
            eh_norms.extend(gguf_f32(g, &pfx("nextn.hnorm.weight"))?);
            let w_eh_proj = QscLinear::upload_full(ctx, sc, &pfx("nextn.eh_proj.weight"), None, dontneed)?;
            // MTP `blk.40` is REPLICATED (`tp_size = 1`) on both ranks -> 0 PCIe syncs during drafting!
            let block = load_block(il, &mut gdn_idx, &mut qsa_idx, 0, 1, full_cfg, false)?;
            let hc_head_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("nextn.hc_head_norm.weight"))?)?;
            let w_hc_head_down = QscLinear::upload_full(ctx, sc, &pfx("nextn.hc_head_down.weight"), None, dontneed)?;
            let w_hc_head_up = QscLinear::upload_full(ctx, sc, &pfx("nextn.hc_head_up.weight"), None, dontneed)?;
            let mtp_vocab: usize = std::env::var("QWEN4_MTP_VOCAB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(98_304)
                .min(vocab);
            let w_mtp_output = upload_mtp_lm_head_q4k(ctx, g, mtp_vocab)?;
            Some(DevMtp {
                enorm_hnorm: upload_f32s(ctx, &eh_norms)?,
                w_eh_proj,
                block,
                hc_head_norm,
                w_hc_head_down,
                w_hc_head_up,
                w_mtp_output,
            })
        } else {
            None
        };

        if dontneed {
            g.advise_dontneed();
            sc.advise_dontneed_all();
        }

        Ok(Self {
            embed_w,
            blocks,
            out_hc_norm,
            w_out_hc_down,
            w_out_hc_up,
            w_output,
            vocab_offset,
            local_vocab,
            mtp,
        })
    }
}

// ======================= Scratch, State & Prefix Cache =======================

struct Q4Scratch {
    d_tokens: DeviceBuffer,
    d_frame: DeviceBuffer,
    d_res_hc: DeviceBuffer,
    d_ple_rows: DeviceBuffer,
    d_ple_emb_bf16: DeviceBuffer,
    d_ple_q8: DeviceBuffer,
    d_ple_ds: DeviceBuffer,
    d_ple_key: DeviceBuffer,
    d_ple_val: DeviceBuffer,
    d_ple_gated: DeviceBuffer,
    d_ple_normed: DeviceBuffer,
    d_xn_f32: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_lo_inj: DeviceBuffer,
    d_inject_w: DeviceBuffer,
    d_lo_bf16: DeviceBuffer,
    d_lo_q8: DeviceBuffer,
    d_lo_ds: DeviceBuffer,
    d_hc_gate: DeviceBuffer,
    d_cur_f32: DeviceBuffer,
    d_cur_bf16: DeviceBuffer,
    d_cur_q8: DeviceBuffer,
    d_cur_ds: DeviceBuffer,
    // GDN / QSA scratch
    d_qkvz: DeviceBuffer,
    d_ba: DeviceBuffer,
    d_qkv_silu: DeviceBuffer,
    d_gb: DeviceBuffer,
    d_delta_out: DeviceBuffer,
    d_attn_bf16: DeviceBuffer,
    d_attn_q8: DeviceBuffer,
    d_attn_ds: DeviceBuffer,
    d_attn_out: DeviceBuffer, // F32 (`TP=1`) or BF16 (`TP=2`)
    d_q_gate: DeviceBuffer,
    d_k_in: DeviceBuffer,
    d_v_in: DeviceBuffer,
    d_q_buf: DeviceBuffer,
    d_gate_buf: DeviceBuffer,
    d_idx_q: DeviceBuffer,
    d_idx_k: DeviceBuffer,
    d_idx_scores: DeviceBuffer,
    d_idx_sel: DeviceBuffer,
    d_part_o: DeviceBuffer,
    d_part_ml: DeviceBuffer,
    // MoE + Shared expert scratch
    d_router: DeviceBuffer,
    d_exp_ids: DeviceBuffer,
    d_exp_wts: DeviceBuffer,
    d_eoff: DeviceBuffer,
    d_dst2src: DeviceBuffer,
    d_mid_q8: DeviceBuffer,
    d_mid_ds: DeviceBuffer,
    d_exp_partials: DeviceBuffer,
    d_sh_gate: DeviceBuffer,
    d_sh_up: DeviceBuffer,
    d_sh_bf16: DeviceBuffer,
    d_sh_q8: DeviceBuffer,
    d_sh_ds: DeviceBuffer,
    d_sh_down: DeviceBuffer,
    d_moe_bf16_part: DeviceBuffer,
    // Logits & Argmax
    d_logits: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
    d_q6kp_xabs: DeviceBuffer,
    d_q6kp_meta: DeviceBuffer,
    // MTP scratch
    d_mtp_tok: DeviceBuffer,
    d_mtp_frame: DeviceBuffer,
    d_mtp_tok_emb: DeviceBuffer,
    d_mtp_h_in: DeviceBuffer,
    d_mtp_eh_bf16: DeviceBuffer,
    d_mtp_eh_q8: DeviceBuffer,
    d_mtp_eh_ds: DeviceBuffer,
    d_mtp_hc_out: DeviceBuffer,
    d_mtp_argmax: DeviceBuffer,
}

impl Q4Scratch {
    fn allocate(
        ctx: &Context,
        full_cfg: &Qwen4CudaConfig,
        local_cfg: &Qwen4CudaConfig,
        ctx_aligned: usize,
        max_rows: usize,
        local_vocab: usize,
        mtp_vocab: usize,
    ) -> Result<Self> {
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes.max(16)));
        let e = full_cfg.n_embd as usize;
        let hc = full_cfg.hc_mult as usize;
        let hc_dim = full_cfg.hc_dim() as usize;
        let lr = full_cfg.hc_low_rank as usize;
        let pe_dim = full_cfg.ple_emb_dim().max(32) as usize;
        let ple_heads = full_cfg.ple_n_heads.max(1) as usize;

        // Size GDN/QSA/MoE scratch to fit BOTH local trunk (`max_rows`) AND full-width MTP (`1` token)!
        let conv_dim = local_cfg.conv_dim() as usize;
        let val_dim = local_cfg.value_dim() as usize;
        let qkvz_dim = conv_dim + val_dim;
        let nv = local_cfg.dt_rank as usize;
        let nh = local_cfg.head_count as usize;
        let nkv = local_cfg.head_count_kv as usize;
        let full_nh = full_cfg.head_count as usize;
        let full_nkv = full_cfg.head_count_kv as usize;
        let hd = full_cfg.head_dim as usize;
        let idx_h = full_cfg.idx_n_head as usize;
        let idx_hd = full_cfg.idx_head_dim as usize;
        let max_pool = (ctx_aligned / 4).max(1);
        let top_blk = (full_cfg.idx_top_k / full_cfg.idx_kpool).max(1) as usize;
        let n_exp = full_cfg.n_expert as usize;
        let top_k = full_cfg.n_expert_used as usize;
        let inter = local_cfg.n_ff_exp as usize;
        let full_inter = full_cfg.n_ff_exp as usize;
        let sh_inter = local_cfg.n_ff_shexp as usize;
        let full_sh_inter = full_cfg.n_ff_shexp as usize;

        let attn_dim_max = (max_rows * (nh * hd).max(val_dim)).max(full_nh * hd);
        let q_gate_elems = (max_rows * nh * 2 * hd).max(full_nh * 2 * hd);
        let kv_in_elems = (max_rows * nkv * hd).max(full_nkv * hd);
        let q_buf_elems = (max_rows * nh * hd).max(full_nh * hd);
        let part_o_elems = (max_rows * QSA_SPLIT_K * nh * hd).max(QSA_SPLIT_K * full_nh * hd);
        let part_ml_elems = (max_rows * QSA_SPLIT_K * nh).max(QSA_SPLIT_K * full_nh);
        let mid_elems = (max_rows * top_k * inter).max(top_k * full_inter);
        let sh_elems = (max_rows * sh_inter).max(full_sh_inter);
        let max_logit_rows = max_rows.min(16).max(4);
        let logits_elems = (max_logit_rows * local_vocab).max(mtp_vocab);

        let d_eoff = alloc((n_exp + 16) * 4)?;
        d_eoff.zero()?;

        Ok(Self {
            d_tokens: alloc(max_rows * 4)?,
            d_frame: alloc(16)?,
            d_res_hc: alloc(max_rows * hc_dim * 4)?,
            d_ple_rows: alloc(max_rows * ple_heads * 4)?,
            d_ple_emb_bf16: alloc(max_rows * pe_dim * 2)?,
            d_ple_q8: alloc(max_rows * pe_dim)?,
            d_ple_ds: alloc(max_rows * (pe_dim / 16).max(1) * 8)?,
            d_ple_key: alloc(max_rows * hc_dim * 4)?,
            d_ple_val: alloc(max_rows * e * 4)?,
            d_ple_gated: alloc(max_rows * hc_dim * 4)?,
            d_ple_normed: alloc(max_rows * hc_dim * 4)?,
            d_xn_f32: alloc(max_rows * hc_dim * 4)?,
            d_xn_bf16: alloc(max_rows * hc_dim * 2)?,
            d_xn_q8: alloc(max_rows * hc_dim)?,
            d_xn_ds: alloc(max_rows * (hc_dim / 16) * 8)?,
            d_lo_inj: alloc(max_rows * (lr + hc) * 4)?,
            d_inject_w: alloc(max_rows * hc * 4)?,
            d_lo_bf16: alloc(max_rows * lr * 2)?,
            d_lo_q8: alloc(max_rows * lr)?,
            d_lo_ds: alloc(max_rows * (lr / 16).max(1) * 8)?,
            d_hc_gate: alloc(max_rows * hc_dim * 4)?,
            d_cur_f32: alloc(max_rows * e * 4)?,
            d_cur_bf16: alloc(max_rows * e * 2)?,
            d_cur_q8: alloc(max_rows * e)?,
            d_cur_ds: alloc(max_rows * (e / 16) * 8)?,
            d_qkvz: alloc(max_rows * qkvz_dim * 4)?,
            d_ba: alloc(max_rows * 2 * nv * 4)?,
            d_qkv_silu: alloc(max_rows * conv_dim * 4)?,
            d_gb: alloc(max_rows * 2 * nv * 4)?,
            d_delta_out: alloc(max_rows * val_dim * 4)?,
            d_attn_bf16: alloc(attn_dim_max * 2)?,
            d_attn_q8: alloc(attn_dim_max)?,
            d_attn_ds: alloc((attn_dim_max / 16).max(1) * 8)?,
            d_attn_out: alloc(max_rows * e * 4)?,
            d_q_gate: alloc(q_gate_elems * 4)?,
            d_k_in: alloc(kv_in_elems * 4)?,
            d_v_in: alloc(kv_in_elems * 4)?,
            d_q_buf: alloc(q_buf_elems * 4)?,
            d_gate_buf: alloc(q_buf_elems * 4)?,
            d_idx_q: alloc(max_rows * idx_h * idx_hd * 4)?,
            d_idx_k: alloc(max_rows * idx_hd * 4)?,
            d_idx_scores: alloc(max_rows * max_pool * 4)?,
            d_idx_sel: alloc(max_rows * top_blk * 4)?,
            d_part_o: alloc(part_o_elems * 4)?,
            d_part_ml: alloc(part_ml_elems * 8)?,
            d_router: alloc(max_rows * n_exp * 4)?,
            d_exp_ids: alloc(max_rows * top_k * 4)?,
            d_exp_wts: alloc(max_rows * top_k * 4)?,
            d_eoff,
            d_dst2src: alloc(max_rows * top_k * 4)?,
            d_mid_q8: alloc(mid_elems)?,
            d_mid_ds: alloc((mid_elems / 16).max(1) * 8)?,
            d_exp_partials: alloc(max_rows * top_k * e * 4)?,
            d_sh_gate: alloc(sh_elems * 4)?,
            d_sh_up: alloc(sh_elems * 4)?,
            d_sh_bf16: alloc(sh_elems * 2)?,
            d_sh_q8: alloc(sh_elems)?,
            d_sh_ds: alloc((sh_elems / 16).max(1) * 8)?,
            d_sh_down: alloc(max_rows * e * 4)?,
            d_moe_bf16_part: alloc(max_rows * e * 2)?,
            d_logits: alloc(logits_elems * 4)?,
            d_am_vals: alloc(max_logit_rows * 64 * 4)?,
            d_am_idxs: alloc(max_logit_rows * 64 * 4)?,
            d_argmax: alloc(max_logit_rows * 4)?,
            d_q6kp_xabs: alloc(4 * (e / 16).max(1) * 4)?,
            d_q6kp_meta: alloc(4 * 32)?,
            d_mtp_tok: alloc(16)?,
            d_mtp_frame: alloc(16)?,
            d_mtp_tok_emb: alloc(e * 4)?,
            d_mtp_h_in: alloc(hc_dim * 4)?,
            d_mtp_eh_bf16: alloc(hc * 2 * e * 2)?,
            d_mtp_eh_q8: alloc(hc * 2 * e)?,
            d_mtp_eh_ds: alloc(hc * (2 * e / 16) * 8)?,
            d_mtp_hc_out: alloc(hc_dim * 4)?,
            d_mtp_argmax: alloc(16)?,
        })
    }
}

struct Q4PrefixSlot {
    tokens: Vec<u32>,
    has_mtp: bool,
    d_gdn: DeviceBuffer,
    d_gconv: DeviceBuffer,
    d_pconv: DeviceBuffer,
    d_mtp_h: DeviceBuffer,
    d_idx_tail: DeviceBuffer,
    tail_base_slot: u32,
}

pub struct Qwen4Cuda {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    stream_aux: Stream,
    ev_fork: Event,
    ev_join: Event,
    pub kernels: Kernels,
    pub full_cfg: Qwen4CudaConfig,
    pub local_cfg: Qwen4CudaConfig,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub batch_m: usize,
    pub kv_q8: bool,
    pub has_mtp: bool,
    pub last_prefix_hit: usize,
    pub ple_io_secs: f64,
    weights: Qwen4Weights,
    ple: Option<CudaPleStore>,
    scratch: Q4Scratch,
    tp_ep: Option<TpRankEndpoints>,
    // Persistent recurrent & KV caches
    gdn_fp16: bool,
    n_state_slots: usize,
    live_slot: usize,
    d_gdn_state: DeviceBuffer,
    gdn_state_bytes: usize,
    d_gdn_conv: DeviceBuffer,
    gdn_conv_bytes: usize,
    d_ple_conv: DeviceBuffer,
    ple_conv_bytes: usize,
    d_kv_cache: DeviceBuffer,
    d_mtp_kv_cache: Option<DeviceBuffer>,
    d_idx_raw: DeviceBuffer,
    d_idx_pool: DeviceBuffer,
    n_qsa_total: usize,
    // Prefix cache & token history
    prefix_slots: Vec<Q4PrefixSlot>,
    next_prefix_evict: usize,
    tok_hist: Vec<u32>,
    gpu_kv_tokens: Vec<u32>,
    gpu_mtp_kv_tokens: Vec<u32>,
    mtp_kv_len: usize,
    // Captured CUDA Graphs
    graph_m1: Option<GraphExec>,
    graph_batch: Option<GraphExec>,
    graph_mtp_draft: Option<GraphExec>,
    graph_mtp_kv: Option<GraphExec>,
    m1_warmed: bool,
    batch_warmed: bool,
    mtp_draft_warmed: bool,
    mtp_kv_warmed: bool,
    vram_baseline_free: usize,
}

/// Returns `true` when `TP=1` `PleModePref::Auto` should upload the full shard-2 PLE table into
/// GPU VRAM (zero NVMe `pread` I/O). Requires a 48+ GiB card (`total_vram_bytes >= 40 GiB`) and
/// comfortable free headroom after shard-1 trunk weights, PLE bytes, KV cache (~24 KiB/tok), and
/// a 2 GiB safety margin — protecting 24/32 GiB cards, 512K contexts, and higher-quant (`Q6_K`/`Q8_0`) trunks.
pub fn should_auto_vram_ple_tp1(
    total_vram_bytes: usize,
    free_vram_bytes: usize,
    trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx_len: usize,
) -> bool {
    const GIB: u64 = 1u64 << 30;
    if (total_vram_bytes as u64) < 40 * GIB || ple_file_bytes == 0 {
        return false;
    }
    let trunk_est = trunk_bytes.max(22 * GIB);
    let margin = 2 * GIB;
    let kv_est_bytes = (ctx_len as u64).saturating_mul(24_576);
    let req = trunk_est
        .saturating_add(margin)
        .saturating_add(ple_file_bytes)
        .saturating_add(kv_est_bytes);
    (free_vram_bytes as u64) >= req
}

impl Qwen4Cuda {
    #[allow(clippy::too_many_arguments)]
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
    ) -> Result<Self> {
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;

        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let trunk_bytes: u64 = g
            .tensors
            .iter()
            .filter(|t| t.name != "token_embd.weight")
            .map(|t| t.nbytes)
            .sum();
        let use_vram_ple = match (ple_file.as_ref(), ple_pref) {
            (Some(_), PleModePref::GpuVram) => true,
            (Some(p), PleModePref::Auto) => {
                let ple_bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                should_auto_vram_ple_tp1(total_vram, free_before, trunk_bytes, ple_bytes, ctx_len)
            }
            _ => false,
        };
        let ple = match ple_file {
            Some(ref p) if use_vram_ple => Some(CudaPleStore::upload_vram_shard(&ctx, p, &full_cfg, 0, 1)?),
            Some(ref p) => Some(CudaPleStore::HostPread {
                table: Arc::new(Mutex::new(PlePreadTable::open(p, 512)?)),
            }),
            None => None,
        };

        let weights = Qwen4Weights::load(&ctx, g, sc, &full_cfg, &full_cfg, None, 0, 1, false, load_mtp)?;
        Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg.clone(),
            full_cfg,
            weights,
            ple,
            ctx_len,
            chunk,
            batch_m,
            None,
            free_before,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_tp2(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;
        let local_cfg = full_cfg.sharded(2)?;
        let sm0 = Sm::from_cc(devices[0].compute_capability()?);
        let sm1 = Sm::from_cc(devices[1].compute_capability()?);
        let ctx0 = Context::primary(&devices[0])?;
        let ctx1 = Context::primary(&devices[1])?;
        let (free0_before, total0) = ctx0.mem_info().unwrap_or((0, 0));
        let (free1_before, total1) = ctx1.mem_info().unwrap_or((0, 0));
        let s0 = Stream::new(&ctx0, 0)?;
        let s1 = Stream::new(&ctx1, 0)?;
        let k0 = Kernels::load_auto(&ctx0, sm0)?;
        let k1 = Kernels::load_auto(&ctx1, sm1)?;

        let max_ch = if total0.min(total1) >= 40 * (1usize << 30) { 2048 } else { 1024 };
        let eff_chunk = chunk.clamp(16, max_ch);
        let max_rows = eff_chunk.max(batch_m.max(1));
        let syncs_per_step = (2 + 2 * full_cfg.n_layer() as usize + 8) as i32;
        let comm = Arc::new(Tp2Comm::open_auto(
            &ctx0,
            &ctx1,
            &k0,
            &k1,
            max_rows,
            full_cfg.hc_dim().max(full_cfg.n_embd) as usize,
            syncs_per_step.max(TP2_DEFAULT_SYNCS_PER_STEP),
        )?);

        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let can_shard_ple = ple_file.is_some()
            && full_cfg.ple_n_heads > 0
            && full_cfg.ple_n_heads % 2 == 0
            && full_cfg.ple_emb_dim() % 64 == 0;
        // Auto-enable VramSharded PLE at TP=2 whenever each card has >= 18 GiB total free before model load
        // (leaving >= 7.0 GiB free after sharded weights + 128K Q8_0 KV!)
        let want_vram_ple = match ple_pref {
            PleModePref::GpuVram => can_shard_ple,
            PleModePref::CpuPread => false,
            PleModePref::Auto => can_shard_ple && free0_before.min(free1_before) >= 17 * (1usize << 30),
        };

        let w0 = Qwen4Weights::load(&ctx0, g, sc, &full_cfg, &local_cfg, None, 0, 2, want_vram_ple, load_mtp)?;
        let w1 = Qwen4Weights::load(&ctx1, g, sc, &full_cfg, &local_cfg, Some(&w0.embed_w), 1, 2, want_vram_ple, load_mtp)?;

        let (ple0, ple1) = match ple_file {
            Some(ref p) if want_vram_ple => {
                let p0 = CudaPleStore::upload_vram_shard(&ctx0, p, &full_cfg, 0, 2)?;
                let p1 = CudaPleStore::upload_vram_shard(&ctx1, p, &full_cfg, 1, 2)?;
                (Some(p0), Some(p1))
            }
            Some(ref p) => {
                let shared = Arc::new(Mutex::new(PlePreadTable::open(p, 512)?));
                (
                    Some(CudaPleStore::HostPread { table: Arc::clone(&shared) }),
                    Some(CudaPleStore::HostPread { table: shared }),
                )
            }
            None => (None, None),
        };

        let r0 = Self::finish_open(
            devices[0],
            sm0,
            ctx0,
            s0,
            k0,
            full_cfg.clone(),
            local_cfg.clone(),
            w0,
            ple0,
            ctx_len,
            eff_chunk,
            batch_m,
            Some(comm.endpoints[0]),
            free0_before,
        )?;
        let r1 = Self::finish_open(
            devices[1],
            sm1,
            ctx1,
            s1,
            k1,
            full_cfg,
            local_cfg,
            w1,
            ple1,
            ctx_len,
            eff_chunk,
            batch_m,
            Some(comm.endpoints[1]),
            free1_before,
        )?;
        Ok((r0, r1, comm))
    }

    fn resolve_ple_path(g: &Gguf, cfg: &Qwen4CudaConfig, ple_override: Option<&Path>) -> Result<Option<PathBuf>> {
        if cfg.ple_layer.is_none() {
            return Ok(None);
        }
        if let Some(ov) = ple_override {
            return Ok(Some(ov.to_path_buf()));
        }
        if g.tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
            return Ok(Some(g.path.clone()));
        }
        let cand = default_ple_path(&g.path).ok_or_else(|| {
            anyhow!(
                "Qwen4 PLE table not found next to {} (expected -00002-of-00002.gguf or pass --ple)",
                g.path.display()
            )
        })?;
        Ok(Some(cand))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open(
        dev: Device,
        sm: Sm,
        ctx: Context,
        stream: Stream,
        kernels: Kernels,
        full_cfg: Qwen4CudaConfig,
        local_cfg: Qwen4CudaConfig,
        mut weights: Qwen4Weights,
        ple: Option<CudaPleStore>,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        tp_ep: Option<TpRankEndpoints>,
        free_before: usize,
    ) -> Result<Self> {
        let _ = weights.w_output.enable_q6kp_screen(&ctx, &kernels, &stream)?;
        let ctx_aligned = ctx_len.next_multiple_of(4).max(64);
        let (_, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let max_ch = if total_vram >= 40 * (1usize << 30) { 2048 } else { 1024 };
        let eff_chunk = chunk.clamp(16, max_ch);
        let m_cap = batch_m.clamp(1, 4);
        let max_rows = eff_chunk.max(m_cap);
        let has_mtp = weights.mtp.is_some();
        let mtp_vocab = weights.mtp.as_ref().map_or(0, |m| m.w_mtp_output.rows);

        let kv_q8 = match std::env::var("QWEN4_KV_Q8").ok().as_deref() {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => ctx_aligned > 8192,
        };

        let n_gdn = local_cfg.n_gdn_layers() as usize;
        let n_qsa_trunk = local_cfg.n_qsa_layers() as usize;
        let n_qsa_total = n_qsa_trunk + usize::from(has_mtp);
        let n_state_slots = if m_cap > 1 { m_cap + 1 } else { 1 };
        let nv = local_cfg.dt_rank as usize;
        let ds = local_cfg.d_state as usize;
        let conv_dim = local_cfg.conv_dim() as usize;
        let hc_dim = full_cfg.hc_dim() as usize;
        let ple_hist = full_cfg.ple_conv_hist().max(1) as usize;
        let hd = full_cfg.head_dim as usize;
        let nkv_local = local_cfg.head_count_kv as usize;
        let nkv_full = full_cfg.head_count_kv as usize;
        let idx_hd = full_cfg.idx_head_dim as usize;

        let gdn_fp16 = std::env::var("LUNATIC_GDN_FP16_STATE").map(|v| v == "1").unwrap_or(false);
        let gdn_state_bytes = (n_gdn * nv * ds * ds * if gdn_fp16 { 2 } else { 4 }).max(16);
        let d_gdn_state = DeviceBuffer::alloc(&ctx, n_state_slots * gdn_state_bytes)?;
        let gdn_conv_bytes = (n_gdn * conv_dim * (full_cfg.conv_kernel as usize - 1) * 4).max(16);
        let d_gdn_conv = DeviceBuffer::alloc(&ctx, n_state_slots * gdn_conv_bytes)?;
        let ple_conv_bytes = (hc_dim * ple_hist * 4).max(16);
        let d_ple_conv = DeviceBuffer::alloc(&ctx, n_state_slots * ple_conv_bytes)?;

        let kv_head_u32 = if kv_q8 { 68usize } else { hd / 2 };
        let d_kv_cache = DeviceBuffer::alloc(&ctx, (n_qsa_trunk.max(1) * ctx_aligned * 2 * nkv_local * kv_head_u32 * 4).max(16))?;
        let d_mtp_kv_cache = if has_mtp {
            Some(DeviceBuffer::alloc(&ctx, (ctx_aligned * 2 * nkv_full * kv_head_u32 * 4).max(16))?)
        } else {
            None
        };
        let d_idx_raw = DeviceBuffer::alloc(&ctx, (n_qsa_total.max(1) * IDX_RAW_RING * (idx_hd / 2) * 4).max(16))?;
        let d_idx_pool = DeviceBuffer::alloc(&ctx, (n_qsa_total.max(1) * (ctx_aligned / 4) * (idx_hd / 2) * 4).max(16))?;
        d_idx_raw.zero()?;
        d_idx_pool.zero()?;

        let (_, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let n_prefix_slots = crate::runtime::default_prefix_slots(total_vram, ctx_aligned);
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        let idx_tail_bytes = (n_qsa_total.max(1) * 4 * idx_hd * 2).max(16);
        for _ in 0..n_prefix_slots {
            prefix_slots.push(Q4PrefixSlot {
                tokens: Vec::new(),
                has_mtp: false,
                d_gdn: DeviceBuffer::alloc(&ctx, gdn_state_bytes)?,
                d_gconv: DeviceBuffer::alloc(&ctx, gdn_conv_bytes)?,
                d_pconv: DeviceBuffer::alloc(&ctx, ple_conv_bytes)?,
                d_mtp_h: DeviceBuffer::alloc(&ctx, hc_dim * 4)?,
                d_idx_tail: DeviceBuffer::alloc(&ctx, idx_tail_bytes)?,
                tail_base_slot: 0,
            });
        }

        let scratch = Q4Scratch::allocate(&ctx, &full_cfg, &local_cfg, ctx_aligned, max_rows, weights.local_vocab, mtp_vocab)?;
        let stream_aux = Stream::new(&ctx, 0)?;
        let ev_fork = Event::new_disable_timing(&ctx)?;
        let ev_join = Event::new_disable_timing(&ctx)?;

        let mut this = Self {
            dev,
            sm,
            ctx,
            stream,
            stream_aux,
            ev_fork,
            ev_join,
            kernels,
            full_cfg,
            local_cfg,
            ctx_cap: ctx_aligned,
            chunk: eff_chunk,
            batch_m: m_cap,
            kv_q8,
            has_mtp,
            last_prefix_hit: 0,
            ple_io_secs: 0.0,
            weights,
            ple,
            scratch,
            tp_ep,
            gdn_fp16,
            n_state_slots,
            live_slot: 0,
            d_gdn_state,
            gdn_state_bytes,
            d_gdn_conv,
            gdn_conv_bytes,
            d_ple_conv,
            ple_conv_bytes,
            d_kv_cache,
            d_mtp_kv_cache,
            d_idx_raw,
            d_idx_pool,
            n_qsa_total,
            prefix_slots,
            next_prefix_evict: 0,
            tok_hist: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            gpu_mtp_kv_tokens: Vec::new(),
            mtp_kv_len: 0,
            graph_m1: None,
            graph_batch: None,
            graph_mtp_draft: None,
            graph_mtp_kv: None,
            m1_warmed: false,
            batch_warmed: false,
            mtp_draft_warmed: false,
            mtp_kv_warmed: false,
            vram_baseline_free: free_before,
        };
        this.reset()?;
        Ok(this)
    }

    pub fn ple_mode_label(&self) -> &'static str {
        self.ple.as_ref().map_or("None", CudaPleStore::mode_label)
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
    }

    pub fn ple_stats(&self) -> (u64, u64) {
        match &self.ple {
            Some(CudaPleStore::HostPread { table }) => {
                let g = table.lock().unwrap();
                (g.hits, g.misses)
            }
            _ => (0, 0),
        }
    }

    pub fn vram_used_bytes(&self) -> usize {
        let (free_now, total) = self.ctx.mem_info().unwrap_or((0, 0));
        if self.vram_baseline_free > free_now {
            self.vram_baseline_free - free_now
        } else {
            total.saturating_sub(free_now)
        }
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        if let Some(CudaPleStore::HostPread { table }) = &self.ple {
            table.lock().unwrap().finish_prefetch();
        }
        self.d_gdn_state.zero_async(&self.stream)?;
        self.d_gdn_conv.zero_async(&self.stream)?;
        self.d_ple_conv.zero_async(&self.stream)?;
        self.scratch.d_mtp_h_in.zero_async(&self.stream)?;
        self.stream.synchronize()?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.mtp_kv_len = 0;
        self.ple_io_secs = 0.0;
        self.last_prefix_hit = 0;
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
        }
        Ok(())
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32], with_mtp: bool) {
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
        }
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
        }
        if with_mtp {
            if self.gpu_mtp_kv_tokens.len() > pos0 {
                self.gpu_mtp_kv_tokens.truncate(pos0);
            }
            if self.gpu_mtp_kv_tokens.len() == pos0 {
                self.gpu_mtp_kv_tokens.extend_from_slice(toks);
            }
        }
    }

    pub fn save_prefix_ckpt(&mut self, with_mtp: bool) -> Result<()> {
        let len = self.tok_hist.len();
        if len < 16 || self.prefix_slots.is_empty() {
            return Ok(());
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(());
        }
        let mtp_ok = with_mtp
            && self.has_mtp
            && self.mtp_kv_len == len
            && self.gpu_mtp_kv_tokens.len() >= len
            && self.gpu_mtp_kv_tokens[..len] == self.tok_hist[..len];

        let slot_idx = self
            .prefix_slots
            .iter()
            .position(|s| s.tokens.len() == len && s.tokens == self.tok_hist)
            .unwrap_or_else(|| {
                let s = self.next_prefix_evict % self.prefix_slots.len();
                self.next_prefix_evict = (s + 1) % self.prefix_slots.len();
                s
            });

        self.ctx.bind()?;
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let tail_base = ((len & !3) & (IDX_RAW_RING - 1)) as u64;
        let ps = &self.prefix_slots[slot_idx];
        copy_dtod_async(
            ps.d_gdn.ptr(),
            self.d_gdn_state.ptr() + (self.live_slot * self.gdn_state_bytes) as u64,
            self.gdn_state_bytes,
            &self.stream,
        )?;
        copy_dtod_async(
            ps.d_gconv.ptr(),
            self.d_gdn_conv.ptr() + (self.live_slot * self.gdn_conv_bytes) as u64,
            self.gdn_conv_bytes,
            &self.stream,
        )?;
        copy_dtod_async(
            ps.d_pconv.ptr(),
            self.d_ple_conv.ptr() + (self.live_slot * self.ple_conv_bytes) as u64,
            self.ple_conv_bytes,
            &self.stream,
        )?;
        if mtp_ok {
            copy_dtod_async(ps.d_mtp_h.ptr(), self.scratch.d_mtp_h_in.ptr(), hc_bytes, &self.stream)?;
        }
        let ring_layer_bytes = IDX_RAW_RING * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        for l in 0..self.n_qsa_total {
            copy_dtod_async(
                ps.d_idx_tail.ptr() + (l * tail_layer_bytes) as u64,
                self.d_idx_raw.ptr() + (l * ring_layer_bytes) as u64 + tail_base * idx_hd_bytes as u64,
                tail_layer_bytes,
                &self.stream,
            )?;
        }
        self.stream.synchronize()?;
        let ps = &mut self.prefix_slots[slot_idx];
        ps.tokens.clear();
        ps.tokens.extend_from_slice(&self.tok_hist);
        ps.has_mtp = mtp_ok;
        ps.tail_base_slot = tail_base as u32;
        Ok(())
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], need_mtp: bool) -> Result<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || l >= prompt.len() {
                continue;
            }
            if need_mtp && !ps.has_mtp {
                continue;
            }
            if prompt[..l] != ps.tokens[..l] {
                continue;
            }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..l] {
                continue;
            }
            if need_mtp && (self.gpu_mtp_kv_tokens.len() < l || self.gpu_mtp_kv_tokens[..l] != ps.tokens[..l]) {
                continue;
            }
            if best.map(|(_, bl)| l > bl).unwrap_or(true) {
                best = Some((si, l));
            }
        }

        let Some((si, l)) = best else {
            self.reset()?;
            return Ok(0);
        };

        self.ctx.bind()?;
        if let Some(CudaPleStore::HostPread { table }) = &self.ple {
            table.lock().unwrap().finish_prefetch();
        }
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let ring_layer_bytes = IDX_RAW_RING * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        let ps = &self.prefix_slots[si];
        copy_dtod_async(self.d_gdn_state.ptr(), ps.d_gdn.ptr(), self.gdn_state_bytes, &self.stream)?;
        copy_dtod_async(self.d_gdn_conv.ptr(), ps.d_gconv.ptr(), self.gdn_conv_bytes, &self.stream)?;
        copy_dtod_async(self.d_ple_conv.ptr(), ps.d_pconv.ptr(), self.ple_conv_bytes, &self.stream)?;
        if need_mtp {
            copy_dtod_async(self.scratch.d_mtp_h_in.ptr(), ps.d_mtp_h.ptr(), hc_bytes, &self.stream)?;
        }
        for layer in 0..self.n_qsa_total {
            copy_dtod_async(
                self.d_idx_raw.ptr() + (layer * ring_layer_bytes) as u64 + (ps.tail_base_slot as u64) * idx_hd_bytes as u64,
                ps.d_idx_tail.ptr() + (layer * tail_layer_bytes) as u64,
                tail_layer_bytes,
                &self.stream,
            )?;
        }
        self.stream.synchronize()?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        if need_mtp {
            self.gpu_mtp_kv_tokens.truncate(l);
            self.mtp_kv_len = l;
        } else {
            self.gpu_mtp_kv_tokens.clear();
            self.mtp_kv_len = 0;
        }
        self.ple_io_secs = 0.0;
        self.last_prefix_hit = l;
        Ok(l)
    }

    // ======================= Core Device Body Launchers =======================

    fn launch_hc_mix(
        &self,
        m: usize,
        res_ptr: u64,
        norm_w_ptr: u64,
        w_down: &QscLinear,
        w_up: &QscLinear,
        has_inject: bool,
        skip_norm: bool,
    ) -> Result<()> {
        let e = self.full_cfg.n_embd as i32;
        let hc = self.full_cfg.hc_mult as i32;
        let lr = self.full_cfg.hc_low_rank as i32;
        let inv_hc = 1.0f32 / hc as f32;

        if !skip_norm {
            let mut hn = Q4HcArgs {
                res_hc: res_ptr,
                norm_w: norm_w_ptr,
                out_f32: self.scratch.d_xn_f32.ptr(),
                out_bf16: self.scratch.d_xn_bf16.ptr(),
                out_q8: self.scratch.d_xn_q8.ptr(),
                out_ds: self.scratch.d_xn_ds.ptr(),
                m: m as i32,
                n_embd: e,
                hc,
                eps: self.full_cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("q4_hc_norm_q8", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut hn)?;
            }
        }

        w_down.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_xn_bf16.ptr(),
            self.scratch.d_xn_q8.ptr(),
            self.scratch.d_xn_ds.ptr(),
            self.scratch.d_lo_inj.ptr(),
            m,
            1,
            0.0,
            0,
        )?;

        let mut hlo = Q4HcArgs {
            sub_in: self.scratch.d_lo_inj.ptr(),
            inject_w: self.scratch.d_inject_w.ptr(),
            out_bf16: self.scratch.d_lo_bf16.ptr(),
            out_q8: self.scratch.d_lo_q8.ptr(),
            out_ds: self.scratch.d_lo_ds.ptr(),
            m: m as i32,
            hc,
            low_rank: lr,
            stride: w_down.rows as i32,
            flags: i32::from(has_inject),
            inv_hc,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_hc_lo_silu_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &self.stream), &mut hlo)?;
        }

        w_up.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_lo_bf16.ptr(),
            self.scratch.d_lo_q8.ptr(),
            self.scratch.d_lo_ds.ptr(),
            self.scratch.d_hc_gate.ptr(),
            m,
            1,
            0.0,
            0,
        )?;

        let mut hgm = Q4HcArgs {
            res_hc: self.scratch.d_xn_f32.ptr(),
            sub_in: self.scratch.d_hc_gate.ptr(),
            out_f32: self.scratch.d_cur_f32.ptr(),
            out_bf16: self.scratch.d_cur_bf16.ptr(),
            out_q8: self.scratch.d_cur_q8.ptr(),
            out_ds: self.scratch.d_cur_ds.ptr(),
            m: m as i32,
            n_embd: e,
            hc,
            inv_hc,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_hc_gate_mix_q8", &LaunchConfig::new([(e as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut hgm)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_block(
        &self,
        il: usize,
        blk: &DevBlock,
        m: usize,
        res_ptr: u64,
        frame_ptr: u64,
        b_cfg: &Qwen4CudaConfig,
        kv_cache_ptr: u64,
        kv_layer_idx: usize,
        kv_only: bool,
        use_tp: bool,
    ) -> Result<()> {
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as usize;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let eps = self.full_cfg.rms_eps;
        let tp_ep = if use_tp { self.tp_ep.as_ref() } else { None };

        // 1. Optional Layer-1 PLE
        if let Some(ref ple_w) = blk.ple {
            let ple_k_dim = match self.ple.as_ref() {
                Some(CudaPleStore::VramSharded {
                    codes,
                    params,
                    fmt,
                    scale,
                    local_heads,
                    row_offset,
                    head_dim,
                    ..
                }) => {
                    let mut ga = Q4QscPleArgs {
                        row_indices: self.scratch.d_ple_rows.ptr(),
                        ple_codes: codes.ptr(),
                        ple_params: params.as_ref().map_or(0, DeviceBuffer::ptr),
                        out_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                        out_q8: self.scratch.d_ple_q8.ptr(),
                        out_ds: self.scratch.d_ple_ds.ptr(),
                        m: m as i32,
                        local_heads: *local_heads as i32,
                        head_dim: *head_dim as i32,
                        row_offset: *row_offset as i32,
                        fmt_and_flags: *fmt,
                        scale: *scale,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("q4_ple_gather_vram", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                    }
                    *local_heads * *head_dim
                }
                Some(CudaPleStore::HostPread { .. }) => {
                    let pdim = self.full_cfg.ple_emb_dim() as usize;
                    let mut qa = QscQuantXArgs {
                        x_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                        x_q8: self.scratch.d_ple_q8.ptr(),
                        x_ds: self.scratch.d_ple_ds.ptr(),
                        rows: m as i32,
                        cols: pdim as i32,
                    };
                    unsafe {
                        self.kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &self.stream), &mut qa)?;
                    }
                    pdim
                }
                None => 0,
            };
            let _ = ple_k_dim;
            let ple_tp = ple_w.sharded_k && tp_ep.is_some();
            let ple_mode = if ple_tp { 0 } else { 1 }; // BF16 partials for TP=2 AllReduce, F32 for TP=1!
            ple_w.w_key.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_ple_emb_bf16.ptr(),
                self.scratch.d_ple_q8.ptr(),
                self.scratch.d_ple_ds.ptr(),
                self.scratch.d_ple_key.ptr(),
                m,
                ple_mode,
                0.0,
                0,
            )?;
            ple_w.w_val.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_ple_emb_bf16.ptr(),
                self.scratch.d_ple_q8.ptr(),
                self.scratch.d_ple_ds.ptr(),
                self.scratch.d_ple_val.ptr(),
                m,
                ple_mode,
                0.0,
                0,
            )?;
            if ple_tp {
                let ep = tp_ep.unwrap();
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    0,
                    self.scratch.d_ple_key.ptr(),
                    0,
                    0,
                    self.scratch.d_ple_key.ptr(),
                    0,
                    0,
                    0,
                    m,
                    hc_dim,
                    eps,
                )?;
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    1,
                    self.scratch.d_ple_val.ptr(),
                    0,
                    0,
                    self.scratch.d_ple_val.ptr(),
                    0,
                    0,
                    0,
                    m,
                    e,
                    eps,
                )?;
            }
            let mut pa = Q4QscPleArgs {
                ple_key: self.scratch.d_ple_key.ptr(),
                ple_val: self.scratch.d_ple_val.ptr(),
                res_hc: res_ptr,
                norms_cat: ple_w.norms_cat.ptr(),
                conv_w: ple_w.conv_w.ptr(),
                conv_state: self.d_ple_conv.ptr(),
                gated: self.scratch.d_ple_gated.ptr(),
                normed: self.scratch.d_ple_normed.ptr(),
                frame: frame_ptr,
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                fmt_and_flags: if ple_tp { 0x10000 } else { 0 },
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("q4_qsc_ple_gate_norm", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut pa)?;
                self.kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut pa)?;
            }
        }

        // 2. HC Pre-Mix (Attn / GDN)
        self.launch_hc_mix(m, res_ptr, blk.hc_attn_norm.ptr(), &blk.w_hc_attn_down, &blk.w_hc_attn_up, !kv_only, false)?;

        // 3. Token Mixer (GDN or Sparse QSA)
        let mixer_out_mode = if tp_ep.is_some() { 0 } else { 1 }; // BF16 partial for TP=2 AllReduce, F32 for TP=1!
        match &blk.mixer {
            DevMixer::Gdn { gdn_idx, w_qkvz, w_ba, conv_w, ssm_dt, ssm_a, ssm_norm, w_out } => {
                w_qkvz.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_qkvz.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                w_ba.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_ba.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                let nk = b_cfg.n_group as i32;
                let nv = b_cfg.dt_rank as i32;
                let ds = b_cfg.d_state as i32;
                let fp16_flag = if self.gdn_fp16 { 0x20000 } else { 0 };
                let conv_dim = b_cfg.conv_dim();
                let mut ga = Q4GdnArgs {
                    qkvz: self.scratch.d_qkvz.ptr(),
                    ba: self.scratch.d_ba.ptr(),
                    conv_w: conv_w.ptr(),
                    conv_state: self.d_gdn_conv.ptr(),
                    ssm_dt: ssm_dt.ptr(),
                    ssm_a: ssm_a.ptr(),
                    ssm_norm: ssm_norm.ptr(),
                    qkv_silu: self.scratch.d_qkv_silu.ptr(),
                    gb: self.scratch.d_gb.ptr(),
                    gdn_state: self.d_gdn_state.ptr(),
                    delta_out: self.scratch.d_delta_out.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: self.scratch.d_attn_q8.ptr(),
                    out_ds: self.scratch.d_attn_ds.ptr(),
                    frame: frame_ptr,
                    m: m as i32,
                    gdn_idx: *gdn_idx as i32,
                    n_gdn: b_cfg.n_gdn_layers() as i32,
                    n_k_heads: nk,
                    n_v_heads: nv,
                    d_state: ds | fp16_flag,
                    flags: 0,
                    eps,
                };
                if m == 1 && ds == 128 {
                    unsafe {
                        self.kernels.launch("q4_gdn_prep_m1", &LaunchConfig::new([(2 * nk + nv + 1) as u32, 1, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_state_norm_gate_m1", &LaunchConfig::new([nv as u32, 1, 1], [512, 1, 1], &self.stream), &mut ga)?;
                    }
                } else {
                    let use_chunk_tc = m >= 16 && ds == 128;
                    unsafe {
                        if use_chunk_tc {
                            self.kernels.launch("q4_gdn_conv_silu_par", &LaunchConfig::new([conv_dim.div_ceil(256), (m as u32).div_ceil(16), 1], [256, 1, 1], &self.stream), &mut ga)?;
                            self.kernels.launch("q4_gdn_conv_state_tail", &LaunchConfig::new([conv_dim.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                        } else {
                            self.kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([conv_dim.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                        }
                        self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        let n_wy_chunks = m.div_ceil(32);
                        let wy_bytes = (nv as usize) * n_wy_chunks * 9408 * 2;
                        let use_wy32 = use_chunk_tc
                            && m >= 32
                            && self.scratch.d_exp_partials.len() >= wy_bytes
                            && std::env::var("LUNATIC_GDN_C16").ok().as_deref() != Some("1");
                        if use_wy32 {
                            let saved_out = ga.out_bf16;
                            ga.out_bf16 = self.scratch.d_exp_partials.ptr();
                            self.kernels.launch("q4_gdn_wy32_prep", &LaunchConfig::new([nv as u32, n_wy_chunks as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            if nv >= 32 {
                                self.kernels.launch("q4_gdn_wy32_scan_ns2", &LaunchConfig::new([nv as u32, 2, 1], [256, 1, 1], &self.stream), &mut ga)?;
                            } else {
                                self.kernels.launch("q4_gdn_wy32_scan_ns4", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            }
                            ga.out_bf16 = saved_out;
                        } else if use_chunk_tc {
                            self.kernels.launch("q4_gdn_chunk16_tc", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        } else {
                            self.kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        }
                        self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    }
                }
                w_out.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_attn_bf16.ptr(),
                    self.scratch.d_attn_q8.ptr(),
                    self.scratch.d_attn_ds.ptr(),
                    self.scratch.d_attn_out.ptr(),
                    m,
                    mixer_out_mode,
                    0.0,
                    0,
                )?;
            }
            DevMixer::Qsa { qsa_idx, w_q, w_k, w_v, qk_norms, w_idx_q, w_idx_k, idx_norms, w_out } => {
                w_k.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_k_in.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                w_v.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_v_in.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                w_idx_k.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_idx_k.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                if !kv_only {
                    w_q.launch_prequant(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_bf16.ptr(),
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q_gate.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                    )?;
                    w_idx_q.launch_prequant(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_bf16.ptr(),
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_idx_q.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                    )?;
                }

                let nh = b_cfg.head_count as i32;
                let nkv = b_cfg.head_count_kv as i32;
                let hd = b_cfg.head_dim as i32;
                let idx_h = self.full_cfg.idx_n_head as i32;
                let idx_hd = self.full_cfg.idx_head_dim as i32;
                let top_blk = (self.full_cfg.idx_top_k / self.full_cfg.idx_kpool) as i32;
                let sk_flags = (QSA_SPLIT_K as i32)
                    | if self.kv_q8 { 0x10000 } else { 0 }
                    | if kv_only { 0x20000 } else { 0 };

                let mut qa_prep = Q4QsaArgs {
                    q_gate: self.scratch.d_q_gate.ptr(),
                    k_in: self.scratch.d_k_in.ptr(),
                    v_in: self.scratch.d_v_in.ptr(),
                    qk_norms: qk_norms.ptr(),
                    q_out: self.scratch.d_q_buf.ptr(),
                    gate_out: self.scratch.d_gate_buf.ptr(),
                    kv_cache: kv_cache_ptr,
                    idx_q: self.scratch.d_idx_q.ptr(),
                    idx_k_in: self.scratch.d_idx_k.ptr(),
                    idx_norms: idx_norms.ptr(),
                    idx_raw: self.d_idx_raw.ptr(),
                    idx_pool: self.d_idx_pool.ptr(),
                    idx_scores: self.scratch.d_idx_scores.ptr(),
                    idx_sel: self.scratch.d_idx_sel.ptr(),
                    part_o: self.scratch.d_part_o.ptr(),
                    part_ml: self.scratch.d_part_ml.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: self.scratch.d_attn_q8.ptr(),
                    out_ds: self.scratch.d_attn_ds.ptr(),
                    frame: frame_ptr,
                    m: m as i32,
                    layer: kv_layer_idx as i32,
                    ctx: self.ctx_cap as i32,
                    n_head: nh,
                    n_kv: nkv,
                    hd,
                    n_rot: self.full_cfg.rope_dims as i32,
                    idx_n_head: idx_h,
                    idx_hd,
                    top_blk,
                    split_k_and_flags: sk_flags,
                    eps,
                    rope_base: self.full_cfg.rope_base,
                    kq_scale: (hd as f32).sqrt().recip(),
                };
                // Note: `q4_qsa_idx_*` indexes `d_idx_raw` / `d_idx_pool` by global `*qsa_idx`,
                // whereas `d_kv_cache` vs `d_mtp_kv_cache` uses `kv_layer_idx` (`*qsa_idx` for trunk, `0` for MTP)!
                let mut qa_idx = qa_prep;
                qa_idx.layer = *qsa_idx as i32;

                unsafe {
                    self.kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_prep)?;
                    self.kernels.launch("q4_qsa_idx_prep", &LaunchConfig::new([(idx_h + 1) as u32, 1, 1], [128, 1, 1], &self.stream), &mut qa_idx)?;
                }
                if kv_only {
                    return Ok(());
                }
                let max_pool = (self.ctx_cap / 4) as u32;
                if max_pool as i32 > top_blk {
                    unsafe {
                        self.kernels.launch("q4_qsa_idx_score", &LaunchConfig::new([max_pool.div_ceil(8), 1, 1], [256, 1, 1], &self.stream), &mut qa_idx)?;
                        self.kernels.launch("q4_qsa_idx_topk", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_idx)?;
                    }
                }
                let gqa_rep = nh / nkv;
                let dense_tc = m > 4 && (self.tok_hist.len() + m) <= (top_blk as usize) * 4;
                unsafe {
                    if dense_tc {
                        self.kernels.launch("q4_qsa_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(32), nh as u32, 1], [128, 1, 1], &self.stream), &mut qa_prep)?;
                    } else if gqa_rep <= 8 {
                        self.kernels.launch("q4_qsa_decode_gqa_part", &LaunchConfig::new([nkv as u32, QSA_SPLIT_K as u32, m as u32], [256, 1, 1], &self.stream), &mut qa_prep)?;
                        self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_prep)?;
                    } else {
                        self.kernels.launch("q4_qsa_attn_splitk_part", &LaunchConfig::new([nh as u32, QSA_SPLIT_K as u32, m as u32], [256, 1, 1], &self.stream), &mut qa_prep)?;
                        self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_prep)?;
                    }
                }
                w_out.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_attn_bf16.ptr(),
                    self.scratch.d_attn_q8.ptr(),
                    self.scratch.d_attn_ds.ptr(),
                    self.scratch.d_attn_out.ptr(),
                    m,
                    mixer_out_mode,
                    0.0,
                    0,
                )?;
            }
        }

        // AllReduce #1 (Mixer output at TP=2)
        if let Some(ep) = tp_ep {
            ep.launch_allreduce_bf16(
                &self.kernels,
                &self.stream,
                (2 + 2 * il) as i32,
                self.scratch.d_attn_out.ptr(),
                0,
                0,
                self.scratch.d_attn_out.ptr(),
                0,
                0,
                0,
                m,
                e,
                eps,
            )?;
        }

        // 4. Fused HC Combine (Attn -> res_hc) + FFN HC Norm + Pre-Mix
        let mut cn = Q4HcArgs {
            res_hc: res_ptr,
            sub_in: self.scratch.d_attn_out.ptr(),
            norm_w: blk.hc_ffn_norm.ptr(),
            inject_w: self.scratch.d_inject_w.ptr(),
            out_f32: self.scratch.d_xn_f32.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: m as i32,
            n_embd: e as i32,
            hc: hc as i32,
            flags: i32::from(tp_ep.is_some()),
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_hc_combine_norm_q8", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut cn)?;
        }
        self.launch_hc_mix(m, res_ptr, blk.hc_ffn_norm.ptr(), &blk.w_hc_ffn_down, &blk.w_hc_ffn_up, true, true)?;

        // 5. MoE Router + Experts overlapped with Shared Expert (`stream_aux` parallel DAG inside CUDA Graph!)
        let use_aux = !env_flag("QWEN4_NO_AUX_STREAM");
        let sh_stream = if use_aux {
            self.ev_fork.record(&self.stream)?;
            self.ev_fork.wait_on(&self.stream_aux)?;
            &self.stream_aux
        } else {
            &self.stream
        };
        blk.w_router.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_router.ptr(),
            m,
            1,
            0.0,
            0,
        )?;
        blk.w_sh_gate.launch_prequant(
            &self.kernels,
            sh_stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_sh_gate.ptr(),
            m,
            1,
            0.0,
            0,
        )?;
        blk.w_sh_up.launch_prequant(
            &self.kernels,
            sh_stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_sh_up.ptr(),
            m,
            1,
            0.0,
            0,
        )?;

        let sh_inter = b_cfg.n_ff_shexp as usize;
        let mut ma = Q4MoeArgs {
            router_logits: self.scratch.d_router.ptr(),
            out_ids: self.scratch.d_exp_ids.ptr(),
            out_weights: self.scratch.d_exp_wts.ptr(),
            expert_offsets: self.scratch.d_eoff.ptr(),
            dst2src: self.scratch.d_dst2src.ptr(),
            sh_gate: self.scratch.d_sh_gate.ptr(),
            sh_up: self.scratch.d_sh_up.ptr(),
            sh_bf16: self.scratch.d_sh_bf16.ptr(),
            sh_q8: self.scratch.d_sh_q8.ptr(),
            sh_ds: self.scratch.d_sh_ds.ptr(),
            exp_partials: self.scratch.d_exp_partials.ptr(),
            sh_down: self.scratch.d_sh_down.ptr(),
            cur_f32: self.scratch.d_cur_f32.ptr(),
            shexp_gate_w: blk.shexp_gate_w.ptr(),
            inject_w: self.scratch.d_inject_w.ptr(),
            res_hc_or_bf16: if tp_ep.is_some() { self.scratch.d_moe_bf16_part.ptr() } else { res_ptr },
            m: m as i32,
            n_embd: e as i32,
            n_experts: self.full_cfg.n_expert as i32,
            top_k: self.full_cfg.n_expert_used as i32,
            sh_inter: sh_inter as i32,
            hc: hc as i32,
            write_bf16_partial: i32::from(tp_ep.is_some()),
            route_scale: self.full_cfg.expert_weights_scale,
        };
        unsafe {
            self.kernels.launch("q4_swiglu_q8", &LaunchConfig::new([(sh_inter as u32).div_ceil(256), m as u32, 1], [256, 1, 1], sh_stream), &mut ma)?;
        }
        blk.w_sh_down.launch_prequant(
            &self.kernels,
            sh_stream,
            self.scratch.d_sh_bf16.ptr(),
            self.scratch.d_sh_q8.ptr(),
            self.scratch.d_sh_ds.ptr(),
            self.scratch.d_sh_down.ptr(),
            m,
            1,
            0.0,
            0,
        )?;
        if use_aux {
            self.ev_join.record(&self.stream_aux)?;
        }
        unsafe {
            if m > 8 {
                self.kernels.launch("q4_router_top8_stage1", &LaunchConfig::new([(m as u32).div_ceil(8), 1, 1], [256, 1, 1], &self.stream), &mut ma)?;
                self.kernels.launch("q4_router_top8_stage2", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ma)?;
            } else {
                self.kernels.launch("q4_router_top8_softmax", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ma)?;
            }
        }

        blk.experts.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_dst2src.ptr(),
            self.scratch.d_eoff.ptr(),
            self.scratch.d_exp_wts.ptr(),
            self.scratch.d_mid_q8.ptr(),
            self.scratch.d_mid_ds.ptr(),
            self.scratch.d_exp_partials.ptr(),
            m,
            self.full_cfg.n_expert_used as usize,
            if m == 1 { 1 | 0x100 } else { 1 }, // Standard SwiGLU + M=1 O(1) direct expert_offsets lookup!
            0.0,
            0.0,
        )?;
        if use_aux {
            self.ev_join.wait_on(&self.stream)?;
        }

        unsafe {
            let comb_tpb: u32 = if e >= 2048 { 512 } else { 256 };
            self.kernels.launch("q4_moe_shexp_combine", &LaunchConfig::new([1, m as u32, 1], [comb_tpb, 1, 1], &self.stream), &mut ma)?;
        }

        // AllReduce #2 (MoE + ShExp combined output at TP=2) + HC Combine
        if let Some(ep) = tp_ep {
            ep.launch_allreduce_bf16(
                &self.kernels,
                &self.stream,
                (2 + 2 * il + 1) as i32,
                self.scratch.d_moe_bf16_part.ptr(),
                0,
                0,
                self.scratch.d_moe_bf16_part.ptr(),
                0,
                0,
                0,
                m,
                e,
                eps,
            )?;
            let mut hcb = Q4HcArgs {
                res_hc: res_ptr,
                sub_in: self.scratch.d_moe_bf16_part.ptr(),
                inject_w: self.scratch.d_inject_w.ptr(),
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                flags: 1, // BF16 sub_in
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("q4_hc_combine", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut hcb)?;
            }
        }
        Ok(())
    }

    fn launch_trunk_body(&self, m: usize, compute_head_tail_rows: usize) -> Result<()> {
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        let e = self.full_cfg.n_embd as i32;
        let hc = self.full_cfg.hc_mult as i32;

        let mut emb = Q4HcArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            res_hc: self.scratch.d_res_hc.ptr(),
            m: m as i32,
            n_embd: e,
            hc,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
        }

        for (il, blk) in self.weights.blocks.iter().enumerate() {
            let kv_layer = match &blk.mixer {
                DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                _ => 0,
            };
            self.launch_block(
                il,
                blk,
                m,
                self.scratch.d_res_hc.ptr(),
                self.scratch.d_frame.ptr(),
                &self.local_cfg,
                self.d_kv_cache.ptr(),
                kv_layer,
                false,
                true,
            )?;
        }

        if compute_head_tail_rows > 0 {
            let tail = compute_head_tail_rows.min(m);
            let skip = m - tail;
            let res_tail_ptr = self.scratch.d_res_hc.ptr() + (skip * self.full_cfg.hc_dim() as usize * 4) as u64;
            self.launch_output_head(tail, res_tail_ptr)?;
        }
        Ok(())
    }

    fn launch_output_head(&self, tail_rows: usize, res_ptr: u64) -> Result<()> {
        self.launch_hc_mix(
            tail_rows,
            res_ptr,
            self.weights.out_hc_norm.ptr(),
            &self.weights.w_out_hc_down,
            &self.weights.w_out_hc_up,
            false,
            false,
        )?;
        if self.weights.w_output.is_q6kp() && tail_rows <= 4 {
            if let Some(ep) = &self.tp_ep {
                self.weights.w_output.launch_q6kp_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_q6kp_xabs.ptr(),
                    self.scratch.d_logits.ptr(),
                    self.scratch.d_q6kp_meta.ptr(),
                    self.scratch.d_am_vals.ptr(),
                    self.scratch.d_am_idxs.ptr(),
                    tail_rows,
                    0,
                )?;
                return ep.launch_vocab_argmax_ex(
                    &self.kernels,
                    &self.stream,
                    (2 + 2 * self.full_cfg.n_layer() as usize) as i32,
                    self.scratch.d_am_vals.ptr(),
                    self.scratch.d_am_idxs.ptr(),
                    self.scratch.d_argmax.ptr(),
                    tail_rows,
                    1,
                    self.weights.vocab_offset,
                    self.full_cfg.vocab_size as usize,
                    0.0,
                    2,
                );
            } else {
                return self.weights.w_output.launch_q6kp_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_q6kp_xabs.ptr(),
                    self.scratch.d_logits.ptr(),
                    self.scratch.d_q6kp_meta.ptr(),
                    0,
                    self.scratch.d_argmax.ptr(),
                    tail_rows,
                    0,
                );
            }
        }
        self.weights.w_output.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_logits.ptr(),
            tail_rows,
            1,
            0.0,
            0,
        )?;
        if let Some(ep) = &self.tp_ep {
            let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: self.scratch.d_logits.ptr(),
                part_vals: self.scratch.d_am_vals.ptr(),
                part_idxs: self.scratch.d_am_idxs.ptr(),
                out_toks: self.scratch.d_argmax.ptr(),
                m: tail_rows as i32,
                vocab: self.weights.local_vocab as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, tail_rows as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
            }
            ep.launch_vocab_argmax_ex(
                &self.kernels,
                &self.stream,
                (2 + 2 * self.full_cfg.n_layer() as usize) as i32,
                self.scratch.d_am_vals.ptr(),
                self.scratch.d_am_idxs.ptr(),
                self.scratch.d_argmax.ptr(),
                tail_rows,
                num_parts as usize,
                self.weights.vocab_offset,
                self.full_cfg.vocab_size as usize,
                0.0,
                2,
            )
        } else {
            let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: self.scratch.d_logits.ptr(),
                part_vals: self.scratch.d_am_vals.ptr(),
                part_idxs: self.scratch.d_am_idxs.ptr(),
                out_toks: self.scratch.d_argmax.ptr(),
                m: tail_rows as i32,
                vocab: self.weights.local_vocab as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, tail_rows as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
                self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, tail_rows as u32, 1], [64, 1, 1], &self.stream), &mut aa)
            }
        }
    }

    fn launch_mtp_body(&self, kv_only: bool) -> Result<()> {
        let mtp = self.weights.mtp.as_ref().context("MTP not loaded")?;
        let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV missing")?;
        let e = self.full_cfg.n_embd as i32;
        let hc = self.full_cfg.hc_mult as i32;

        let mut emb = Q4HcArgs {
            tokens: self.scratch.d_mtp_tok.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            out_f32: self.scratch.d_mtp_tok_emb.ptr(),
            m: 1,
            n_embd: e,
            hc,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
        }

        let mut mp = Q4HcArgs {
            res_hc: self.scratch.d_mtp_h_in.ptr(),
            sub_in: self.scratch.d_mtp_tok_emb.ptr(),
            norm_w: mtp.enorm_hnorm.ptr(),
            out_bf16: self.scratch.d_mtp_eh_bf16.ptr(),
            out_q8: self.scratch.d_mtp_eh_q8.ptr(),
            out_ds: self.scratch.d_mtp_eh_ds.ptr(),
            m: 1,
            n_embd: e,
            hc,
            eps: self.full_cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_mtp_prep_q8", &LaunchConfig::new([hc as u32, 1, 1], [256, 1, 1], &self.stream), &mut mp)?;
        }

        // `eh_proj` batched over `hc = 4` streams -> `d_mtp_hc_out [4, n_embd]`
        mtp.w_eh_proj.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_mtp_eh_bf16.ptr(),
            self.scratch.d_mtp_eh_q8.ptr(),
            self.scratch.d_mtp_eh_ds.ptr(),
            self.scratch.d_mtp_hc_out.ptr(),
            hc as usize,
            1,
            0.0,
            0,
        )?;

        self.launch_block(
            self.full_cfg.n_layer() as usize,
            &mtp.block,
            1,
            self.scratch.d_mtp_hc_out.ptr(),
            self.scratch.d_mtp_frame.ptr(),
            &self.full_cfg,
            mtp_kv.ptr(),
            0,
            kv_only,
            false, // MTP is replicated -> zero PCIe syncs!
        )?;

        if !kv_only {
            self.launch_hc_mix(
                1,
                self.scratch.d_mtp_hc_out.ptr(),
                mtp.hc_head_norm.ptr(),
                &mtp.w_hc_head_down,
                &mtp.w_hc_head_up,
                false,
                false,
            )?;
            mtp.w_mtp_output.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_cur_bf16.ptr(),
                self.scratch.d_cur_q8.ptr(),
                self.scratch.d_cur_ds.ptr(),
                self.scratch.d_logits.ptr(),
                1,
                1,
                0.0,
                0,
            )?;
            let mv = mtp.w_mtp_output.rows;
            let num_parts = 64.min(mv.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: self.scratch.d_logits.ptr(),
                part_vals: self.scratch.d_am_vals.ptr(),
                part_idxs: self.scratch.d_am_idxs.ptr(),
                out_toks: self.scratch.d_mtp_argmax.ptr(),
                m: 1,
                vocab: mv as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, 1, 1], [256, 1, 1], &self.stream), &mut aa)?;
                self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, 1, 1], [64, 1, 1], &self.stream), &mut aa)?;
            }
        }
        Ok(())
    }

    // ======================= Host Input Staging =======================

    fn stage_trunk_inputs(&mut self, tokens: &[u32], pos0: usize, ring_commit: bool) -> Result<()> {
        let m = tokens.len();
        let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&toks_i32), &self.stream)?;
        let frame = [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, u32::from(ring_commit)];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        if let Some(ref ple) = self.ple {
            let base_len = pos0.min(self.tok_hist.len());
            let mut tmp_hist: Vec<u32> = self.tok_hist[base_len.saturating_sub(2)..base_len].to_vec();
            let full_heads = self.full_cfg.ple_n_heads as usize;
            let mut all_rows = Vec::with_capacity(m * full_heads);
            for &tok in tokens {
                all_rows.extend_from_slice(&self.full_cfg.ple_row_indices(tok, &tmp_hist));
                tmp_hist.push(tok);
            }
            match ple {
                CudaPleStore::VramSharded { head_start, local_heads, .. } => {
                    let mut loc_rows = Vec::with_capacity(m * *local_heads);
                    for mi in 0..m {
                        let base = mi * full_heads + *head_start;
                        for h_i in 0..*local_heads {
                            loc_rows.push(all_rows[base + h_i] as i32);
                        }
                    }
                    self.scratch.d_ple_rows.write_async(0, bytemuck::cast_slice(&loc_rows), &self.stream)?;
                }
                CudaPleStore::HostPread { table } => {
                    let t_io = std::time::Instant::now();
                    let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                    let mut ple_bf = vec![0u16; m * pe_dim];
                    table.lock().unwrap().gather_into_bf16(&all_rows, &mut ple_bf)?;
                    self.ple_io_secs += t_io.elapsed().as_secs_f64();
                    self.scratch.d_ple_emb_bf16.write_async(0, bytemuck::cast_slice(&ple_bf), &self.stream)?;
                }
            }
        }
        Ok(())
    }

    fn start_ple_prefetch(&self, tok: u32, pos: usize) {
        if let Some(CudaPleStore::HostPread { table }) = &self.ple {
            let base_len = pos.min(self.tok_hist.len());
            let rows = self.full_cfg.ple_row_indices(tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
            table.lock().unwrap().start_prefetch(&rows);
        }
    }

    // ======================= Public Execution Methods =======================

    /// Single-token trunk step at `pos`, returning greedy argmax token ID.
    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(&[tok], pos, false)?;

        let use_graph = !env_flag("QWEN4_NO_GRAPH");
        if use_graph {
            if let Some(exec) = self.graph_m1.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.m1_warmed {
                self.launch_trunk_body(1, 1)?;
                self.m1_warmed = true;
            } else {
                self.graph_m1 = try_capture_graph(&self.stream, || self.launch_trunk_body(1, 1))?;
            }
        } else {
            self.launch_trunk_body(1, 1)?;
        }

        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax.read(0, &mut id_bytes)?;
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        self.record_kv_written(pos, &[tok], false);
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    /// Read back this rank's local logits (`[0..local_vocab]`) from the last executed head step.
    pub fn read_local_logits(&self) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        if self.weights.w_output.is_q6kp() {
            self.weights.w_output.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_cur_bf16.ptr(),
                self.scratch.d_cur_q8.ptr(),
                self.scratch.d_cur_ds.ptr(),
                self.scratch.d_logits.ptr(),
                1,
                1,
                0.0,
                0,
            )?;
            self.stream.synchronize()?;
        }
        let mut out = vec![0.0f32; self.weights.local_vocab];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Single-token step returning `(global_argmax, local_logits[0..local_vocab])`.
    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let arg = self.step_m1(tok, pos)?;
        let logits = self.read_local_logits()?;
        Ok((arg, logits))
    }

    /// Batched `M`-token trunk verify (`tokens.len() == self.batch_m`) using circular ring snapshots.
    /// Caller MUST call `commit_state(n_kept)` afterward!
    pub fn step_batch(&mut self, tokens: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = self.batch_m;
        ensure!(tokens.len() == m, "step_batch expected {m} tokens, got {}", tokens.len());
        ensure!(pos0 + m <= self.ctx_cap, "pos0+m {} exceeds ctx {}", pos0 + m, self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(tokens, pos0, true)?;

        let use_graph = !env_flag("QWEN4_NO_GRAPH");
        if use_graph {
            if let Some(exec) = self.graph_batch.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.batch_warmed {
                self.launch_trunk_body(m, m)?;
                self.batch_warmed = true;
            } else {
                self.graph_batch = try_capture_graph(&self.stream, || self.launch_trunk_body(m, m))?;
            }
        } else {
            self.launch_trunk_body(m, m)?;
        }

        self.stream.synchronize()?;
        let mut ids_i32 = vec![0i32; m];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut ids_i32))?;
        Ok(ids_i32.into_iter().map(|x| x as u32).collect())
    }

    pub fn commit_state(&mut self, n_kept: usize) -> Result<()> {
        ensure!(n_kept > 0 && n_kept <= self.batch_m, "invalid commit n_kept={n_kept}");
        self.live_slot = (self.live_slot + n_kept) % self.n_state_slots;
        Ok(())
    }

    fn copy_res_slot_to_mtp_h(&self, slot: usize) -> Result<()> {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        copy_dtod_async(
            self.scratch.d_mtp_h_in.ptr(),
            self.scratch.d_res_hc.ptr() + (slot * hc_bytes) as u64,
            hc_bytes,
            &self.stream,
        )
    }

    fn copy_mtp_out_to_mtp_h(&self) -> Result<()> {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        copy_dtod_async(self.scratch.d_mtp_h_in.ptr(), self.scratch.d_mtp_hc_out.ptr(), hc_bytes, &self.stream)
    }

    fn run_mtp_step(&mut self, tok: u32, pos: usize, kv_only: bool) -> Result<u32> {
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        self.scratch.d_mtp_tok.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        let frame = [pos as u32, 0u32, 1u32, 0u32];
        self.scratch.d_mtp_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        let use_graph = !env_flag("QWEN4_NO_GRAPH");
        if kv_only {
            if use_graph {
                if let Some(exec) = self.graph_mtp_kv.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.mtp_kv_warmed {
                    self.launch_mtp_body(true)?;
                    self.mtp_kv_warmed = true;
                } else {
                    self.graph_mtp_kv = try_capture_graph(&self.stream, || self.launch_mtp_body(true))?;
                }
            } else {
                self.launch_mtp_body(true)?;
            }
            Ok(0)
        } else {
            if use_graph {
                if let Some(exec) = self.graph_mtp_draft.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.mtp_draft_warmed {
                    self.launch_mtp_body(false)?;
                    self.mtp_draft_warmed = true;
                } else {
                    self.graph_mtp_draft = try_capture_graph(&self.stream, || self.launch_mtp_body(false))?;
                }
            } else {
                self.launch_mtp_body(false)?;
            }
            self.stream.synchronize()?;
            let mut id_bytes = [0u8; 4];
            self.scratch.d_mtp_argmax.read(0, &mut id_bytes)?;
            Ok(i32::from_le_bytes(id_bytes) as u32)
        }
    }

    /// Chunked prefill of `prompt` tokens (up to `self.chunk` tokens/pass), returning greedy next token.
    pub fn prefill(&mut self, prompt: &[u32], with_mtp: bool) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.ctx_cap, "prompt len {} at pos {pos} exceeds ctx {}", prompt.len(), self.ctx_cap);
        self.ctx.bind()?;
        if with_mtp && self.has_mtp && pos == 0 {
            self.scratch.d_mtp_h_in.zero_async(&self.stream)?;
        }

        let mut off = 0usize;
        let mut last_pred = 0u32;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(self.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            self.stage_trunk_inputs(slice, pos, false)?;
            self.launch_trunk_body(take, usize::from(is_last))?;
            if with_mtp && self.has_mtp {
                // Keep MTP KV synchronized across prompt tokens
                for (mi, &tok) in slice.iter().enumerate() {
                    if mi > 0 {
                        self.copy_res_slot_to_mtp_h(mi - 1)?;
                    }
                    self.run_mtp_step(tok, pos + mi, true)?;
                }
                self.copy_res_slot_to_mtp_h(take - 1)?;
                self.record_kv_written(pos, slice, true);
            } else {
                self.record_kv_written(pos, slice, false);
            }
            self.tok_hist.extend_from_slice(slice);
            pos += take;
            off += take;
            if is_last {
                self.stream.synchronize()?;
                let mut id_bytes = [0u8; 4];
                self.scratch.d_argmax.read(0, &mut id_bytes)?;
                last_pred = i32::from_le_bytes(id_bytes) as u32;
            }
        }
        if with_mtp && self.has_mtp {
            self.mtp_kv_len = pos;
        }
        Ok(last_pred)
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset(prefix, false)?;
        let suffix = &prefix[hit..];
        if !suffix.is_empty() {
            let _ = self.prefill(suffix, false)?;
            let _ = self.save_prefix_ckpt(false);
        }
        Ok(hit)
    }

    pub fn eval_local_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        let hit = self.restore_prefix_or_reset(ids, false)?;
        let suffix = &ids[hit..];
        if !suffix.is_empty() {
            let _ = self.prefill(suffix, false)?;
        }
        let logits = self.read_local_logits()?;
        Ok((logits, hit))
    }

    /// Plain autoregressive streaming decode (greedy or sampled on `TP=1`; greedy on `TP=2` or coordinated externally).
    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut stats = CudaSpecStats::default();
        let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| seed).unwrap_or(1);

        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt, false)?;
        if !greedy {
            let logits = self.read_local_logits()?;
            next_tok = sample_host_logits(&logits, sample.unwrap().0, &mut rng);
        }
        let _ = self.save_prefix_ckpt(false);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.tok_hist.len();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            let arg = self.step_m1(next_tok, pos)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = if greedy {
                arg
            } else {
                let logits = self.read_local_logits()?;
                sample_host_logits(&logits, sample.unwrap().0, &mut rng)
            };
            pos += 1;
        }
        let _ = self.save_prefix_ckpt(false);
        Ok(stats)
    }

    /// Lossless greedy MTP speculative decoding (`k_draft = 1..=batch_m-1`, bit-exact with `generate_stream`!).
    pub fn generate_stream_mtp(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let k_draft = n_draft.min(self.batch_m.saturating_sub(1));
        if !self.has_mtp || k_draft == 0 {
            return self.generate_stream(prompt, max_new, None, sink);
        }

        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt, true)?;
        let _ = self.save_prefix_ckpt(true);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let m = self.batch_m;
        let mut stopped = false;

        while emitted < max_new && pos + m <= self.ctx_cap {
            // 1. Draft `k_draft` tokens locally on `blk.40` (0 PCIe syncs at TP=2!)
            let td = std::time::Instant::now();
            let mut drafts = Vec::with_capacity(k_draft);
            let mut d_in = next_tok;
            for d in 0..k_draft {
                self.start_ple_prefetch(d_in, pos + d);
                let dt = self.run_mtp_step(d_in, pos + d, false)?;
                drafts.push(dt);
                d_in = dt;
                if d + 1 < k_draft {
                    self.copy_mtp_out_to_mtp_h()?;
                }
            }
            stats.draft_secs += td.elapsed().as_secs_f64();
            stats.drafted += k_draft;

            // 2. Verify `[next_tok, drafts...]` in ONE batched `M`-token trunk pass
            let mut batch_toks = Vec::with_capacity(m);
            batch_toks.push(next_tok);
            batch_toks.extend_from_slice(&drafts);
            while batch_toks.len() < m {
                batch_toks.push(0);
            }
            let tv = std::time::Instant::now();
            let preds = self.step_batch(&batch_toks, pos)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;

            // 3. Exact greedy verification
            let mut n_acc = 0usize;
            while n_acc < k_draft && preds[n_acc] == drafts[n_acc] {
                n_acc += 1;
            }
            stats.accepted += n_acc;
            let n_kept = n_acc + 1;

            // 4. Zero-copy circular commit of GDN / conv / PLE state
            self.commit_state(n_kept)?;
            for j in 0..n_kept {
                let p = pos + j;
                if self.tok_hist.len() <= p {
                    self.tok_hist.resize(p + 1, 0);
                }
                self.tok_hist[p] = batch_toks[j];
            }
            self.record_kv_written(pos, &batch_toks[..n_kept], false);

            // 5. Refresh MTP KV for accepted tokens + stage target `h` for next round
            self.record_kv_written(pos, &[batch_toks[0]], true);
            for j in 1..n_kept {
                self.copy_res_slot_to_mtp_h(j - 1)?;
                self.run_mtp_step(batch_toks[j], pos + j, true)?;
                self.record_kv_written(pos + j, &[batch_toks[j]], true);
            }
            self.copy_res_slot_to_mtp_h(n_kept - 1)?;
            pos += n_kept;
            self.mtp_kv_len = pos;

            // 6. Emit accepted draft tokens + bonus token
            for &dt in &drafts[..n_acc] {
                if emitted >= max_new || !sink(dt) {
                    stopped = true;
                    break;
                }
                emitted += 1;
            }
            if stopped || emitted >= max_new {
                break;
            }
            let bonus = preds[n_acc];
            if !sink(bonus) {
                stopped = true;
                break;
            }
            emitted += 1;
            next_tok = bonus;
        }

        // Fallback M=1 tail if within `m` tokens of `ctx_cap`
        while !stopped && emitted < max_new && pos < self.ctx_cap {
            let tv = std::time::Instant::now();
            let pred = self.step_m1(next_tok, pos)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            if !sink(pred) {
                break;
            }
            emitted += 1;
            next_tok = pred;
        }
        let _ = self.save_prefix_ckpt(true);
        Ok(stats)
    }
}
