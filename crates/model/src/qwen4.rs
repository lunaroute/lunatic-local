//! Qwen4 (`qwen4exp`, e.g. Qwen4-35B-A3B) configuration, lazy SSD PLE n-gram table,
//! and pure-Rust CPU reference oracles for verifying Vulkan kernels.

use anyhow::{anyhow, bail, Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub n_embd: u32,
    pub block_count: u32,      // trunk + nextn (41)
    pub nextn_layers: u32,     // 1
    pub n_ff_exp: u32,         // 512
    pub n_ff_shexp: u32,       // 512
    pub n_expert: u32,         // 256
    pub n_expert_used: u32,    // 8
    pub expert_weights_scale: f32,
    pub head_count: u32,       // 16
    pub head_count_kv: u32,    // 2
    pub head_dim: u32,         // 256
    pub rms_eps: f32,          // 1e-6
    pub rope_dims: u32,        // 64
    pub rope_base: f32,        // 1e7
    pub d_inner: u32,          // 4096
    pub d_state: u32,          // 128
    pub conv_kernel: u32,      // 4
    pub n_group: u32,          // 16 (n_k_heads)
    pub dt_rank: u32,          // 32 (n_v_heads)
    pub hc_mult: u32,          // 4
    pub hc_low_rank: u32,      // 256
    pub idx_n_head: u32,       // 4
    pub idx_head_dim: u32,     // 128
    pub idx_top_k: u32,        // 2048
    pub idx_kpool: u32,        // 4
    pub is_recr: Vec<bool>,    // len = block_count
    pub compress_ratios: Vec<u32>,
    // PLE n-gram embedding (single layer, e.g. layer 1)
    pub ple_layer: Option<u32>,
    pub ple_ngram_size: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_n_heads: u32,
    pub ple_head_dim: u32,
    pub ple_conv_kernel: u32,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub vocab_size: u32,
    pub ctx_len: u32,
}

impl Qwen4Config {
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
        if block_count < nextn_layers {
            bail!("block_count {block_count} < nextn_layers {nextn_layers}");
        }
        let n_layer = block_count - nextn_layers;

        let n_embd = req("embedding_length")?;
        let head_dim = req("attention.key_length")?;
        let value_len = req("attention.value_length")?;
        if head_dim != value_len {
            bail!("key_length {head_dim} != value_length {value_len}");
        }
        let d_inner = req("ssm.inner_size")?;
        let d_state = req("ssm.state_size")?;
        let dt_rank = req("ssm.time_step_rank")?;
        if d_inner != dt_rank * d_state {
            bail!("ssm.inner_size {d_inner} != dt_rank {dt_rank} * d_state {d_state}");
        }

        let is_recr = if let Some(arr) = m.get_bool_array("qwen4exp.attention.recurrent_layers") {
            if arr.len() < block_count as usize {
                let mut v = arr;
                v.resize(block_count as usize, false);
                v
            } else {
                arr[..block_count as usize].to_vec()
            }
        } else {
            let interval = m.get_u32("qwen4exp.full_attention_interval").unwrap_or(4).max(1);
            (0..block_count)
                .map(|i| i < n_layer && (i + 1) % interval != 0)
                .collect()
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
            ple_image_token_id,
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
            let img_tok = m.get_u32("qwen4exp.ple.image_token_id").filter(|&v| v != 0).unwrap_or(eos);
            let mults = m
                .get_u64_array("qwen4exp.ple.layer_multipliers")
                .context("missing qwen4exp.ple.layer_multipliers")?;
            let offs: Vec<u32> = m
                .get_u64_array("qwen4exp.ple.head_offsets")
                .context("missing qwen4exp.ple.head_offsets")?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            let vocabs: Vec<u32> = m
                .get_u64_array("qwen4exp.ple.head_vocab_sizes")
                .context("missing qwen4exp.ple.head_vocab_sizes")?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            (ngram, hpn, n_heads, hdim, ck, eos, img_tok, mults, offs, vocabs)
        } else {
            (0, 0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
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
            ple_image_token_id,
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
        self.ple_conv_kernel.saturating_sub(1) * self.ple_ngram_size
    }

    /// Compute the `ple_n_heads` row indices in `per_layer_token_embd.weight` for a token
    /// given the preceding token history (most-recent last, NOT including `cur_tok`).
    /// Matches `llm_graph_input_qwen4exp_ple::set_input` in llama.cpp bit-for-bit.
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
                out[h_i] = (mixed % self.ple_head_vocab_sizes[h_i] as u64) as u32
                    + self.ple_head_offsets[h_i];
            }
        }
        out
    }
}

/// Rank standalone `engram` / `ngram` / `ple` GGUF files so compact, high-throughput
/// Unified-Memory-friendly quants (`IQ4_NL`, `Q5_1`, `Q8_0`) win over 41 GiB `BF16`
/// when multiple standalone PLE files sit in the same `engram/` or `ngram/` directory.
fn standalone_ple_quant_rank(lower_name: &str) -> u8 {
    if lower_name.contains("iq4_nl") || lower_name.contains("iq4_xs") {
        0
    } else if lower_name.contains("q5_1") || lower_name.contains("q5_0") || lower_name.contains("q4_k") || lower_name.contains("q4_0") || lower_name.contains("q4_1") {
        1
    } else if lower_name.contains("q6_k") || lower_name.contains("q8_0") {
        2
    } else if lower_name.contains("iq3_") || lower_name.contains("iq2_") || lower_name.contains("q3_k") || lower_name.contains("q2_k") {
        3
    } else if lower_name.contains("f16") || lower_name.contains("bf16") {
        4
    } else {
        5
    }
}

/// Resolve the sibling or standalone GGUF path holding `per_layer_token_embd.weight`
/// across:
///   1. Explicit `LUNATIC_PLE_PATH` override (`--ple <path>`),
///   2. 2-shard (`-00002-of-00002.gguf`) and N-shard (`-0000k-of-0000N.gguf`) splits,
///   3. Standalone `Swift-Qwen4` / `Qwen4` Engram / n-gram tables (`*.gguf` or `*.gguf_file`)
///      in `./`, `./engram/`, `./ngram/`, `../engram/`, or `../ngram/`.
pub fn default_ple_path(shard1: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("LUNATIC_PLE_PATH") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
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

    let dir = shard1.parent()?;
    let mut search_dirs = vec![
        dir.to_path_buf(),
        dir.join("engram"),
        dir.join("ngram"),
    ];
    if let Some(parent) = dir.parent() {
        search_dirs.push(parent.join("engram"));
        search_dirs.push(parent.join("ngram"));
    }
    let stem_lower = shard1
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_swift = stem_lower.contains("swift");

    let mut cands: Vec<(u8, u8, String, PathBuf)> = Vec::new();
    for d in search_dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p == shard1 || !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else { continue };
            let nl = fname.to_ascii_lowercase();
            let valid_ext = nl.ends_with(".gguf") || nl.ends_with(".gguf_file");
            let looks_like_ple = nl.contains("engram") || nl.contains("ngram") || nl.contains("ple");
            if !valid_ext || !looks_like_ple {
                continue;
            }
            if cands.iter().any(|(_, _, _, existing)| existing == &p) {
                continue;
            }
            if let Ok((_, tensors, _)) = Gguf::open_header_only(&p) {
                if tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
                    let family_penalty = if is_swift && nl.contains("swift") { 0 } else { 1 };
                    let q_rank = standalone_ple_quant_rank(&nl);
                    cands.push((family_penalty, q_rank, nl, p));
                }
            }
        }
    }
    cands.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    cands.into_iter().next().map(|(_, _, _, p)| p)
}

struct MmapPool {
    txs: Vec<std::sync::mpsc::Sender<Vec<(u64, usize)>>>,
    done: std::sync::Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
}

impl MmapPool {
    fn new(
        mmap: std::sync::Arc<memmap2::Mmap>,
        data_offset: u64,
        row_bytes: usize,
        row_elems: usize,
        canon: Canonical,
        scale: f32,
        n_workers: usize,
    ) -> Self {
        use std::sync::{Arc, Condvar, Mutex};
        let done = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut txs = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<(u64, usize)>>();
            txs.push(tx);
            let mm_c = Arc::clone(&mmap);
            let done_c = Arc::clone(&done);
            std::thread::spawn(move || {
                let mmap_bytes: &[u8] = &mm_c;
                while let Ok(items) = rx.recv() {
                    for (r, addr) in items {
                        let dst = unsafe { std::slice::from_raw_parts_mut(addr as *mut f32, row_elems) };
                        PleTable::dequant_mmap_row(mmap_bytes, data_offset, row_bytes, canon, scale, r, dst);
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
        Self { txs, done }
    }

    fn run(&self, misses: &[(usize, u64, usize)], buf: &mut [f32], row_elems: usize) {
        if misses.is_empty() {
            return;
        }
        let nw = misses.len().min(self.txs.len());
        let chunk = misses.len().div_ceil(nw);
        let base_addr = buf.as_mut_ptr() as usize;
        let stride_bytes = row_elems * std::mem::size_of::<f32>();
        let mut jobs = Vec::with_capacity(nw);
        let mut start = 0usize;
        while start < misses.len() {
            let cnt = chunk.min(misses.len() - start);
            let mut batch = Vec::with_capacity(cnt);
            for k in start..start + cnt {
                batch.push((misses[k].1, base_addr + k * stride_bytes));
            }
            jobs.push(batch);
            start += cnt;
        }
        let (lock, cv) = &*self.done;
        *lock.lock().unwrap() = jobs.len();
        for (i, j) in jobs.into_iter().enumerate() {
            let _ = self.txs[i].send(j);
        }
        let mut rem = lock.lock().unwrap();
        while *rem > 0 {
            rem = cv.wait(rem).unwrap();
        }
    }
}

/// Persistent worker pool with one dedicated channel per worker so all 32 NVMe `pread`s
/// issue simultaneously with zero lock contention (0.25 ms vs 3.5 ms serialized!).
/// Under `F_NOCACHE` on macOS, aligns reads outward to 4 KiB blocks into a 16 KiB page-aligned
/// worker buffer so APFS uses its direct NVMe fast path instead of unaligned kernel staging.
struct PreadPool {
    txs: Vec<std::sync::mpsc::Sender<Vec<(u64, usize)>>>,
    done: std::sync::Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
    // Background prefetch job (optional, overlaps NVMe I/O with GPU MTP draft steps!)
    bg_rows: Vec<(u64, usize)>,
    bg_buf: Vec<u8>,
    bg_in_flight: bool,
}

impl PreadPool {
    fn new(file: std::sync::Arc<File>, data_offset: u64, row_bytes: usize, n_workers: usize) -> Self {
        use std::sync::{Arc, Condvar, Mutex};
        let done = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut txs = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<(u64, usize)>>();
            txs.push(tx);
            let f_c = Arc::clone(&file);
            let done_c = Arc::clone(&done);
            std::thread::spawn(move || {
                #[repr(align(16384))]
                struct Aligned16K([u8; 16384]);
                let mut aligned = Box::new(Aligned16K([0u8; 16384]));
                while let Ok(items) = rx.recv() {
                    for (r, addr) in items {
                        let slice = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, row_bytes) };
                        let off = data_offset + r * row_bytes as u64;
                        if cfg!(target_os = "macos") && row_bytes <= 8192 {
                            let off_lo = off & !4095u64;
                            let in_blk = (off - off_lo) as usize;
                            let read_len = (in_blk + row_bytes).next_multiple_of(4096);
                            if read_len <= aligned.0.len()
                                && f_c.read_at(&mut aligned.0[..read_len], off_lo).is_ok_and(|n| n >= in_blk + row_bytes)
                            {
                                slice.copy_from_slice(&aligned.0[in_blk..in_blk + row_bytes]);
                                continue;
                            }
                        }
                        let _ = f_c.read_exact_at(slice, off);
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

/// RAII guard that keeps the NVMe controller in PS0 (0.5 ms vs 4.0 ms APST PS3 wakeup)
/// ONLY when using the `pread` fallback on Linux (zero-cost no-op in `mmap` mode!).
pub struct PleActiveGuard {
    active: Option<std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
}

impl Drop for PleActiveGuard {
    fn drop(&mut self) {
        if let Some(ref act) = self.active {
            let (lock, _) = &**act;
            *lock.lock().unwrap() = false;
        }
    }
}

/// Fast `per_layer_token_embd.weight` store:
/// - Default (`mmap: Some(_)`): Zero-copy `memmap2::Mmap` (`MADV_RANDOM`) + direct-mapped
///   pre-dequantized `f32` hot-row cache + multi-core parallel prefill dequantization
///   (0 syscalls, 0 mutexes, 0 background threads at rest, ~20x faster prefill PLE staging!).
/// - Fallback (`LUNATIC_PLE_PREAD=1` or if `mmap` fails): 16-worker parallel `pread` pool +
///   bounded raw-row cache.
pub(crate) fn host_physical_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut mem: u64 = 0;
        let mut sz = std::mem::size_of::<u64>();
        if libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut mem).cast::<libc::c_void>(),
            &raw mut sz,
            std::ptr::null_mut(),
            0,
        ) == 0
            && mem > 0
        {
            return mem;
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    unsafe {
        let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
        let psize = libc::sysconf(libc::_SC_PAGESIZE);
        if pages > 0 && psize > 0 {
            return (pages as u64).saturating_mul(psize as u64);
        }
    }
    0
}

/// Effective RAM ceiling for `PleTable` mode and cache sizing (respects Linux `MemAvailable`
/// and cgroup v2 `memory.max` headroom so bounded scopes on 64–128 GiB UMA hosts do not launch
/// background 11.5 GiB `MADV_WILLNEED` prewarming or oversized `f32` caches).
pub(crate) fn effective_host_ram_bytes() -> u64 {
    let phys = host_physical_ram_bytes();
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    if let Some(avail) = crate::moe_stream::linux::available_bytes() {
        return if phys > 0 { phys.min(avail) } else { avail };
    }
    phys
}

#[inline]
fn ple_ram_decisions(host_ram: u64, file_len: u64, gpu_trunk_bytes: u64) -> (bool, bool, bool) {
    let est_gpu = if gpu_trunk_bytes > 0 {
        gpu_trunk_bytes.saturating_add(2u64 << 30)
    } else {
        12u64 << 30
    };
    let ram_after_gpu = host_ram.saturating_sub(est_gpu);
    let tight_ram = host_ram > 0
        && file_len >= (4u64 << 30)
        && ram_after_gpu < file_len.saturating_add(10u64 << 30);
    let prewarm_est_gpu = if gpu_trunk_bytes > 0 {
        gpu_trunk_bytes.saturating_add(2u64 << 30)
    } else {
        0
    };
    let prewarm_after_gpu = host_ram.saturating_sub(prewarm_est_gpu);
    let can_prewarm = file_len >= (64 << 20)
        && host_ram >= file_len.saturating_mul(4)
        && prewarm_after_gpu >= file_len.saturating_mul(2).saturating_add(12u64 << 30);
    let large_cache = file_len >= (64 << 20) && host_ram >= (96u64 << 30);
    (tight_ram, can_prewarm, large_cache)
}

/// Where the Qwen4 PLE table lives on a host-PLE backend (Vulkan / Metal). Device-resident PLE
/// (`--ple-gpu`) exists only in the CUDA engine (`crates/cuda/src/qwen4.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostPleMode {
    Auto,
    Mmap,
    Pread,
}

/// Parse `LUNATIC_PLE_MODE` / `LUNATIC_PLE_PREAD` (`--ple-gpu` / `--ple-cpu`).
fn host_ple_mode(mode_env: Option<&str>, pread_env: Option<&str>) -> Result<HostPleMode> {
    if matches!(mode_env, Some("gpu" | "vram" | "1")) {
        bail!(
            "--ple-gpu places the Qwen4 PLE table in GPU VRAM and is CUDA-only; this backend keeps it in host memory (drop --ple-gpu, or pass --ple-cpu for host pread)"
        );
    }
    if matches!(mode_env, Some("mmap")) {
        return Ok(HostPleMode::Mmap);
    }
    if matches!(pread_env, Some("1" | "true")) || matches!(mode_env, Some("pread" | "cpu" | "0")) {
        return Ok(HostPleMode::Pread);
    }
    Ok(HostPleMode::Auto)
}

pub struct PleTable {
    file: std::sync::Arc<File>,
    mmap: Option<std::sync::Arc<memmap2::Mmap>>,
    mmap_pool: Option<MmapPool>,
    prewarm_stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    data_offset: u64,
    row_bytes: usize,
    row_elems: usize,
    n_rows: u64,
    canon: Canonical,
    scale: f32,
    /// Direct-mapped cache: `cache_mask + 1` slots holding either pre-dequantized `f32` rows
    /// (`f32_vals` in `mmap` mode) or raw quantized row bytes (`vals` in `pread` mode).
    cache_mask: usize,
    tags: Vec<u64>,
    f32_vals: Vec<f32>,
    vals: Vec<u8>,
    pool: Option<PreadPool>,
    keepalive: Option<std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    sync_tmp: Vec<u8>,
    miss_f32_tmp: Vec<f32>,
    dedup_first: std::collections::HashMap<u32, usize>,
    pub hits: u64,
    pub misses: u64,
}

impl PleTable {
    pub fn num_rows(&self) -> u64 {
        self.n_rows
    }

    pub fn canon_name(&self) -> &'static str {
        self.canon.name()
    }

    pub fn is_mmap(&self) -> bool {
        self.mmap.is_some()
    }

    pub fn open(path: &Path, cache_mib: usize) -> Result<Self> {
        Self::open_for_trunk(path, cache_mib, 0)
    }

    pub fn open_for_trunk(path: &Path, cache_mib: usize, gpu_trunk_bytes: u64) -> Result<Self> {
        let mode = host_ple_mode(
            std::env::var("LUNATIC_PLE_MODE").ok().as_deref(),
            std::env::var("LUNATIC_PLE_PREAD").ok().as_deref(),
        )?;
        let explicit_mmap = mode == HostPleMode::Mmap;
        let explicit_pread = mode == HostPleMode::Pread;
        // Dynamic RAM-headroom PLE mode across all Apple Silicon / UMA tiers (16 GiB Base .. 512+ GiB Ultra):
        // - Tight headroom (`ram_after_gpu < ple_len + 10 GiB`, e.g. 16..36 GiB Base/Pro/Max, or 48 GiB Max with Q5_K_M/Q6_K):
        //   uncached 32-reader `pread` (`F_NOCACHE`) + 168 MiB (2.1M-row) 2-way cache (`0 B` OS file-cache pressure, zero swap).
        // - Medium headroom (`ple_len + 10 GiB <= ram_after_gpu < 2*ple_len + 12 GiB`, e.g. 48 GiB Max with 21 GiB Q4_K_M):
        //   zero-copy demand-paged `mmap` (`MADV_RANDOM`, no background 11 GiB prewarm spike) + `f32` cache.
        // - Abundant headroom (`ram_after_gpu >= 2*ple_len + 12 GiB`, e.g. 64..512+ GiB Max & Ultra):
        //   zero-copy `mmap` + 4-thread background `MADV_WILLNEED` full prewarmer + 2 GiB `f32` cache.
        let host_ram = effective_host_ram_bytes();
        let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let (tight_ram, _, _) = ple_ram_decisions(host_ram, file_len, gpu_trunk_bytes);
        let auto_low_ram_pread = !explicit_mmap && tight_ram;
        let eff_cache_mib = if auto_low_ram_pread {
            cache_mib.min(168).max(160)
        } else {
            cache_mib
        };
        Self::open_with_mode_and_trunk(
            path,
            eff_cache_mib,
            explicit_pread || auto_low_ram_pread,
            gpu_trunk_bytes,
        )
    }

    pub fn open_with_mode(path: &Path, cache_mib: usize, force_pread: bool) -> Result<Self> {
        Self::open_with_mode_and_trunk(path, cache_mib, force_pread, 0)
    }

    fn open_with_mode_and_trunk(
        path: &Path,
        cache_mib: usize,
        force_pread: bool,
        gpu_trunk_bytes: u64,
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
        let n_rows = *t.dims.get(1).context("missing PLE row count")?;
        let row_bytes = ty.nbytes(&[row_elems as u64]) as usize;

        let file = std::sync::Arc::new(File::open(path)?);
        // Disable OS sequential readahead on random PLE row lookups, and warn once if the PLE table
        // sits on an exFAT/FAT volume (~13K vs ~290K random IOPS).
        {
            use std::os::unix::io::AsRawFd;
            #[cfg(target_os = "linux")]
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
                let mut sfs: libc::statfs = std::mem::zeroed();
                if libc::fstatfs(file.as_raw_fd(), &mut sfs) == 0 {
                    let ft = sfs.f_type as u64;
                    if ft == 0x2011_BAB0 || ft == 0x4d44 {
                        eprintln!(
                            "warning: Qwen4 PLE table {} is on an exFAT/FAT filesystem, which serializes random reads (~13K vs ~290K IOPS); move to ext4/XFS NVMe for full speed",
                            path.display()
                        );
                    }
                }
            }
            #[cfg(target_os = "macos")]
            unsafe {
                libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
                let host_ram = host_physical_ram_bytes();
                let est_gpu = if gpu_trunk_bytes > 0 {
                    gpu_trunk_bytes.saturating_add(2u64 << 30)
                } else {
                    12u64 << 30
                };
                let ple_est = n_rows.saturating_mul(row_bytes as u64);
                if force_pread && host_ram > 0 && host_ram.saturating_sub(est_gpu) < ple_est.saturating_add(10u64 << 30) {
                    libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
                }
                let mut sfs: libc::statfs = std::mem::zeroed();
                if libc::fstatfs(file.as_raw_fd(), &mut sfs) == 0 {
                    let fstype = std::ffi::CStr::from_ptr(sfs.f_fstypename.as_ptr()).to_string_lossy();
                    if fstype.eq_ignore_ascii_case("exfat") || fstype.eq_ignore_ascii_case("msdos") {
                        eprintln!(
                            "warning: Qwen4 PLE table {} is on an {} volume, which serializes random reads (~13K vs ~290K IOPS); move to APFS NVMe for full speed",
                            path.display(),
                            fstype
                        );
                    }
                }
            }
        }
        let mut scale = 1.0f32;
        if let Some(st) = tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let mut sb = [0u8; 4];
            file.read_exact_at(&mut sb, data_start + st.offset)?;
            scale = f32::from_le_bytes(sb);
        }

        let data_offset = data_start + t.offset;
        let ple_total_bytes = n_rows.saturating_mul(row_bytes as u64);

        let mmap_opt = if !force_pread && usize::BITS >= 64 {
            unsafe { memmap2::MmapOptions::new().map(&*file) }.ok().filter(|m| {
                (data_offset + ple_total_bytes) <= m.len() as u64
            })
        } else {
            None
        };

        if let Some(mmap) = mmap_opt {
            let mmap = std::sync::Arc::new(mmap);
            let host_ram = effective_host_ram_bytes();
            let (_, want_prewarm, large_cache) = ple_ram_decisions(host_ram, ple_total_bytes, gpu_trunk_bytes);
            let can_prewarm = want_prewarm
                && !matches!(
                    std::env::var("LUNATIC_PLE_PREWARM").ok().as_deref(),
                    Some("0" | "false")
                );
            #[cfg(unix)]
            unsafe {
                let ps = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize;
                let aligned_off = (data_offset as usize) & !(ps - 1);
                let map_len = (mmap.len()).saturating_sub(aligned_off);
                if map_len > 0 && !can_prewarm {
                    let _ = libc::madvise(
                        mmap.as_ptr().add(aligned_off) as *mut libc::c_void,
                        map_len,
                        libc::MADV_RANDOM,
                    );
                }
            }
            let prewarm_stop = if can_prewarm {
                let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let n_workers = 4usize;
                let start_off = (data_offset as usize).min(mmap.len());
                let total_span = mmap.len().saturating_sub(start_off);
                let span_per_w = total_span.div_ceil(n_workers);
                for wi in 0..n_workers {
                    let w_lo = start_off + wi * span_per_w;
                    let w_hi = (w_lo + span_per_w).min(mmap.len());
                    if w_lo >= w_hi {
                        continue;
                    }
                    let mm_c = std::sync::Arc::clone(&mmap);
                    let st_c = std::sync::Arc::clone(&stop);
                    let _ = std::thread::Builder::new()
                        .name(format!("lunatic-ple-warm-{wi}"))
                        .spawn(move || {
                            #[cfg(unix)]
                            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize };
                            #[cfg(not(unix))]
                            let ps = 4096usize;
                            let bytes: &[u8] = &mm_c;
                            let mut acc = 0u8;
                            let win = 32usize << 20;
                            let mut cur = w_lo & !(ps - 1);
                            while cur < w_hi && !st_c.load(std::sync::atomic::Ordering::Relaxed) {
                                let end = (cur + win).min(w_hi);
                                #[cfg(unix)]
                                unsafe {
                                    let _ = libc::madvise(
                                        bytes.as_ptr().add(cur) as *mut libc::c_void,
                                        end - cur,
                                        libc::MADV_WILLNEED,
                                    );
                                }
                                let mut p = cur;
                                while p < end {
                                    acc ^= unsafe { std::ptr::read_volatile(bytes.as_ptr().add(p)) };
                                    p += ps;
                                }
                                cur = end;
                            }
                            std::hint::black_box(acc);
                        });
                }
                Some(stop)
            } else {
                None
            };
            // Cap hot-row f32 cache at 4 MiB for tiny synthetic test tables (< 64 MiB PLE)
            // so unit tests allocate almost zero RAM, while real 20.5M-row tables get `cache_mib`
            // (auto-boosted to >= 2 GiB on >= 96 GiB unified-memory hosts like 128 GiB M5 Max!).
            let eff_mib = if ple_total_bytes < (64 << 20) {
                cache_mib.clamp(1, 4)
            } else if large_cache {
                cache_mib.max(2048)
            } else {
                cache_mib.max(16)
            };
            let budget = eff_mib * (1024 * 1024);
            let slot_cost = (row_elems * 4 + 8).max(16);
            let raw_slots = (budget / slot_cost).max(1024);
            let n_slots = (raw_slots.next_power_of_two() >> 1).max(1024);
            let mmap_pool = if !can_prewarm && ple_total_bytes >= (64 << 20) {
                let nw = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(8)
                    .clamp(4, 16);
                Some(MmapPool::new(
                    std::sync::Arc::clone(&mmap),
                    data_offset,
                    row_bytes,
                    row_elems,
                    canon,
                    scale,
                    nw,
                ))
            } else {
                None
            };
            return Ok(Self {
                file,
                mmap: Some(mmap),
                mmap_pool,
                prewarm_stop,
                data_offset,
                row_bytes,
                row_elems,
                n_rows,
                canon,
                scale,
                cache_mask: n_slots - 1,
                tags: vec![u64::MAX; n_slots],
                f32_vals: vec![0.0f32; n_slots * row_elems],
                vals: Vec::new(),
                pool: None,
                keepalive: None,
                sync_tmp: Vec::new(),
                miss_f32_tmp: Vec::new(),
                dedup_first: std::collections::HashMap::new(),
                hits: 0,
                misses: 0,
            });
        }

        // Fallback: Power-of-two 2-way set-associative raw-row cache (up to 2,097,152 rows in ~160 MiB) + 32-worker `pread` pool.
        let budget = cache_mib.max(1) * (1024 * 1024);
        let slot_cost = row_bytes + 8;
        let raw_slots = (budget / slot_cost).max(1024);
        let p2 = raw_slots.next_power_of_two();
        let n_slots = (if p2 * slot_cost <= budget.saturating_add(budget / 16) {
            p2
        } else {
            p2 >> 1
        })
        .max(1024);

        let pool = PreadPool::new(std::sync::Arc::clone(&file), data_offset, row_bytes, 32);

        // Lightweight Linux NVMe PS0 keepalive thread (only needed on Linux NVMe APST in pread mode).
        let keepalive = if cfg!(target_os = "linux") {
            let ka = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
            let ka_c = std::sync::Arc::clone(&ka);
            let f_c = std::sync::Arc::clone(&file);
            let total_bytes = ple_total_bytes.max(8192);
            std::thread::spawn(move || {
                use std::os::unix::io::AsRawFd;
                let fd = f_c.as_raw_fd();
                let mut b = [0u8; 1];
                let mut pos = 0u64;
                let (lock, cv) = &*ka_c;
                loop {
                    {
                        let mut active = lock.lock().unwrap();
                        while !*active {
                            active = cv.wait(active).unwrap();
                        }
                    }
                    while *lock.lock().unwrap() {
                        let off = data_offset + (pos % (total_bytes - 4096));
                        let _ = f_c.read_exact_at(&mut b, off);
                        #[cfg(target_os = "linux")]
                        unsafe {
                            libc::posix_fadvise(fd, (off & !4095) as libc::off_t, 4096, libc::POSIX_FADV_DONTNEED);
                        }
                        #[cfg(not(target_os = "linux"))]
                        let _ = fd;
                        pos = pos.wrapping_add(4096 * 97);
                        std::thread::sleep(std::time::Duration::from_millis(6));
                    }
                }
            });
            Some(ka)
        } else {
            None
        };

        Ok(Self {
            file,
            mmap: None,
            mmap_pool: None,
            prewarm_stop: None,
            data_offset,
            row_bytes,
            row_elems,
            n_rows,
            canon,
            scale,
            cache_mask: n_slots - 1,
            tags: vec![u64::MAX; n_slots],
            f32_vals: Vec::new(),
            vals: vec![0u8; n_slots * row_bytes],
            pool: Some(pool),
            keepalive,
            sync_tmp: Vec::new(),
            miss_f32_tmp: Vec::new(),
            dedup_first: std::collections::HashMap::new(),
            hits: 0,
            misses: 0,
        })
    }

    pub fn enter_active(&self) -> PleActiveGuard {
        if let Some(ref ka) = self.keepalive {
            let (lock, cv) = &**ka;
            *lock.lock().unwrap() = true;
            cv.notify_all();
            PleActiveGuard { active: Some(std::sync::Arc::clone(ka)) }
        } else {
            PleActiveGuard { active: None }
        }
    }

    pub fn row_elems(&self) -> usize {
        self.row_elems
    }

    #[inline]
    fn dequant_mmap_row(
        mmap: &[u8],
        data_offset: u64,
        row_bytes: usize,
        canon: Canonical,
        scale: f32,
        r: u64,
        dst: &mut [f32],
    ) {
        let off = (data_offset + r * row_bytes as u64) as usize;
        dequant_row(canon, &mmap[off..off + row_bytes], dst);
        if scale != 1.0 {
            for v in dst.iter_mut() {
                *v *= scale;
            }
        }
    }

    /// Flush any background prefetch into the cache (must be called before reading cache or starting a new prefetch).
    pub fn finish_prefetch(&mut self) {
        let Some(ref mut pool) = self.pool else {
            return;
        };
        if !pool.bg_in_flight {
            return;
        }
        pool.wait();
        let rb = self.row_bytes;
        for (k, &(r, slot)) in pool.bg_rows.iter().enumerate() {
            let off = slot * rb;
            self.vals[off..off + rb].copy_from_slice(&pool.bg_buf[k * rb..(k + 1) * rb]);
            self.tags[slot] = r;
        }
        pool.bg_rows.clear();
        pool.bg_in_flight = false;
    }

    /// Start non-blocking background prefetch for `rows` so NVMe page-in overlaps with GPU work (e.g. DFlash2 / MTP drafting / current prefill chunk).
    pub fn start_prefetch(&mut self, rows: &[u32]) {
        if let Some(ref mmap) = self.mmap {
            #[cfg(unix)]
            unsafe {
                let ps = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize;
                let base_ptr = mmap.as_ptr();
                let mlen = mmap.len();
                let mut prev_page = usize::MAX;
                let step = if rows.len() <= 256 { 1 } else { 4 };
                for &r_u32 in rows.iter().step_by(step) {
                    let r = r_u32 as u64;
                    if r >= self.n_rows {
                        continue;
                    }
                    let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
                    if self.tags[slot] == r {
                        continue;
                    }
                    let page = ((self.data_offset + r * self.row_bytes as u64) as usize) & !(ps - 1);
                    if page != prev_page && page < mlen {
                        let len = ps.min(mlen - page);
                        let _ = libc::madvise(
                            base_ptr.add(page) as *mut libc::c_void,
                            len,
                            libc::MADV_WILLNEED,
                        );
                        prev_page = page;
                    }
                }
            }
            return;
        }

        self.finish_prefetch();
        let Some(ref mut pool) = self.pool else { return };
        pool.bg_rows.clear();
        for &r_u32 in rows {
            let r = r_u32 as u64;
            if r >= self.n_rows { continue; }
            let s0 = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.cache_mask & !1usize);
            let s1 = s0 | 1;
            if self.tags[s0] != r && self.tags[s1] != r && !pool.bg_rows.iter().any(|&(mr, _)| mr == r) {
                let dst_slot = if self.tags[s0] == u64::MAX {
                    s0
                } else if self.tags[s1] == u64::MAX {
                    s1
                } else {
                    s0 | (((r >> 17) as usize) & 1)
                };
                pool.bg_rows.push((r, dst_slot));
            }
        }
        if pool.bg_rows.is_empty() {
            return;
        }
        self.misses += pool.bg_rows.len() as u64;
        let need = pool.bg_rows.len() * self.row_bytes;
        if pool.bg_buf.len() < need {
            pool.bg_buf.resize(need, 0);
        }
        let rows_copy = std::mem::take(&mut pool.bg_rows);
        let mut buf_copy = std::mem::take(&mut pool.bg_buf);
        pool.dispatch(&rows_copy, &mut buf_copy, self.row_bytes);
        pool.bg_rows = rows_copy;
        pool.bg_buf = buf_copy;
        pool.bg_in_flight = true;
    }

    #[inline]
    pub fn has_prefetch_in_flight(&self) -> bool {
        self.pool.as_ref().is_some_and(|p| p.bg_in_flight)
    }

    /// Gather and dequantize `rows` into `out` (`rows.len() * row_elems` f32s).
    pub fn gather_into(&mut self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        debug_assert_eq!(out.len(), rows.len() * self.row_elems);
        if let Some(ref mmap) = self.mmap {
            let mmap_bytes: &[u8] = mmap;
            let re = self.row_elems;
            let rb = self.row_bytes;
            let doff = self.data_offset;
            let canon = self.canon;
            let scale = self.scale;
            let mask = self.cache_mask;
            let n_rows = self.n_rows;

            if rows.len() <= 16 && self.mmap_pool.is_none() {
                for (i, &r_u32) in rows.iter().enumerate() {
                    let r = r_u32 as u64;
                    if r >= n_rows {
                        bail!("PLE row {r} out of range (n_rows={n_rows})");
                    }
                    let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
                    let dst = &mut out[i * re..(i + 1) * re];
                    let c_off = slot * re;
                    if self.tags[slot] == r {
                        self.hits += 1;
                        dst.copy_from_slice(&self.f32_vals[c_off..c_off + re]);
                    } else {
                        self.misses += 1;
                        Self::dequant_mmap_row(mmap_bytes, doff, rb, canon, scale, r, dst);
                        self.f32_vals[c_off..c_off + re].copy_from_slice(dst);
                        self.tags[slot] = r;
                    }
                }
                return Ok(());
            }

            self.dedup_first.clear();
            self.dedup_first.reserve(rows.len() / 2);
            let mut uniq_misses: Vec<(usize, u64, usize)> = Vec::new();
            let mut dup_copies: Vec<(usize, usize)> = Vec::new();
            for (i, &r_u32) in rows.iter().enumerate() {
                let r = r_u32 as u64;
                if r >= n_rows {
                    bail!("PLE row {r} out of range (n_rows={n_rows})");
                }
                if let Some(&first_i) = self.dedup_first.get(&r_u32) {
                    self.hits += 1;
                    dup_copies.push((first_i, i));
                    continue;
                }
                self.dedup_first.insert(r_u32, i);
                let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
                if self.tags[slot] == r {
                    self.hits += 1;
                    let c_off = slot * re;
                    out[i * re..(i + 1) * re].copy_from_slice(&self.f32_vals[c_off..c_off + re]);
                } else {
                    self.misses += 1;
                    uniq_misses.push((i, r, slot));
                }
            }

            if !uniq_misses.is_empty() {
                let n_miss = uniq_misses.len();
                if n_miss >= 2 && self.mmap_pool.is_some() {
                    if self.miss_f32_tmp.len() < n_miss * re {
                        self.miss_f32_tmp.resize(n_miss * re, 0.0);
                    }
                    self.mmap_pool.as_ref().unwrap().run(&uniq_misses, &mut self.miss_f32_tmp[..n_miss * re], re);
                    for (j, &(i, r, slot)) in uniq_misses.iter().enumerate() {
                        let src = &self.miss_f32_tmp[j * re..(j + 1) * re];
                        out[i * re..(i + 1) * re].copy_from_slice(src);
                        let c_off = slot * re;
                        self.f32_vals[c_off..c_off + re].copy_from_slice(src);
                        self.tags[slot] = r;
                    }
                } else if n_miss < 12 {
                    for &(i, r, slot) in &uniq_misses {
                        let dst = &mut out[i * re..(i + 1) * re];
                        Self::dequant_mmap_row(mmap_bytes, doff, rb, canon, scale, r, dst);
                        let c_off = slot * re;
                        self.f32_vals[c_off..c_off + re].copy_from_slice(dst);
                        self.tags[slot] = r;
                    }
                } else {
                    let mut miss_buf = vec![0.0f32; n_miss * re];
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(8)
                        .clamp(1, 16)
                        .min(n_miss.div_ceil(8));
                    let chunk_r = n_miss.div_ceil(n_thr).max(1);
                    std::thread::scope(|scope| {
                        let mut dst_rest = miss_buf.as_mut_slice();
                        let mut m_off = 0usize;
                        while m_off < n_miss {
                            let cnt = chunk_r.min(n_miss - m_off);
                            let miss_sl = &uniq_misses[m_off..m_off + cnt];
                            let (dst_sl, next) = dst_rest.split_at_mut(cnt * re);
                            dst_rest = next;
                            m_off += cnt;
                            scope.spawn(move || {
                                for (j, &(_, r, _)) in miss_sl.iter().enumerate() {
                                    Self::dequant_mmap_row(
                                        mmap_bytes,
                                        doff,
                                        rb,
                                        canon,
                                        scale,
                                        r,
                                        &mut dst_sl[j * re..(j + 1) * re],
                                    );
                                }
                            });
                        }
                    });
                    for (j, &(i, r, slot)) in uniq_misses.iter().enumerate() {
                        let src = &miss_buf[j * re..(j + 1) * re];
                        out[i * re..(i + 1) * re].copy_from_slice(src);
                        let c_off = slot * re;
                        self.f32_vals[c_off..c_off + re].copy_from_slice(src);
                        self.tags[slot] = r;
                    }
                }
            }

            for (first_i, dst_i) in dup_copies {
                out.copy_within(first_i * re..(first_i + 1) * re, dst_i * re);
            }
            return Ok(());
        }

        self.finish_prefetch();
        let mut misses: Vec<(u64, usize)> = Vec::new();
        for &r_u32 in rows {
            let r = r_u32 as u64;
            if r >= self.n_rows {
                bail!("PLE row {r} out of range (n_rows={})", self.n_rows);
            }
            let s0 = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.cache_mask & !1usize);
            let s1 = s0 | 1;
            if self.tags[s0] == r || self.tags[s1] == r {
                self.hits += 1;
            } else {
                self.misses += 1;
                let dst_slot = if self.tags[s0] == u64::MAX {
                    s0
                } else if self.tags[s1] == u64::MAX {
                    s1
                } else {
                    s0 | (((r >> 17) as usize) & 1)
                };
                misses.push((r, dst_slot));
            }
        }
        // O(N log N) sorted dedup (replaces O(N^2) linear scan AND sorts SSD pread offsets sequentially!)
        if misses.len() > 1 {
            misses.sort_unstable_by_key(|&(r, _)| r);
            misses.dedup_by_key(|x| x.0);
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
            } else if let Some(ref pool) = self.pool {
                pool.dispatch(&misses, &mut self.sync_tmp[..need], rb);
                pool.wait();
            }
            for (k, &(r, slot)) in misses.iter().enumerate() {
                let off = slot * rb;
                self.vals[off..off + rb].copy_from_slice(&self.sync_tmp[k * rb..(k + 1) * rb]);
                self.tags[slot] = r;
            }
        }

        let mut scratch = [0u8; 512];
        let re = self.row_elems;
        if rows.len() >= 256 {
            let n_workers = 4usize.min(rows.len().div_ceil(128)).max(1);
            let rows_per = rows.len().div_ceil(n_workers);
            let tags_ref = &self.tags;
            let vals_ref = &self.vals;
            let file_ref = &self.file;
            let data_off = self.data_offset;
            let canon = self.canon;
            let scale = self.scale;
            let mask_even = self.cache_mask & !1usize;
            let mut worker_err: Option<anyhow::Error> = None;
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(n_workers);
                for (r_ch, out_ch) in rows.chunks(rows_per).zip(out.chunks_mut(rows_per * re)) {
                    handles.push(sc.spawn(move || -> Result<()> {
                        let mut loc_scratch = [0u8; 512];
                        let mut loc_dedup: std::collections::HashMap<u32, usize> =
                            std::collections::HashMap::with_capacity(r_ch.len() / 2);
                        for (i, &r_u32) in r_ch.iter().enumerate() {
                            if let Some(&first_i) = loc_dedup.get(&r_u32) {
                                out_ch.copy_within(first_i * re..(first_i + 1) * re, i * re);
                                continue;
                            }
                            loc_dedup.insert(r_u32, i);
                            let r = r_u32 as u64;
                            let s0 = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask_even;
                            let s1 = s0 | 1;
                            let dst = &mut out_ch[i * re..(i + 1) * re];
                            if tags_ref[s0] == r {
                                let off = s0 * rb;
                                dequant_row(canon, &vals_ref[off..off + rb], dst);
                            } else if tags_ref[s1] == r {
                                let off = s1 * rb;
                                dequant_row(canon, &vals_ref[off..off + rb], dst);
                            } else {
                                file_ref.read_exact_at(&mut loc_scratch[..rb], data_off + r * rb as u64)?;
                                dequant_row(canon, &loc_scratch[..rb], dst);
                            }
                            if scale != 1.0 {
                                for v in dst.iter_mut() {
                                    *v *= scale;
                                }
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    if let Err(e) = h.join().expect("ple dequant worker panicked") {
                        if worker_err.is_none() {
                            worker_err = Some(e);
                        }
                    }
                }
            });
            if let Some(e) = worker_err {
                return Err(e);
            }
        } else if rows.len() >= 32 {
            // Per-chunk n-gram row deduplication: dequantize each unique row once and memcpy duplicates in L1!
            self.dedup_first.clear();
            self.dedup_first.reserve(rows.len() / 2);
            for (i, &r_u32) in rows.iter().enumerate() {
                if let Some(&first_i) = self.dedup_first.get(&r_u32) {
                    out.copy_within(first_i * re..(first_i + 1) * re, i * re);
                    continue;
                }
                self.dedup_first.insert(r_u32, i);
                let r = r_u32 as u64;
                let s0 = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.cache_mask & !1usize);
                let s1 = s0 | 1;
                let dst = &mut out[i * re..(i + 1) * re];
                if self.tags[s0] == r {
                    let off = s0 * rb;
                    dequant_row(self.canon, &self.vals[off..off + rb], dst);
                } else if self.tags[s1] == r {
                    let off = s1 * rb;
                    dequant_row(self.canon, &self.vals[off..off + rb], dst);
                } else {
                    self.file.read_exact_at(&mut scratch[..rb], self.data_offset + r * rb as u64)?;
                    dequant_row(self.canon, &scratch[..rb], dst);
                }
                if self.scale != 1.0 {
                    for v in dst.iter_mut() {
                        *v *= self.scale;
                    }
                }
            }
        } else {
            for (i, &r_u32) in rows.iter().enumerate() {
                let r = r_u32 as u64;
                let s0 = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.cache_mask & !1usize);
                let s1 = s0 | 1;
                let dst = &mut out[i * re..(i + 1) * re];
                if self.tags[s0] == r {
                    let off = s0 * rb;
                    dequant_row(self.canon, &self.vals[off..off + rb], dst);
                } else if self.tags[s1] == r {
                    let off = s1 * rb;
                    dequant_row(self.canon, &self.vals[off..off + rb], dst);
                } else {
                    self.file.read_exact_at(&mut scratch[..rb], self.data_offset + r * rb as u64)?;
                    dequant_row(self.canon, &scratch[..rb], dst);
                }
                if self.scale != 1.0 {
                    for v in dst.iter_mut() {
                        *v *= self.scale;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for PleTable {
    fn drop(&mut self) {
        if let Some(ref st) = self.prewarm_stop {
            st.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

// ======================= Pure-Rust CPU Reference Oracles =======================

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Grouped RMSNorm over `hc` streams of width `n_embd` (`x` and `w` are `[hc * n_embd]`).
pub fn grouped_rms_norm_ref(x: &[f32], w: &[f32], hc: usize, n_embd: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; hc * n_embd];
    for s in 0..hc {
        let xs = &x[s * n_embd..(s + 1) * n_embd];
        let ws = &w[s * n_embd..(s + 1) * n_embd];
        let os = &mut out[s * n_embd..(s + 1) * n_embd];
        let ss: f32 = xs.iter().map(|&v| v * v).sum();
        let sc = 1.0 / (ss / n_embd as f32 + eps).sqrt();
        for i in 0..n_embd {
            os[i] = xs[i] * sc * ws[i];
        }
    }
    out
}

/// Reference hyper-connection mix given `xn = grouped_rms_norm(res_hc, w_norm)` and
/// `lo_inject = w_down_inject @ xn`, `gate = w_up @ silu(lo_inject[..lr] / hc)`.
/// Returns `(cur [n_embd], inject_w [hc])` where `inject_w = 2 * sigmoid(inject / hc)`.
pub fn hc_gate_mix_ref(xn: &[f32], gate: &[f32], hc: usize, n_embd: usize) -> Vec<f32> {
    let inv_hc = 1.0 / hc as f32;
    let mut cur = vec![0.0f32; n_embd];
    for s in 0..hc {
        let xs = &xn[s * n_embd..(s + 1) * n_embd];
        let gs = &gate[s * n_embd..(s + 1) * n_embd];
        for i in 0..n_embd {
            cur[i] += xs[i] * sigmoid(gs[i]);
        }
    }
    for v in &mut cur {
        *v *= inv_hc;
    }
    cur
}

pub fn hc_combine_ref(res_hc: &mut [f32], block_out: &[f32], inject_w: &[f32], hc: usize, n_embd: usize) {
    for s in 0..hc {
        let w = inject_w[s];
        let rs = &mut res_hc[s * n_embd..(s + 1) * n_embd];
        for i in 0..n_embd {
            rs[i] += block_out[i] * w;
        }
    }
}

/// Reference PLE update at layer `ple_layer`: given `key = ple_key @ emb` (`[hc_dim]`) and
/// `val = ple_value @ emb` (`[n_embd]`), updates `conv_hist [hist, hc_dim]` and `res_hc [hc_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn ple_apply_ref(
    res_hc: &mut [f32],
    key: &[f32],
    val: &[f32],
    w_norm_key: &[f32],
    w_norm_query: &[f32],
    w_norm_conv: &[f32],
    conv_w: &[f32],      // [hc_dim * kern] (row c has kern weights k=0..kern)
    conv_hist: &mut [f32], // [hc_dim * hist] (oldest first: slot 0 = t-hist, ..., slot hist-1 = t-1)
    hc: usize,
    n_embd: usize,
    kern: usize,
    dil: usize,
    eps: f32,
) {
    let hc_dim = hc * n_embd;
    let hist = (kern - 1) * dil;
    let key_n = grouped_rms_norm_ref(key, w_norm_key, hc, n_embd, eps);
    let qry_n = grouped_rms_norm_ref(res_hc, w_norm_query, hc, n_embd, eps);

    let mut gated = vec![0.0f32; hc_dim];
    let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
    for s in 0..hc {
        let dot: f32 = (0..n_embd)
            .map(|i| key_n[s * n_embd + i] * qry_n[s * n_embd + i])
            .sum::<f32>()
            * inv_sqrt;
        let sgn = if dot > 0.0 { 1.0 } else if dot < 0.0 { -1.0 } else { 0.0 };
        let g = sigmoid(sgn * dot.abs().max(1e-6).sqrt());
        for i in 0..n_embd {
            gated[s * n_embd + i] = val[i] * g;
        }
    }

    let normed = grouped_rms_norm_ref(&gated, w_norm_conv, hc, n_embd, eps);

    let mut conv_out = vec![0.0f32; hc_dim];
    for c in 0..hc_dim {
        let h_slice = &mut conv_hist[c * hist..(c + 1) * hist];
        let w_slice = &conv_w[c * kern..(c + 1) * kern];
        let cur_x = normed[c];
        let mut acc = 0.0f32;
        for k in 0..kern {
            let idx = k * dil;
            let tap = if idx < hist { h_slice[idx] } else { cur_x };
            acc += tap * w_slice[k];
        }
        conv_out[c] = silu(acc);
        // shift history left by 1 and push cur_x
        h_slice.copy_within(1..hist, 0);
        h_slice[hist - 1] = cur_x;
    }

    for c in 0..hc_dim {
        res_hc[c] += gated[c] + conv_out[c];
    }
}

/// Reference Qwen4 router: softmax over `n_expert` (256), top-8 descending (tie -> lower id),
/// normalize selected weights by `max(sum, 6.103515625e-5) * scale`.
pub fn router_top8_softmax_ref(logits: &[f32], k: usize, scale: f32) -> (Vec<u32>, Vec<f32>) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum_e: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum_e;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    idx.truncate(k);
    let ids: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
    let mut ws: Vec<f32> = idx.iter().map(|&i| probs[i]).collect();
    let wsum: f32 = ws.iter().sum::<f32>().max(6.103515625e-5);
    for w in &mut ws {
        *w = (*w / wsum) * scale;
    }
    (ids, ws)
}

/// Partial NeoX RoPE (in-place on `head[0..rope_dims]`, leaving `rope_dims..` unchanged).
pub fn rope_neox_partial_ref(v: &mut [f32], pos: u32, rope_dims: usize, base: f32) {
    let half = rope_dims / 2;
    let p = pos as f32;
    for i in 0..half {
        let freq = base.powf(-2.0 * (i as f32) / (rope_dims as f32));
        let ang = p * freq;
        let (s, c) = ang.sin_cos();
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> Qwen4Config {
        Qwen4Config {
            n_embd: 16,
            block_count: 5,
            nextn_layers: 1,
            n_ff_exp: 8,
            n_ff_shexp: 8,
            n_expert: 16,
            n_expert_used: 4,
            expert_weights_scale: 1.0,
            head_count: 4,
            head_count_kv: 2,
            head_dim: 16,
            rms_eps: 1e-6,
            rope_dims: 8,
            rope_base: 10_000_000.0,
            d_inner: 32,
            d_state: 8,
            conv_kernel: 4,
            n_group: 2,
            dt_rank: 4,
            hc_mult: 4,
            hc_low_rank: 8,
            idx_n_head: 2,
            idx_head_dim: 8,
            idx_top_k: 8,
            idx_kpool: 4,
            is_recr: vec![true, true, true, false, false],
            compress_ratios: vec![0, 0, 0, 4, 4],
            ple_layer: Some(1),
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_n_heads: 4,
            ple_head_dim: 4,
            ple_conv_kernel: 4,
            ple_eos_token_id: 99,
            ple_image_token_id: 99,
            ple_layer_multipliers: vec![17, 31, 53],
            ple_head_offsets: vec![0, 100, 200, 300],
            ple_head_vocab_sizes: vec![97, 101, 103, 107],
            vocab_size: 128,
            ctx_len: 1024,
        }
    }

    #[test]
    fn ple_hash_eos_reset_semantics() {
        let cfg = test_cfg();
        // Position 0: no predecessors -> both prev slots become EOS (99).
        let r0 = cfg.ple_row_indices(10, &[]);
        let r0_eos = cfg.ple_row_indices(10, &[99]);
        let r0_eos2 = cfg.ple_row_indices(10, &[42, 99]);
        assert_eq!(r0, r0_eos);
        assert_eq!(r0, r0_eos2);
        // EOS as current token does NOT cut its own predecessors:
        let r_cur_eos = cfg.ple_row_indices(99, &[7, 8]);
        let r_cur_eos_empty = cfg.ple_row_indices(99, &[]);
        assert_ne!(r_cur_eos, r_cur_eos_empty);
        // Normal trigram differs from bigram-only (EOS at t-2)
        let r_tri = cfg.ple_row_indices(10, &[7, 8]);
        let r_bi = cfg.ple_row_indices(10, &[99, 8]);
        assert_eq!(&r_tri[0..2], &r_bi[0..2]); // bigram heads identical
        assert_ne!(&r_tri[2..4], &r_bi[2..4]); // trigram heads differ
    }

    #[test]
    fn router_top8_softmax_normalized() {
        let logits: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01).collect();
        let (ids, ws) = router_top8_softmax_ref(&logits, 8, 1.0);
        assert_eq!(ids, vec![255, 254, 253, 252, 251, 250, 249, 248]);
        let sum: f32 = ws.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn host_ple_mode_matches_cuda_vocabulary_and_refuses_device_ple() {
        assert_eq!(host_ple_mode(None, None).unwrap(), HostPleMode::Auto);
        assert_eq!(host_ple_mode(Some("mmap"), None).unwrap(), HostPleMode::Mmap);
        for m in ["pread", "cpu", "0"] {
            assert_eq!(host_ple_mode(Some(m), None).unwrap(), HostPleMode::Pread, "{m}");
        }
        assert_eq!(host_ple_mode(None, Some("1")).unwrap(), HostPleMode::Pread);
        for m in ["gpu", "vram", "1"] {
            let err = host_ple_mode(Some(m), None).unwrap_err().to_string();
            assert!(err.contains("CUDA-only") && err.contains("--ple-cpu"), "{m}: {err}");
        }
    }

    #[test]
    fn ple_ram_decisions_respect_cgroup_and_moe_pool_headroom() {
        let ple = 11_520u64 << 20; // 11.25 GiB shard-2 PLE
        // 10 GiB cgroup scope on a 64 GiB Strix host with 2.7 GiB trunk + 512 MiB MoE pool:
        // must choose tight_ram (pread 168 MiB), zero prewarm, no 2 GiB cache.
        assert_eq!(ple_ram_decisions(10 << 30, ple, 3200 << 20), (true, false, false));
        // 33 GiB available RAM on a 64 GiB Strix host with 2.2 GiB trunk + 24 GiB MoE pool:
        // ram_after_gpu = 33 - 28.2 = 4.8 GiB -> tight_ram, no prewarm!
        assert_eq!(ple_ram_decisions(33 << 30, ple, 26_200 << 20), (true, false, false));
        // 50 GiB available RAM with 19 GiB resident model -> ram_after_gpu = 29 GiB:
        // demand-paged mmap (not tight), but no 11.5 GiB background prewarm storm (< 34.5 GiB).
        assert_eq!(ple_ram_decisions(50 << 30, ple, 19 << 30), (false, false, false));
        // 115 GiB available RAM on 128 GiB UMA with 20 GiB resident model -> prewarm + 2 GiB cache.
        assert_eq!(ple_ram_decisions(115 << 30, ple, 20 << 30), (false, true, true));
    }
}
