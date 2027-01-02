//! GPU forward-pass engine for NVIDIA Nemotron 3.5 Decision 8B (`mistral3` bidirectional Ministral-3).
//!
//! Uses quantized `.qsc` sidecar matmuls (`qwen4_mm` with F32 accumulation), YaRN RoPE +
//! Llama-4 per-position query temperature scaling (`nemotron_decision_ops`), and arbitrary
//! multi-segment bidirectional FlashAttention-2 (`nemotron_decision_attn`).

use crate::decider_b256;
use crate::flint::read_weight_scale_scalar;
use crate::moe_stream::HostEmbTable;
use crate::nemotron_decision::{yarn_inv_freqs, DecisionSegment, NemotronDecisionConfig};
use crate::nemotron_decision_state::{
    detect_shared_state_plan, state_cache_fingerprint as compute_state_cache_fingerprint,
    DecisionStateKvCache, SharedStatePlan, StateCacheKey, STATE_CACHE_KERNEL_VERSION,
    STATE_CACHE_LAYOUT_SHARED,
};
use anyhow::{bail, Context, Result};
use gguf::Gguf;
use kernels::inkling::{pipe_gemm_decider_i8_128, pipe_gemm_kq, PcGemm};
use kernels::nemotron_decision::{
    attn_br, attn_long_context, nd_op_push, pipe_nd_attn_paired, pipe_nd_attn_with, pipe_nd_op, PcNdAttn,
    ND_ATTN_PAIRED_BR, ND_OP_GATHER_NORM_F16,
    ND_OP_QUANT_Q8_128, ND_OP_RES_ADD_RMSNORM_F16, ND_OP_RMSNORM_F16, ND_OP_ROPE_QK_F16, ND_OP_SWIGLU_F16,
};
use kernels::qwen4::{canonical_mm_fmt, pipe_q4_mm_acc_grid, q4_op_push, PcQ4Mm};
use kernels::tables_u32;
use kernels::vision::{pipe_vit_op, VIT_OP_QUANT_Q8};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::ops::Range;
use vk::{Buf, Gpu, Item, Pipe, RecordedChain};

fn alloc_bytes(bufs: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4))?;
    bufs.push(b);
    Ok(bufs.len() - 1)
}

fn alloc_f32(bufs: &mut Vec<Buf>, gpu: &Gpu, len: usize) -> Result<usize> {
    alloc_bytes(bufs, gpu, (len.max(1) * 4) as u64)
}

fn alloc_u32(bufs: &mut Vec<Buf>, gpu: &Gpu, len: usize) -> Result<usize> {
    alloc_bytes(bufs, gpu, (len.max(1) * 4) as u64)
}

fn upload_f32(bufs: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let idx = alloc_f32(bufs, gpu, data.len())?;
    if !data.is_empty() {
        gpu.write_buf(&bufs[idx], bytemuck::cast_slice(data))?;
    }
    Ok(idx)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn projection_windows(
    mut streams: Vec<(u64, u64)>,
    page: u64,
    limit: u64,
    file_len: u64,
) -> Vec<Range<u64>> {
    streams.sort_unstable_by_key(|&(off, _)| off);
    let mut windows: Vec<Range<u64>> = Vec::new();
    for (off, len) in streams {
        let start = off / page * page;
        let end = (off + len.next_multiple_of(4)).next_multiple_of(page).min(file_len);
        if let Some(last) = windows.last_mut() {
            let joined_end = last.end.max(end);
            // Include at most one page of padding to avoid one parent per tensor.
            if start <= last.end.saturating_add(page) && joined_end - last.start <= limit {
                last.end = joined_end;
                continue;
            }
        }
        windows.push(start..end);
    }
    windows
}

struct ProjectionSidecar<'a> {
    sc: &'a Sidecar,
    windows: Vec<Range<u64>>,
}

impl<'a> ProjectionSidecar<'a> {
    fn new(gpu: &Gpu, sc: &'a Sidecar, layers: u32) -> Self {
        let windows = if cfg!(target_os = "macos") {
            let streams = sc.tensors().iter().filter(|e| {
                let Some((layer, suffix)) = e.name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
                    return false;
                };
                layer.parse::<u32>().is_ok_and(|n| n < layers)
                    && matches!(suffix, "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
                        | "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight")
            }).flat_map(|e| [(e.codes_off, e.codes_len), (e.params_off, e.params_len)])
                .filter(|&(_, len)| len != 0).collect();
            let page = gpu.min_import_align();
            let limit = gpu.max_mem_alloc_size.min(4_u64 << 30) / page * page;
            projection_windows(streams, page, limit, sc.raw_bytes().len() as u64)
        } else {
            Vec::new()
        };
        Self { sc, windows }
    }

    fn upload(&self, gpu: &Gpu, off: u64, bytes: &[u8]) -> Result<Buf> {
        if let Some(r) = self.windows.iter().find(|r| r.start <= off && off + bytes.len() as u64 <= r.end) {
            kernels::upload_sidecar_stream_window(gpu, self.sc, r.clone(), off, bytes)
        } else {
            kernels::upload_sidecar_stream(gpu, self.sc, off, bytes)
        }
    }
}

#[cfg(test)]
#[test]
fn projection_imports_cover_streams_without_covering_host_tables() {
    let streams = vec![(832, 32), (64, 80), (896, 32), (144, 96), (256, 128), (802, 14)];
    let windows = projection_windows(streams.clone(), 16, 192, 928);
    assert_eq!(windows, [64..240, 256..384, 800..864, 896..928]);
    for (off, len) in streams {
        assert!(windows.iter().any(|w| w.start <= off && w.end >= off + len.next_multiple_of(4)));
    }
}

/// Int8 cooperative-matrix dense-GEMM path (`gemm_kq_xmx` on Xe, `gemm_kq_wmma` on RDNA, with
/// per-32-block Q8 activations; `LUNATIC_DECIDER_INT8=0` opts out). The tile is fixed at 64x64
/// for every batch size and each output's k-loop is independent of `n_tok`, so Q=1 and Q=N keep
/// the exact batch invariance.
fn decider_int8(gpu: &Gpu) -> bool {
    !cfg!(target_os = "macos")
        && (gpu.coop_mat_i8_xmx || gpu.coop_mat_i8_rdna3)
        && std::env::var("LUNATIC_DECIDER_INT8").map(|v| v != "0").unwrap_or(true)
}

fn int8_kq_canon(c: Canonical) -> bool {
    matches!(c, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K | Canonical::Q8 | Canonical::Iq4Xs)
}

/// Initial `NdWorkspace` token capacity. Short Q=1 Decision requests fit here; larger inputs grow
/// to the exact 64-token tile multiple instead of the next power of two.
pub const WORKSPACE_INITIAL_CAP_N: usize = 256;
/// Fixed segment and readout capacities used by [`NdWorkspace`].
pub const WORKSPACE_CAP_SEGS: usize = 32;
pub const WORKSPACE_CAP_B: usize = 32;
/// Growth granularity once a request exceeds the initial capacity. 512 is a multiple of the
/// 64-token GEMM tile; the headroom avoids consecutive workspace rebuilds for nearby Q=1/Q=8
/// sizes while adding <1% over-allocation at long context.
pub const WORKSPACE_GROWTH_QUANTUM: usize = 512;
/// Keep workspace growth within this fraction of the device's reported working set.
const WORKSPACE_HEAP_MARGIN_PCT: u64 = 95;

/// Token capacity for a request: floor at the initial capacity, then round up to the 64-token
/// GEMM tile multiple so partial tails do not force a power-of-two-sized workspace.
pub fn workspace_cap_for_tokens(n_tok: usize) -> usize {
    n_tok.div_ceil(64).saturating_mul(64).max(WORKSPACE_INITIAL_CAP_N)
}

/// Capacity to grow to for a request that exceeds `current_cap`: a 512-token tile multiple with
/// the initial floor, never shrinking below the current capacity.
pub fn workspace_growth_cap(n_tok: usize, current_cap: usize) -> usize {
    n_tok
        .div_ceil(WORKSPACE_GROWTH_QUANTUM)
        .saturating_mul(WORKSPACE_GROWTH_QUANTUM)
        .max(WORKSPACE_INITIAL_CAP_N)
        .max(current_cap)
}

fn ws_alloc_bytes(n: u64) -> u64 {
    n.max(4)
}

fn ws_f32_bytes(len: usize) -> u64 {
    ws_alloc_bytes((len.max(1) as u64).saturating_mul(4))
}

fn ws_u32_bytes(len: usize) -> u64 {
    ws_f32_bytes(len)
}

fn workspace_tile_tokens(cap_n: usize) -> usize {
    // Keep stock bindings for short requests. On long Metal requests the
    // GEMM reduction is unchanged; tile boundaries align with its 64 token rows.
    if cfg!(target_os = "macos") && cap_n > 2048 { 1024 } else { cap_n }
}

fn whole_row_strides(e: usize, q: usize, kv: usize) -> [u64; 7] {
    [e as u64 * 4, e as u64 * 2, q as u64 * 2, kv as u64 * 2, kv as u64 * 2, q as u64 * 2, 4]
}

fn ws_row_bytes(rows: usize, stride: u64) -> u64 {
    ws_alloc_bytes((rows as u64).saturating_mul(stride))
}

/// Extra bytes over [`estimate_workspace_bytes`] for the suffix workspace's combined K/V
/// buffers: k.full/v.full grow to `kv_rows` rows and k/v always keep a separate tile buffer.
fn suffix_kv_extra_bytes(cfg: &NemotronDecisionConfig, cap_n: usize, kv_rows: usize) -> u64 {
    let stride = cfg.kv_dim() as u64 * 2;
    let tile_n = workspace_tile_tokens(cap_n);
    let full = ws_row_bytes(kv_rows, stride);
    let tile = ws_row_bytes(tile_n, stride);
    let base_full = ws_row_bytes(cap_n, stride);
    let base_tile = if tile_n < cap_n { tile } else { 0 };
    full.saturating_add(tile)
        .saturating_sub(base_full.saturating_add(base_tile))
        .saturating_mul(2)
}
/// Whether the Vulkan backend will add its int8 XMX workspace scratch buffers on this device.
pub fn workspace_uses_int8(gpu: &Gpu) -> bool {
    decider_int8(gpu)
}

/// Whether `base_gpu_bytes + workspace_bytes` stays within the conservative 95% working-set
/// limit. `heap_bytes == 0` means the backend did not report a working set, so no limit is applied.
pub fn workspace_fits_in_heap(base_gpu_bytes: u64, workspace_bytes: u64, heap_bytes: u64) -> bool {
    if heap_bytes == 0 {
        return true;
    }
    let limit = heap_bytes.saturating_mul(WORKSPACE_HEAP_MARGIN_PCT) / 100;
    base_gpu_bytes.saturating_add(workspace_bytes) <= limit
}

/// Conservative build-time fit predicate for the state cache: cache bytes + capture workspace +
/// suffix workspace/combined-KV extra must all fit the 95% working-set bound together.
fn state_cache_build_fits(
    base_gpu_bytes: u64,
    cache_bytes: u64,
    capture_ws_bytes: u64,
    suffix_ws_bytes: u64,
    heap_bytes: u64,
) -> bool {
    let total = cache_bytes
        .saturating_add(capture_ws_bytes)
        .saturating_add(suffix_ws_bytes);
    workspace_fits_in_heap(base_gpu_bytes, total, heap_bytes)
}

/// Typed pre-allocation fit-guard rejection. Kept as its own error so the HTTP decision surface
/// can return a client error (400) rather than a generic 500 while keeping the actionable detail.
#[derive(Debug, Clone)]
pub struct WorkspaceFitError {
    pub message: String,
}

impl std::fmt::Display for WorkspaceFitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WorkspaceFitError {}

/// Exact sum of every GPU buffer [`NdWorkspace::build`] allocates for these caps, including the
/// 4-byte allocation floor and the optional int8 XMX scratch buffers. The pre-allocation fit guard
/// uses this bound; `bufs.iter().map(|b| b.size)` must match it at build time.
pub fn estimate_workspace_bytes_for_dims(
    cap_n: usize,
    cap_segs: usize,
    cap_b: usize,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
    n_ff: usize,
    use_i8: bool,
    f16_copies: bool,
) -> u64 {
    let n = |x: usize, y: usize| x.saturating_mul(y);
    let tile_n = workspace_tile_tokens(cap_n);
    let mut total = 0u64;
    for stride in whole_row_strides(n_embd, q_dim, kv_dim) {
        total = total.saturating_add(ws_row_bytes(cap_n, stride));
        if tile_n < cap_n {
            total = total.saturating_add(ws_row_bytes(tile_n, stride));
        }
    }
    total = total.saturating_add(ws_f32_bytes(n(tile_n, n_embd))); // i_sub
    total = total.saturating_add(ws_f32_bytes(n(tile_n, q_dim))); // i_q32
    total = total.saturating_add(ws_f32_bytes(n(tile_n, kv_dim))); // i_k32
    total = total.saturating_add(ws_f32_bytes(n(tile_n, kv_dim))); // i_v32
    total = total.saturating_add(ws_f32_bytes(n(tile_n, n_ff))); // i_ff0
    total = total.saturating_add(ws_f32_bytes(n(tile_n, n_ff))); // i_ff1
    total = total.saturating_add(ws_u32_bytes(n(tile_n, n_ff / 2))); // i_ff16
    total = total.saturating_add(ws_alloc_bytes(
        (cap_segs.saturating_mul(std::mem::size_of::<DecisionSegment>())) as u64,
    )); // i_segs
    total = total.saturating_add(ws_u32_bytes(cap_b)); // i_ro_pos
    total = total.saturating_add(ws_u32_bytes(n(cap_b, n_embd / 2))); // i_ro_f16
    total = total.saturating_add(ws_f32_bytes(n(cap_b, n_embd))); // i_ro_f32
    if use_i8 {
        total = total.saturating_add(ws_alloc_bytes(n(tile_n, n_embd) as u64)); // i_q8_xn
        total = total.saturating_add(ws_f32_bytes(n(tile_n, (n_embd / 32).max(1)))); // i_sa_xn
        total = total.saturating_add(ws_alloc_bytes(n(tile_n, q_dim) as u64)); // i_q8_at
        total = total.saturating_add(ws_f32_bytes(n(tile_n, (q_dim / 32).max(1)))); // i_sa_at
        total = total.saturating_add(ws_alloc_bytes(n(tile_n, n_ff) as u64)); // i_q8_ff
        total = total.saturating_add(ws_f32_bytes(n(tile_n, (n_ff / 32).max(1)))); // i_sa_ff
    } else {
        total = total.saturating_add(4 * 3); // i_q8_xn/i_q8_at/i_q8_ff
        total = total.saturating_add(ws_f32_bytes(1) * 3); // i_sa_*
    }
    if f16_copies && cap_n >= DECISION_F16_MIN_TOKENS as usize {
        total = total.saturating_add((n(n_ff.max(q_dim), n_embd) * 2) as u64); // i_f16
    }
    total
}

/// Exact workspace bound for a parsed Decision config on `gpu` (includes the device's int8 XMX
/// scratch when that path is active). The CLI fit guard also uses the dimension-only helper for
/// HF summaries before a cached GGUF exists.
pub fn estimate_workspace_bytes(
    gpu: &Gpu,
    cfg: &NemotronDecisionConfig,
    cap_n: usize,
    cap_segs: usize,
    cap_b: usize,
) -> u64 {
    estimate_workspace_bytes_for_dims(
        cap_n,
        cap_segs,
        cap_b,
        cfg.n_embd as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.n_ff as usize,
        decider_int8(gpu),
        decision_f16_copies(gpu),
    )
}

struct NdMmPipe {
    pi: usize,
    bm: u32,
    bn: u32,
    swap: bool,
    i8: bool,
    b256: bool,
}

struct NdDenseW {
    ci: usize,
    pi: usize,
    i_ws: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
    b256: bool,
}

impl NdDenseW {
    /// The two pipes a long request uses instead of the quantized pipe: a dequantizing dispatch
    /// of this projection into the shared 16-bit scratch, then the stock pipe over that copy.
    /// Same products and sums as the quantized pipe, bit for bit; `None` for formats or layouts
    /// whose copy does not reproduce it.
    #[allow(clippy::too_many_arguments)]
    fn f16_pipes(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        i_tab: usize,
        i_dummy: usize,
        pipes: &mut Vec<Pipe>,
        bufs: &[Buf],
        i_f16: usize,
        x_buf: &Buf,
        y_buf: &Buf,
    ) -> Result<Option<(usize, usize)>> {
        if self.b256 || !f16_copy_canon(self.canon) {
            return Ok(None);
        }
        let fmt = canonical_mm_fmt(self.canon);
        let aux = if self.canon == Canonical::Nvfp4 { &keep[self.i_ws] } else { &keep[i_tab] };
        pipes.push(kernels::qwen4::pipe_q4_dequant_f16(
            gpu, fmt, &keep[self.ci], &keep[self.pi], aux, &bufs[i_f16], &keep[i_dummy],
        )?);
        let deq = pipes.len() - 1;
        pipes.push(pipe_q4_mm_acc_grid(
            gpu,
            kernels::qwen4::Q4_MM_F16,
            true,
            0,
            64,
            64,
            false,
            false,
            &bufs[i_f16],
            &keep[self.pi],
            x_buf,
            y_buf,
            aux,
            &keep[i_dummy],
        )?);
        Ok(Some((deq, pipes.len() - 1)))
    }

    fn upload(
        gpu: &Gpu,
        g: &Gguf,
        weights: &ProjectionSidecar<'_>,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
        use_b256: bool,
    ) -> Result<Self> {
        if use_b256 {
            if let Some(w) = decider_b256::try_upload(gpu, g, name, keep)? {
                let i_ws = upload_f32(keep, gpu, &[1.0])?;
                return Ok(Self {
                    ci: w.codes,
                    pi: w.scales,
                    i_ws,
                    canon: w.canon,
                    k: w.k,
                    rows: w.rows,
                    b256: true,
                });
            }
        }
        let sc = weights.sc;
        let entry = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
        let ci = keep.len();
        keep.push(weights.upload(gpu, entry.codes_off, sc.codes(entry))?);
        let pi = if entry.params_len > 0 {
            let i = keep.len();
            keep.push(weights.upload(gpu, entry.params_off, sc.params(entry))?);
            i
        } else {
            i_dummy
        };
        sc.advise_dontneed(entry);
        let k = entry.dims[0] as u32;
        let rows = entry.dims.get(1).copied().unwrap_or(1) as u32;
        let scale = read_weight_scale_scalar(g, name)?;
        let i_ws = upload_f32(keep, gpu, &[scale])?;
        Ok(Self { ci, pi, i_ws, canon: entry.canonical, k, rows, b256: false })
    }

    fn pipe(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        i_tab: usize,
        i_dummy: usize,
        pipes: &mut Vec<Pipe>,
        x_buf: &Buf,
        y_buf: &Buf,
        x_q8: Option<(&Buf, &Buf)>,
    ) -> Result<NdMmPipe> {
        if self.b256 {
            let Some((xq8, xsa)) = x_q8 else {
                bail!("b256 GEMM requires quantized activations");
            };
            let p = pipe_gemm_decider_i8_128(
                gpu,
                &keep[self.ci],
                &keep[self.pi],
                xq8,
                xsa,
                y_buf,
            )?;
            pipes.push(p);
            return Ok(NdMmPipe {
                pi: pipes.len() - 1,
                bm: 64,
                bn: 128,
                swap: false,
                i8: true,
                b256: true,
            });
        }
        let swap = !cfg!(target_os = "macos")
            && (gpu.coop_mat_i8_xmx || gpu.coop_mat_i8_rdna3)
            && std::env::var("LUNATIC_DECIDER_SWAP").map(|v| v != "0").unwrap_or(true);
        if decider_int8(gpu) && int8_kq_canon(self.canon) && self.k % 256 == 0 {
            if let Some((xq8, xsa)) = x_q8 {
                let p = pipe_gemm_kq(gpu, self.canon, &keep[self.ci], &keep[self.pi], xq8, xsa, y_buf)?;
                pipes.push(p);
                // RDNA `gemm_kq_wmma` is faster row-major (its non-swap path keeps the GRP=2 L2
                // swizzle); Intel XMX `gemm_kq_xmx` wants token-tile-major beyond one tile.
                let swap_i8 = swap && gpu.coop_mat_i8_xmx;
                return Ok(NdMmPipe { pi: pipes.len() - 1, bm: 64, bn: 64, swap: swap_i8, i8: true, b256: false });
            }
        }
        let fmt = canonical_mm_fmt(self.canon);
        let aux = if self.canon == Canonical::Nvfp4 {
            &keep[self.i_ws]
        } else {
            &keep[i_tab]
        };
        let dummy = &keep[i_dummy];
        // Lock a single consistent (64x64) tile across all batch sizes so Q=1 and Q=N
        // share identical FP16 accumulation trees (0.000000 JevBench BAT invariance). Xe / RDNA
        // may dispatch the grid token-tile-major (`SWAP_GRID`), which only reorders workgroups
        // and keeps each output's accumulation tree unchanged.
        let (bm, bn) = (64u32, 64u32);
        let p = pipe_q4_mm_acc_grid(
            gpu, fmt, true, 0, bm, bn, false, swap, &keep[self.ci], &keep[self.pi], x_buf, y_buf,
            aux, dummy,
        )?;
        pipes.push(p);
        Ok(NdMmPipe { pi: pipes.len() - 1, bm, bn, swap, i8: false, b256: false })
    }
}

struct NdLayerW {
    i_attn_norm: usize,
    i_ffn_norm: usize,
    w_q: NdDenseW,
    w_k: NdDenseW,
    w_v: NdDenseW,
    w_o: NdDenseW,
    w_gate: NdDenseW,
    w_up: NdDenseW,
    w_down: NdDenseW,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NdKvMode {
    /// Normal graph that can optionally capture state K/V into an engine-owned cache.
    Capture,
    /// Suffix-only graph whose attention reads combined state+suffix K/V in k.full/v.full.
    Suffix,
}

/// Fewest tokens a request needs before its dense projections read 16-bit weight copies. The
/// dequantizing dispatch before a projection costs the same at any length while the multiply time
/// the copy saves grows with the request.
pub const DECISION_F16_MIN_TOKENS: u32 = 1024;

/// Whether the dense projections of the decision model default to 16-bit weight copies: on the
/// measured Apple M1 (with at least 8 GiB of Metal heap), M2 Ultra and M5 Ultra. Other Metal
/// devices, and an Apple M1 with a smaller or unknown heap, keep them opt-in.
fn decision_f16_copies_default(device_name: &str, heap_bytes: u64) -> bool {
    match device_name {
        "Apple M1" => heap_bytes >= 8 * (1u64 << 30),
        "Apple M2 Ultra" | "Apple M5 Ultra" => true,
        _ => false,
    }
}

/// Whether the dense projections of the decision model read 16-bit weight copies: default on
/// Apple M1, M2 Ultra and M5 Ultra; `LUNATIC_DEC_F16=0` disables and `=1` forces the copies on
/// any Metal device. The quantized kernel dequantizes
/// every weight tile once per token tile; one flat dequantizing dispatch into a shared scratch,
/// then the stock pipe over the 16-bit weights, gives the same products and sums bit for bit.
/// Drained at 8,192 tokens on the M5 Ultra the six projections take 23 to 33 percent less time
/// each. Through the server on that chip a 6,000-word state takes 10 percent less time with one
/// question (6.33 against 5.70 s) and with eight (16.59 against 14.85 s), and a 24,000-word state
/// 4 percent less (55.95 against 53.59 s). On the M2 Ultra a 9,507-token state takes 16.6 percent
/// less with one question (21.49 against 17.92 s) and 16.3 percent less with eight (23.01 against
/// 19.26 s), with 0.3 GB more peak memory for the scratch. On base M1 an 8,000-token state took
/// 12.3 percent less end to end through the server, with bit-identical readout hidden values at
/// cap 8,192. The down projection keeps the
/// quantized kernel, because every token tile re-reads its long 16-bit rows and it is 38 percent
/// slower from copies.
pub fn decision_f16_copies(gpu: &vk::Gpu) -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    match std::env::var("LUNATIC_DEC_F16").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => decision_f16_copies_default(&gpu.device_name(), gpu.device_local_heap_bytes()),
    }
}

/// The weight formats whose 16-bit copies reproduce the quantized kernel's products bit for bit.
fn f16_copy_canon(c: Canonical) -> bool {
    matches!(c, Canonical::Q4K | Canonical::Q6K | Canonical::Q8)
}

enum OpTemplate {
    Mm {
        pi: usize,
        bm: u32,
        bn: u32,
        m: u32,
        k: u32,
        bar: bool,
        swap: bool,
        i8: bool,
        b256: bool,
        /// The dequantizing dispatch and the pipe over the 16-bit copy, when this projection
        /// reads copies ([`decision_f16_copies`]).
        f16: Option<(usize, usize)>,
    },
    /// Per-32-block Q8 activation quantization (`VIT_OP_QUANT_Q8`) for the int8 XMX/RDNA GEMMs.
    Quant {
        pi: usize,
        k: u32,
        bar: bool,
        b256: bool,
    },
    Op {
        pi: usize,
        push: Vec<u8>,
        gx: u32,
        gy_mode: GyMode,
        bar: bool,
    },
    /// `pair`: the pipe covers two heads a threadgroup (see [`decision_paired_attention`]), so the
    /// dispatch has half as many head groups. The long-context override is never paired.
    Attn {
        pi: usize,
        bar: bool,
        pair: bool,
    },
    /// Flat-workspace per-layer K/V transfer. Tiled workspaces emit these copies directly in
    /// `tile_items` after all projection tiles/RoPE.
    KvCopy {
        layer: usize,
    },
}

/// Whether the paired-head tile defaults on this Metal device: Apple M1 only, where it measured
/// 8.1 percent less end-to-end time at 8,000 tokens; other chips keep it opt-in.
fn decision_paired_default(device_name: &str) -> bool {
    cfg!(target_os = "macos") && device_name == "Apple M1"
}

/// Whether the decision attention runs the paired-head tile: default on Apple M1 and opt-in with
/// `LUNATIC_DECISION_PAIRED=1` on other Metal devices without the M5 matrix path, for a model whose
/// head dimension is 128 (the 32-row stock tile) and whose heads pair up inside a key-value head
/// (an even number of query heads per key-value head). One threadgroup then covers two heads that
/// share a key-value head and stages the keys and values once for both: 24 rows of each head,
/// 384 threads, 31,680 bytes of threadgroup memory. Measured on an M2 Ultra: 21 percent less kernel
/// time at 4,096 tokens, 8 percent of a 9,507-token forward with one question and 20 percent of a
/// 28,197-token request with eight, with identical outputs. On base M1 it took 8.1 percent less at
/// 8,000 tokens and combined with 16-bit dense copies at 20.9 percent less, with bit-identical
/// readout hidden values at cap 8,192. `LUNATIC_DECISION_PAIRED=0` disables it.
pub fn decision_paired_attention(gpu: &vk::Gpu, cfg: &NemotronDecisionConfig) -> bool {
    if !cfg!(target_os = "macos") || gpu.has_nax() {
        return false;
    }
    let enabled = match std::env::var("LUNATIC_DECISION_PAIRED").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        Ok(_) => return false,
        Err(_) => decision_paired_default(&gpu.device_name()),
    };
    enabled && paired_head_geometry(cfg.head_dim, cfg.n_head, cfg.n_kv)
}

/// The heads a paired-head tile needs: the stock 32-row tile (`head_dim == 128`) and an even number
/// of query heads per key-value head, so that heads `2k` and `2k + 1` read the same key-value head.
pub fn paired_head_geometry(head_dim: u32, n_head: u32, n_kv: u32) -> bool {
    head_dim == 128 && n_kv > 0 && n_head > 0 && n_head % n_kv == 0 && (n_head / n_kv) % 2 == 0
}

#[derive(Clone, Copy)]
enum GyMode {
    Tokens,
    Readouts,
}

#[derive(Clone, Copy)]
struct NdRows {
    full: usize,
    tile: usize,
    stride: u64,
}

#[derive(Clone, Copy, Debug)]
enum NdBufRef {
    Workspace(usize),
    CacheK(usize),
    CacheV(usize),
}

impl NdRows {
    fn alloc(bufs: &mut Vec<Buf>, gpu: &Gpu, cap_n: usize, tile_n: usize, stride: u64) -> Result<Self> {
        let full = alloc_bytes(bufs, gpu, ws_row_bytes(cap_n, stride))?;
        let tile = if tile_n == cap_n { full } else { alloc_bytes(bufs, gpu, ws_row_bytes(tile_n, stride))? };
        Ok(Self { full, tile, stride })
    }

    /// Allocate a full buffer with a different row capacity from the tile buffer (suffix K/V:
    /// combined state+suffix rows in full, local suffix tile in tile). Always keeps both buffers.
    fn alloc_split(
        bufs: &mut Vec<Buf>,
        gpu: &Gpu,
        full_rows: usize,
        tile_n: usize,
        stride: u64,
    ) -> Result<Self> {
        let full = alloc_bytes(bufs, gpu, ws_row_bytes(full_rows, stride))?;
        let tile = alloc_bytes(bufs, gpu, ws_row_bytes(tile_n, stride))?;
        Ok(Self { full, tile, stride })
    }

    fn pull(self, items: &mut Vec<NdItem<'_>>, row: usize, count: usize) {
        items.push(NdItem::Copy {
            src: NdBufRef::Workspace(self.full),
            src_off: row as u64 * self.stride,
            dst: NdBufRef::Workspace(self.tile),
            dst_off: 0,
            len: count as u64 * self.stride,
        });
    }

    fn push(self, items: &mut Vec<NdItem<'_>>, row: usize, count: usize) {
        items.push(NdItem::Copy {
            src: NdBufRef::Workspace(self.tile),
            src_off: 0,
            dst: NdBufRef::Workspace(self.full),
            dst_off: row as u64 * self.stride,
            len: count as u64 * self.stride,
        });
    }

    fn push_at(self, items: &mut Vec<NdItem<'_>>, dst_row: usize, count: usize) {
        items.push(NdItem::Copy {
            src: NdBufRef::Workspace(self.tile),
            src_off: 0,
            dst: NdBufRef::Workspace(self.full),
            dst_off: dst_row as u64 * self.stride,
            len: count as u64 * self.stride,
        });
    }
}

struct NdLayerSchedule {
    layer: usize,
    projections: Range<usize>,
    attention: usize,
    output: Range<usize>,
}

enum NdPush<'a> {
    Fixed(&'a [u8]),
    Quant(Vec<u8>),
    Mm(PcQ4Mm),
    Int8(PcGemm),
    Attention(PcNdAttn),
}

enum NdItem<'a> {
    Dispatch {
        pipe: usize,
        push: NdPush<'a>,
        x: u32,
        y: u32,
        z: u32,
        barrier: bool,
    },
    Copy {
        src: NdBufRef,
        src_off: u64,
        dst: NdBufRef,
        dst_off: u64,
        len: u64,
    },
}

impl<'a> NdItem<'a> {
    fn bind<'b>(
        &'b self,
        bufs: &'b [Buf],
        pipes: &'b [Pipe],
        cache: Option<&'b DecisionStateKvCache>,
    ) -> Item<'b> {
        match self {
            Self::Dispatch { pipe, push, x, y, z, barrier } => {
                let push = match push {
                    NdPush::Fixed(bytes) => *bytes,
                    NdPush::Quant(bytes) => bytes.as_slice(),
                    NdPush::Mm(pc) => bytemuck::bytes_of(pc),
                    NdPush::Int8(pc) => bytemuck::bytes_of(pc),
                    NdPush::Attention(pc) => bytemuck::bytes_of(pc),
                };
                Item::Dispatch3(&pipes[*pipe], push, *x, *y, *z, *barrier)
            }
            Self::Copy { src, src_off, dst, dst_off, len } => {
                let resolve = |r: NdBufRef| -> &Buf {
                    match r {
                        NdBufRef::Workspace(i) => &bufs[i],
                        NdBufRef::CacheK(l) => cache
                            .expect("cache-backed copy requires a state cache")
                            .layer_k(l),
                        NdBufRef::CacheV(l) => cache
                            .expect("cache-backed copy requires a state cache")
                            .layer_v(l),
                    }
                };
                Item::Copy(resolve(*src), *src_off, resolve(*dst), *dst_off, *len)
            }
        }
    }
}

impl OpTemplate {
    fn push_items<'a>(
        &'a self,
        items: &mut Vec<NdItem<'a>>,
        n_tok: u32,
        max_q_tiles: u32,
        n_ro: u32,
        attention: PcNdAttn,
        attn_override: Option<usize>,
        ordered: bool,
    ) {
        match self {
            Self::Mm { pi, bm, bn, m, k, bar, swap, i8, b256, f16 } => {
                let use_f16 = f16.filter(|_| n_tok >= DECISION_F16_MIN_TOKENS);
                if let Some((deq, _)) = use_f16 {
                    // Fill the shared 16-bit copy first; the multiply waits for it whatever
                    // the step's own barrier flag says.
                    let pc_fill = PcQ4Mm { m: *m, n: 0, k: *k, split_k: 1, hc: 0 };
                    let gx = (u64::from(*m) * u64::from(*k / 32) * 4).div_ceil(128) as u32;
                    items.push(NdItem::Dispatch {
                        pipe: deq,
                        push: NdPush::Mm(pc_fill),
                        x: gx,
                        y: 1,
                        z: 1,
                        barrier: true,
                    });
                }
                let (pipe, bar) = match use_f16 {
                    Some((_, p16)) => (p16, true),
                    None => (*pi, *bar || ordered),
                };
                let (x, y) = if *swap {
                    (n_tok.div_ceil(*bn), m.div_ceil(*bm))
                } else {
                    (m.div_ceil(*bm), n_tok.div_ceil(*bn))
                };
                let push = if *i8 {
                    NdPush::Int8(PcGemm {
                        n_rows: *m,
                        n_blocks: if *b256 { *k / 128 } else { *k / 256 },
                        n_tok,
                        pad: u32::from(*swap),
                    })
                } else {
                    NdPush::Mm(PcQ4Mm { m: *m, n: n_tok, k: *k, split_k: 1, hc: 1 })
                };
                items.push(NdItem::Dispatch {
                    pipe, push, x, y, z: 1, barrier: bar,
                });
            }
            Self::Quant { pi, k, bar, b256 } => {
                let (push, x, y) = if *b256 {
                    let gx = (u64::from(n_tok) * u64::from(*k / 128) * 2).div_ceil(256) as u32;
                    (nd_op_push(ND_OP_QUANT_Q8_128, *k, n_tok, 0, 0, 0, 0.0, 0.0), gx, 1)
                } else {
                    (q4_op_push(VIT_OP_QUANT_Q8, *k, 0, 0, 0, 0, 0.0, 0.0), 1, n_tok)
                };
                items.push(NdItem::Dispatch { pipe: *pi, push: NdPush::Quant(push), x, y, z: 1, barrier: *bar || ordered });
            }
            Self::Op { pi, push, gx, gy_mode, bar } => {
                let y = match gy_mode {
                    GyMode::Tokens => n_tok,
                    GyMode::Readouts => n_ro,
                };
                items.push(NdItem::Dispatch {
                    pipe: *pi, push: NdPush::Fixed(push), x: *gx, y, z: 1, barrier: *bar || ordered,
                });
            }
            Self::Attn { pi, bar, pair } => items.push(NdItem::Dispatch {
                pipe: attn_override.unwrap_or(*pi), push: NdPush::Attention(attention), x: max_q_tiles.max(1),
                y: if *pair && attn_override.is_none() { attention.n_head / 2 } else { attention.n_head },
                z: attention.n_segs, barrier: *bar || ordered,
            }),
            Self::KvCopy { .. } => unreachable!("KvCopy is expanded by the flat item builder"),
        }
    }
}

struct NdWorkspace {
    cap_n: usize,
    cap_segs: usize,
    cap_b: usize,
    tile_n: usize,
    bufs: Vec<Buf>,
    h: NdRows,
    xn: NdRows,
    pos: NdRows,
    q: NdRows,
    k: NdRows,
    v: NdRows,
    attn: NdRows,
    i_segs: usize,
    i_ro_pos: usize,
    i_ro_f32: usize,
    pipes: Vec<Pipe>,
    /// The attention pipe on the Neural Accelerators (`LUNATIC_DEC_ATTN=1`), if one was built.
    attn_long: Option<usize>,
    /// The tile attention pipe covers two heads a threadgroup (see [`decision_paired_attention`]).
    pair_attn: bool,
    steps: Vec<OpTemplate>,
    schedule: Vec<NdLayerSchedule>,
    kv_mode: NdKvMode,
    kv_scratch_rows: usize,
    cached_key: Option<(u32, u32, u32, u32, u32, u64)>,
    /// Bound command size for tiled Metal and preserve watchdog splitting on Vulkan.
    cached_cmd: Option<RecordedChain>,
}

impl NdWorkspace {
    /// Sum of the sizes of every live GPU buffer owned by this workspace.
    fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.size).sum()
    }

    /// Drop the old workspace's buffers and command cache before allocating a larger workspace.
    /// The caller rebuilds immediately; keeping the old buffers alive during a growth doubles peak
    /// device memory.
    fn release(&mut self) {
        self.cached_cmd = None;
        self.cached_key = None;
        self.steps.clear();
        self.schedule.clear();
        self.pipes.clear();
        self.bufs.clear();
        self.cap_n = 0;
        self.cap_segs = 0;
        self.cap_b = 0;
        self.kv_scratch_rows = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        keep: &[Buf],
        layers: &[NdLayerW],
        i_dummy: usize,
        i_tab: usize,
        i_inv_freq: usize,
        i_out_norm: usize,
        yarn_attn_factor: f32,
        cap_n: usize,
        cap_segs: usize,
        cap_b: usize,
        use_b256: bool,
    ) -> Result<Self> {
        Self::build_with_kv(
            gpu,
            cfg,
            keep,
            layers,
            i_dummy,
            i_tab,
            i_inv_freq,
            i_out_norm,
            yarn_attn_factor,
            cap_n,
            cap_segs,
            cap_b,
            use_b256,
            NdKvMode::Capture,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_suffix(
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        keep: &[Buf],
        layers: &[NdLayerW],
        i_dummy: usize,
        i_tab: usize,
        i_inv_freq: usize,
        i_out_norm: usize,
        yarn_attn_factor: f32,
        cap_n: usize,
        cap_segs: usize,
        cap_b: usize,
        kv_scratch_rows: usize,
        use_b256: bool,
    ) -> Result<Self> {
        Self::build_with_kv(
            gpu,
            cfg,
            keep,
            layers,
            i_dummy,
            i_tab,
            i_inv_freq,
            i_out_norm,
            yarn_attn_factor,
            cap_n,
            cap_segs,
            cap_b,
            use_b256,
            NdKvMode::Suffix,
            kv_scratch_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_kv(
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        keep: &[Buf],
        layers: &[NdLayerW],
        i_dummy: usize,
        i_tab: usize,
        i_inv_freq: usize,
        i_out_norm: usize,
        yarn_attn_factor: f32,
        cap_n: usize,
        cap_segs: usize,
        cap_b: usize,
        use_b256: bool,
        kv_mode: NdKvMode,
        kv_scratch_rows: usize,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let qd = cfg.q_dim() as usize;
        let kvd = cfg.kv_dim() as usize;
        let ff = cfg.n_ff as usize;

        let tile_n = workspace_tile_tokens(cap_n);
        let [hs, xns, qs, ks, vs, ats, ps] = whole_row_strides(e, qd, kvd);
        let mut bufs = Vec::with_capacity(if tile_n < cap_n { 31 } else { 24 });
        let h = NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, hs)?;
        let xn = NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, xns)?;
        let q = NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, qs)?;
        let (k, v) = if kv_mode == NdKvMode::Suffix {
            (
                NdRows::alloc_split(&mut bufs, gpu, kv_scratch_rows, tile_n, ks)?,
                NdRows::alloc_split(&mut bufs, gpu, kv_scratch_rows, tile_n, vs)?,
            )
        } else {
            (
                NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, ks)?,
                NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, vs)?,
            )
        };
        let attn = NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, ats)?;
        let pos = NdRows::alloc(&mut bufs, gpu, cap_n, tile_n, ps)?;
        let i_sub = alloc_f32(&mut bufs, gpu, tile_n * e)?;
        let i_q32 = alloc_f32(&mut bufs, gpu, tile_n * qd)?;
        let i_k32 = alloc_f32(&mut bufs, gpu, tile_n * kvd)?;
        let i_v32 = alloc_f32(&mut bufs, gpu, tile_n * kvd)?;
        let i_ff0 = alloc_f32(&mut bufs, gpu, tile_n * ff)?;
        let i_ff1 = alloc_f32(&mut bufs, gpu, tile_n * ff)?;
        let i_ff16 = alloc_u32(&mut bufs, gpu, tile_n * (ff / 2))?;
        let i_segs = alloc_bytes(&mut bufs, gpu, (cap_segs * std::mem::size_of::<DecisionSegment>()) as u64)?;
        let i_ro_pos = alloc_u32(&mut bufs, gpu, cap_b)?;
        let i_ro_f16 = alloc_u32(&mut bufs, gpu, cap_b * (e / 2))?;
        let i_ro_f32 = alloc_f32(&mut bufs, gpu, cap_b * e)?;
        let use_i8 = decider_int8(gpu);
        let i_q8_xn = alloc_bytes(&mut bufs, gpu, if use_i8 { (tile_n * e) as u64 } else { 4 })?;
        let i_sa_xn = alloc_f32(&mut bufs, gpu, if use_i8 { tile_n * (e / 32).max(1) } else { 1 })?;
        let i_q8_at = alloc_bytes(&mut bufs, gpu, if use_i8 { (tile_n * qd) as u64 } else { 4 })?;
        let i_sa_at = alloc_f32(&mut bufs, gpu, if use_i8 { tile_n * (qd / 32).max(1) } else { 1 })?;
        let i_q8_ff = alloc_bytes(&mut bufs, gpu, if use_i8 { (tile_n * ff) as u64 } else { 4 })?;
        let i_sa_ff = alloc_f32(&mut bufs, gpu, if use_i8 { tile_n * (ff / 32).max(1) } else { 1 })?;
        // One projection's 16-bit copy at a time; the gate projection (n_ff by n_embd) is the
        // largest whose copy the engine reads (the down projection keeps its quantized pipe). A
        // workspace capped below the copy floor never dispatches a copy, so it reserves nothing;
        // a longer request grows the workspace first.
        let i_f16 = if decision_f16_copies(gpu) && cap_n as u64 >= u64::from(DECISION_F16_MIN_TOKENS) {
            alloc_bytes(&mut bufs, gpu, (ff.max(qd) * e * 2) as u64)?
        } else {
            usize::MAX
        };
        let use_b = use_i8 && use_b256;

        let mut pipes = Vec::with_capacity(layers.len() * 20 + 8);
        let mut steps = Vec::with_capacity(layers.len() * 14 + 4);
        let tiled = tile_n < cap_n;
        let mut schedule = Vec::with_capacity(if tiled { layers.len() } else { 0 });
        let d = &keep[i_dummy];
        let nh = cfg.n_head;
        let nkv = cfg.n_kv;
        let hd = cfg.head_dim;
        let rope_pairs = cfg.rope_dims / 2;
        let pair_attn = decision_paired_attention(gpu, cfg);
        // One shared Neural-Accelerator attention pipe across all layers (binds only workspace buffers),
        // used for states within the measured length when LUNATIC_DEC_ATTN=1 selects it.
        let attn_long = if attn_long_context(gpu, hd) {
            let p = pipe_nd_attn_with(
                gpu,
                hd,
                &bufs[q.full],
                &bufs[k.full],
                &bufs[v.full],
                &bufs[attn.full],
                &bufs[i_segs],
                true,
            )?;
            pipes.push(p);
            Some(pipes.len() - 1)
        } else {
            None
        };

        // Initial layer 0 RMSNorm
        {
            let p = pipe_nd_op(
                gpu,
                ND_OP_RMSNORM_F16,
                &bufs[h.tile],
                &keep[layers[0].i_attn_norm],
                &bufs[xn.tile],
                d,
                d,
                d,
                d,
                d,
            )?;
            pipes.push(p);
            steps.push(OpTemplate::Op {
                pi: pipes.len() - 1,
                push: nd_op_push(ND_OP_RMSNORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                gx: 1,
                gy_mode: GyMode::Tokens,
                bar: false,
            });
        }

        let q_xn_o = use_i8.then(|| (&bufs[i_q8_xn], &bufs[i_sa_xn]));
        let q_at_o = use_i8.then(|| (&bufs[i_q8_at], &bufs[i_sa_at]));
        let q_ff_o = use_i8.then(|| (&bufs[i_q8_ff], &bufs[i_sa_ff]));
        let q_xn_b = use_b.then(|| (&bufs[i_q8_xn], &bufs[i_sa_xn]));
        let q_at_b = use_b.then(|| (&bufs[i_q8_at], &bufs[i_sa_at]));
        let q_ff_b = use_b.then(|| (&bufs[i_q8_ff], &bufs[i_sa_ff]));
        let (mut p_q_xn_o, mut p_q_at_o, mut p_q_ff_o) = (0usize, 0usize, 0usize);
        if use_i8 {
            let mk_old = |pipes: &mut Vec<Pipe>, inp: &Buf, q8: &Buf, sa: &Buf| -> Result<usize> {
                pipes.push(pipe_vit_op(gpu, VIT_OP_QUANT_Q8, inp, q8, sa, d, d, d, d, d)?);
                Ok(pipes.len() - 1)
            };
            p_q_xn_o = mk_old(&mut pipes, &bufs[xn.tile], &bufs[i_q8_xn], &bufs[i_sa_xn])?;
            p_q_at_o = mk_old(&mut pipes, &bufs[attn.tile], &bufs[i_q8_at], &bufs[i_sa_at])?;
            p_q_ff_o = mk_old(&mut pipes, &bufs[i_ff16], &bufs[i_q8_ff], &bufs[i_sa_ff])?;
        }
        let (mut p_q_xn_b, mut p_q_at_b, mut p_q_ff_b) = (0usize, 0usize, 0usize);
        if use_b {
            let mk_b = |pipes: &mut Vec<Pipe>, inp: &Buf, q8: &Buf, sa: &Buf| -> Result<usize> {
                pipes.push(pipe_nd_op(gpu, ND_OP_QUANT_Q8_128, inp, q8, sa, d, d, d, d, d)?);
                Ok(pipes.len() - 1)
            };
            p_q_xn_b = mk_b(&mut pipes, &bufs[xn.tile], &bufs[i_q8_xn], &bufs[i_sa_xn])?;
            p_q_at_b = mk_b(&mut pipes, &bufs[attn.tile], &bufs[i_q8_at], &bufs[i_sa_at])?;
            p_q_ff_b = mk_b(&mut pipes, &bufs[i_ff16], &bufs[i_q8_ff], &bufs[i_sa_ff])?;
        }

        for (il, lyr) in layers.iter().enumerate() {
            let projection_start = steps.len();
            let pq = lyr.w_q.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[xn.tile], &bufs[i_q32], if lyr.w_q.b256 { q_xn_b } else { q_xn_o })?;
            let pk = lyr.w_k.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[xn.tile], &bufs[i_k32], if lyr.w_k.b256 { q_xn_b } else { q_xn_o })?;
            let pv = lyr.w_v.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[xn.tile], &bufs[i_v32], if lyr.w_v.b256 { q_xn_b } else { q_xn_o })?;
            let need_b = pq.b256 || pk.b256 || pv.b256;
            let need_o = (pq.i8 && !pq.b256) || (pk.i8 && !pk.b256) || (pv.i8 && !pv.b256);
            if need_b {
                steps.push(OpTemplate::Quant { pi: p_q_xn_b, k: cfg.n_embd, bar: true, b256: true });
            }
            if need_o {
                steps.push(OpTemplate::Quant { pi: p_q_xn_o, k: cfg.n_embd, bar: !need_b, b256: false });
            }
            let f16_copies = decision_f16_copies(gpu) && i_f16 != usize::MAX;
            for (r, w, bar, xb, yb) in [(&pq, &lyr.w_q, true, xn.tile, i_q32), (&pk, &lyr.w_k, false, xn.tile, i_k32), (&pv, &lyr.w_v, false, xn.tile, i_v32)] {
                let f16 = if f16_copies { w.f16_pipes(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs, i_f16, &bufs[xb], &bufs[yb])? } else { None };
                steps.push(OpTemplate::Mm { pi: r.pi, bm: r.bm, bn: r.bn, m: w.rows, k: w.k, bar, swap: r.swap, i8: r.i8, b256: r.b256, f16 });
            }

            {
                let p = pipe_nd_op(
                    gpu,
                    ND_OP_ROPE_QK_F16,
                    &bufs[i_q32],
                    &bufs[i_k32],
                    &bufs[i_v32],
                    &bufs[q.tile],
                    &bufs[k.tile],
                    &bufs[v.tile],
                    &bufs[pos.tile],
                    &keep[i_inv_freq],
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Op {
                    pi: pipes.len() - 1,
                    push: nd_op_push(
                        ND_OP_ROPE_QK_F16,
                        nh,
                        nkv,
                        hd,
                        rope_pairs,
                        cfg.rope_orig_ctx,
                        cfg.attn_temp_scale,
                        yarn_attn_factor,
                    ),
                    gx: nh + 2 * nkv,
                    gy_mode: GyMode::Tokens,
                    bar: true,
                });
            }

            if !tiled {
                steps.push(OpTemplate::KvCopy { layer: il });
            }
            let attention_step = steps.len();
            {
                // The tile pipe, whatever LUNATIC_DEC_ATTN says: it is the default and it serves
                // every state longer than the measured length.
                // On a device without the accelerator matrix it may instead cover two heads a
                // threadgroup (`LUNATIC_DECISION_PAIRED=1`).
                let p = if pair_attn {
                    pipe_nd_attn_paired(gpu, &bufs[q.full], &bufs[k.full], &bufs[v.full], &bufs[attn.full], &bufs[i_segs])?
                } else {
                    pipe_nd_attn_with(
                        gpu,
                        hd,
                        &bufs[q.full],
                        &bufs[k.full],
                        &bufs[v.full],
                        &bufs[attn.full],
                        &bufs[i_segs],
                        false,
                    )?
                };
                pipes.push(p);
                steps.push(OpTemplate::Attn {
                    pi: pipes.len() - 1,
                    bar: true,
                    pair: pair_attn,
                });
            }

            {
                let r = lyr.w_o.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[attn.tile], &bufs[i_sub], if lyr.w_o.b256 { q_at_b } else { q_at_o })?;
                if r.b256 {
                    steps.push(OpTemplate::Quant { pi: p_q_at_b, k: cfg.q_dim(), bar: true, b256: true });
                } else if r.i8 {
                    steps.push(OpTemplate::Quant { pi: p_q_at_o, k: cfg.q_dim(), bar: true, b256: false });
                }
                let f16 = if f16_copies { lyr.w_o.f16_pipes(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs, i_f16, &bufs[attn.tile], &bufs[i_sub])? } else { None };
                steps.push(OpTemplate::Mm { pi: r.pi, bm: r.bm, bn: r.bn, m: lyr.w_o.rows, k: lyr.w_o.k, bar: true, swap: r.swap, i8: r.i8, b256: r.b256, f16 });
            }

            {
                let p = pipe_nd_op(
                    gpu,
                    ND_OP_RES_ADD_RMSNORM_F16,
                    &bufs[h.tile],
                    &bufs[i_sub],
                    &keep[lyr.i_ffn_norm],
                    &bufs[xn.tile],
                    d,
                    d,
                    d,
                    d,
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Op {
                    pi: pipes.len() - 1,
                    push: nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                    gx: 1,
                    gy_mode: GyMode::Tokens,
                    bar: true,
                });
            }

            {
                let pg = lyr.w_gate.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[xn.tile], &bufs[i_ff0], if lyr.w_gate.b256 { q_xn_b } else { q_xn_o })?;
                let pu = lyr.w_up.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[xn.tile], &bufs[i_ff1], if lyr.w_up.b256 { q_xn_b } else { q_xn_o })?;
                let need_b = pg.b256 || pu.b256;
                let need_o = (pg.i8 && !pg.b256) || (pu.i8 && !pu.b256);
                if need_b {
                    steps.push(OpTemplate::Quant { pi: p_q_xn_b, k: cfg.n_embd, bar: true, b256: true });
                }
                if need_o {
                    steps.push(OpTemplate::Quant { pi: p_q_xn_o, k: cfg.n_embd, bar: !need_b, b256: false });
                }
                let f16_copies = decision_f16_copies(gpu) && i_f16 != usize::MAX;
                let f16_g = if f16_copies { lyr.w_gate.f16_pipes(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs, i_f16, &bufs[xn.tile], &bufs[i_ff0])? } else { None };
                let f16_u = if f16_copies { lyr.w_up.f16_pipes(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs, i_f16, &bufs[xn.tile], &bufs[i_ff1])? } else { None };
                steps.push(OpTemplate::Mm { pi: pg.pi, bm: pg.bm, bn: pg.bn, m: lyr.w_gate.rows, k: lyr.w_gate.k, bar: true, swap: pg.swap, i8: pg.i8, b256: pg.b256, f16: f16_g });
                steps.push(OpTemplate::Mm { pi: pu.pi, bm: pu.bm, bn: pu.bn, m: lyr.w_up.rows, k: lyr.w_up.k, bar: false, swap: pu.swap, i8: pu.i8, b256: pu.b256, f16: f16_u });
            }

            {
                let p = pipe_nd_op(
                    gpu,
                    ND_OP_SWIGLU_F16,
                    &bufs[i_ff0],
                    &bufs[i_ff1],
                    &bufs[i_ff16],
                    d,
                    d,
                    d,
                    d,
                    d,
                )?;
                pipes.push(p);
                steps.push(OpTemplate::Op {
                    pi: pipes.len() - 1,
                    push: nd_op_push(ND_OP_SWIGLU_F16, cfg.n_ff, 0, 0, 0, 0, 0.0, 0.0),
                    gx: (cfg.n_ff / 2).div_ceil(256),
                    gy_mode: GyMode::Tokens,
                    bar: true,
                });
            }

            {
                let r = lyr.w_down.pipe(gpu, keep, i_tab, i_dummy, &mut pipes, &bufs[i_ff16], &bufs[i_sub], if lyr.w_down.b256 { q_ff_b } else { q_ff_o })?;
                if r.b256 {
                    steps.push(OpTemplate::Quant { pi: p_q_ff_b, k: cfg.n_ff, bar: true, b256: true });
                } else if r.i8 {
                    steps.push(OpTemplate::Quant { pi: p_q_ff_o, k: cfg.n_ff, bar: true, b256: false });
                }
                // The down projection keeps its quantized pipe: every token tile re-reads its long
                // 16-bit rows, which measured 38 percent slower than dequantizing per tile.
                steps.push(OpTemplate::Mm { pi: r.pi, bm: r.bm, bn: r.bn, m: lyr.w_down.rows, k: lyr.w_down.k, bar: true, swap: r.swap, i8: r.i8, b256: r.b256, f16: None });
            }

            let next_norm = if il + 1 < layers.len() {
                &keep[layers[il + 1].i_attn_norm]
            } else {
                &keep[i_out_norm]
            };
            let p = pipe_nd_op(
                gpu,
                ND_OP_RES_ADD_RMSNORM_F16,
                &bufs[h.tile],
                &bufs[i_sub],
                next_norm,
                &bufs[xn.tile],
                d,
                d,
                d,
                d,
            )?;
            pipes.push(p);
            steps.push(OpTemplate::Op {
                pi: pipes.len() - 1,
                push: nd_op_push(ND_OP_RES_ADD_RMSNORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                gx: 1,
                gy_mode: GyMode::Tokens,
                bar: true,
            });
            if tiled {
                schedule.push(NdLayerSchedule {
                    layer: il,
                    projections: projection_start..attention_step,
                    attention: attention_step,
                    output: attention_step + 1..steps.len(),
                });
            }
        }

        // Gather & RMSNorm final hidden states at readout positions into `[B, n_embd] f32`.
        {
            let p = pipe_nd_op(
                gpu,
                ND_OP_GATHER_NORM_F16,
                &bufs[h.full],
                &keep[i_out_norm],
                &bufs[i_ro_pos],
                &bufs[i_ro_f16],
                &bufs[i_ro_f32],
                d,
                d,
                d,
            )?;
            pipes.push(p);
            steps.push(OpTemplate::Op {
                pi: pipes.len() - 1,
                push: nd_op_push(ND_OP_GATHER_NORM_F16, cfg.n_embd, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                gx: 1,
                gy_mode: GyMode::Readouts,
                bar: true,
            });
        }

        let ws = Self {
            cap_n,
            cap_segs,
            cap_b,
            tile_n,
            bufs,
            h,
            xn,
            pos,
            q,
            k,
            v,
            attn,
            i_segs,
            i_ro_pos,
            i_ro_f32,
            pipes,
            attn_long,
            pair_attn,
            steps,
            schedule,
            kv_mode,
            kv_scratch_rows,
            cached_key: None,
            cached_cmd: None,
        };
        let mut expected = estimate_workspace_bytes(gpu, cfg, cap_n, cap_segs, cap_b);
        if kv_mode == NdKvMode::Suffix {
            expected = expected.saturating_add(suffix_kv_extra_bytes(cfg, cap_n, kv_scratch_rows));
        }
        debug_assert_eq!(ws.bytes(), expected);
        Ok(ws)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        n_tok: u32,
        max_q_tiles: u32,
        n_segs: u32,
        n_ro: u32,
        max_keys: u32,
        cache: Option<&DecisionStateKvCache>,
    ) -> Result<()> {
        let kv_tag = match (self.kv_mode, cache) {
            (NdKvMode::Capture, Some(cache)) => (cache.generation() << 2) | 1,
            (NdKvMode::Suffix, Some(cache)) => (cache.generation() << 2) | 2,
            _ => 0,
        };
        let key = (n_tok, max_q_tiles, n_segs, n_ro, max_keys, kv_tag);
        if self.cached_key != Some(key) {
            let recorded = {
                let attention = PcNdAttn {
                    n_head: cfg.n_head,
                    n_kv: cfg.n_kv,
                    n_segs,
                    pad: n_tok,
                    scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                };
                let attn_override = self
                    .attn_long
                    .filter(|_| max_keys <= kernels::nemotron_decision::attention_long_context_max_tokens());
                let tiled = self.tile_n < self.cap_n;
                let ops = if tiled {
                    self.tile_items(n_tok as usize, max_q_tiles, n_ro, attention, attn_override, cache)?
                } else {
                    self.flat_items(n_tok, max_q_tiles, n_ro, attention, attn_override, cache)?
                };
                let items: Vec<_> = ops
                    .iter()
                    .map(|op| op.bind(&self.bufs, &self.pipes, cache))
                    .collect();
                let batch = if tiled {
                    256
                } else if cfg!(target_os = "macos") {
                    items.len().max(1)
                } else {
                    (32 * 1024 / n_tok.max(1) as usize).clamp(16, 32)
                };
                gpu.record_chain(&items, batch)?
            };
            self.cached_cmd = Some(recorded);
            self.cached_key = Some(key);
        }

        gpu.submit_chain(self.cached_cmd.as_ref().unwrap())?;
        Ok(())
    }

    fn flat_items<'a>(
        &'a self,
        n_tok: u32,
        max_q_tiles: u32,
        n_ro: u32,
        attention: PcNdAttn,
        attn_override: Option<usize>,
        cache: Option<&'a DecisionStateKvCache>,
    ) -> Result<Vec<NdItem<'a>>> {
        let stride = self.k.stride;
        let mut items = Vec::with_capacity(self.steps.len() * 2 + 8);
        for st in &self.steps {
            match st {
                OpTemplate::KvCopy { layer } => match (self.kv_mode, cache) {
                    (NdKvMode::Capture, Some(cache)) => {
                        anyhow::ensure!(*layer < cache.num_layers(), "state cache layer {layer} out of range");
                        let bytes = cache.state_len() as u64 * stride;
                        anyhow::ensure!(
                            cache.state_len() <= n_tok as usize
                                && bytes <= self.bufs[self.k.full].size
                                && bytes <= self.bufs[self.v.full].size,
                            "capture K/V buffer overflow"
                        );
                        if bytes > 0 {
                            items.push(NdItem::Copy {
                                src: NdBufRef::Workspace(self.k.full),
                                src_off: 0,
                                dst: NdBufRef::CacheK(*layer),
                                dst_off: 0,
                                len: bytes,
                            });
                            items.push(NdItem::Copy {
                                src: NdBufRef::Workspace(self.v.full),
                                src_off: 0,
                                dst: NdBufRef::CacheV(*layer),
                                dst_off: 0,
                                len: bytes,
                            });
                        }
                    }
                    (NdKvMode::Suffix, Some(cache)) => {
                        anyhow::ensure!(*layer < cache.num_layers(), "state cache layer {layer} out of range");
                        let state_bytes = cache.state_len() as u64 * stride;
                        let suffix_bytes = u64::from(n_tok) * stride;
                        let need = state_bytes.saturating_add(suffix_bytes);
                        anyhow::ensure!(
                            need <= self.bufs[self.k.full].size && need <= self.bufs[self.v.full].size,
                            "suffix K/V combined buffer overflow"
                        );
                        items.push(NdItem::Copy {
                            src: NdBufRef::CacheK(*layer),
                            src_off: 0,
                            dst: NdBufRef::Workspace(self.k.full),
                            dst_off: 0,
                            len: state_bytes,
                        });
                        items.push(NdItem::Copy {
                            src: NdBufRef::CacheV(*layer),
                            src_off: 0,
                            dst: NdBufRef::Workspace(self.v.full),
                            dst_off: 0,
                            len: state_bytes,
                        });
                        items.push(NdItem::Copy {
                            src: NdBufRef::Workspace(self.k.tile),
                            src_off: 0,
                            dst: NdBufRef::Workspace(self.k.full),
                            dst_off: state_bytes,
                            len: suffix_bytes,
                        });
                        items.push(NdItem::Copy {
                            src: NdBufRef::Workspace(self.v.tile),
                            src_off: 0,
                            dst: NdBufRef::Workspace(self.v.full),
                            dst_off: state_bytes,
                            len: suffix_bytes,
                        });
                    }
                    (NdKvMode::Capture, None) => {}
                    (NdKvMode::Suffix, None) => {
                        bail!("suffix workspace requires an engine state cache");
                    }
                },
                other => other.push_items(&mut items, n_tok, max_q_tiles, n_ro, attention, attn_override, false),
            }
        }
        Ok(items)
    }

    fn tile_items<'a>(
        &'a self,
        n_tok: usize,
        max_q_tiles: u32,
        n_ro: u32,
        attention: PcNdAttn,
        attn_override: Option<usize>,
        cache: Option<&'a DecisionStateKvCache>,
    ) -> Result<Vec<NdItem<'a>>> {
        let stride = self.k.stride;
        let cache_state_len = match (self.kv_mode, cache) {
            (NdKvMode::Suffix, None) => bail!("suffix tiled workspace requires an engine state cache"),
            (_, Some(cache)) => cache.state_len(),
            (_, None) => 0,
        };
        if self.kv_mode == NdKvMode::Suffix {
            let need = (cache_state_len + n_tok) as u64 * stride;
            anyhow::ensure!(
                need <= self.bufs[self.k.full].size && need <= self.bufs[self.v.full].size,
                "suffix tiled K/V combined buffer overflow"
            );
        }
        let n_tiles = n_tok.div_ceil(self.tile_n);
        let tiles = || (0..n_tok).step_by(self.tile_n).map(|off| (off, self.tile_n.min(n_tok - off)));
        let mut items = Vec::with_capacity(n_tiles * (self.steps.len() + self.schedule.len() * 9));
        let emit = |items: &mut Vec<NdItem<'a>>, ops: &'a [OpTemplate], count: usize| {
            for (i, op) in ops.iter().enumerate() {
                op.push_items(items, count as u32, max_q_tiles, n_ro, attention, attn_override, i == 0);
            }
        };

        for (off, count) in tiles() {
            self.h.pull(&mut items, off, count);
            emit(&mut items, &self.steps[..1], count);
            self.xn.push(&mut items, off, count);
        }
        for layer in &self.schedule {
            if self.kv_mode == NdKvMode::Suffix {
                let cache = cache.expect("suffix workspace requires cache");
                anyhow::ensure!(layer.layer < cache.num_layers(), "state cache layer out of range");
                let state_bytes = cache_state_len as u64 * stride;
                items.push(NdItem::Copy {
                    src: NdBufRef::CacheK(layer.layer),
                    src_off: 0,
                    dst: NdBufRef::Workspace(self.k.full),
                    dst_off: 0,
                    len: state_bytes,
                });
                items.push(NdItem::Copy {
                    src: NdBufRef::CacheV(layer.layer),
                    src_off: 0,
                    dst: NdBufRef::Workspace(self.v.full),
                    dst_off: 0,
                    len: state_bytes,
                });
            }
            // Bidirectional attention can read K/V from any row in its segment.
            // Finish the entire packed Q/K/V for this layer before launching it.
            for (off, count) in tiles() {
                self.xn.pull(&mut items, off, count);
                self.pos.pull(&mut items, off, count);
                emit(&mut items, &self.steps[layer.projections.clone()], count);
                self.q.push(&mut items, off, count);
                if self.kv_mode == NdKvMode::Suffix {
                    self.k.push_at(&mut items, cache_state_len + off, count);
                    self.v.push_at(&mut items, cache_state_len + off, count);
                } else {
                    self.k.push(&mut items, off, count);
                    self.v.push(&mut items, off, count);
                }
            }
            if self.kv_mode == NdKvMode::Capture {
                if let Some(cache) = cache {
                    anyhow::ensure!(layer.layer < cache.num_layers(), "state cache layer out of range");
                    let bytes = cache.state_len() as u64 * stride;
                    anyhow::ensure!(
                        cache.state_len() <= n_tok
                            && bytes <= self.bufs[self.k.full].size
                            && bytes <= self.bufs[self.v.full].size,
                        "capture tiled K/V buffer overflow"
                    );
                    if bytes > 0 {
                        items.push(NdItem::Copy {
                            src: NdBufRef::Workspace(self.k.full),
                            src_off: 0,
                            dst: NdBufRef::CacheK(layer.layer),
                            dst_off: 0,
                            len: bytes,
                        });
                        items.push(NdItem::Copy {
                            src: NdBufRef::Workspace(self.v.full),
                            src_off: 0,
                            dst: NdBufRef::CacheV(layer.layer),
                            dst_off: 0,
                            len: bytes,
                        });
                    }
                }
            }
            emit(&mut items, &self.steps[layer.attention..=layer.attention], n_tok);
            for (off, count) in tiles() {
                self.h.pull(&mut items, off, count);
                self.attn.pull(&mut items, off, count);
                emit(&mut items, &self.steps[layer.output.clone()], count);
                self.h.push(&mut items, off, count);
                self.xn.push(&mut items, off, count);
            }
        }
        emit(&mut items, &self.steps[self.steps.len() - 1..], n_tok);
        Ok(items)
    }
}

/// GPU inference engine for `Nemotron-3.5-Decision-8B`.
pub struct NemotronDecisionGpu {
    pub cfg: NemotronDecisionConfig,
    keep: Vec<Buf>,
    layers: Vec<NdLayerW>,
    i_dummy: usize,
    i_tab: usize,
    i_inv_freq: usize,
    i_out_norm: usize,
    yarn_attn_factor: f32,
    emb_bytes: HostEmbTable,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    emb_scale: f32,
    /// Actual `gpu.allocated` bytes at construction excluding the initial workspace (includes
    /// imported sidecar windows; `gpu.allocated` is cumulative and never decremented on drop).
    base_gpu_bytes: u64,
    ws: NdWorkspace,
    use_b256: bool,
    /// Engine-owned single-entry exact state K/V cache (Metal-only, shared layout only).
    state_cache: DecisionStateKvCache,
    /// Suffix-only workspace paired with the cached state (kept across hits).
    suffix_ws: Option<NdWorkspace>,
    /// Model/sidecar/config/precision fingerprint included in every state-cache key.
    state_cache_fingerprint: u64,
    state_cache_enabled: bool,
}

pub use crate::nemotron_decision::read_decision_output_rows;

impl NemotronDecisionGpu {
    pub fn new(g: &Gguf, cfg: &NemotronDecisionConfig, sc: &Sidecar, gpu: &Gpu) -> Result<Self> {
        let use_b256 = decider_int8(gpu) && decider_b256::enabled(gpu, g);
        let mut keep = Vec::with_capacity(cfg.n_layer as usize * 16 + 16);
        let i_dummy = alloc_bytes(&mut keep, gpu, 64)?;
        let tab_u32 = tables_u32();
        let b_tab = gpu.alloc((tab_u32.len() * 4) as u64)?;
        gpu.write_buf(&b_tab, bytemuck::cast_slice(&tab_u32))?;
        keep.push(b_tab);
        let i_tab = keep.len() - 1;

        let (inv_freqs, yarn_attn_factor) = yarn_inv_freqs(cfg);
        let i_inv_freq = upload_f32(&mut keep, gpu, &inv_freqs)?;

        let out_norm_f32 = dequant_gguf_f32(g, "output_norm.weight")?;
        let i_out_norm = upload_f32(&mut keep, gpu, &out_norm_f32)?;

        let emb_t = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let emb_canon =
            Canonical::from_ggml(emb_t.ty.context("unknown token_embd type")?).context("unmapped token_embd type")?;
        let n_embd = cfg.n_embd as usize;
        let emb_row_bytes = (n_embd / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = HostEmbTable::load(g, "token_embd.weight", true)?;
        let emb_scale = read_weight_scale_scalar(g, "token_embd.weight")?;

        let weights = ProjectionSidecar::new(gpu, sc, cfg.n_layer);
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let attn_norm = dequant_gguf_f32(g, &format!("blk.{il}.attn_norm.weight"))?;
            let ffn_norm = dequant_gguf_f32(g, &format!("blk.{il}.ffn_norm.weight"))?;
            let i_attn_norm = upload_f32(&mut keep, gpu, &attn_norm)?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &ffn_norm)?;
            layers.push(NdLayerW {
                i_attn_norm,
                i_ffn_norm,
                w_q: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_q.weight"), use_b256)?,
                w_k: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_k.weight"), use_b256)?,
                w_v: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_v.weight"), use_b256)?,
                w_o: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.attn_output.weight"), use_b256)?,
                w_gate: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.ffn_gate.weight"), use_b256)?,
                w_up: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.ffn_up.weight"), use_b256)?,
                w_down: NdDenseW::upload(gpu, g, &weights, &mut keep, i_dummy, &format!("blk.{il}.ffn_down.weight"), use_b256)?,
            });
        }

        let cap_n = WORKSPACE_INITIAL_CAP_N;
        let cap_segs = WORKSPACE_CAP_SEGS;
        let cap_b = WORKSPACE_CAP_B;
        let ws = NdWorkspace::build(
            gpu,
            cfg,
            &keep,
            &layers,
            i_dummy,
            i_tab,
            i_inv_freq,
            i_out_norm,
            yarn_attn_factor,
            cap_n,
            cap_segs,
            cap_b,
            use_b256,
        )?;

        let base_gpu_bytes = gpu
            .allocated
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(ws.bytes());
        let heap = gpu.device_local_heap_bytes();
        if !workspace_fits_in_heap(base_gpu_bytes, ws.bytes(), heap) {
            let limit = heap.saturating_mul(WORKSPACE_HEAP_MARGIN_PCT) / 100;
            bail!(
                "Nemotron-3.5-Decision initial workspace does not fit: base {:.2} GiB + workspace {:.2} GiB > {:.2} GiB working-set limit ({WORKSPACE_HEAP_MARGIN_PCT}% of {:.2} GiB)",
                base_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ws.bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                limit as f64 / (1024.0 * 1024.0 * 1024.0),
                heap as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let state_cache_fingerprint = compute_state_cache_fingerprint(g, cfg, sc);
        let state_cache_enabled = std::env::var("LUNATIC_NEMOTRON_DECISION_STATE_CACHE")
            .map(|v| v != "0")
            .unwrap_or(true);
        Ok(Self {
            cfg: cfg.clone(),
            keep,
            layers,
            i_dummy,
            i_tab,
            i_inv_freq,
            i_out_norm,
            yarn_attn_factor,
            emb_bytes,
            emb_canon,
            emb_row_bytes,
            emb_scale,
            base_gpu_bytes,
            ws,
            use_b256,
            state_cache: DecisionStateKvCache::new(),
            suffix_ws: None,
            state_cache_fingerprint,
            state_cache_enabled,
        })
    }

    fn checked_workspace_growth(
        &self,
        gpu: &Gpu,
        old: (usize, usize, usize),
        needed: (usize, usize, usize),
    ) -> Result<(usize, usize, usize)> {
        let (old_n, old_segs, old_b) = old;
        let (n_tok, n_segs, n_ro) = needed;
        if n_tok <= old_n && n_segs <= old_segs && n_ro <= old_b {
            return Ok(old);
        }
        let new_n = workspace_growth_cap(n_tok, old_n);
        let new_segs = n_segs.next_power_of_two().max(old_segs);
        let new_b = n_ro.next_power_of_two().max(old_b);
        let new_ws_bytes = estimate_workspace_bytes(gpu, &self.cfg, new_n, new_segs, new_b);
        let heap = gpu.device_local_heap_bytes();
        if !workspace_fits_in_heap(self.base_gpu_bytes, new_ws_bytes, heap) {
            let limit = heap.saturating_mul(WORKSPACE_HEAP_MARGIN_PCT) / 100;
            let projected = self.base_gpu_bytes.saturating_add(new_ws_bytes);
            let message = format!(
                "Nemotron-3.5-Decision request needs {:.2} GiB workspace for {n_tok} tokens; \
                 projected {:.2} GiB > {:.2} GiB working-set limit (base {:.2} GiB, \
                 {WORKSPACE_HEAP_MARGIN_PCT}% margin)",
                new_ws_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                projected as f64 / (1024.0 * 1024.0 * 1024.0),
                limit as f64 / (1024.0 * 1024.0 * 1024.0),
                self.base_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            return Err(anyhow::Error::new(WorkspaceFitError { message }));
        }
        Ok((new_n, new_segs, new_b))
    }

    /// Preflight every isolated-question group. Return only cuts between groups
    /// and carry the simulated high-water workspace across them.
    pub fn plan_isolated_question_groups(
        &self,
        gpu: &Gpu,
        state_len: usize,
        suffixes: &[&[u32]],
        ctx: usize,
    ) -> Result<Vec<usize>> {
        // Group short questions to amortize weight reads. A long question may
        // exceed this soft pack budget, but only on its own and within --ctx.
        const PACK_TOKENS: usize = 4096;
        let pack_cap = ctx.min(PACK_TOKENS);
        let question_len = |suffix: &[u32]| {
            let len = state_len.saturating_add(suffix.len());
            if len > ctx {
                Err(WorkspaceFitError {
                    message: format!("Nemotron-3.5-Decision question needs {len} tokens, exceeding --ctx {ctx}"),
                })
            } else {
                Ok(len)
            }
        };
        let mut caps = (self.ws.cap_n, self.ws.cap_segs, self.ws.cap_b);
        let mut cuts = Vec::new();
        let mut start = 0;
        while start < suffixes.len() {
            let mut tokens = question_len(suffixes[start])?;
            let mut group_caps = self.checked_workspace_growth(gpu, caps, (tokens, 1, 1))?;
            let mut end = start + 1;
            while end < suffixes.len() {
                let joined = tokens.saturating_add(question_len(suffixes[end])?);
                if joined > pack_cap {
                    break;
                }
                let questions = end + 1 - start;
                let Ok(next_caps) = self.checked_workspace_growth(gpu, caps, (joined, questions, questions)) else {
                    break;
                };
                tokens = joined;
                group_caps = next_caps;
                end += 1;
            }
            if end < suffixes.len() {
                cuts.push(end);
            }
            caps = group_caps;
            start = end;
        }
        Ok(cuts)
    }

    fn clear_state_cache(&mut self) {
        // Drop the suffix graph and release any recorded capture commands that reference cache
        // buffers before the cache itself is released.
        let had = self.state_cache.has_entry();
        self.suffix_ws = None;
        if had {
            self.ws.cached_cmd = None;
            self.ws.cached_key = None;
        }
        self.state_cache.clear();
    }

    /// Enable or disable the in-memory state/K-V cache; disabling evicts any cached entry.
    pub fn set_state_cache_enabled(&mut self, enabled: bool) {
        self.state_cache_enabled = enabled;
        if !enabled {
            self.clear_state_cache();
        }
    }

    /// `(hits, misses)` accumulated by the state/K-V cache since engine construction.
    pub fn state_cache_stats(&self) -> (u64, u64) {
        (self.state_cache.hits, self.state_cache.misses)
    }

    /// Ensure the normal workspace can hold this request. Used by both the uncached path and the
    /// state-only capture pass.
    fn ensure_ws_capacity(&mut self, gpu: &Gpu, n_tok: usize, n_segs: usize, n_ro: usize) -> Result<()> {
        let old = (self.ws.cap_n, self.ws.cap_segs, self.ws.cap_b);
        let new = self.checked_workspace_growth(gpu, old, (n_tok, n_segs, n_ro))?;
        if new == old {
            return Ok(());
        }
        let (old_n, old_segs, old_b) = old;
        let (new_n, new_segs, new_b) = new;
        self.ws.release();
        match NdWorkspace::build(
            gpu,
            &self.cfg,
            &self.keep,
            &self.layers,
            self.i_dummy,
            self.i_tab,
            self.i_inv_freq,
            self.i_out_norm,
            self.yarn_attn_factor,
            new_n,
            new_segs,
            new_b,
            self.use_b256,
        ) {
            Ok(ws) => self.ws = ws,
            Err(err) => {
                match NdWorkspace::build(
                    gpu,
                    &self.cfg,
                    &self.keep,
                    &self.layers,
                    self.i_dummy,
                    self.i_tab,
                    self.i_inv_freq,
                    self.i_out_norm,
                    self.yarn_attn_factor,
                    old_n,
                    old_segs,
                    old_b,
                    self.use_b256,
                ) {
                    Ok(old_ws) => self.ws = old_ws,
                    Err(restore_err) => {
                        return Err(err.context(format!(
                            "also failed to restore previous NdWorkspace: {restore_err:#}"
                        )));
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }

    /// Release the large capture workspace after the state has been cached. Cache hits use only
    /// the small suffix workspace; a later miss or uncached request grows `ws` again through the
    /// fit-guarded path.
    fn reset_ws_initial(&mut self, gpu: &Gpu) -> Result<()> {
        self.ws.release();
        self.ws = NdWorkspace::build(
            gpu,
            &self.cfg,
            &self.keep,
            &self.layers,
            self.i_dummy,
            self.i_tab,
            self.i_inv_freq,
            self.i_out_norm,
            self.yarn_attn_factor,
            WORKSPACE_INITIAL_CAP_N,
            WORKSPACE_CAP_SEGS,
            WORKSPACE_CAP_B,
            self.use_b256,
        )?;
        Ok(())
    }

    fn suffix_workspace_spec(
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        plan: &SharedStatePlan,
    ) -> (usize, usize, usize, usize, u64) {
        let cap_n = workspace_growth_cap(plan.suffix_len, WORKSPACE_INITIAL_CAP_N);
        let cap_segs = plan.suffix_segments.len().next_power_of_two().max(WORKSPACE_CAP_SEGS);
        let cap_b = plan.suffix_readouts.len().next_power_of_two().max(WORKSPACE_CAP_B);
        let kv_rows = plan.state_len.saturating_add(cap_n);
        let bytes = estimate_workspace_bytes(gpu, cfg, cap_n, cap_segs, cap_b)
            .saturating_add(suffix_kv_extra_bytes(cfg, cap_n, kv_rows));
        (cap_n, cap_segs, cap_b, kv_rows, bytes)
    }

    /// Ensure the suffix-only workspace exists and has room for this question set. Returns `false`
    /// when the cache + suffix workspace would exceed the working-set guard.
    fn ensure_suffix_workspace(&mut self, gpu: &Gpu, plan: &SharedStatePlan) -> Result<bool> {
        let (cap_n, cap_segs, cap_b, kv_rows, ws_bytes) =
            Self::suffix_workspace_spec(gpu, &self.cfg, plan);
        let enough = self.suffix_ws.as_ref().is_some_and(|ws| {
            ws.kv_mode == NdKvMode::Suffix
                && ws.cap_n >= plan.suffix_len
                && ws.cap_segs >= plan.suffix_segments.len()
                && ws.cap_b >= plan.suffix_readouts.len()
                && ws.kv_scratch_rows >= plan.state_len.saturating_add(plan.suffix_len)
        });
        if enough {
            return Ok(true);
        }
        let total = self
            .state_cache
            .bytes()
            .saturating_add(self.ws.bytes())
            .saturating_add(ws_bytes);
        if !workspace_fits_in_heap(self.base_gpu_bytes, total, gpu.device_local_heap_bytes()) {
            return Ok(false);
        }
        // Release the old suffix workspace before building the larger one to avoid overlap.
        self.suffix_ws = None;
        let ws = NdWorkspace::build_suffix(
            gpu,
            &self.cfg,
            &self.keep,
            &self.layers,
            self.i_dummy,
            self.i_tab,
            self.i_inv_freq,
            self.i_out_norm,
            self.yarn_attn_factor,
            cap_n,
            cap_segs,
            cap_b,
            kv_rows,
            self.use_b256,
        )?;
        self.suffix_ws = Some(ws);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_in_workspace(
        gpu: &Gpu,
        cfg: &NemotronDecisionConfig,
        emb_bytes: &HostEmbTable,
        emb_canon: Canonical,
        emb_row_bytes: usize,
        emb_scale: f32,
        ws: &mut NdWorkspace,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
        cache: Option<&DecisionStateKvCache>,
    ) -> Result<Vec<f32>> {
        let n_tok = input_ids.len();
        let n_segs = segments.len();
        let n_ro = readout_positions.len();
        let n_embd = cfg.n_embd as usize;
        anyhow::ensure!(
            n_tok <= ws.cap_n && n_segs <= ws.cap_segs && n_ro <= ws.cap_b,
            "workspace capacity mismatch"
        );

        // Dequantize into a bounded host chunk and upload it straight into the existing F32 GPU
        // activation buffer; avoid an n_tok * n_embd host allocation (512 MiB at 32K tokens).
        const EMBED_UPLOAD_CHUNK: usize = 256;
        let emb = emb_bytes.as_bytes();
        let mut h_chunk = vec![0.0f32; EMBED_UPLOAD_CHUNK.min(n_tok) * n_embd];
        for (chunk_idx, ids) in input_ids.chunks(EMBED_UPLOAD_CHUNK).enumerate() {
            let dst = &mut h_chunk[..ids.len() * n_embd];
            for (i, &tid) in ids.iter().enumerate() {
                let r = tid as usize;
                if (r + 1) * emb_row_bytes > emb.len() {
                    bail!("input_id {tid} out of vocabulary bounds");
                }
                let row = &mut dst[i * n_embd..(i + 1) * n_embd];
                dequant_row(emb_canon, &emb[r * emb_row_bytes..(r + 1) * emb_row_bytes], row);
                if emb_scale != 1.0 {
                    for v in row.iter_mut() {
                        *v *= emb_scale;
                    }
                }
            }
            let byte_off = (chunk_idx * EMBED_UPLOAD_CHUNK * n_embd * std::mem::size_of::<f32>()) as u64;
            gpu.write_buf_at(&ws.bufs[ws.h.full], byte_off, bytemuck::cast_slice(dst))?;
        }

        gpu.write_buf(&ws.bufs[ws.pos.full], bytemuck::cast_slice(position_ids))?;
        gpu.write_buf(&ws.bufs[ws.i_segs], bytemuck::cast_slice(segments))?;
        gpu.write_buf(&ws.bufs[ws.i_ro_pos], bytemuck::cast_slice(readout_positions))?;

        let br = if ws.pair_attn { ND_ATTN_PAIRED_BR } else { attn_br() };
        let max_q_tiles = segments
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start).div_ceil(br))
            .max()
            .unwrap_or(1)
            .max(1);
        // The longest run of keys any one segment attends: the state plus that segment's own
        // rows under the default layout, however many segments the request packs. This is the
        // length the attention path is chosen for.
        let max_keys = segments
            .iter()
            .map(|s| s.k0_end.saturating_sub(s.k0_start).saturating_add(s.k1_end.saturating_sub(s.k1_start)))
            .max()
            .unwrap_or(0);

        ws.submit(gpu, cfg, n_tok as u32, max_q_tiles, n_segs as u32, n_ro as u32, max_keys, cache)?;

        let mut ro_f32 = vec![0.0f32; n_ro * n_embd];
        gpu.read_buf(&ws.bufs[ws.i_ro_f32], bytemuck::cast_slice_mut(&mut ro_f32))?;
        Ok(ro_f32)
    }

    /// Try the lossless state-K/V cache for `StateSeesNoQuestions`. Returns `None` when the request
    /// does not match the shared layout or when the cache build/scratch does not fit the 95% guard;
    /// the caller then uses the normal uncached path.
    fn try_eval_shared_cached(
        &mut self,
        gpu: &Gpu,
        plan: &SharedStatePlan,
        input_ids: &[u32],
        position_ids: &[u32],
    ) -> Result<Option<Vec<f32>>> {
        if !cfg!(target_os = "macos") {
            return Ok(None);
        }
        let state_len = plan.state_len;
        let suffix_len = plan.suffix_len;
        if state_len == 0 || suffix_len == 0 {
            return Ok(None);
        }
        if self.state_cache.matches_parts(
            self.state_cache_fingerprint,
            STATE_CACHE_KERNEL_VERSION,
            STATE_CACHE_LAYOUT_SHARED,
            &input_ids[..state_len],
            &position_ids[..state_len],
        ) {
            if !self.ensure_suffix_workspace(gpu, plan)? {
                self.clear_state_cache();
                return Ok(None);
            }
            self.state_cache.record_hit();
            let suffix_ws = self.suffix_ws.as_mut().expect("suffix workspace ensured");
            let hidden = Self::eval_in_workspace(
                gpu,
                &self.cfg,
                &self.emb_bytes,
                self.emb_canon,
                self.emb_row_bytes,
                self.emb_scale,
                suffix_ws,
                &input_ids[state_len..],
                &position_ids[state_len..],
                &plan.suffix_segments,
                &plan.suffix_readouts,
                Some(&self.state_cache),
            )?;
            return Ok(Some(hidden));
        }

        // Single-entry cache: a different state evicts the old entry before the fit check.
        self.clear_state_cache();
        let key = StateCacheKey {
            fingerprint: self.state_cache_fingerprint,
            kernel_version: STATE_CACHE_KERNEL_VERSION,
            layout: STATE_CACHE_LAYOUT_SHARED,
            state_ids: input_ids[..state_len].to_vec(),
            state_positions: position_ids[..state_len].to_vec(),
        };
        let cache_bytes = DecisionStateKvCache::cache_bytes(&self.cfg, state_len);
        let capture_cap = workspace_growth_cap(state_len, self.ws.cap_n);
        let capture_ws_bytes =
            estimate_workspace_bytes(gpu, &self.cfg, capture_cap, self.ws.cap_segs, self.ws.cap_b);
        let (_, _, _, _, suffix_ws_bytes) = Self::suffix_workspace_spec(gpu, &self.cfg, plan);
        if !state_cache_build_fits(
            self.base_gpu_bytes,
            cache_bytes,
            capture_ws_bytes,
            suffix_ws_bytes,
            gpu.device_local_heap_bytes(),
        ) {
            return Ok(None);
        }

        self.ensure_ws_capacity(gpu, state_len, 1, 1)?;
        if let Err(err) = self.state_cache.allocate(gpu, &self.cfg, key, state_len) {
            self.clear_state_cache();
            return Err(err);
        }
        let state_segments = [DecisionSegment::new(0, state_len as u32, 0, state_len as u32, 0, 0)];
        let state_ro = [(state_len - 1) as u32];
        let captured = Self::eval_in_workspace(
            gpu,
            &self.cfg,
            &self.emb_bytes,
            self.emb_canon,
            self.emb_row_bytes,
            self.emb_scale,
            &mut self.ws,
            &input_ids[..state_len],
            &position_ids[..state_len],
            &state_segments,
            &state_ro,
            Some(&self.state_cache),
        );
        if let Err(err) = captured {
            self.clear_state_cache();
            return Err(err);
        }
        if let Err(err) = self.reset_ws_initial(gpu) {
            self.clear_state_cache();
            return Err(err);
        }
        if !self.ensure_suffix_workspace(gpu, plan)? {
            self.clear_state_cache();
            return Ok(None);
        }
        let suffix_ws = self.suffix_ws.as_mut().expect("suffix workspace ensured");
        let hidden = Self::eval_in_workspace(
            gpu,
            &self.cfg,
            &self.emb_bytes,
            self.emb_canon,
            self.emb_row_bytes,
            self.emb_scale,
            suffix_ws,
            &input_ids[state_len..],
            &position_ids[state_len..],
            &plan.suffix_segments,
            &plan.suffix_readouts,
            Some(&self.state_cache),
        );
        match hidden {
            Ok(hidden) => Ok(Some(hidden)),
            Err(err) => {
                self.clear_state_cache();
                Err(err)
            }
        }
    }

    /// Run bidirectional transformer forward pass on GPU and return RMS-normalized
    /// hidden states `[readout_positions.len(), n_embd]` in F32.
    pub fn eval_readout_hidden(
        &mut self,
        gpu: &Gpu,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<f32>> {
        let n_tok = input_ids.len();
        let n_segs = segments.len();
        let n_ro = readout_positions.len();
        anyhow::ensure!(n_tok > 0, "input_ids must not be empty");
        anyhow::ensure!(position_ids.len() == n_tok, "position_ids length mismatch");
        anyhow::ensure!(n_segs > 0, "segments must not be empty");
        anyhow::ensure!(n_ro > 0, "readout_positions must not be empty");

        if cfg!(target_os = "macos") && self.state_cache_enabled {
            if let Some(plan) = detect_shared_state_plan(input_ids, position_ids, segments, readout_positions) {
                if let Some(hidden) = self.try_eval_shared_cached(gpu, &plan, input_ids, position_ids)? {
                    return Ok(hidden);
                }
            } else {
                // Any non-shared packing (default, StateSeesAllQuestions) stays uncached and evicts.
                self.clear_state_cache();
            }
        } else if cfg!(target_os = "macos") {
            self.clear_state_cache();
        }

        self.ensure_ws_capacity(gpu, n_tok, n_segs, n_ro)?;
        Self::eval_in_workspace(
            gpu,
            &self.cfg,
            &self.emb_bytes,
            self.emb_canon,
            self.emb_row_bytes,
            self.emb_scale,
            &mut self.ws,
            input_ids,
            position_ids,
            segments,
            readout_positions,
            None,
        )
    }

    /// Evaluate logits against a preloaded F32 candidate weight matrix `[n_cand, n_embd]`.
    pub fn eval_readout_candidate_logits(
        &mut self,
        gpu: &Gpu,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
        candidate_weights_f32: &[f32],
        n_cand: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let n_embd = self.cfg.n_embd as usize;
        anyhow::ensure!(
            candidate_weights_f32.len() == n_cand * n_embd,
            "candidate_weights_f32 length mismatch"
        );
        let hidden = self.eval_readout_hidden(gpu, input_ids, position_ids, segments, readout_positions)?;
        let n_ro = readout_positions.len();
        let mut out = Vec::with_capacity(n_ro);
        for b in 0..n_ro {
            let x = &hidden[b * n_embd..(b + 1) * n_embd];
            let mut logits = Vec::with_capacity(n_cand);
            for c in 0..n_cand {
                let w = &candidate_weights_f32[c * n_embd..(c + 1) * n_embd];
                let mut acc = 0.0f32;
                for k in 0..n_embd {
                    acc += x[k] * w[k];
                }
                logits.push(acc);
            }
            out.push(logits);
        }
        Ok(out)
    }

    /// Full-vocabulary F32 logit evaluation (used by parity tests).
    pub fn eval_readout_full_logits(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let n_vocab = self.cfg.vocab_size as usize;
        let all_ids: Vec<u32> = (0..n_vocab as u32).collect();
        let weights = read_decision_output_rows(g, &self.cfg, &all_ids)?;
        self.eval_readout_candidate_logits(
            gpu,
            input_ids,
            position_ids,
            segments,
            readout_positions,
            &weights,
            n_vocab,
        )
    }
}

#[cfg(test)]
mod state_cache_real_tests {
    use super::*;
    use crate::nemotron_decision::{pack_decision_batch, DecisionAttnLayoutKind};
    use gguf::Gguf;
    use sidecar::Sidecar;
    use std::path::PathBuf;
    use std::time::Instant;

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn dot_logits(hidden: &[f32], weights: &[f32], n_ro: usize, n_cand: usize, n_embd: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n_ro * n_cand);
        for b in 0..n_ro {
            let x = &hidden[b * n_embd..(b + 1) * n_embd];
            for c in 0..n_cand {
                let w = &weights[c * n_embd..(c + 1) * n_embd];
                let mut acc = 0.0f32;
                for k in 0..n_embd {
                    acc += x[k] * w[k];
                }
                out.push(acc);
            }
        }
        out
    }

    /// Ignored by default. Set `LUNATIC_DECISION_REAL_GGUF` (and optional
    /// `LUNATIC_DECISION_STATE_TEST_TOKENS`, default 32768) to verify raw bit parity of
    /// full-pass vs state-only-captured K/V and fresh vs suffix-only hidden/logits.
    #[test]
    #[ignore = "requires a real Nemotron-3.5-Decision GGUF + .qsc via LUNATIC_DECISION_REAL_GGUF"]
    fn real_shared_state_cache_bit_parity() -> Result<()> {
        let Ok(path) = std::env::var("LUNATIC_DECISION_REAL_GGUF") else {
            return Ok(());
        };
        let path = PathBuf::from(path);
        let state_len: usize = std::env::var("LUNATIC_DECISION_STATE_TEST_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32768);
        let t0 = Instant::now();
        let g = Gguf::open(&path)?;
        let cfg = NemotronDecisionConfig::from_gguf(&g)?;
        let sc = Sidecar::open(&path.with_extension("qsc"))?;
        let gpu = Gpu::new()?;
        let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
        let vocab = cfg.vocab_size as usize;
        let state: Vec<u32> = (0..state_len)
            .map(|i| ((i * 37 + 11) % (vocab - 100) + 1) as u32)
            .collect();
        let q_tokens: usize = std::env::var("LUNATIC_DECISION_STATE_TEST_Q_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24);
        let q1_ids: Vec<u32> = (0..q_tokens)
            .map(|i| ((i * 17 + 3) % (vocab - 100) + 1) as u32)
            .collect();
        let q1: Vec<Vec<u32>> = vec![q1_ids.clone()];
        let q8: Vec<Vec<u32>> = (0..8)
            .map(|qi| {
                if qi == 0 {
                    q1_ids.clone()
                } else {
                    (0..q_tokens)
                        .map(|i| ((qi * 97 + i * 13 + 5) % (vocab - 100) + 1) as u32)
                        .collect()
                }
            })
            .collect();
        let q8_refs: Vec<&[u32]> = q8.iter().map(Vec::as_slice).collect();
        let q1_refs: Vec<&[u32]> = q1.iter().map(Vec::as_slice).collect();
        let (ids8, pos8, segs8, ros8) =
            pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state, &q8_refs);
        let (ids1, pos1, segs1, ros1) =
            pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state, &q1_refs);
        let cand_ids = [1u32, 2, 3];
        let cand_w = read_decision_output_rows(&g, &cfg, &cand_ids)?;
        let n_embd = cfg.n_embd as usize;

        // Full-pass reference Q8, capturing the state rows' full-pass K/V into a separate cache.
        engine.ensure_ws_capacity(&gpu, ids8.len(), segs8.len(), ros8.len())?;
        let mut full_cache = DecisionStateKvCache::new();
        full_cache.allocate(
            &gpu,
            &cfg,
            StateCacheKey {
                fingerprint: engine.state_cache_fingerprint,
                kernel_version: STATE_CACHE_KERNEL_VERSION,
                layout: STATE_CACHE_LAYOUT_SHARED,
                state_ids: Vec::new(),
                state_positions: Vec::new(),
            },
            state_len,
        )?;
        let fresh_q8 = NemotronDecisionGpu::eval_in_workspace(
            &gpu,
            &engine.cfg,
            &engine.emb_bytes,
            engine.emb_canon,
            engine.emb_row_bytes,
            engine.emb_scale,
            &mut engine.ws,
            &ids8,
            &pos8,
            &segs8,
            &ros8,
            Some(&full_cache),
        )?;
        let fresh_q8_logits = dot_logits(&fresh_q8, &cand_w, ros8.len(), cand_ids.len(), n_embd);

        let kvd = cfg.kv_dim() as usize;
        let per_layer = (state_len * (kvd / 2)) * 4;
        let spool = std::env::var("LUNATIC_DECISION_STATE_TEST_SPOOL")
            .map(|v| v != "0")
            .unwrap_or(state_len > 70_000);
        let spool_path = std::env::temp_dir().join(format!("nd-state-kv-{}-{state_len}.bin", std::process::id()));
        let mut full_cache = Some(full_cache);
        if spool {
            use std::io::{BufWriter, Write};
            let f = std::fs::File::create(&spool_path)?;
            let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
            let mut tmp = vec![0u8; per_layer];
            for l in 0..cfg.n_layer as usize {
                let fc = full_cache.as_ref().unwrap();
                gpu.read_buf(fc.layer_k(l), &mut tmp)?;
                w.write_all(&tmp)?;
                gpu.read_buf(fc.layer_v(l), &mut tmp)?;
                w.write_all(&tmp)?;
            }
            w.flush()?;
            drop(w);
            full_cache = None;
        }

        let skip_q1 = std::env::var("LUNATIC_DECISION_STATE_TEST_SKIP_Q1")
            .map(|v| v != "0")
            .unwrap_or(false);
        // Fresh Q1 full pass (uncached path). For large states the Q1 segment is the first
        // question of the fresh Q8 pass, so its readout is already fresh; assert they are
        // bit-identical at smaller sizes and allow reusing it for the 100K run.
        let fresh_q1 = if skip_q1 {
            fresh_q8[..n_embd].to_vec()
        } else {
            let fresh_q1 = NemotronDecisionGpu::eval_in_workspace(
                &gpu,
                &engine.cfg,
                &engine.emb_bytes,
                engine.emb_canon,
                engine.emb_row_bytes,
                engine.emb_scale,
                &mut engine.ws,
                &ids1,
                &pos1,
                &segs1,
                &ros1,
                None,
            )?;
            assert!(
                bits_eq(&fresh_q1, &fresh_q8[..n_embd]),
                "Q1 standalone fresh readout differs from first Q8 readout"
            );
            fresh_q1
        };
        let fresh_q1_logits = dot_logits(&fresh_q1, &cand_w, ros1.len(), cand_ids.len(), n_embd);

        // Cached build (miss) then hit for the same Q8 packing, followed by a Q1 hit.
        engine.set_state_cache_enabled(true);
        let first_q8 = engine.eval_readout_hidden(&gpu, &ids8, &pos8, &segs8, &ros8)?;
        let hit_q8 = engine.eval_readout_hidden(&gpu, &ids8, &pos8, &segs8, &ros8)?;
        let hit_q1 = engine.eval_readout_hidden(&gpu, &ids1, &pos1, &segs1, &ros1)?;
        let first_q8_logits = dot_logits(&first_q8, &cand_w, ros8.len(), cand_ids.len(), n_embd);
        let hit_q8_logits = dot_logits(&hit_q8, &cand_w, ros8.len(), cand_ids.len(), n_embd);
        let hit_q1_logits = dot_logits(&hit_q1, &cand_w, ros1.len(), cand_ids.len(), n_embd);
        assert!(bits_eq(&fresh_q8, &first_q8), "Q8 cache-build hidden differs from fresh full pass");
        assert!(bits_eq(&fresh_q8, &hit_q8), "Q8 cache-hit hidden differs from fresh full pass");
        assert!(bits_eq(&fresh_q1, &hit_q1), "Q1 cache-hit hidden differs from fresh full pass");
        assert!(bits_eq(&fresh_q8_logits, &first_q8_logits), "Q8 cache-build logits differ");
        assert!(bits_eq(&fresh_q8_logits, &hit_q8_logits), "Q8 cache-hit logits differ");
        assert!(bits_eq(&fresh_q1_logits, &hit_q1_logits), "Q1 cache-hit logits differ");
        assert_eq!(engine.state_cache_stats(), (2, 1));

        // Direct byte comparison of every layer's state-only captured K/V against the full pass.
        let mut cache_k = vec![0u8; per_layer];
        let mut cache_v = vec![0u8; per_layer];
        let mut full_k = vec![0u8; per_layer];
        let mut full_v = vec![0u8; per_layer];
        let mut mismatched_layers = 0usize;
        let mut spool_reader = if full_cache.is_none() {
            use std::io::BufReader;
            let f = std::fs::File::open(&spool_path)?;
            Some(BufReader::with_capacity(8 * 1024 * 1024, f))
        } else {
            None
        };
        for l in 0..cfg.n_layer as usize {
            gpu.read_buf(engine.state_cache.layer_k(l), &mut cache_k)?;
            gpu.read_buf(engine.state_cache.layer_v(l), &mut cache_v)?;
            if let Some(fc) = full_cache.as_ref() {
                gpu.read_buf(fc.layer_k(l), &mut full_k)?;
                gpu.read_buf(fc.layer_v(l), &mut full_v)?;
            } else {
                use std::io::Read;
                let r = spool_reader.as_mut().unwrap();
                r.read_exact(&mut full_k)?;
                r.read_exact(&mut full_v)?;
            }
            if cache_k != full_k || cache_v != full_v {
                mismatched_layers += 1;
                if mismatched_layers <= 4 {
                    let kdiff = cache_k.iter().zip(full_k.iter()).filter(|(a, b)| a != b).count();
                    let vdiff = cache_v.iter().zip(full_v.iter()).filter(|(a, b)| a != b).count();
                    eprintln!("layer {l}: K differing bytes {kdiff}/{per_layer}, V differing bytes {vdiff}/{per_layer}");
                }
            }
        }
        drop(spool_reader);
        if spool {
            let _ = std::fs::remove_file(&spool_path);
        }
        assert_eq!(
            mismatched_layers, 0,
            "state-only captured K/V differs from full-pass K/V in {mismatched_layers} layers"
        );
        println!(
            "real state cache bit parity ok: state_len={state_len} q8_tokens={} q1_tokens={} layers={} elapsed={:.1}s cache_bytes={:.2}GiB spool={spool} skip_q1={skip_q1}",
            ids8.len(),
            ids1.len(),
            cfg.n_layer,
            t0.elapsed().as_secs_f64(),
            engine.state_cache.bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(())
    }
}


#[cfg(test)]
mod fit_tests {
    use super::{workspace_fits_in_heap, WORKSPACE_HEAP_MARGIN_PCT};

    #[test]
    fn workspace_fit_guard_allows_exact_margin_and_rejects_over_limit() {
        let heap = 100u64 * 1024 * 1024 * 1024;
        let limit = heap * WORKSPACE_HEAP_MARGIN_PCT / 100;
        assert!(workspace_fits_in_heap(0, limit, heap));
        assert!(!workspace_fits_in_heap(0, limit + 1, heap));
        assert!(workspace_fits_in_heap(limit / 2, limit - limit / 2, heap));
        assert!(!workspace_fits_in_heap(limit / 2, limit - limit / 2 + 1, heap));
        // Initial load uses the same predicate: base over the margin must reject before serving.
        assert!(!workspace_fits_in_heap(limit + 1, 0, heap));
        // Unknown heap skips the guard rather than rejecting valid loads.
        assert!(workspace_fits_in_heap(u64::MAX, u64::MAX, 0));
    }

    #[test]
    fn state_cache_build_fit_counts_cache_capture_and_suffix_together() {
        use super::state_cache_build_fits;

        let heap = 100u64 * 1024 * 1024 * 1024;
        let limit = heap * WORKSPACE_HEAP_MARGIN_PCT / 100;
        let cache = 1_000_000u64;
        let capture = 2_000_000u64;
        let suffix = 3_000_000u64;
        let base = limit - cache - capture - suffix;
        assert!(state_cache_build_fits(base, cache, capture, suffix, heap));
        assert!(!state_cache_build_fits(base + 1, cache, capture, suffix, heap));
        assert!(!state_cache_build_fits(base, cache, capture, suffix + 1, heap));
        assert!(state_cache_build_fits(base, cache, capture, suffix, 0));
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn workspace_fit_guard_uses_bounded_tile_at_growth_boundary() {
        use super::{
            estimate_workspace_bytes_for_dims, workspace_growth_cap, WORKSPACE_CAP_B,
            WORKSPACE_CAP_SEGS, WORKSPACE_INITIAL_CAP_N,
        };

        const MIB: u64 = 1 << 20;
        let fits = |tokens| {
            let cap = workspace_growth_cap(tokens, WORKSPACE_INITIAL_CAP_N);
            let workspace = estimate_workspace_bytes_for_dims(
                cap, WORKSPACE_CAP_SEGS, WORKSPACE_CAP_B, 4096, 4096, 1024, 14_336, false, false,
            );
            workspace_fits_in_heap(4600 * MIB, workspace, 5250 * MIB)
        };
        // 387.5 MiB for scratch: the last flat cap is too large, the first tiled cap
        // fits, then full-context buffers eventually consume the remaining budget.
        assert!(!fits(2048));
        assert!(fits(2049));
        assert!(!fits(4096));
    }

    #[test]
    fn m1_defaults_select_copies_and_paired_attention_while_other_chips_stay_opt_in() {
        use super::{decision_f16_copies_default, decision_paired_default};

        assert!(decision_f16_copies_default("Apple M1", 12 << 30));
        assert!(!decision_f16_copies_default("Apple M1", 6 << 30));
        assert!(!decision_f16_copies_default("Apple M1", 0));
        assert!(decision_f16_copies_default("Apple M2 Ultra", 0));
        assert!(decision_f16_copies_default("Apple M5 Ultra", 0));
        for other in ["Apple M1 Pro", "Apple M1 Max", "Apple M1 Ultra", "Apple M2", "Apple M4 Max", "Apple M6"] {
            assert!(!decision_f16_copies_default(other, 64 << 30), "unexpected copy default for {other}");
        }
        assert_eq!(decision_paired_default("Apple M1"), cfg!(target_os = "macos"));
        for other in ["Apple M1 Pro", "Apple M1 Max", "Apple M2 Air", "Apple M2 Ultra", "Apple M4 Max", "Apple M5 Ultra"] {
            assert!(!decision_paired_default(other), "unexpected paired default for {other}");
        }
    }
}
