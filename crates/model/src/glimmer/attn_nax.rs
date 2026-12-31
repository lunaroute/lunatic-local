//! Apple10+ Metal 4 NAX FlashAttention & Split-KV Tree-Masked FlashDecoding for Glimmer 1.5
//! (Target GQA-16 `32Q/2KV` and DFlash-2 Draft GQA-4 `32Q/8KV`, `D = 128`, FP16 and Q8_0 KV).

use anyhow::Result;
use vk::{Buf, Gpu, Item, Pipe};

const ATTN_NAX_MSL: &str = include_str!("attn_nax.metal");

pub(super) const SWA_VERIFY_SPLITS: u32 = 4;
pub(super) const GLOBAL_VERIFY_SPLITS: u32 = 8;
pub(super) const SWA_DECODE_SPLITS: u32 = 16;
pub(super) const GLOBAL_DECODE_SPLITS: u32 = 32;
pub(super) const DRAFT_SPLITS: u32 = 4;
pub(super) const MAX_PARTIAL_SLOTS: u32 = 16 * 48; // covers N=1 SPLITS=32 (32) and N=48 SPLITS=16 (768)

fn global_verify_splits() -> u32 {
    std::env::var("LUNATIC_GLIMMER_GLOBAL_VSPLITS")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&v| matches!(v, 2 | 4 | 8 | 16))
        .unwrap_or(GLOBAL_VERIFY_SPLITS)
}

pub(super) fn attn_nax_enabled(gpu: &Gpu) -> bool {
    gpu.has_metal4()
        && gpu.has_nax()
        && !matches!(
            std::env::var("LUNATIC_GLIMMER_ATTN_NAX").ok().as_deref(),
            Some("0" | "false" | "off")
        )
}

#[allow(clippy::too_many_arguments)]
fn compile_pipe(
    gpu: &Gpu,
    op: u32,
    kv_q8: bool,
    kv_paged: bool,
    is_local: bool,
    gqa: u32,
    m_tile: u32,
    splits: u32,
    gated: bool,
    batched: bool,
    bufs: &[&Buf],
) -> Result<Pipe> {
    let q8 = u32::from(kv_q8);
    let pg = u32::from(kv_paged);
    let loc = u32::from(is_local);
    let gt = u32::from(gated);
    let bt = u32::from(batched);
    let lx = if op == 1 { 32 } else { 128 };
    let src = format!(
        "#define ATTN_OP {op}\n#define KV_Q8 {q8}\n#define KV_PAGED {pg}\n#define ATTN_LOCAL {loc}\n#define ATTN_GQA {gqa}\n#define ATTN_M {m_tile}\n#define ATTN_SPLITS {splits}\n#define ATTN_GATED {gt}\n#define ATTN_BATCHED {bt}\n{ATTN_NAX_MSL}"
    );
    gpu.native_pipe(&src, bufs, 32, lx)
}

/// Target GQA-16 (`32Q/2KV`) NAX attention pipelines bound to one layer's KV cache.
pub(super) struct TargetAttnNax {
    decode_short: Pipe,         // M=16, SPLITS=1 (N=1 short, Segmented, and n<=32 Causal)
    decode_split1: Pipe,        // M=16, SPLITS=16 (SWA) or 32 (Global)
    decode_split2: Pipe,        // Reduce for decode_split1
    verify_split1: Pipe,        // M=32, SPLITS=4 (SWA) or 8 (Global, tunable) (N=2..32 Tree verify)
    verify_split2: Pipe,        // Reduce for verify_split1
    prefill: Pipe,              // M=32, SPLITS=1 exact online softmax (N=33..256 Causal)
    prefill_fast: Option<Pipe>, // M=32, SPLITS=1 ATTN_OP=2 lazy-reference fast prefill (N > 256, KV_PAGED=1)
    decode_splits: u32,
    verify_splits: u32,
    kv_q8: bool,
    kv_paged: bool,
}

impl TargetAttnNax {
    pub(super) fn supports_segmented(&self) -> bool {
        !self.kv_q8 || self.kv_paged
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_prefill_fast(
        gpu: &Gpu,
        q: &Buf,
        cache: &Buf,
        gate: &Buf,
        out: &Buf,
        frame: &Buf,
        kv_q8: bool,
        kv_paged: bool,
        is_local: bool,
    ) -> Result<Pipe> {
        let direct = [q, cache, gate, out, frame];
        let op = if kv_paged { 2 } else { 0 };
        compile_pipe(gpu, op, kv_q8, kv_paged, if kv_paged { is_local } else { false }, 16, 32, 1, true, false, &direct)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &Gpu,
        q: &Buf,
        cache: &Buf,
        gate: &Buf,
        out: &Buf,
        p_out: &Buf,
        p_stats: &Buf,
        frame: &Buf,
        kv_q8: bool,
        kv_paged: bool,
        is_local: bool,
    ) -> Result<Self> {
        let decode_splits = if is_local { SWA_DECODE_SPLITS } else { GLOBAL_DECODE_SPLITS };
        let verify_splits = if is_local { SWA_VERIFY_SPLITS } else { global_verify_splits() };
        let direct = [q, cache, gate, out, frame];
        let s1 = [q, cache, p_out, p_stats, frame];
        let s2 = [p_out, p_stats, gate, out, frame];
        let prefill_fast = if kv_paged {
            Some(compile_pipe(gpu, 2, kv_q8, true, is_local, 16, 32, 1, true, false, &direct)?)
        } else {
            None
        };
        // SWA (window=2048) runs faster with exact ATTN_OP=0 (no initial raise or scalar tree loop);
        // Global layers (up to 256K) use lean zero-cross_kv ATTN_OP=3.
        let verify_op = if kv_paged && !is_local { 3 } else { 0 };
        Ok(Self {
            decode_short: compile_pipe(gpu, 0, kv_q8, kv_paged, false, 16, 16, 1, true, false, &direct)?,
            decode_split1: compile_pipe(gpu, 0, kv_q8, kv_paged, false, 16, 16, decode_splits, true, false, &s1)?,
            decode_split2: compile_pipe(gpu, 1, false, false, false, 16, 16, decode_splits, true, false, &s2)?,
            verify_split1: compile_pipe(gpu, verify_op, kv_q8, kv_paged, if verify_op == 3 { is_local } else { false }, 16, 32, verify_splits, true, false, &s1)?,
            verify_split2: compile_pipe(gpu, 1, false, false, false, 16, 32, verify_splits, true, false, &s2)?,
            prefill: compile_pipe(gpu, 0, kv_q8, kv_paged, false, 16, 32, 1, true, false, &direct)?,
            prefill_fast,
            decode_splits,
            verify_splits,
            kv_q8,
            kv_paged,
        })
    }

    pub(super) fn push_items<'a>(
        &'a self,
        params: &'a [u32; 8],
        n: u32,
        mode: super::AttnMode,
        use_split_kv: bool,
        barrier: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        let heads = params[0];
        let kv_heads = params[1];
        if mode == super::AttnMode::Segmented {
            debug_assert!(self.supports_segmented(), "Segmented TargetAttnNax requires FP16 or paged INT8 KV");
            // One token per TG (M=16, SPLITS=1) guarantees exact per-token determinism
            // (BAT = 0.00000000 across segment permutations and bit-identical 2-token decode).
            out.push(Item::Dispatch2(
                &self.decode_short,
                bytemuck::cast_slice(params),
                n,
                kv_heads,
                barrier,
            ));
            return;
        }
        if n == 1 {
            if use_split_kv {
                out.push(Item::Dispatch2(
                    &self.decode_split1,
                    bytemuck::cast_slice(params),
                    1,
                    kv_heads * self.decode_splits,
                    true,
                ));
                out.push(Item::Dispatch2(
                    &self.decode_split2,
                    bytemuck::cast_slice(params),
                    heads,
                    1,
                    barrier,
                ));
            } else {
                out.push(Item::Dispatch2(
                    &self.decode_short,
                    bytemuck::cast_slice(params),
                    1,
                    kv_heads,
                    barrier,
                ));
            }
        } else if n <= 32 && mode == super::AttnMode::Causal && (!self.kv_q8 || self.kv_paged) {
            // For non-speculative short prompt tails (n <= 32, FP16 KV), use 1 token/TG (SPLITS=1)
            // so `eval_logits` and `eval_logits_batch` (Segmented) execute identical reductions
            // (zero INT8 q4ku rounding divergence across 52 layers).
            out.push(Item::Dispatch2(
                &self.decode_short,
                bytemuck::cast_slice(params),
                n,
                kv_heads,
                barrier,
            ));
        } else if n <= 32 {
            out.push(Item::Dispatch2(
                &self.verify_split1,
                bytemuck::cast_slice(params),
                n.div_ceil(2),
                kv_heads * self.verify_splits,
                true,
            ));
            out.push(Item::Dispatch2(
                &self.verify_split2,
                bytemuck::cast_slice(params),
                heads,
                n,
                barrier,
            ));
        } else {
            let ring = params[2];
            let window = params[3];
            // ATTN_OP == 2's `plain` loop uses single subtraction wrap for SWA (`ring_pages >= 4`).
            let pipe = if n > 256 && (window == 0 || ring >= 128) {
                self.prefill_fast.as_ref().unwrap_or(&self.prefill)
            } else {
                &self.prefill
            };
            out.push(Item::Dispatch2(
                pipe,
                bytemuck::cast_slice(params),
                n.div_ceil(2),
                kv_heads,
                barrier,
            ));
        }
    }
}

/// DFlash-2 Draft GQA-4 (`32Q/8KV`, non-causal, ungated, FP16 KV) NAX attention pipelines.
pub(super) struct DraftAttnNax {
    split1: Pipe, // M=32, SPLITS=4 (8 tokens x 4 Q heads = 32 rows per TG)
    split2: Pipe, // Reduce (ungated)
}

impl DraftAttnNax {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &Gpu,
        q: &Buf,
        cache: &Buf,
        out: &Buf,
        p_out: &Buf,
        p_stats: &Buf,
        frame: &Buf,
    ) -> Result<Self> {
        let s1 = [q, cache, p_out, p_stats, frame];
        let s2 = [p_out, p_stats, q, out, frame]; // buffer(2) unused when ATTN_GATED=0
        Ok(Self {
            split1: compile_pipe(gpu, 0, false, false, true, 4, 32, DRAFT_SPLITS, false, false, &s1)?,
            split2: compile_pipe(gpu, 1, false, false, true, 4, 32, DRAFT_SPLITS, false, false, &s2)?,
        })
    }

    pub(super) fn push_items<'a>(
        &'a self,
        params: &'a [u32; 8],
        n: u32,
        barrier: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        let heads = params[0];
        let kv_heads = params[1];
        out.push(Item::Dispatch2(
            &self.split1,
            bytemuck::cast_slice(params),
            n.div_ceil(8),
            kv_heads * DRAFT_SPLITS,
            true,
        ));
        out.push(Item::Dispatch2(
            &self.split2,
            bytemuck::cast_slice(params),
            heads,
            n,
            barrier,
        ));
    }
}

/// Multi-slot batched Target GQA-16 (`32Q/2KV`) NAX attention pipelines (only compiled when `slots > 1`).
pub(super) struct TargetAttnNaxBatch {
    decode_split1: Pipe, // M=16, SPLITS=decode_splits (1 tok/TG per active slot)
    decode_split2: Pipe, // Reduce for decode_split1
    verify_split1: Pipe, // M=32, SPLITS=verify_splits (up to 2 toks/TG per tile, total_rows <= 48)
    verify_split2: Pipe, // Reduce for verify_split1
    verify_direct: Pipe, // M=32, SPLITS=1 (SWA batched tree-verify fast path when num_tiles*kv >= 20)
    prefill: Pipe,       // M=32, SPLITS=1 (ragged multi-slot Causal prefill, ATTN_OP=2 when KV_PAGED=1)
    decode_splits: u32,
    verify_splits: u32,
    kv_q8: bool,
    kv_paged: bool,
}

impl TargetAttnNaxBatch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &Gpu,
        q: &Buf,
        cache: &Buf,
        gate: &Buf,
        out: &Buf,
        p_out: &Buf,
        p_stats: &Buf,
        frame: &Buf,
        batch_meta: &Buf,
        kv_q8: bool,
        kv_paged: bool,
        is_local: bool,
    ) -> Result<Self> {
        let decode_splits = if is_local { SWA_DECODE_SPLITS } else { GLOBAL_DECODE_SPLITS };
        let verify_splits = if is_local { SWA_VERIFY_SPLITS } else { global_verify_splits() };
        let direct = [q, cache, gate, out, frame, batch_meta];
        let s1 = [q, cache, p_out, p_stats, frame, batch_meta];
        let s2 = [p_out, p_stats, gate, out, frame];
        let prefill_op = if kv_paged { 2 } else { 0 };
        let verify_op = if kv_paged && !is_local { 3 } else { 0 };
        Ok(Self {
            decode_split1: compile_pipe(gpu, 0, kv_q8, kv_paged, false, 16, 16, decode_splits, true, true, &s1)?,
            decode_split2: compile_pipe(gpu, 1, false, false, false, 16, 16, decode_splits, true, false, &s2)?,
            verify_split1: compile_pipe(gpu, verify_op, kv_q8, kv_paged, if verify_op == 3 { is_local } else { false }, 16, 32, verify_splits, true, true, &s1)?,
            verify_split2: compile_pipe(gpu, 1, false, false, false, 16, 32, verify_splits, true, false, &s2)?,
            verify_direct: compile_pipe(gpu, 0, kv_q8, kv_paged, false, 16, 32, 1, true, true, &direct)?,
            prefill: compile_pipe(gpu, prefill_op, kv_q8, kv_paged, if prefill_op == 2 { is_local } else { false }, 16, 32, 1, true, true, &direct)?,
            decode_splits,
            verify_splits,
            kv_q8,
            kv_paged,
        })
    }

    pub(super) fn push_decode<'a>(
        &'a self,
        params: &'a [u32; 8],
        num_tiles: u32,
        total_rows: u32,
        barrier: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        let heads = params[0];
        let kv_heads = params[1];
        out.push(Item::Dispatch2(
            &self.decode_split1,
            bytemuck::cast_slice(params),
            num_tiles,
            kv_heads * self.decode_splits,
            true,
        ));
        out.push(Item::Dispatch2(
            &self.decode_split2,
            bytemuck::cast_slice(params),
            heads,
            total_rows,
            barrier,
        ));
    }

    pub(super) fn push_verify<'a>(
        &'a self,
        params: &'a [u32; 8],
        num_tiles: u32,
        total_rows: u32,
        barrier: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        let heads = params[0];
        let kv_heads = params[1];
        let is_local = params[3] != 0;
        // For SWA layers (window=2048), once num_tiles * kv_heads >= 20 TGs we already saturate
        // all GPU cores: direct SPLITS=1 avoids 39 Pass-2 reductions & partial DRAM round-trips.
        if is_local && (!self.kv_q8 || self.kv_paged) && num_tiles * kv_heads >= 20 {
            out.push(Item::Dispatch2(
                &self.verify_direct,
                bytemuck::cast_slice(params),
                num_tiles,
                kv_heads,
                barrier,
            ));
            return;
        }
        out.push(Item::Dispatch2(
            &self.verify_split1,
            bytemuck::cast_slice(params),
            num_tiles,
            kv_heads * self.verify_splits,
            true,
        ));
        out.push(Item::Dispatch2(
            &self.verify_split2,
            bytemuck::cast_slice(params),
            heads,
            total_rows,
            barrier,
        ));
    }

    pub(super) fn push_prefill<'a>(
        &'a self,
        params: &'a [u32; 8],
        num_tiles: u32,
        barrier: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        let kv_heads = params[1];
        let ring = params[2];
        let window = params[3];
        let pipe = if num_tiles > 128 && (window == 0 || ring >= 128) {
            &self.prefill
        } else {
            &self.verify_direct
        };
        out.push(Item::Dispatch2(
            pipe,
            bytemuck::cast_slice(params),
            num_tiles,
            kv_heads,
            barrier,
        ));
    }
}

/// Multi-slot batched DFlash-2 Draft GQA-4 (`32Q/8KV`, non-causal, ungated) NAX attention pipelines.
pub(super) struct DraftAttnNaxBatch {
    split1: Pipe,
    split2: Pipe,
}

impl DraftAttnNaxBatch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &Gpu,
        q: &Buf,
        cache: &Buf,
        out: &Buf,
        p_out: &Buf,
        p_stats: &Buf,
        frame: &Buf,
        batch_meta: &Buf,
    ) -> Result<Self> {
        let s1 = [q, cache, p_out, p_stats, frame, batch_meta];
        let s2 = [p_out, p_stats, q, out, frame];
        Ok(Self {
            split1: compile_pipe(gpu, 0, false, false, true, 4, 32, DRAFT_SPLITS, false, true, &s1)?,
            split2: compile_pipe(gpu, 1, false, false, true, 4, 32, DRAFT_SPLITS, false, false, &s2)?,
        })
    }

    pub(super) fn push_items<'a>(
        &'a self,
        params: &'a [u32; 8],
        num_tiles: u32,
        total_rows: u32,
        barrier: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        let heads = params[0];
        let kv_heads = params[1];
        out.push(Item::Dispatch2(
            &self.split1,
            bytemuck::cast_slice(params),
            num_tiles,
            kv_heads * DRAFT_SPLITS,
            true,
        ));
        out.push(Item::Dispatch2(
            &self.split2,
            bytemuck::cast_slice(params),
            heads,
            total_rows,
            barrier,
        ));
    }
}
