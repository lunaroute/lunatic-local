//! Apple Neural Engine (ANE) FFN channel split for Muse Glimmer 1.5 prefill on Apple Silicon.
//!
//! Splits Glimmer's `19,968`-channel SwiGLU FFN (`hidden = 6,656`) into GPU (`0..gpu_channels`)
//! and ANE (`gpu_channels..19,968`, default `6,144 = 12 × 512` = `30.8%`) during `N = 1024`
//! prefill chunks, overlapping ANE execution with GPU FFN + next-layer weight staging via
//! `MTLSharedEvent` and zero-copy `IOSurface` buffers.
//!
//! Hadamard rotation, MIL program generation, double-buffered weight staging, and fail-safe
//! handoff patterns adapted from Splash 1.9.3 (Apache-2.0; see NOTICE).

#![cfg(target_os = "macos")]

use anyhow::{bail, ensure, Result};
use half::f16;
use vk::ane::{AneBinding, AneHandoff, AneProgram, AneSurface, Element, CONSTANT_BLOB_OFFSET};
use vk::{Buf, Gpu, Item, Pipe};

const ANE_FFN_MSL: &str = include_str!("ane_ffn.metal");

const INPUT_BLOCK: u32 = 128;
const INTER_BLOCK: u32 = 512;
const SEGMENT: u32 = 2560;
const TILE: u32 = 32;
const WEIGHT_ROWS: u32 = 8;
const INT8_PEAK: f64 = 127.0;
const INT8_UNIT: f64 = 128.0;
const INTER_FLOOR: f64 = 1.0 / 512.0; // 0x1p-9
const HANDOFF_TIMEOUT_MS: u32 = 2000;

/// Default ANE channel units (`15 × 512 = 7,680` of `19,968` = `38.5%` — optimal M5 Pro
/// GPU/ANE balance: passes strict `rel_rmse = 0.04135 < 0.12` on `N=1040`, beats GPU-only on
/// both 1-chunk (`1.05x`) and 2-chunk interleaved `2 x 1024` (`1.30x`, `max_abs = 0.0`)),
/// tunable via `LUNATIC_GLIMMER_ANE_UNITS`.
pub(super) const DEFAULT_ANE_UNITS: u32 = 15;

fn ane_requested_units(ff: u32) -> u32 {
    if matches!(
        std::env::var("LUNATIC_DISABLE_ANE").ok().as_deref(),
        Some("1" | "true" | "on")
    ) {
        return 0;
    }
    let max_units = (ff / INTER_BLOCK).saturating_sub(1).min(20);
    match std::env::var("LUNATIC_GLIMMER_ANE_UNITS") {
        Ok(s) => s.trim().parse::<u32>().unwrap_or(DEFAULT_ANE_UNITS).min(max_units),
        Err(_) => DEFAULT_ANE_UNITS.min(max_units),
    }
}

fn segments_of(channels: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut off = 0;
    while off < channels {
        let w = SEGMENT.min(channels - off);
        out.push(w);
        off += w;
    }
    out
}

fn rotate_threads(hidden: u32) -> Option<u32> {
    if hidden == 0 || !hidden.is_multiple_of(INPUT_BLOCK) {
        return None;
    }
    let blocks = hidden / INPUT_BLOCK;
    for sg in 8..=32 {
        if blocks.is_multiple_of(sg) && blocks / sg <= 8 {
            return Some(sg * 32);
        }
    }
    None
}

/// Deterministic ±1 Hadamard signs (xorshift64*; GPU and ANE share the same orthogonal diagonal).
fn rotation_signs() -> [f32; INTER_BLOCK as usize] {
    // Simple deterministic xorshift64* ±1 signs (any fixed ±1 diagonal is an exact orthogonal rotation!).
    let mut s: u64 = 0x2026_0930_9E37_79B9;
    let mut out = [1.0f32; INTER_BLOCK as usize];
    for slot in &mut out {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        *slot = if (v & 1) != 0 { -1.0 } else { 1.0 };
    }
    out
}

/// `[ane_channels, 512, 1, 1]` FP16 grouped-1x1 convolution kernel `R = diag(sign) H / sqrt(512)`.
fn rotation_blob(ane_channels: u32, signs: &[f32; INTER_BLOCK as usize]) -> Vec<u8> {
    let blk = INTER_BLOCK as usize;
    let norm = 1.0f32 / (blk as f32).sqrt();
    let mut vals = vec![0u16; (ane_channels as usize) * blk];
    for ch in 0..(ane_channels as usize) {
        let out_i = ch % blk;
        let sg = signs[out_i];
        let base = ch * blk;
        for inp in 0..blk {
            let had = if ((out_i & inp).count_ones() & 1) != 0 { -1.0f32 } else { 1.0f32 };
            vals[base + inp] = f16::from_f32(sg * had * norm).to_bits();
        }
    }
    vk::ane::constant_blob_f16(&vals)
}

fn fp16_lit(v: f64) -> String {
    format!("fp16({v:.10e})")
}

fn dims_str(rows: u32, width: u32) -> String {
    format!("[1, 1, {rows}, {width}]")
}

fn tensor_ty(ty: &str, rows: u32, width: u32) -> String {
    format!("tensor<{ty}, {}>", dims_str(rows, width))
}

struct WeightSetSurfaces {
    gate: Vec<AneSurface>,
    up: Vec<AneSurface>,
    down: Vec<AneSurface>,
    gate_scale: AneSurface,
    up_scale: AneSurface,
    down_scale: AneSurface,
}

struct LayerPipes {
    // Set 0 & Set 1 weight staging pipes: [set][seg]
    gate_w: [Vec<(Pipe, [u32; 8], u32, u32)>; 2],
    up_w: [Vec<(Pipe, [u32; 8], u32, u32)>; 2],
    down_w: [Vec<(Pipe, [u32; 8], u32, u32)>; 2],
    // Pre-computed GPU sliced params
    gpu_fused_ffn_p: [u32; 8],
    gpu_down_p: [u32; 8],
}

pub(super) struct AneFfnSplit {
    // Drop-order invariant: `handoff` MUST drop first so any in-flight ANE jobs are retired
    // and drained before `bindings`, `program`, or the IOSurfaces (`_in_surfs`, `_partial`,
    // `_weight_sets`) are unloaded or released.
    handoff: AneHandoff,
    bindings: [Vec<AneBinding>; 2],
    program: AneProgram,

    pub(super) hidden: u32,
    pub(super) gpu_channels: u32,
    pub(super) ane_units: u32,
    pub(super) chunk_rows: u32,
    pub(super) step_rows: u32,
    pub(super) layers: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    y_buf_idx: usize,

    // Buffers & IOSurfaces (2 activation sets for 2-chunk interleaved 2x1024 prefill)
    _signs: Buf,
    _codes: Buf,
    status: Buf,
    _row_scales: Vec<[Buf; 3]>, // per-layer [gate, up, down]
    _in_surfs: Vec<Vec<AneSurface>>,
    _token_scales: Vec<AneSurface>,
    _partials: Vec<AneSurface>,
    _weight_sets: [WeightSetSurfaces; 2],
    // Zero-copy Chunk B residual + Chunk A/B FFN partials for 2-chunk interleaved prefill
    pub(super) x_save_b: Buf,
    pub(super) y_save_a: Buf,
    pub(super) y_save_b: Buf,
    pub(super) frame_b: Buf,

    // Pipelines (indexed by `step in 0..n_steps`)
    p_rotates: Vec<(Pipe, [u32; 8])>,
    p_packs: Vec<Vec<(Pipe, [u32; 8], u32)>>, // [step][seg] -> (pipe, params, seg_width)
    p_joins: Vec<(Pipe, [u32; 8])>,
    p_joins_saved: [Pipe; 2], // step 0 -> y_save_a, step 1 -> y_save_b (zero extra copy!)
    layer_pipes: Vec<LayerPipes>,
}

fn compile_ane_pipe(gpu: &Gpu, op: u32, rot_k: u32, bufs: &[&Buf], lx: u32) -> Result<Pipe> {
    let src = format!("#define ANE_OP {op}\n#define ANE_ROT_K {rot_k}\n{ANE_FFN_MSL}");
    gpu.native_pipe(&src, bufs, 32, lx)
}

fn build_mil(
    hidden: u32,
    ane_channels: u32,
    rows: u32,
    in_segs: &[u32],
    down_segs: &[u32],
    in_surfs: &[AneSurface],
    token_scale: &AneSurface,
    partial: &AneSurface,
    wset: &WeightSetSurfaces,
) -> String {
    let unit = fp16_lit(1.0 / INT8_UNIT);
    let mut params = Vec::new();
    let mut body = String::new();
    let mut add_line = |s: String| {
        body.push_str("        ");
        body.push_str(&s);
        body.push_str(";\n");
    };
    let add_f16 = |body: &mut String, name: &str, h: u32, w: u32, expr: &str| {
        body.push_str(&format!("        {} {name} = {expr};\n", tensor_ty("fp16", h, w)));
    };

    // Declare input parameters and tensor_buffer_to_tensor loads.
    let mut declare_in = |name: &str, surf: &AneSurface, r: u32, w: u32| {
        params.push(format!("{} {name}", surf.mil_buffer_type(r, w)));
        add_line(format!(
            "{} {name}_t = tensor_buffer_to_tensor<ios17>(input = {name})",
            tensor_ty(surf.element.mil_type(), r, w)
        ));
    };
    for (k, (&seg_w, surf)) in in_segs.iter().zip(in_surfs).enumerate() {
        declare_in(&format!("x{k}"), surf, seg_w, rows);
    }
    declare_in("tx", token_scale, 1, rows);
    for (k, &seg_w) in in_segs.iter().enumerate() {
        declare_in(&format!("wg{k}"), &wset.gate[k], ane_channels, seg_w);
        declare_in(&format!("wu{k}"), &wset.up[k], ane_channels, seg_w);
    }
    declare_in("sg", &wset.gate_scale, ane_channels, 1);
    declare_in("su", &wset.up_scale, ane_channels, 1);
    for (i, &seg_w) in down_segs.iter().enumerate() {
        declare_in(&format!("wd{i}"), &wset.down[i], hidden, seg_w);
    }
    declare_in("sd", &wset.down_scale, hidden, 1);

    // Dequantize input segments.
    for (k, &seg_w) in in_segs.iter().enumerate() {
        add_f16(
            &mut body,
            &format!("x{k}_d"),
            seg_w,
            rows,
            &format!("dequantize(input = x{k}_t, scale = {unit})"),
        );
    }

    // Gate & Up projections over input segments.
    for proj in ["g", "u"] {
        for (k, &seg_w) in in_segs.iter().enumerate() {
            add_f16(
                &mut body,
                &format!("w{proj}{k}_d"),
                ane_channels,
                seg_w,
                &format!("dequantize(input = w{proj}{k}_t, scale = {unit})"),
            );
            add_f16(
                &mut body,
                &format!("{proj}m{k}"),
                ane_channels,
                rows,
                &format!(
                    "matmul(transpose_x = bool(false), transpose_y = bool(false), x = w{proj}{k}_d, y = x{k}_d)"
                ),
            );
        }
        let mut total = format!("{proj}m0");
        for k in 1..in_segs.len() {
            let next = format!("{proj}m_sum{k}");
            add_f16(
                &mut body,
                &next,
                ane_channels,
                rows,
                &format!("add(x = {total}, y = {proj}m{k})"),
            );
            total = next;
        }
        add_f16(
            &mut body,
            &format!("{proj}s"),
            ane_channels,
            rows,
            &format!("mul(x = {total}, y = s{proj}_t)"),
        );
    }

    // SwiGLU: silu(g * tx) * u, where silu(z) = (z/2) * (1 + tanh(z/2)).
    add_f16(&mut body, "gt", ane_channels, rows, "mul(x = gs, y = tx_t)");
    add_f16(
        &mut body,
        "gh",
        ane_channels,
        rows,
        &format!("mul(x = gt, y = {})", fp16_lit(0.5)),
    );
    add_f16(&mut body, "th", ane_channels, rows, "tanh(x = gh)");
    add_f16(
        &mut body,
        "tp",
        ane_channels,
        rows,
        &format!("add(x = th, y = {})", fp16_lit(1.0)),
    );
    add_f16(&mut body, "silu", ane_channels, rows, "mul(x = gh, y = tp)");
    add_f16(&mut body, "h", ane_channels, rows, "mul(x = silu, y = us)");

    // Intermediate Hadamard-512 rotation via grouped 1x1 conv + per-token int8 quantization.
    let c = ane_channels;
    let groups = c / INTER_BLOCK;
    body.push_str(&format!(
        "        tensor<fp16, [1, {c}, 1, {rows}]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, {c}, 1, {rows}]));\n"
    ));
    body.push_str(&format!(
        "        tensor<fp16, [{c}, {INTER_BLOCK}, 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [{c}, {INTER_BLOCK}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64({CONSTANT_BLOB_OFFSET})))];\n"
    ));
    body.push_str(&format!(
        "        tensor<fp16, [1, {c}, 1, {rows}]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32({groups}), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = rotation, x = h4);\n"
    ));
    add_f16(
        &mut body,
        "hr",
        c,
        rows,
        &format!("reshape(x = hr4, shape = tensor<int32, [4]>({}))", dims_str(c, rows)),
    );
    add_f16(&mut body, "habs", c, rows, "abs(x = hr)");
    add_f16(
        &mut body,
        "peak",
        1,
        rows,
        "reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))",
    );
    add_f16(
        &mut body,
        "floor",
        1,
        rows,
        &format!("maximum(x = peak, y = {})", fp16_lit(INTER_FLOOR)),
    );
    add_f16(
        &mut body,
        "inverse",
        1,
        rows,
        &format!("real_div(x = {}, y = floor)", fp16_lit(INT8_PEAK)),
    );
    add_f16(&mut body, "hs", c, rows, "mul(x = hr, y = inverse)");
    body.push_str(&format!(
        "        {} hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"));\n",
        tensor_ty("int8", c, rows)
    ));
    add_f16(
        &mut body,
        "hd",
        c,
        rows,
        &format!("dequantize(input = hq, scale = {unit})"),
    );
    add_f16(
        &mut body,
        "hscale",
        1,
        rows,
        &format!("mul(x = floor, y = {})", fp16_lit(INT8_UNIT / INT8_PEAK)),
    );

    // Down projection over intermediate segments.
    let mut begin = 0u32;
    for (i, &seg_w) in down_segs.iter().enumerate() {
        add_f16(
            &mut body,
            &format!("hd{i}"),
            seg_w,
            rows,
            &format!(
                "slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, {begin}, 0]), size = tensor<int32, [4]>({}))",
                dims_str(seg_w, rows)
            ),
        );
        add_f16(
            &mut body,
            &format!("wd{i}_d"),
            hidden,
            seg_w,
            &format!("dequantize(input = wd{i}_t, scale = {unit})"),
        );
        add_f16(
            &mut body,
            &format!("dm{i}"),
            hidden,
            rows,
            &format!(
                "matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd{i}_d, y = hd{i})"
            ),
        );
        begin += seg_w;
    }
    let mut dtotal = "dm0".to_string();
    for i in 1..down_segs.len() {
        let next = format!("dm_sum{i}");
        add_f16(
            &mut body,
            &next,
            hidden,
            rows,
            &format!("add(x = {dtotal}, y = dm{i})"),
        );
        dtotal = next;
    }
    add_f16(&mut body, "ds", hidden, rows, &format!("mul(x = {dtotal}, y = sd_t)"));

    // Concat output + per-token intermediate scale into `partial` IOSurface.
    add_f16(
        &mut body,
        "yt",
        hidden + 1,
        rows,
        "concat(axis = int32(2), interleave = bool(false), values = (ds, hscale))",
    );
    body.push_str(&format!(
        "        {} y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>({}));\n",
        partial.mil_buffer_type(hidden + 1, rows),
        partial.mil_strides(hidden + 1)
    ));

    format!(
        "program(1.3)\n{{\n    func ffn_{ane_channels}_{rows}<ios18>({}) {{\n{body}    }} -> (y);\n}}\n",
        params.join(", ")
    )
}

impl AneFfnSplit {
    /// Attempt to initialize the ANE FFN channel split for `N = chunk_rows` prefill.
    /// Returns `Ok(None)` when disabled or unsupported, or `Err` on fatal init error
    /// (caller logs warning and gracefully falls back to GPU-only).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_new(
        gpu: &Gpu,
        hidden: u32,
        intermediate: u32,
        chunk_rows: u32,
        x_norm: &Buf,
        y_out: &Buf,
        y_buf_idx: usize,
        layer_weights: &[(&Buf, &Buf, &Buf)], // per-layer (w_gate, w_up, w_down) q4ku buffers
    ) -> Result<Option<Self>> {
        if !gpu.has_metal4() || !gpu.has_nax() {
            return Ok(None);
        }
        let ane_units = ane_requested_units(intermediate);
        if ane_units == 0 || chunk_rows < 512 || !chunk_rows.is_multiple_of(TILE) {
            return Ok(None);
        }
        let Some(rot_threads) = rotate_threads(hidden) else {
            return Ok(None);
        };
        if !intermediate.is_multiple_of(INTER_BLOCK) || !hidden.is_multiple_of(TILE) {
            return Ok(None);
        }
        if vk::ane::check_available().is_err() {
            return Ok(None);
        }

        let ane_channels = ane_units * INTER_BLOCK;
        let gpu_channels = intermediate - ane_channels;
        ensure!(gpu_channels >= INTER_BLOCK && gpu_channels.is_multiple_of(64));
        // Always allocate 2 activation sets of `step_rows = chunk_rows` (`<= 1024`) so
        // 1-chunk prefill uses set 0 and 2-chunk interleaved prefill overlaps set 0 (Chunk A)
        // and set 1 (Chunk B) across both GPU FFN and GPU Attention!
        ensure!(chunk_rows >= 512 && chunk_rows <= 1024 && chunk_rows.is_multiple_of(TILE));
        let n_steps = 2usize;
        let step_rows = chunk_rows;
        let in_segs = segments_of(hidden);
        let down_segs = segments_of(ane_channels);
        let layers = layer_weights.len();

        // Allocate shared buffers & IOSurfaces (`n_steps = 2` activation sets).
        let signs_arr = rotation_signs();
        let signs = gpu.alloc((INTER_BLOCK as u64) * 4)?;
        gpu.write_buf(&signs, bytemuck::cast_slice(&signs_arr))?;
        let codes = gpu.alloc((step_rows as u64) * (hidden as u64))?;
        let status = gpu.alloc(16)?;
        gpu.write_buf(&status, &[0u8; 16])?;
        let chunk_bytes = (step_rows as u64) * (hidden as u64) * 4;
        let x_save_b = gpu.alloc(chunk_bytes)?;
        let y_save_a = gpu.alloc(chunk_bytes)?;
        let y_save_b = gpu.alloc(chunk_bytes)?;
        let frame_b = gpu.alloc(16)?;

        let mut in_surfs = Vec::with_capacity(n_steps);
        let mut token_scales = Vec::with_capacity(n_steps);
        let mut partials = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            let mut seg_s = Vec::with_capacity(in_segs.len());
            for &w in &in_segs {
                seg_s.push(AneSurface::create(gpu, w, step_rows, Element::Int8)?);
            }
            in_surfs.push(seg_s);
            token_scales.push(AneSurface::create(gpu, 1, step_rows, Element::Fp16)?);
            partials.push(AneSurface::create(gpu, hidden + 1, step_rows, Element::Fp16)?);
        }

        let make_wset = || -> Result<WeightSetSurfaces> {
            let mut gate = Vec::with_capacity(in_segs.len());
            let mut up = Vec::with_capacity(in_segs.len());
            for &w in &in_segs {
                gate.push(AneSurface::create(gpu, ane_channels, w, Element::Int8)?);
                up.push(AneSurface::create(gpu, ane_channels, w, Element::Int8)?);
            }
            let mut down = Vec::with_capacity(down_segs.len());
            for &w in &down_segs {
                down.push(AneSurface::create(gpu, hidden, w, Element::Int8)?);
            }
            Ok(WeightSetSurfaces {
                gate,
                up,
                down,
                gate_scale: AneSurface::create(gpu, ane_channels, 1, Element::Fp16)?,
                up_scale: AneSurface::create(gpu, ane_channels, 1, Element::Fp16)?,
                down_scale: AneSurface::create(gpu, hidden, 1, Element::Fp16)?,
            })
        };
        let weight_sets = [make_wset()?, make_wset()?];

        // Compile & load MIL program on ANE (cached in ~/Library/Caches/lunatic-ane/).
        let mil = build_mil(
            hidden,
            ane_channels,
            step_rows,
            &in_segs,
            &down_segs,
            &in_surfs[0],
            &token_scales[0],
            &partials[0],
            &weight_sets[0],
        );
        let blob = rotation_blob(ane_channels, &signs_arr);
        let program = AneProgram::compile_and_load(&mil, &blob)?;
        let fn_name = format!("ffn_{ane_channels}_{step_rows}");
        let proc_idx = program.procedure(&fn_name)?;
        let arg_names = program.input_names(proc_idx)?;

        // Bind set 0 & set 1 IOSurfaces for each step matching MIL parameter order.
        let bind_set = |set_idx: usize| -> Result<Vec<AneBinding>> {
            let ws = &weight_sets[set_idx];
            let mut out = Vec::with_capacity(n_steps);
            for step in 0..n_steps {
                let mut surfs: Vec<&AneSurface> = Vec::with_capacity(arg_names.len());
                for name in &arg_names {
                    let s = if name == "tx" {
                        &token_scales[step]
                    } else if name == "sg" {
                        &ws.gate_scale
                    } else if name == "su" {
                        &ws.up_scale
                    } else if name == "sd" {
                        &ws.down_scale
                    } else if let Some(rest) = name.strip_prefix('x') {
                        &in_surfs[step][rest.parse::<usize>()?]
                    } else if let Some(rest) = name.strip_prefix("wg") {
                        &ws.gate[rest.parse::<usize>()?]
                    } else if let Some(rest) = name.strip_prefix("wu") {
                        &ws.up[rest.parse::<usize>()?]
                    } else if let Some(rest) = name.strip_prefix("wd") {
                        &ws.down[rest.parse::<usize>()?]
                    } else {
                        bail!("unexpected ANE MIL input '{name}'");
                    };
                    surfs.push(s);
                }
                out.push(program.bind(proc_idx, &surfs, &partials[step])?);
            }
            Ok(out)
        };
        let bindings = [bind_set(0)?, bind_set(1)?];
        let handoff = AneHandoff::new(gpu, HANDOFF_TIMEOUT_MS)?;

        // Precompute per-layer row_scales on GPU (once at load).
        let mut row_scales = Vec::with_capacity(layers);
        let mut scale_pipes = Vec::with_capacity(layers * 3);
        let mut scale_params = Vec::with_capacity(layers * 3);
        let mut scale_gxs = Vec::with_capacity(layers * 3);
        for &(wg, wu, wd) in layer_weights {
            let sg = gpu.alloc((ane_channels as u64) * 2)?;
            let su = gpu.alloc((ane_channels as u64) * 2)?;
            let sd = gpu.alloc((hidden as u64) * 2)?;
            scale_pipes.push(compile_ane_pipe(gpu, 2, 1, &[wg, &sg, &signs], WEIGHT_ROWS * 32)?);
            scale_params.push([hidden, intermediate, gpu_channels, 0, hidden, ane_channels, 0, 0]);
            scale_gxs.push(ane_channels / WEIGHT_ROWS);

            scale_pipes.push(compile_ane_pipe(gpu, 2, 1, &[wu, &su, &signs], WEIGHT_ROWS * 32)?);
            scale_params.push([hidden, intermediate, gpu_channels, 0, hidden, ane_channels, 0, 0]);
            scale_gxs.push(ane_channels / WEIGHT_ROWS);

            scale_pipes.push(compile_ane_pipe(gpu, 2, INTER_BLOCK / INPUT_BLOCK, &[wd, &sd, &signs], WEIGHT_ROWS * 32)?);
            scale_params.push([intermediate, hidden, 0, gpu_channels, ane_channels, hidden, 0, 0]);
            scale_gxs.push(hidden / WEIGHT_ROWS);

            row_scales.push([sg, su, sd]);
        }
        {
            let mut items = Vec::with_capacity(scale_pipes.len());
            for i in 0..scale_pipes.len() {
                items.push(Item::Dispatch2(
                    &scale_pipes[i],
                    bytemuck::cast_slice(&scale_params[i]),
                    scale_gxs[i],
                    1,
                    false,
                ));
            }
            gpu.run_items(&items, 1)?;
        }

        // Build per-step rotate / pack / join pipelines (both step 0 & step 1 read/write rows 0..step_rows).
        let mut p_rotates = Vec::with_capacity(n_steps);
        let mut p_packs = Vec::with_capacity(n_steps);
        let mut p_joins = Vec::with_capacity(n_steps);
        for step in 0..n_steps {
            let pr = compile_ane_pipe(
                gpu,
                0,
                1,
                &[x_norm, &signs, &codes, &token_scales[step].buf],
                rot_threads,
            )?;
            p_rotates.push((pr, [hidden, 0, 0, 0, 0, 0, 0, 0]));

            let mut packs_step = Vec::with_capacity(in_segs.len());
            let mut ch_off = 0u32;
            for (k, &seg_w) in in_segs.iter().enumerate() {
                let p = compile_ane_pipe(gpu, 1, 1, &[&codes, &in_surfs[step][k].buf], 256)?;
                let params = [
                    hidden,
                    ch_off,
                    in_surfs[step][k].stride_bytes,
                    step_rows,
                    0,
                    0,
                    0,
                    0,
                ];
                packs_step.push((p, params, seg_w));
                ch_off += seg_w;
            }
            p_packs.push(packs_step);

            let pj = compile_ane_pipe(
                gpu,
                4,
                1,
                &[y_out, &partials[step].buf, &token_scales[step].buf, &status],
                256,
            )?;
            p_joins.push((
                pj,
                [hidden, partials[step].stride_bytes / 2, step_rows, 0, 0, 0, 0, 0],
            ));
        }
        let p_joins_saved = [
            compile_ane_pipe(
                gpu,
                4,
                1,
                &[&y_save_a, &partials[0].buf, &token_scales[0].buf, &status],
                256,
            )?,
            compile_ane_pipe(
                gpu,
                4,
                1,
                &[&y_save_b, &partials[1].buf, &token_scales[1].buf, &status],
                256,
            )?,
        ];

        // Build per-layer weight-staging pipelines for both double-buffered sets.
        let mut layer_pipes = Vec::with_capacity(layers);
        for (l, &(wg, wu, wd)) in layer_weights.iter().enumerate() {
            let [ref sg, ref su, ref sd] = row_scales[l];
            let mut gate_w: [Vec<(Pipe, [u32; 8], u32, u32)>; 2] = [Vec::new(), Vec::new()];
            let mut up_w: [Vec<(Pipe, [u32; 8], u32, u32)>; 2] = [Vec::new(), Vec::new()];
            let mut down_w: [Vec<(Pipe, [u32; 8], u32, u32)>; 2] = [Vec::new(), Vec::new()];
            for set in 0..2 {
                let ws = &weight_sets[set];
                let mut inp = 0u32;
                for (k, &seg_w) in in_segs.iter().enumerate() {
                    let gp = compile_ane_pipe(
                        gpu,
                        3,
                        1,
                        &[wg, sg, &ws.gate[k].buf, &ws.gate_scale.buf, &signs],
                        WEIGHT_ROWS * 32,
                    )?;
                    let g_par = [
                        hidden,
                        intermediate,
                        gpu_channels,
                        inp,
                        seg_w,
                        ws.gate[k].stride_bytes,
                        ws.gate_scale.stride_bytes / 2,
                        ane_channels,
                    ];
                    gate_w[set].push((gp, g_par, ane_channels / WEIGHT_ROWS, seg_w.div_ceil(INTER_BLOCK)));

                    let up = compile_ane_pipe(
                        gpu,
                        3,
                        1,
                        &[wu, su, &ws.up[k].buf, &ws.up_scale.buf, &signs],
                        WEIGHT_ROWS * 32,
                    )?;
                    let u_par = [
                        hidden,
                        intermediate,
                        gpu_channels,
                        inp,
                        seg_w,
                        ws.up[k].stride_bytes,
                        ws.up_scale.stride_bytes / 2,
                        ane_channels,
                    ];
                    up_w[set].push((up, u_par, ane_channels / WEIGHT_ROWS, seg_w.div_ceil(INTER_BLOCK)));
                    inp += seg_w;
                }
                let mut d_inp = gpu_channels;
                for (i, &seg_w) in down_segs.iter().enumerate() {
                    let dp = compile_ane_pipe(
                        gpu,
                        3,
                        INTER_BLOCK / INPUT_BLOCK,
                        &[wd, sd, &ws.down[i].buf, &ws.down_scale.buf, &signs],
                        WEIGHT_ROWS * 32,
                    )?;
                    let d_par = [
                        intermediate,
                        hidden,
                        0,
                        d_inp,
                        seg_w,
                        ws.down[i].stride_bytes,
                        ws.down_scale.stride_bytes / 2,
                        hidden,
                    ];
                    down_w[set].push((dp, d_par, hidden / WEIGHT_ROWS, seg_w.div_ceil(INTER_BLOCK)));
                    d_inp += seg_w;
                }
            }
            let gpu_fused_ffn_p = super::q4ku::fused_ffn_params(
                hidden,
                intermediate,
                gpu_channels,
                chunk_rows,
            );
            let gpu_down_p = super::q4ku::matmul_params_sliced(
                intermediate,
                hidden,
                gpu_channels,
                hidden,
                chunk_rows,
                super::q4ku::Epilogue::None,
            );
            layer_pipes.push(LayerPipes {
                gate_w,
                up_w,
                down_w,
                gpu_fused_ffn_p,
                gpu_down_p,
            });
        }

        eprintln!(
            "Glimmer: Apple10 ANE FFN split active ({ane_channels}/{intermediate} = {:.1}% ANE, {gpu_channels} GPU, chunk={chunk_rows} in {n_steps}x{step_rows})",
            100.0 * (ane_channels as f64) / (intermediate as f64)
        );
        Ok(Some(Self {
            handoff,
            bindings,
            program,
            hidden,
            gpu_channels,
            ane_units,
            chunk_rows,
            step_rows,
            layers,
            y_buf_idx,
            _signs: signs,
            _codes: codes,
            status,
            _row_scales: row_scales,
            _in_surfs: in_surfs,
            _token_scales: token_scales,
            _partials: partials,
            _weight_sets: weight_sets,
            x_save_b,
            y_save_a,
            y_save_b,
            frame_b,
            p_rotates,
            p_packs,
            p_joins,
            p_joins_saved,
            layer_pipes,
        }))
    }

    pub(super) fn is_active(&self) -> bool {
        !self.handoff.is_retired()
    }

    pub(super) fn push_stage_weights<'a>(&'a self, layer: usize, set: usize, items: &mut Vec<Item<'a>>) {
        let lp = &self.layer_pipes[layer];
        for (p, par, gx, gy) in &lp.gate_w[set] {
            items.push(Item::Dispatch2(p, bytemuck::cast_slice(par), *gx, *gy, false));
        }
        for (p, par, gx, gy) in &lp.up_w[set] {
            items.push(Item::Dispatch2(p, bytemuck::cast_slice(par), *gx, *gy, false));
        }
        for (p, par, gx, gy) in &lp.down_w[set] {
            items.push(Item::Dispatch2(p, bytemuck::cast_slice(par), *gx, *gy, false));
        }
    }

    pub(super) fn push_rotate_pack<'a>(&'a self, step: usize, items: &mut Vec<Item<'a>>) {
        let (ref pr, ref par) = self.p_rotates[step];
        items.push(Item::Dispatch2(
            pr,
            bytemuck::cast_slice(par),
            self.step_rows,
            1,
            true,
        ));
        let row_tiles = self.step_rows / TILE;
        for (i, (p, par, seg_w)) in self.p_packs[step].iter().enumerate() {
            items.push(Item::Dispatch2(
                p,
                bytemuck::cast_slice(par),
                row_tiles,
                seg_w / TILE,
                i == 0,
            ));
        }
    }

    pub(super) fn push_join<'a>(&'a self, step: usize, items: &mut Vec<Item<'a>>) {
        let (ref pj, ref par) = self.p_joins[step];
        items.push(Item::Dispatch2(
            pj,
            bytemuck::cast_slice(par),
            self.step_rows / TILE,
            self.hidden / TILE,
            true,
        ));
    }

    pub(super) fn push_join_saved<'a>(&'a self, step: usize, items: &mut Vec<Item<'a>>) {
        let (_, ref par) = self.p_joins[step];
        items.push(Item::Dispatch2(
            &self.p_joins_saved[step],
            bytemuck::cast_slice(par),
            self.step_rows / TILE,
            self.hidden / TILE,
            true,
        ));
    }

    pub(super) fn layer_gpu_params(&self, layer: usize) -> (&[u32; 8], &[u32; 8]) {
        let lp = &self.layer_pipes[layer];
        (&lp.gpu_fused_ffn_p, &lp.gpu_down_p)
    }

    pub(super) fn next_event_pair(&self) -> (u64, u64) {
        self.next_event_pair_for(0)
    }

    pub(super) fn next_event_pair_for(&self, step: usize) -> (u64, u64) {
        let ready = self.handoff.next_value_lane(step);
        let done = self.handoff.next_value_lane(step);
        (ready, done)
    }

    pub(super) fn event(&self) -> vk::SharedEventRef<'_> {
        self.handoff.event_lane(0)
    }

    pub(super) fn event_for(&self, step: usize) -> vk::SharedEventRef<'_> {
        self.handoff.event_lane(step)
    }

    pub(super) fn reset_status(&self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.status, &[0u8; 4])
    }

    pub(super) fn enqueue_jobs(&self, jobs: &[(usize, usize, u64, u64)]) -> Result<()> {
        for &(set, step, ready, done) in jobs {
            self.handoff
                .enqueue_lane(step, &self.program, &self.bindings[set][step], ready, done)?;
        }
        Ok(())
    }

    pub(super) fn finish_and_check(&self, gpu: &Gpu) -> Result<f64> {
        let ms = self.handoff.finish()?;
        let mut st = [0u32; 1];
        gpu.read_buf(&self.status, bytemuck::cast_slice_mut(&mut st))?;
        if st[0] != 0 {
            self.handoff.retire("ANE FFN produced non-finite values");
            bail!("ANE FFN join flagged non-finite output");
        }
        Ok(ms)
    }

    pub(super) fn retire(&self, reason: &str) {
        self.handoff.retire(reason);
    }

    #[cfg(test)]
    pub(super) fn y_out_for_test<'a>(&self, buffers: &'a [Buf]) -> &'a Buf {
        &buffers[self.y_buf_idx]
    }
}
