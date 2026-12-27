//! Native zero-`cuBLAS` NVIDIA CUDA engine and 48 kHz vocoder for **Caramel-2** (`naklecha/caramel-2`).
//!
//! - Model weights (`model.safetensors`, ~2.16 GiB BF16) are uploaded directly to VRAM with
//!   load-time fused `qkv` (`[2560, H]`) and `gate_up` (`[2*I, H]`) projections (zero extra VRAM).
//! - Vocoder weights (`vocoder.safetensors`, ~240 MiB F32) run in pure FP32 (`>115 dB` SNR vs MLX)
//!   with repacked multi-phase `ConvTranspose1d` weights (`[stride, C_out, 2*C_in]`) and GPU-resident
//!   causal history buffers for bit-identical streaming vs buffered decoding.

use crate::params::TtsOpArgs;
use crate::runtime::{
    copy_dtod_async, copy_uva_async, memset_zero_async, Context, Device, DeviceBuffer, Event,
    Graph, GraphExec, HostMappedBuffer, Kernels, LaunchConfig, Stream,
};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use model::caramel::config::{plan as plan_request, Plan};
use model::caramel::cpu::{
    batch_patch_budget, inject_or_draw_noise, CaramelRequest, CaramelResult, CaramelStop,
    CaramelTiming, DecodedTake,
};
use model::caramel::master::{find_ffmpeg, master_audio, TARGET_LUFS};
use model::caramel::model::CaramelModel;
use model::caramel::score::{score_candidates, ScoreCandidate};
use model::caramel::tables::{self, FlowSchedule};
use model::caramel::tokenize::CaramelTokenizer;
use model::caramel::weights::CaramelWeights;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

/// Maximum 25 Hz frames decoded per vocoder submission (64 frames = 2.56 s = 122,880 samples).
/// Peak ping-pong size: 3 × 122,880 × 32 × 4 B ≈ 45 MiB.
const MAX_VOC_FRAMES: usize = 64;
const VOC_PING_FLOATS: usize = MAX_VOC_FRAMES * 1920 * 32 + 2048 * 4;

struct VocUnitOffs {
    a0: usize,
    w1: usize,
    b1: usize,
    dil: usize,
    pad: usize,
    a2: usize,
    w3: usize,
    b3: usize,
    hist: usize,
}

struct VocBlockOffs {
    sr_scale: usize,
    sr_bias: usize,
    up_a: usize,
    up_w: usize, // repacked [stride, c_out, 2 * c_in]
    up_b: usize,
    c_in: usize,
    c_out: usize,
    stride: usize,
    prev_x: usize,
    units: [VocUnitOffs; 3],
}

/// Pure-FP32 48 kHz CUDA vocoder for Caramel-2 (`>115 dB` SNR vs MLX, bit-exact streaming).
pub struct CaramelVocoderCuda {
    ctx: Arc<Context>,
    kernels: Arc<Kernels>,
    stream: Stream,
    arena: DeviceBuffer,
    weights: DeviceBuffer,
    buf_a: usize,
    buf_b: usize,
    buf_c: usize,
    out_wav: usize,
    hist_scratch: usize,
    hist_in: usize,
    hist_out: usize,
    hist_start: usize,
    hist_total: usize,
    in0_w: usize,
    in0_b: usize,
    in1_w: usize,
    in1_b: usize,
    out_a: usize,
    out_w: usize,
    out_b: usize,
    blocks: Vec<VocBlockOffs>,
}

impl CaramelVocoderCuda {
    pub fn load(ctx: Arc<Context>, kernels: Arc<Kernels>, w: &CaramelWeights) -> Result<Self> {
        ctx.bind()?;
        let stream = Stream::new(&ctx, 0)?;

        let mut w_data: Vec<f32> = Vec::with_capacity(62_000_000);
        let push_raw = |buf: &mut Vec<f32>, data: &[f32]| -> usize {
            let off = buf.len();
            buf.extend_from_slice(data);
            while buf.len() % 4 != 0 {
                buf.push(0.0);
            }
            off
        };
        let push_w = |buf: &mut Vec<f32>, name: &str, want: &[usize]| -> Result<usize> {
            let t = w.vocoder_tensor(name)?;
            if t.shape != want {
                bail!("vocoder tensor {name}: shape {:?}, expected {want:?}", t.shape);
            }
            Ok(push_raw(buf, &t.as_f32()?))
        };

        let in0_w = push_w(&mut w_data, "in0.w", &[64, 7, 1])?;
        let in0_b = push_w(&mut w_data, "in0.b", &[64])?;
        let in1_w = push_w(&mut w_data, "in1.w", &[2048, 1, 64])?;
        let in1_b = push_w(&mut w_data, "in1.b", &[2048])?;

        let mut ao = 0usize;
        let mut alloc_a = |n: usize| -> usize {
            let s = ao;
            ao += (n + 3) & !3;
            s
        };
        let buf_a = alloc_a(VOC_PING_FLOATS);
        let buf_b = alloc_a(VOC_PING_FLOATS);
        let buf_c = alloc_a(VOC_PING_FLOATS);
        let out_wav = alloc_a(MAX_VOC_FRAMES * 1920);
        let hist_scratch = alloc_a(64 * 1024);
        let hist_start = alloc_a(0);
        let hist_in = alloc_a(6 * 64);

        const C_IN: [usize; 6] = [2048, 1024, 512, 256, 128, 64];
        const C_OUT: [usize; 6] = [1024, 512, 256, 128, 64, 32];
        const K: [usize; 6] = [16, 12, 10, 4, 4, 4];
        let rates = w.cfg.vocoder_rates;
        ensure!(rates == [8, 6, 5, 2, 2, 2], "unsupported vocoder_rates: {rates:?}");

        let mut blocks = Vec::with_capacity(6);
        for (bi, &stride) in rates.iter().enumerate() {
            let (c_in, c_out, k) = (C_IN[bi], C_OUT[bi], K[bi]);
            let bp = format!("b{bi}");
            let prev_x = alloc_a(c_in);
            let mut units_v = Vec::with_capacity(3);
            for (ri, &dil) in [1usize, 3, 9].iter().enumerate() {
                let q = format!("{bp}.r{ri}");
                let pad = 6 * dil;
                units_v.push(VocUnitOffs {
                    a0: push_w(&mut w_data, &format!("{q}.a0"), &[1, 1, c_out])?,
                    w1: push_w(&mut w_data, &format!("{q}.w1"), &[c_out, 7, 1])?,
                    b1: push_w(&mut w_data, &format!("{q}.b1"), &[c_out])?,
                    dil,
                    pad,
                    a2: push_w(&mut w_data, &format!("{q}.a2"), &[1, 1, c_out])?,
                    w3: push_w(&mut w_data, &format!("{q}.w3"), &[c_out, 1, c_out])?,
                    b3: push_w(&mut w_data, &format!("{q}.b3"), &[c_out])?,
                    hist: alloc_a(pad * c_out),
                });
            }
            let units: [VocUnitOffs; 3] = units_v.try_into().ok().expect("3 residual units");

            let sr_scale = push_w(&mut w_data, &format!("{bp}.sr_scale"), &[1, 1, c_in])?;
            let sr_bias = push_w(&mut w_data, &format!("{bp}.sr_bias"), &[1, 1, c_in])?;
            let up_a = push_w(&mut w_data, &format!("{bp}.up_a"), &[1, 1, c_in])?;
            // Repack up_w [c_out, 2*stride, c_in] -> [stride, c_out, 2*c_in] ([w(ph+stride), w(ph)])
            // so c2_voc_gemm_32x64 runs all phases in one 3D grid over contiguous (x_pad[l], x_pad[l+1]).
            let up_w_t = w.vocoder_tensor(&format!("{bp}.up_w"))?;
            if up_w_t.shape != [c_out, k, c_in] {
                bail!("vocoder tensor {bp}.up_w: shape {:?}, expected {:?}", up_w_t.shape, [c_out, k, c_in]);
            }
            let up_w_src = up_w_t.as_f32()?;
            let mut packed = vec![0f32; stride * c_out * 2 * c_in];
            for ph in 0..stride {
                for o in 0..c_out {
                    let dst = (ph * c_out + o) * 2 * c_in;
                    let src_prev = (o * 2 * stride + ph + stride) * c_in;
                    let src_cur = (o * 2 * stride + ph) * c_in;
                    packed[dst..dst + c_in].copy_from_slice(&up_w_src[src_prev..src_prev + c_in]);
                    packed[dst + c_in..dst + 2 * c_in].copy_from_slice(&up_w_src[src_cur..src_cur + c_in]);
                }
            }
            let up_w = push_raw(&mut w_data, &packed);
            let up_b = push_w(&mut w_data, &format!("{bp}.up_b"), &[c_out])?;

            blocks.push(VocBlockOffs {
                sr_scale, sr_bias, up_a, up_w, up_b, c_in, c_out, stride, prev_x, units,
            });
        }
        let out_a = push_w(&mut w_data, "out.a", &[1, 1, 32])?;
        let out_w = push_w(&mut w_data, "out.w", &[1, 7, 32])?;
        let out_b = push_w(&mut w_data, "out.b", &[1])?;
        let hist_out = alloc_a(6 * 32);
        let total_a = alloc_a(0);
        let hist_total = total_a - hist_start;

        let arena = DeviceBuffer::alloc(&ctx, total_a * 4)?;
        arena.zero()?;
        let weights = DeviceBuffer::alloc(&ctx, w_data.len() * 4)?;
        weights.write(0, bytemuck::cast_slice(&w_data))?;

        Ok(Self {
            ctx, kernels, stream, arena, weights,
            buf_a, buf_b, buf_c, out_wav, hist_scratch, hist_in, hist_out, hist_start, hist_total,
            in0_w, in0_b, in1_w, in1_b, out_a, out_w, out_b, blocks,
        })
    }

    #[inline]
    fn aptr(&self, off_f32: usize) -> u64 {
        self.arena.ptr() + (off_f32 as u64) * 4
    }

    #[inline]
    fn wptr(&self, off_f32: usize) -> u64 {
        self.weights.ptr() + (off_f32 as u64) * 4
    }

    pub fn vram_bytes(&self) -> usize {
        self.arena.len() + self.weights.len()
    }

    /// Zero all streaming causal convolution histories and transposed-conv overlap frames.
    pub fn reset_state(&self) -> Result<()> {
        self.ctx.bind()?;
        memset_zero_async(self.aptr(self.hist_start), self.hist_total * 4, &self.stream)?;
        Ok(())
    }

    fn update_hist(&self, x_off: usize, hist_off: usize, l: usize, pad: usize, c: usize) -> Result<()> {
        if l >= pad {
            copy_dtod_async(
                self.aptr(hist_off),
                self.aptr(x_off + (l - pad) * c),
                pad * c * 4,
                &self.stream,
            )?;
        } else {
            let keep = pad - l;
            copy_dtod_async(self.aptr(self.hist_scratch), self.aptr(hist_off + l * c), keep * c * 4, &self.stream)?;
            copy_dtod_async(self.aptr(hist_off), self.aptr(self.hist_scratch), keep * c * 4, &self.stream)?;
            copy_dtod_async(self.aptr(hist_off + keep * c), self.aptr(x_off), l * c * 4, &self.stream)?;
        }
        Ok(())
    }

    fn launch(&self, name: &str, grid: [u32; 3], block: u32, args: &mut TtsOpArgs) -> Result<()> {
        unsafe { self.kernels.launch(name, &LaunchConfig::new(grid, [block, 1, 1], &self.stream), args) }
    }

    /// Decode `[frames][64]` latents into 48 kHz mono samples (`frames * 1920`).
    pub fn decode(&self, latents: &[f32], carry_state: bool) -> Result<Vec<f32>> {
        ensure!(!latents.is_empty() && latents.len() % 64 == 0, "vocoder latents must be non-empty [frames][64]");
        self.ctx.bind()?;
        if !carry_state {
            self.reset_state()?;
        }
        let total_frames = latents.len() / 64;
        let mut out = Vec::with_capacity(total_frames * 1920);
        let mut off = 0usize;
        while off < total_frames {
            let chunk = (total_frames - off).min(MAX_VOC_FRAMES);
            self.decode_chunk(&latents[off * 64..(off + chunk) * 64], chunk, &mut out)?;
            off += chunk;
        }
        Ok(out)
    }

    fn decode_chunk(&self, chunk: &[f32], frames: usize, out: &mut Vec<f32>) -> Result<()> {
        let res = self.decode_chunk_inner(chunk, frames, out);
        if res.is_err() {
            let _ = self.stream.synchronize();
        }
        res
    }

    fn decode_chunk_inner(&self, chunk: &[f32], frames: usize, out: &mut Vec<f32>) -> Result<()> {
        self.arena.write(self.buf_a * 4, bytemuck::cast_slice(chunk))?;

        // in0: depthwise k=7 on 64 ch (buf_a -> buf_b), update hist_in
        let mut a = TtsOpArgs {
            b0: self.aptr(self.buf_a), b1: self.aptr(self.buf_b),
            b2: self.aptr(self.hist_in), b3: self.wptr(self.in0_w), b4: self.wptr(self.in0_b),
            a0: frames as u32, a1: 64, a2: 1, a3: 6,
            ..Default::default()
        };
        self.launch("c2_voc_dw_conv", [((frames * 64) as u32).div_ceil(256), 1, 1], 256, &mut a)?;
        self.update_hist(self.buf_a, self.hist_in, frames, 6, 64)?;

        // in1: pointwise 64 -> 2048 (buf_b -> buf_a)
        let mut a = TtsOpArgs {
            b0: self.aptr(self.buf_b), b1: self.wptr(self.in1_w),
            b2: self.aptr(self.buf_a), b3: self.wptr(self.in1_b),
            a0: 64, a1: 2048, a2: frames as u32, a3: 1, a4: 64, a5: 1,
            ..Default::default()
        };
        self.launch("c2_voc_gemm_32x64", [2048u32.div_ceil(64), (frames as u32).div_ceil(32), 1], 256, &mut a)?;

        let mut cur_frames = frames;
        for b in &self.blocks {
            // 1. Copy prev_x -> buf_b[0..c_in], then snake(x * sr_scale + sr_bias, up_a) -> buf_b[c_in..]
            copy_dtod_async(self.aptr(self.buf_b), self.aptr(b.prev_x), b.c_in * 4, &self.stream)?;
            let mut a = TtsOpArgs {
                b0: self.aptr(self.buf_a), b1: self.aptr(self.buf_b + b.c_in),
                b2: self.wptr(b.up_a), b3: self.wptr(b.sr_scale), b4: self.wptr(b.sr_bias),
                a0: (cur_frames * b.c_in) as u32, a1: b.c_in as u32, a2: 1,
                ..Default::default()
            };
            self.launch("c2_voc_snake", [((cur_frames * b.c_in) as u32).div_ceil(256), 1, 1], 256, &mut a)?;
            copy_dtod_async(self.aptr(b.prev_x), self.aptr(self.buf_b + cur_frames * b.c_in), b.c_in * 4, &self.stream)?;

            // 2. Transposed conv1d: all `stride` phases in one 3D grid launch (buf_b -> buf_a)
            let mut a = TtsOpArgs {
                b0: self.aptr(self.buf_b), b1: self.wptr(b.up_w),
                b2: self.aptr(self.buf_a), b3: self.wptr(b.up_b),
                a0: (2 * b.c_in) as u32, a1: b.c_out as u32, a2: cur_frames as u32,
                a3: 1, a4: b.c_in as u32, a5: b.stride as u32,
                ..Default::default()
            };
            self.launch(
                "c2_voc_gemm_32x64",
                [(b.c_out as u32).div_ceil(64), (cur_frames as u32).div_ceil(32), b.stride as u32],
                256,
                &mut a,
            )?;
            cur_frames *= b.stride;

            // 3. 3 residual units
            for u in &b.units {
                let mut a = TtsOpArgs {
                    b0: self.aptr(self.buf_a), b1: self.aptr(self.buf_b), b2: self.wptr(u.a0),
                    a0: (cur_frames * b.c_out) as u32, a1: b.c_out as u32, a2: 0,
                    ..Default::default()
                };
                self.launch("c2_voc_snake", [((cur_frames * b.c_out) as u32).div_ceil(256), 1, 1], 256, &mut a)?;

                let mut a = TtsOpArgs {
                    b0: self.aptr(self.buf_b), b1: self.aptr(self.buf_c),
                    b2: self.aptr(u.hist), b3: self.wptr(u.w1), b4: self.wptr(u.b1),
                    a0: cur_frames as u32, a1: b.c_out as u32, a2: u.dil as u32, a3: u.pad as u32,
                    ..Default::default()
                };
                self.launch("c2_voc_dw_conv", [((cur_frames * b.c_out) as u32).div_ceil(256), 1, 1], 256, &mut a)?;
                self.update_hist(self.buf_b, u.hist, cur_frames, u.pad, b.c_out)?;

                let mut a = TtsOpArgs {
                    b0: self.aptr(self.buf_c), b1: self.aptr(self.buf_b), b2: self.wptr(u.a2),
                    a0: (cur_frames * b.c_out) as u32, a1: b.c_out as u32, a2: 0,
                    ..Default::default()
                };
                self.launch("c2_voc_snake", [((cur_frames * b.c_out) as u32).div_ceil(256), 1, 1], 256, &mut a)?;

                let mut a = TtsOpArgs {
                    b0: self.aptr(self.buf_b), b1: self.wptr(u.w3),
                    b2: self.aptr(self.buf_a), b3: self.wptr(u.b3),
                    a0: b.c_out as u32, a1: b.c_out as u32, a2: cur_frames as u32,
                    a3: 3, a4: b.c_out as u32, a5: 1, // bias + residual add into buf_a
                    ..Default::default()
                };
                self.launch(
                    "c2_voc_gemm_32x64",
                    [(b.c_out as u32).div_ceil(64), (cur_frames as u32).div_ceil(32), 1],
                    256,
                    &mut a,
                )?;
            }
        }

        // Final snake (buf_a -> buf_b), out_conv + tanh (buf_b -> out_wav), update hist_out.
        let mut a = TtsOpArgs {
            b0: self.aptr(self.buf_a), b1: self.aptr(self.buf_b), b2: self.wptr(self.out_a),
            a0: (cur_frames * 32) as u32, a1: 32, a2: 0,
            ..Default::default()
        };
        self.launch("c2_voc_snake", [((cur_frames * 32) as u32).div_ceil(256), 1, 1], 256, &mut a)?;

        let mut a = TtsOpArgs {
            b0: self.aptr(self.buf_b), b1: self.aptr(self.out_wav),
            b2: self.aptr(self.hist_out), b3: self.wptr(self.out_w), b4: self.wptr(self.out_b),
            a0: cur_frames as u32,
            ..Default::default()
        };
        self.launch("c2_voc_out_conv", [(cur_frames as u32).div_ceil(256), 1, 1], 256, &mut a)?;
        self.update_hist(self.buf_b, self.hist_out, cur_frames, 6, 32)?;

        self.stream.synchronize()?;
        let base_len = out.len();
        out.resize(base_len + cur_frames, 0.0);
        self.arena.read(self.out_wav * 4, bytemuck::cast_slice_mut(&mut out[base_len..]))?;
        Ok(())
    }
}

// =========================================================================
// Full Caramel-2 CUDA Engine (`CaramelCuda`)
// =========================================================================

const MAX_TAKES: usize = 4;
const MAX_ROWS: usize = 256;
const MAX_CAP: usize = 4096;
const AUX_POS: u32 = 0;
const AUX_PATCH: u32 = 1;

struct LayerWeights {
    ln1_w: DeviceBuffer,     // bf16 [H]
    qkv_w: DeviceBuffer,     // fused bf16 [2560, H]
    o_w: DeviceBuffer,       // bf16 [H, 2048]
    ln2_w: DeviceBuffer,     // bf16 [H]
    gate_up_w: DeviceBuffer, // fused bf16 [2*I, H]
    down_w: DeviceBuffer,    // bf16 [H, I]
}

struct LinearWeights {
    w: DeviceBuffer,         // bf16 [N, K]
    b: Option<DeviceBuffer>, // f32 [N]
}

struct VoicePrefix {
    ref_len: usize,
    bk: DeviceBuffer, // f32 [14, ref_len, 256]
    bv: DeviceBuffer, // f32 [14, ref_len, 256]
    rk: DeviceBuffer, // f32 [4, ref_len, 256]
    rv: DeviceBuffer, // f32 [4, ref_len, 256]
    ref_vec: Vec<f64>,
}

struct Scratch {
    sched: DeviceBuffer,          // f32 [64 * 2]
    temb: DeviceBuffer,           // f32 [64 * 1024]
    noise: DeviceBuffer,          // f32 [4 * 4096 * 256]
    patches: DeviceBuffer,        // f32 [4 * 4096 * 256]
    x: DeviceBuffer,              // f32 [4 * 256]
    vel: DeviceBuffer,            // f32 [8 * 4 * 64]
    seq: DeviceBuffer,            // f32 [8 * 11 * 1024]
    mu: DeviceBuffer,             // f32 [4 * 2 * 1024]
    cond: DeviceBuffer,           // f32 [4 * 4 * 1024]
    xp: DeviceBuffer,             // f32 [4 * 4 * 1024]
    lm_h: DeviceBuffer,           // f32 [4 * 2048]
    res_h: DeviceBuffer,          // f32 [4 * 2048]
    stop_h: DeviceBuffer,         // f32 [4 * 2048]
    stop_logits: DeviceBuffer,    // f32 [4 * 2]
    feat: DeviceBuffer,           // f32 [4 * 4 * 1024]
    enc_in: DeviceBuffer,         // f32 [4 * 5 * 1024]
    enc_cls: DeviceBuffer,        // f32 [4 * 1024]
    emb: DeviceBuffer,            // f32 [4 * 2048]
    step_x: DeviceBuffer,         // f32 [4 * 2048]
    res_x: DeviceBuffer,          // f32 [4 * 2048]
    fsq_h: DeviceBuffer,          // f32 [4 * 512]
    fusion_in: DeviceBuffer,      // f32 [4 * 4096]
    qkv: DeviceBuffer,            // f32 [256 * 2560]
    attn_out: DeviceBuffer,       // f32 [256 * 2048]
    gate_up: DeviceBuffer,        // f32 [256 * 8192]
    normed_f32: DeviceBuffer,     // f32 [256 * 4096]
    normed_bf16: DeviceBuffer,    // bf16 [256 * 4096]
    text: DeviceBuffer,           // f32 [256 * 2048]
    text_fusion: DeviceBuffer,    // f32 [256 * 4096]
    text_res: DeviceBuffer,       // f32 [256 * 2048]
    text_ids: DeviceBuffer,       // u32 [256]
    splitk_scratch: DeviceBuffer, // f32 [4 * 256 * 2048]
    d_aux: DeviceBuffer,          // u32 [16]
    h_aux: HostMappedBuffer,      // pinned u32 [16]
    h_stop: HostMappedBuffer,     // pinned f32 [16]
    h_patch: HostMappedBuffer,    // pinned f32 [4 * 256]
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GraphKey {
    b: usize,
    steps: usize,
    zero: usize,
    cap: usize,
    cache_len: usize,
}

struct CapturedGraphs {
    key: GraphKey,
    flow_all: GraphExec,
    ar: GraphExec,
}

/// Native NVIDIA CUDA engine for Caramel-2 (`naklecha/caramel-2`, 1.1B flow-matching TTS + 48 kHz vocoder).
pub struct CaramelCuda {
    ctx: Arc<Context>,
    kernels: Arc<Kernels>,
    stream: Stream,
    weights: Arc<CaramelWeights>,
    host: CaramelModel,
    tokenizer: CaramelTokenizer,
    ffmpeg: Option<PathBuf>,
    vocoder: CaramelVocoderCuda,
    // Model weights (BF16 matrices, F32 biases & special token)
    embed_w: DeviceBuffer,
    special_token: DeviceBuffer,
    base: Vec<LayerWeights>,
    res: Vec<LayerWeights>,
    enc: Vec<LayerWeights>,
    flow: Vec<LayerWeights>,
    norm_base: DeviceBuffer,
    norm_res: DeviceBuffer,
    norm_enc: DeviceBuffer,
    norm_flow: DeviceBuffer,
    lm_to_dit: LinearWeights,
    res_to_dit: LinearWeights,
    enc_to_lm: LinearWeights,
    fusion: LinearWeights,
    stop_proj: LinearWeights,
    stop_head: LinearWeights,
    fsq_in: LinearWeights,
    fsq_out: LinearWeights,
    est_in: LinearWeights,
    est_cond: LinearWeights,
    est_out: LinearWeights,
    fe_in: LinearWeights,
    // RoPE tables (F32)
    cos_lm: DeviceBuffer,
    sin_lm: DeviceBuffer,
    cos_local: DeviceBuffer,
    sin_local: DeviceBuffer,
    // Voices
    voices: Vec<VoicePrefix>,
    // Scratch + dynamic KV cache
    sc: Scratch,
    kv_k: Option<DeviceBuffer>,
    kv_v: Option<DeviceBuffer>,
    kv_cap_per_layer_floats: usize,
    // Captured per-patch CUDA Graphs (flow_all + ar) & cached flow time embeddings
    use_graph: bool,
    graphs: Option<CapturedGraphs>,
    temb_cache: HashMap<(usize, String), Vec<f32>>,
    ev0: Event,
    ev1: Event,
    ev2: Event,
    weights_vram_bytes: usize,
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

fn upload_bytes(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    let d = DeviceBuffer::alloc(ctx, bytes.len().max(4))?;
    if !bytes.is_empty() {
        d.write(0, bytes)?;
    }
    Ok(d)
}

fn upload_f32_buf(ctx: &Context, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(ctx, bytemuck::cast_slice(vals))
}

fn load_bf16_tensor(ctx: &Context, w: &CaramelWeights, name: &str) -> Result<DeviceBuffer> {
    let t = w.tensor(name)?;
    upload_bytes(ctx, t.as_bf16()?)
}

fn load_bf16_concat(ctx: &Context, w: &CaramelWeights, names: &[String]) -> Result<DeviceBuffer> {
    let mut total = 0usize;
    let mut slices = Vec::with_capacity(names.len());
    for n in names {
        let t = w.tensor(n)?;
        let b = t.as_bf16()?;
        total += b.len();
        slices.push(b);
    }
    let d = DeviceBuffer::alloc(ctx, total)?;
    let mut off = 0usize;
    for s in slices {
        d.write(off, s)?;
        off += s.len();
    }
    Ok(d)
}

fn load_linear(ctx: &Context, w: &CaramelWeights, stem: &str, has_bias: bool) -> Result<LinearWeights> {
    let wt = load_bf16_tensor(ctx, w, &format!("{stem}.weight"))?;
    let b = if has_bias {
        let bt = w.tensor(&format!("{stem}.bias"))?;
        let vals = bf16_bytes_to_f32(bt.as_bf16()?);
        Some(upload_f32_buf(ctx, &vals)?)
    } else {
        None
    };
    Ok(LinearWeights { w: wt, b })
}

fn load_layer(ctx: &Context, w: &CaramelWeights, prefix: &str) -> Result<LayerWeights> {
    let ln1_w = load_bf16_tensor(ctx, w, &format!("{prefix}.input_layernorm.weight"))?;
    let qkv_w = load_bf16_concat(
        ctx,
        w,
        &[
            format!("{prefix}.self_attn.q_proj.weight"),
            format!("{prefix}.self_attn.k_proj.weight"),
            format!("{prefix}.self_attn.v_proj.weight"),
        ],
    )?;
    let o_w = load_bf16_tensor(ctx, w, &format!("{prefix}.self_attn.o_proj.weight"))?;
    let ln2_w = load_bf16_tensor(ctx, w, &format!("{prefix}.post_attention_layernorm.weight"))?;
    let gate_up_w = load_bf16_concat(
        ctx,
        w,
        &[
            format!("{prefix}.mlp.gate_proj.weight"),
            format!("{prefix}.mlp.up_proj.weight"),
        ],
    )?;
    let down_w = load_bf16_tensor(ctx, w, &format!("{prefix}.mlp.down_proj.weight"))?;
    Ok(LayerWeights { ln1_w, qkv_w, o_w, ln2_w, gate_up_w, down_w })
}

fn load_voice(ctx: &Context, w: &CaramelWeights, voice: usize, n_base: usize, n_res: usize) -> Result<VoicePrefix> {
    let ref_len = w.voice_len(voice)?;
    let transpose_kv = |part: &str, layers: usize| -> Result<DeviceBuffer> {
        let t = w.voice_tensor(voice, part)?;
        let src = bf16_bytes_to_f32(t.as_bf16()?);
        // [layers, 2, ref_len, 128] -> [layers, ref_len, 256]
        let per_layer = 2 * ref_len * 128;
        ensure!(src.len() == layers * per_layer, "voice {voice}.{part} len mismatch");
        let mut dst = vec![0f32; layers * ref_len * 256];
        for l in 0..layers {
            let sl = &src[l * per_layer..(l + 1) * per_layer];
            let dl = &mut dst[l * per_layer..(l + 1) * per_layer];
            for h in 0..2 {
                for s in 0..ref_len {
                    dl[s * 256 + h * 128..s * 256 + (h + 1) * 128]
                        .copy_from_slice(&sl[h * ref_len * 128 + s * 128..h * ref_len * 128 + (s + 1) * 128]);
                }
            }
        }
        upload_f32_buf(ctx, &dst)
    };
    let bk = transpose_kv("bk", n_base)?;
    let bv = transpose_kv("bv", n_base)?;
    let rk = transpose_kv("rk", n_res)?;
    let rv = transpose_kv("rv", n_res)?;
    let ref_vec = model::caramel::score::reference_vector(&w.voice_tensor(voice, "vec")?.as_f32()?);
    Ok(VoicePrefix { ref_len, bk, bv, rk, rv, ref_vec })
}

impl CaramelCuda {
    /// Load Caramel-2 (`naklecha/caramel-2`) onto an NVIDIA CUDA GPU (`device` or `LUNATIC_CUDA_DEVICE` or `0`).
    pub fn load(dir: &Path, device: Option<usize>) -> Result<Self> {
        let ord = device
            .or_else(|| std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()))
            .unwrap_or(0);
        let dev = Device::get(ord)?;
        let ctx = Arc::new(Context::primary(&dev)?);
        ctx.bind()?;
        let kernels = Arc::new(Kernels::load_auto(&ctx, dev.sm()?)?);
        let stream = Stream::new(&ctx, 0)?;

        let weights = Arc::new(CaramelWeights::open(dir)?);
        let cfg = &weights.cfg;
        ensure!(cfg.backbone.num_heads == 16 && cfg.backbone.num_kv_heads.unwrap_or(2) == 2 && cfg.backbone.head_dim == 128,
                "unsupported Caramel-2 backbone attention geometry");
        ensure!(cfg.encoder.num_heads == 16 && cfg.encoder.num_kv_heads.unwrap_or(2) == 2 && cfg.encoder.head_dim == 128,
                "unsupported Caramel-2 encoder attention geometry");
        ensure!(cfg.flow.num_heads == 16 && cfg.flow.num_kv_heads.unwrap_or(2) == 2 && cfg.flow.head_dim == 128,
                "unsupported Caramel-2 flow attention geometry");

        let host = CaramelModel::new(Arc::clone(&weights));
        let tokenizer = CaramelTokenizer::from_dir(dir)?;
        let vocoder = CaramelVocoderCuda::load(Arc::clone(&ctx), Arc::clone(&kernels), &weights)?;

        let embed_w = load_bf16_tensor(&ctx, &weights, "base_lm.embed_tokens.weight")?;
        let special_token = {
            let t = weights.tensor("feat_encoder.special_token")?;
            upload_f32_buf(&ctx, &bf16_bytes_to_f32(t.as_bf16()?))?
        };
        let mut base = Vec::with_capacity(cfg.backbone.num_layers);
        for i in 0..cfg.backbone.num_layers {
            base.push(load_layer(&ctx, &weights, &format!("base_lm.layers.{i}"))?);
        }
        let mut res = Vec::with_capacity(cfg.backbone.residual_layers);
        for i in 0..cfg.backbone.residual_layers {
            res.push(load_layer(&ctx, &weights, &format!("residual_lm.layers.{i}"))?);
        }
        let mut enc = Vec::with_capacity(cfg.encoder.num_layers);
        for i in 0..cfg.encoder.num_layers {
            enc.push(load_layer(&ctx, &weights, &format!("feat_encoder.encoder.layers.{i}"))?);
        }
        let mut flow = Vec::with_capacity(cfg.flow.num_layers);
        for i in 0..cfg.flow.num_layers {
            flow.push(load_layer(&ctx, &weights, &format!("estimator.decoder.layers.{i}"))?);
        }
        let norm_base = load_bf16_tensor(&ctx, &weights, "base_lm.norm.weight")?;
        let norm_res = load_bf16_tensor(&ctx, &weights, "residual_lm.norm.weight")?;
        let norm_enc = load_bf16_tensor(&ctx, &weights, "feat_encoder.encoder.norm.weight")?;
        let norm_flow = load_bf16_tensor(&ctx, &weights, "estimator.decoder.norm.weight")?;

        let lm_to_dit = load_linear(&ctx, &weights, "lm_to_dit_proj", true)?;
        let res_to_dit = load_linear(&ctx, &weights, "res_to_dit_proj", true)?;
        let enc_to_lm = load_linear(&ctx, &weights, "enc_to_lm_proj", true)?;
        let fusion = load_linear(&ctx, &weights, "fusion_concat_proj", true)?;
        let stop_proj = load_linear(&ctx, &weights, "stop_proj", true)?;
        let stop_head = load_linear(&ctx, &weights, "stop_head", false)?;
        let fsq_in = load_linear(&ctx, &weights, "fsq_layer.in_proj", true)?;
        let fsq_out = load_linear(&ctx, &weights, "fsq_layer.out_proj", true)?;
        let est_in = load_linear(&ctx, &weights, "estimator.in_proj", true)?;
        let est_cond = load_linear(&ctx, &weights, "estimator.cond_proj", true)?;
        let est_out = load_linear(&ctx, &weights, "estimator.out_proj", true)?;
        let fe_in = load_linear(&ctx, &weights, "feat_encoder.in_proj", true)?;

        let (clm, slm) = tables::rope_table(cfg.max_length, 128, cfg.backbone.rope_theta, &cfg.backbone.rope_short_factor)?;
        let (cos_lm, sin_lm) = (upload_f32_buf(&ctx, &clm)?, upload_f32_buf(&ctx, &slm)?);
        let (cloc, sloc) = tables::rope_table(64, 128, cfg.backbone.rope_theta, &cfg.backbone.rope_short_factor)?;
        let (cos_local, sin_local) = (upload_f32_buf(&ctx, &cloc)?, upload_f32_buf(&ctx, &sloc)?);

        let voices = vec![
            load_voice(&ctx, &weights, 0, cfg.backbone.num_layers, cfg.backbone.residual_layers)?,
            load_voice(&ctx, &weights, 1, cfg.backbone.num_layers, cfg.backbone.residual_layers)?,
        ];

        let alloc = |n_f32: usize| -> Result<DeviceBuffer> { DeviceBuffer::alloc(&ctx, n_f32 * 4) };
        let sc = Scratch {
            sched: alloc(64 * 2)?,
            temb: alloc(64 * 1024)?,
            noise: alloc(MAX_TAKES * MAX_CAP * 256)?,
            patches: alloc(MAX_TAKES * MAX_CAP * 256)?,
            x: alloc(MAX_TAKES * 256)?,
            vel: alloc(2 * MAX_TAKES * 4 * 64)?,
            seq: alloc(2 * MAX_TAKES * 11 * 1024)?,
            mu: alloc(MAX_TAKES * 2 * 1024)?,
            cond: alloc(MAX_TAKES * 4 * 1024)?,
            xp: alloc(MAX_TAKES * 4 * 1024)?,
            lm_h: alloc(MAX_TAKES * 2048)?,
            res_h: alloc(MAX_TAKES * 2048)?,
            stop_h: alloc(MAX_TAKES * 2048)?,
            stop_logits: alloc(MAX_TAKES * 2)?,
            feat: alloc(MAX_TAKES * 4 * 1024)?,
            enc_in: alloc(MAX_TAKES * 5 * 1024)?,
            enc_cls: alloc(MAX_TAKES * 1024)?,
            emb: alloc(MAX_TAKES * 2048)?,
            step_x: alloc(MAX_TAKES * 2048)?,
            res_x: alloc(MAX_TAKES * 2048)?,
            fsq_h: alloc(MAX_TAKES * 512)?,
            fusion_in: alloc(MAX_TAKES * 4096)?,
            qkv: alloc(MAX_ROWS * 2560)?,
            attn_out: alloc(MAX_ROWS * 2048)?,
            gate_up: alloc(MAX_ROWS * 8192)?,
            normed_f32: alloc(MAX_ROWS * 4096)?,
            normed_bf16: DeviceBuffer::alloc(&ctx, MAX_ROWS * 4096 * 2)?,
            text: alloc(MAX_ROWS * 2048)?,
            text_fusion: alloc(MAX_ROWS * 4096)?,
            text_res: alloc(MAX_ROWS * 2048)?,
            text_ids: alloc(MAX_ROWS)?,
            splitk_scratch: alloc(4 * MAX_ROWS * 2048)?,
            d_aux: alloc(16)?,
            h_aux: HostMappedBuffer::alloc_zeroed(&ctx, 64)?,
            h_stop: HostMappedBuffer::alloc_zeroed(&ctx, 64)?,
            h_patch: HostMappedBuffer::alloc_zeroed(&ctx, MAX_TAKES * 256 * 4)?,
        };

        let layer_bytes = |ls: &[LayerWeights]| -> usize {
            ls.iter().map(|l| l.ln1_w.len() + l.qkv_w.len() + l.o_w.len() + l.ln2_w.len() + l.gate_up_w.len() + l.down_w.len()).sum()
        };
        let lin_bytes = |l: &LinearWeights| l.w.len() + l.b.as_ref().map_or(0, DeviceBuffer::len);
        let weights_vram_bytes = embed_w.len()
            + special_token.len()
            + layer_bytes(&base)
            + layer_bytes(&res)
            + layer_bytes(&enc)
            + layer_bytes(&flow)
            + norm_base.len() + norm_res.len() + norm_enc.len() + norm_flow.len()
            + lin_bytes(&lm_to_dit) + lin_bytes(&res_to_dit) + lin_bytes(&enc_to_lm)
            + lin_bytes(&fusion) + lin_bytes(&stop_proj) + lin_bytes(&stop_head)
            + lin_bytes(&fsq_in) + lin_bytes(&fsq_out)
            + lin_bytes(&est_in) + lin_bytes(&est_cond) + lin_bytes(&est_out) + lin_bytes(&fe_in)
            + vocoder.vram_bytes();

        let use_graph = std::env::var("LUNATIC_CARAMEL_NO_GRAPH").ok().as_deref() != Some("1");
        let ev0 = Event::new_timed(&ctx)?;
        let ev1 = Event::new_timed(&ctx)?;
        let ev2 = Event::new_timed(&ctx)?;
        Ok(Self {
            ctx, kernels, stream, weights, host, tokenizer,
            ffmpeg: find_ffmpeg(), vocoder,
            embed_w, special_token, base, res, enc, flow,
            norm_base, norm_res, norm_enc, norm_flow,
            lm_to_dit, res_to_dit, enc_to_lm, fusion, stop_proj, stop_head,
            fsq_in, fsq_out, est_in, est_cond, est_out, fe_in,
            cos_lm, sin_lm, cos_local, sin_local, voices, sc,
            kv_k: None, kv_v: None, kv_cap_per_layer_floats: 0,
            use_graph, graphs: None, temb_cache: HashMap::new(),
            ev0, ev1, ev2, weights_vram_bytes,
        })
    }

    pub fn encode(&self, text: &str, tone: &str) -> Result<Vec<u32>> {
        model::caramel::encode_text(&self.tokenizer, text, tone)
    }

    pub fn vram_bytes(&self) -> usize {
        self.weights_vram_bytes
            + self.kv_k.as_ref().map_or(0, DeviceBuffer::len)
            + self.kv_v.as_ref().map_or(0, DeviceBuffer::len)
    }

    fn launch(&self, name: &str, grid: [u32; 3], block: u32, args: &mut TtsOpArgs) -> Result<()> {
        unsafe { self.kernels.launch(name, &LaunchConfig::new(grid, [block, 1, 1], &self.stream), args) }
    }

    fn ensure_kv(&mut self, b: usize, cache_len: usize) -> Result<()> {
        let need_per_layer = b * cache_len * 256;
        if need_per_layer <= self.kv_cap_per_layer_floats && self.kv_k.is_some() {
            return Ok(());
        }
        let n_layers = self.base.len() + self.res.len();
        let total_bytes = n_layers * need_per_layer * 4;
        self.kv_k = Some(DeviceBuffer::alloc(&self.ctx, total_bytes)?);
        self.kv_v = Some(DeviceBuffer::alloc(&self.ctx, total_bytes)?);
        self.kv_cap_per_layer_floats = need_per_layer;
        self.graphs = None; // KV pointers changed; recapture graphs on next call.
        Ok(())
    }

    #[inline]
    fn kv_ptrs(&self, layer: usize, b: usize, cache_len: usize) -> (u64, u64) {
        let off = (layer * b * cache_len * 256 * 4) as u64;
        (self.kv_k.as_ref().unwrap().ptr() + off, self.kv_v.as_ref().unwrap().ptr() + off)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear(
        &self,
        k: usize,
        n: usize,
        m: usize,
        x_ptr: u64,
        xs: usize,
        x_bf16: bool,
        w_ptr: u64,
        out_ptr: u64,
        os: usize,
        bias_ptr: u64,
        accum: bool,
    ) -> Result<()> {
        let flags = (u32::from(bias_ptr != 0)) | (u32::from(accum) << 1) | (u32::from(x_bf16) << 2);
        if m <= 4 {
            let mut a = TtsOpArgs {
                b0: x_ptr, b1: w_ptr, b2: out_ptr, b3: bias_ptr,
                a0: k as u32, a1: n as u32, a2: m as u32, a3: flags,
                a4: xs as u32, a5: os as u32,
                ..Default::default()
            };
            return self.launch("c2_bf16_gemv_m1_4", [(n as u32).div_ceil(4), 1, 1], 128, &mut a);
        }
        // Pick tile so every estimator batch B in 1..=4 (M = 22, 44, 66, 88) fits in ONE weight pass (gy=1)
        // and BN=32 saturates all 128 SMs on N=1024/2560 projections alongside Split-K.
        let use_n32 = n <= 2560;
        let (kname, bm, bn, block) = if m <= 32 {
            if use_n32 { ("c2_bf16_gemm_32x32", 32u32, 32u32, 128u32) } else { ("c2_bf16_gemm_32x64", 32u32, 64u32, 128u32) }
        } else if m <= 64 {
            if use_n32 { ("c2_bf16_gemm_64x32", 64u32, 32u32, 128u32) } else { ("c2_bf16_gemm_64x64", 64u32, 64u32, 128u32) }
        } else if m <= 96 {
            if use_n32 { ("c2_bf16_gemm_96x32", 96u32, 32u32, 192u32) } else { ("c2_bf16_gemm_96x64", 96u32, 64u32, 192u32) }
        } else {
            ("c2_bf16_gemm_64x64", 64u32, 64u32, 128u32)
        };
        let gx = (n as u32).div_ceil(bn);
        let gy = (m as u32).div_ceil(bm);
        let sk: u32 = if gx * gy <= 80 && k >= 1024 && m * n <= MAX_ROWS * 2048 {
            if gx * gy <= 32 && k >= 2048 { 4 } else { 2 }
        } else {
            1
        };
        let mut a = TtsOpArgs {
            b0: x_ptr, b1: w_ptr,
            b2: if sk > 1 { self.sc.splitk_scratch.ptr() } else { out_ptr },
            b3: bias_ptr,
            a0: k as u32, a1: n as u32, a2: m as u32, a3: flags,
            a4: xs as u32, a5: os as u32, a6: sk,
            ..Default::default()
        };
        self.launch(kname, [gx, gy, sk], block, &mut a)?;
        if sk > 1 {
            let mut ra = TtsOpArgs {
                b0: self.sc.splitk_scratch.ptr(), b1: out_ptr, b2: bias_ptr,
                a0: m as u32, a1: n as u32, a2: sk, a3: flags, a4: os as u32,
                ..Default::default()
            };
            self.launch("c2_splitk_reduce", [((m * n) as u32).div_ceil(256), 1, 1], 256, &mut ra)?;
        }
        Ok(())
    }

    fn launch_rmsnorm(&self, x_ptr: u64, w_ptr: u64, out_ptr: u64, h: usize, m: usize, eps: f32, flags: u32) -> Result<()> {
        let mut a = TtsOpArgs {
            b0: x_ptr, b1: w_ptr, b2: out_ptr,
            a0: h as u32, a1: m as u32, a2: flags, a3: 0, f0: eps,
            ..Default::default()
        };
        self.launch("c2_rmsnorm", [m as u32, 1, 1], 128, &mut a)
    }

    /// Run a local bidirectional transformer stack (`feat_encoder` L=5 or `estimator` L=11).
    /// Always runs with `M = R * L > 4` using BF16 HMMA + fused SMEM RoPE/attention.
    fn enqueue_local_stack(&self, layers: &[LayerWeights], x_ptr: u64, r: usize, l: usize, h: usize, inter: usize, eps: f32) -> Result<()> {
        let m = r * l;
        for ly in layers {
            // 1. RMSNorm -> normed_bf16 -> fused QKV
            self.launch_rmsnorm(x_ptr, ly.ln1_w.ptr(), self.sc.normed_bf16.ptr(), h, m, eps, 1)?;
            self.launch_linear(h, 2560, m, self.sc.normed_bf16.ptr(), h, true, ly.qkv_w.ptr(), self.sc.qkv.ptr(), 2560, 0, false)?;
            // 2. Fused local RoPE + bidirectional GQA-8 attention -> normed_bf16 [m, 2048]
            let mut aa = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: self.cos_local.ptr(), b2: self.sin_local.ptr(), b3: self.sc.normed_bf16.ptr(),
                a0: r as u32, a1: l as u32, a2: 1, // write_bf16
                ..Default::default()
            };
            self.launch("c2_local_rope_attn", [2, r as u32, 1], 256, &mut aa)?;
            // 3. o_proj + residual add into x_ptr
            self.launch_linear(2048, h, m, self.sc.normed_bf16.ptr(), 2048, true, ly.o_w.ptr(), x_ptr, h, 0, true)?;
            // 4. RMSNorm -> normed_bf16 -> fused gate_up -> SwiGLU (bf16) -> down_proj + residual add
            self.launch_rmsnorm(x_ptr, ly.ln2_w.ptr(), self.sc.normed_bf16.ptr(), h, m, eps, 1)?;
            self.launch_linear(h, 2 * inter, m, self.sc.normed_bf16.ptr(), h, true, ly.gate_up_w.ptr(), self.sc.gate_up.ptr(), 2 * inter, 0, false)?;
            let mut sa = TtsOpArgs {
                b0: self.sc.gate_up.ptr(), b1: self.sc.normed_bf16.ptr(),
                a0: m as u32, a1: inter as u32, a2: 1, // write_bf16
                ..Default::default()
            };
            self.launch("c2_swiglu", [((m * inter) as u32).div_ceil(256), 1, 1], 256, &mut sa)?;
            self.launch_linear(inter, h, m, self.sc.normed_bf16.ptr(), inter, true, ly.down_w.ptr(), x_ptr, h, 0, true)?;
        }
        Ok(())
    }

    fn voice(&self, idx: usize) -> Result<&VoicePrefix> {
        self.voices
            .get(idx)
            .ok_or_else(|| anyhow::anyhow!("voice index {idx} out of range (have {})", self.voices.len()))
    }

    /// Run prefill for `text_ids` on voice `voice`, replicating `lm_h`, `res_h`, and KV caches to `b` takes.
    fn prefill(&mut self, text_ids: &[u32], voice: usize, b: usize, plan: &Plan) -> Result<()> {
        let cfg = self.weights.cfg.clone();
        let l = text_ids.len();
        ensure!(l >= 1 && l <= MAX_ROWS, "text length {l} out of 1..={MAX_ROWS}");
        let ref_len = self.voice(voice)?.ref_len;
        let cache_len = plan.cache_len;
        let hidden = cfg.backbone.hidden_size;
        let inter = cfg.backbone.intermediate_size;
        let eps = cfg.eps(&cfg.backbone);
        let n_base = self.base.len();
        let n_res = self.res.len();
        let use_bf16_act = l > 4;

        self.ensure_kv(b, cache_len)?;

        // Copy voice prefix K/V into take 0 slots 0..ref_len for all 18 layers.
        let ref_bytes = ref_len * 256 * 4;
        for li in 0..n_base {
            let (kc, vc) = self.kv_ptrs(li, b, cache_len);
            let src_off = (li * ref_bytes) as u64;
            copy_dtod_async(kc, self.voices[voice].bk.ptr() + src_off, ref_bytes, &self.stream)?;
            copy_dtod_async(vc, self.voices[voice].bv.ptr() + src_off, ref_bytes, &self.stream)?;
        }
        for li in 0..n_res {
            let (kc, vc) = self.kv_ptrs(n_base + li, b, cache_len);
            let src_off = (li * ref_bytes) as u64;
            copy_dtod_async(kc, self.voices[voice].rk.ptr() + src_off, ref_bytes, &self.stream)?;
            copy_dtod_async(vc, self.voices[voice].rv.ptr() + src_off, ref_bytes, &self.stream)?;
        }

        // Embed text tokens -> sc.text [L, 2048]
        self.sc.text_ids.write(0, bytemuck::cast_slice(text_ids))?;
        let mut ea = TtsOpArgs {
            b0: self.sc.text_ids.ptr(), b1: self.embed_w.ptr(), b2: self.sc.text.ptr(),
            a0: l as u32, a1: hidden as u32,
            ..Default::default()
        };
        self.launch("c2_embed_gather", [l as u32, 1, 1], 256, &mut ea)?;

        // Run base_lm (14L, RoPE) on sc.text
        for li in 0..n_base {
            let ly = &self.base[li];
            let (kc, vc) = self.kv_ptrs(li, b, cache_len);
            let act_ptr = if use_bf16_act { self.sc.normed_bf16.ptr() } else { self.sc.normed_f32.ptr() };
            self.launch_rmsnorm(self.sc.text.ptr(), ly.ln1_w.ptr(), act_ptr, hidden, l, eps, u32::from(use_bf16_act))?;
            self.launch_linear(hidden, 2560, l, act_ptr, hidden, use_bf16_act, ly.qkv_w.ptr(), self.sc.qkv.ptr(), 2560, 0, false)?;
            let mut kwa = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: kc, b2: vc, b3: self.cos_lm.ptr(), b4: self.sin_lm.ptr(),
                a0: l as u32, a1: ref_len as u32, a2: 1,
                ..Default::default()
            };
            self.launch("c2_lm_prefill_kv_write", [l as u32, 1, 1], 256, &mut kwa)?;
            let attn_dst = if use_bf16_act { self.sc.normed_bf16.ptr() } else { self.sc.attn_out.ptr() };
            let mut aa = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: kc, b2: vc, b3: attn_dst,
                a0: l as u32, a1: ref_len as u32, a2: u32::from(use_bf16_act),
                ..Default::default()
            };
            self.launch("c2_lm_prefill_attn", [16, l as u32, 1], 32, &mut aa)?;
            self.launch_linear(2048, hidden, l, attn_dst, 2048, use_bf16_act, ly.o_w.ptr(), self.sc.text.ptr(), hidden, 0, true)?;

            self.launch_rmsnorm(self.sc.text.ptr(), ly.ln2_w.ptr(), act_ptr, hidden, l, eps, u32::from(use_bf16_act))?;
            self.launch_linear(hidden, 2 * inter, l, act_ptr, hidden, use_bf16_act, ly.gate_up_w.ptr(), self.sc.gate_up.ptr(), 2 * inter, 0, false)?;
            let mut sa = TtsOpArgs {
                b0: self.sc.gate_up.ptr(), b1: act_ptr,
                a0: l as u32, a1: inter as u32, a2: u32::from(use_bf16_act),
                ..Default::default()
            };
            self.launch("c2_swiglu", [((l * inter) as u32).div_ceil(256), 1, 1], 256, &mut sa)?;
            self.launch_linear(inter, hidden, l, act_ptr, inter, use_bf16_act, ly.down_w.ptr(), self.sc.text.ptr(), hidden, 0, true)?;
        }
        self.launch_rmsnorm(self.sc.text.ptr(), self.norm_base.ptr(), self.sc.text.ptr(), hidden, l, eps, 0)?;

        // res_in = fusion_concat_proj([enc_out, zeros]) -> sc.text_res [L, 2048]
        let mut ca = TtsOpArgs {
            b0: self.sc.text.ptr(), b1: 0, b2: self.sc.text_fusion.ptr(),
            a0: l as u32, a1: hidden as u32,
            ..Default::default()
        };
        self.launch("c2_concat_rows", [l as u32, 1, 1], 256, &mut ca)?;
        self.launch_linear(
            2 * hidden, hidden, l,
            self.sc.text_fusion.ptr(), 2 * hidden, false,
            self.fusion.w.ptr(), self.sc.text_res.ptr(), hidden,
            self.fusion.b.as_ref().unwrap().ptr(), false,
        )?;

        // Run residual_lm (4L, no RoPE) on sc.text_res
        for li in 0..n_res {
            let ly = &self.res[li];
            let (kc, vc) = self.kv_ptrs(n_base + li, b, cache_len);
            let act_ptr = if use_bf16_act { self.sc.normed_bf16.ptr() } else { self.sc.normed_f32.ptr() };
            self.launch_rmsnorm(self.sc.text_res.ptr(), ly.ln1_w.ptr(), act_ptr, hidden, l, eps, u32::from(use_bf16_act))?;
            self.launch_linear(hidden, 2560, l, act_ptr, hidden, use_bf16_act, ly.qkv_w.ptr(), self.sc.qkv.ptr(), 2560, 0, false)?;
            let mut kwa = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: kc, b2: vc, b3: self.cos_lm.ptr(), b4: self.sin_lm.ptr(),
                a0: l as u32, a1: ref_len as u32, a2: 0, // no RoPE
                ..Default::default()
            };
            self.launch("c2_lm_prefill_kv_write", [l as u32, 1, 1], 256, &mut kwa)?;
            let attn_dst = if use_bf16_act { self.sc.normed_bf16.ptr() } else { self.sc.attn_out.ptr() };
            let mut aa = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: kc, b2: vc, b3: attn_dst,
                a0: l as u32, a1: ref_len as u32, a2: u32::from(use_bf16_act),
                ..Default::default()
            };
            self.launch("c2_lm_prefill_attn", [16, l as u32, 1], 32, &mut aa)?;
            self.launch_linear(2048, hidden, l, attn_dst, 2048, use_bf16_act, ly.o_w.ptr(), self.sc.text_res.ptr(), hidden, 0, true)?;

            self.launch_rmsnorm(self.sc.text_res.ptr(), ly.ln2_w.ptr(), act_ptr, hidden, l, eps, u32::from(use_bf16_act))?;
            self.launch_linear(hidden, 2 * inter, l, act_ptr, hidden, use_bf16_act, ly.gate_up_w.ptr(), self.sc.gate_up.ptr(), 2 * inter, 0, false)?;
            let mut sa = TtsOpArgs {
                b0: self.sc.gate_up.ptr(), b1: act_ptr,
                a0: l as u32, a1: inter as u32, a2: u32::from(use_bf16_act),
                ..Default::default()
            };
            self.launch("c2_swiglu", [((l * inter) as u32).div_ceil(256), 1, 1], 256, &mut sa)?;
            self.launch_linear(inter, hidden, l, act_ptr, inter, use_bf16_act, ly.down_w.ptr(), self.sc.text_res.ptr(), hidden, 0, true)?;
        }
        self.launch_rmsnorm(self.sc.text_res.ptr(), self.norm_res.ptr(), self.sc.text_res.ptr(), hidden, l, eps, 0)?;

        // Replicate last row (lm_h, res_h) and prefix KV caches [0..prefix_len) to all b takes.
        let last_off = ((l - 1) * hidden * 4) as u64;
        let row_bytes = hidden * 4;
        for k in 0..b {
            let dst_off = (k * row_bytes) as u64;
            copy_dtod_async(self.sc.lm_h.ptr() + dst_off, self.sc.text.ptr() + last_off, row_bytes, &self.stream)?;
            copy_dtod_async(self.sc.res_h.ptr() + dst_off, self.sc.text_res.ptr() + last_off, row_bytes, &self.stream)?;
        }
        if b > 1 {
            let pref_bytes = plan.prefix_len * 256 * 4;
            let take_stride_bytes = (cache_len * 256 * 4) as u64;
            for li in 0..(n_base + n_res) {
                let (kc, vc) = self.kv_ptrs(li, b, cache_len);
                for k in 1..b {
                    copy_dtod_async(kc + (k as u64) * take_stride_bytes, kc, pref_bytes, &self.stream)?;
                    copy_dtod_async(vc + (k as u64) * take_stride_bytes, vc, pref_bytes, &self.stream)?;
                }
            }
        }
        Ok(())
    }

    /// Enqueue prep + noise copy + all (steps - zero) flow denoising steps onto `self.stream`.
    fn enqueue_flow_all(&self, b: usize, cap: usize, steps: usize, zero: usize) -> Result<()> {
        let cfg = &self.weights.cfg;
        let h_f = cfg.flow.hidden_size; // 1024
        let inter_f = cfg.flow.intermediate_size; // 4096
        let eps_f = cfg.eps(&cfg.flow);

        // 1. Prep: mu[b, 0] = lm_to_dit(lm_h[b]), mu[b, 1] = res_to_dit(res_h[b]), cond = cond_proj(x)
        self.launch_linear(
            2048, h_f, b, self.sc.lm_h.ptr(), 2048, false,
            self.lm_to_dit.w.ptr(), self.sc.mu.ptr(), 2 * h_f,
            self.lm_to_dit.b.as_ref().unwrap().ptr(), false,
        )?;
        self.launch_linear(
            2048, h_f, b, self.sc.res_h.ptr(), 2048, false,
            self.res_to_dit.w.ptr(), self.sc.mu.ptr() + (h_f * 4) as u64, 2 * h_f,
            self.res_to_dit.b.as_ref().unwrap().ptr(), false,
        )?;
        self.launch_linear(
            64, h_f, 4 * b, self.sc.x.ptr(), 64, false,
            self.est_cond.w.ptr(), self.sc.cond.ptr(), h_f,
            self.est_cond.b.as_ref().unwrap().ptr(), false,
        )?;

        // 2. Copy noise[b, d_aux[AUX_PATCH]] -> x[b]
        let mut nc = TtsOpArgs {
            b0: self.sc.x.ptr(), b1: self.sc.noise.ptr(), b2: self.sc.d_aux.ptr(),
            a0: b as u32, a1: cap as u32, a2: AUX_PATCH, a3: 0,
            ..Default::default()
        };
        self.launch("c2_copy_patch", [b as u32, 1, 1], 256, &mut nc)?;

        // 3. Unrolled flow iterations j in zero..steps
        let r_flow = 2 * b;
        for j in zero..steps {
            // xp = est_in(x [4*b, 64]) -> [4*b, 1024]
            self.launch_linear(
                64, h_f, 4 * b, self.sc.x.ptr(), 64, false,
                self.est_in.w.ptr(), self.sc.xp.ptr(), h_f,
                self.est_in.b.as_ref().unwrap().ptr(), false,
            )?;
            // seq[2*b, 11, 1024] = [mu(2)/0 | t_emb[j](1) | cond(4) | xp(4)]
            let mut sb = TtsOpArgs {
                b0: self.sc.seq.ptr(), b1: self.sc.mu.ptr(), b2: self.sc.temb.ptr(),
                b3: self.sc.cond.ptr(), b4: self.sc.xp.ptr(),
                a0: b as u32, a1: h_f as u32, a2: j as u32,
                ..Default::default()
            };
            self.launch("c2_flow_seq_build", [(r_flow * 11) as u32, 1, 1], 256, &mut sb)?;

            // 12-layer estimator stack (M = 2*b*11)
            self.enqueue_local_stack(&self.flow, self.sc.seq.ptr(), r_flow, 11, h_f, inter_f, eps_f)?;

            // Final norm ONLY on rows 7..11 of each branch -> normed_bf16 [8*b, 1024]
            self.launch_rmsnorm(
                self.sc.seq.ptr(), self.norm_flow.ptr(), self.sc.normed_bf16.ptr(),
                h_f, 4 * r_flow, eps_f, 3, // write_bf16 | flow_tail_7_11
            )?;
            // est_out: [8*b, 1024] -> vel [8*b, 64] (= [2*b, 256])
            self.launch_linear(
                h_f, 64, 4 * r_flow, self.sc.normed_bf16.ptr(), h_f, true,
                self.est_out.w.ptr(), self.sc.vel.ptr(), 64,
                self.est_out.b.as_ref().unwrap().ptr(), false,
            )?;
            // Euler CFG guidance update on x[b, 256]
            let mut fu = TtsOpArgs {
                b0: self.sc.x.ptr(), b1: self.sc.vel.ptr(), b2: self.sc.sched.ptr(),
                a0: b as u32, a1: j as u32,
                ..Default::default()
            };
            self.launch("c2_flow_update", [b as u32, 1, 1], 256, &mut fu)?;
        }
        Ok(())
    }

    /// Enqueue one autoregressive step onto `self.stream` (reads `pos` & `patch` from `d_aux`).
    fn enqueue_ar(&self, b: usize, cap: usize, cache_len: usize) -> Result<()> {
        let cfg = &self.weights.cfg;
        let h_b = cfg.backbone.hidden_size; // 2048
        let inter_b = cfg.backbone.intermediate_size; // 3072
        let eps_b = cfg.eps(&cfg.backbone);
        let h_e = cfg.encoder.hidden_size; // 1024
        let inter_e = cfg.encoder.intermediate_size; // 4096
        let eps_e = cfg.eps(&cfg.encoder);
        let n_base = self.base.len();

        // 1. stop_logits from PREVIOUS lm_h (before FSQ updates lm_h!)
        self.launch_linear(
            h_b, h_b, b, self.sc.lm_h.ptr(), h_b, false,
            self.stop_proj.w.ptr(), self.sc.stop_h.ptr(), h_b,
            self.stop_proj.b.as_ref().unwrap().ptr(), false,
        )?;
        let mut sl = TtsOpArgs { b0: self.sc.stop_h.ptr(), a0: (b * h_b) as u32, ..Default::default() };
        self.launch("c2_silu_inplace", [((b * h_b) as u32).div_ceil(256), 1, 1], 256, &mut sl)?;
        self.launch_linear(
            h_b, 2, b, self.sc.stop_h.ptr(), h_b, false,
            self.stop_head.w.ptr(), self.sc.stop_logits.ptr(), 2, 0, false,
        )?;

        // 2. Patch encoder: fe_in(x [4*b, 64]) -> feat -> [special, feat] -> 12L encoder -> cls -> enc_to_lm -> emb
        self.launch_linear(
            64, h_e, 4 * b, self.sc.x.ptr(), 64, false,
            self.fe_in.w.ptr(), self.sc.feat.ptr(), h_e,
            self.fe_in.b.as_ref().unwrap().ptr(), false,
        )?;
        let mut eb = TtsOpArgs {
            b0: self.sc.enc_in.ptr(), b1: self.special_token.ptr(), b2: self.sc.feat.ptr(),
            a0: b as u32, a1: h_e as u32,
            ..Default::default()
        };
        self.launch("c2_enc_build", [(b * 5) as u32, 1, 1], 256, &mut eb)?;
        self.enqueue_local_stack(&self.enc, self.sc.enc_in.ptr(), b, 5, h_e, inter_e, eps_e)?;
        let mut gf = TtsOpArgs {
            b0: self.sc.enc_in.ptr(), b1: self.sc.enc_cls.ptr(),
            a0: b as u32, a1: h_e as u32, a2: 5,
            ..Default::default()
        };
        self.launch("c2_gather_first_row", [b as u32, 1, 1], 256, &mut gf)?;
        self.launch_rmsnorm(self.sc.enc_cls.ptr(), self.norm_enc.ptr(), self.sc.enc_cls.ptr(), h_e, b, eps_e, 0)?;
        self.launch_linear(
            h_e, h_b, b, self.sc.enc_cls.ptr(), h_e, false,
            self.enc_to_lm.w.ptr(), self.sc.emb.ptr(), h_b,
            self.enc_to_lm.b.as_ref().unwrap().ptr(), false,
        )?;

        // 3. base_lm 14 layers (M = b <= 4, RoPE = 1)
        copy_dtod_async(self.sc.step_x.ptr(), self.sc.emb.ptr(), b * h_b * 4, &self.stream)?;
        for (li, ly) in self.base.iter().enumerate() {
            let (kc, vc) = self.kv_ptrs(li, b, cache_len);
            self.launch_rmsnorm(self.sc.step_x.ptr(), ly.ln1_w.ptr(), self.sc.normed_f32.ptr(), h_b, b, eps_b, 0)?;
            self.launch_linear(h_b, 2560, b, self.sc.normed_f32.ptr(), h_b, false, ly.qkv_w.ptr(), self.sc.qkv.ptr(), 2560, 0, false)?;
            let mut da = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: kc, b2: vc,
                b3: self.cos_lm.ptr(), b4: self.sin_lm.ptr(),
                b5: self.sc.attn_out.ptr(), b6: self.sc.d_aux.ptr(),
                a0: b as u32, a1: cache_len as u32, a2: 1, a3: AUX_POS,
                ..Default::default()
            };
            self.launch("c2_lm_rope_kv_attn_decode", [2, b as u32, 1], 256, &mut da)?;
            self.launch_linear(2048, h_b, b, self.sc.attn_out.ptr(), 2048, false, ly.o_w.ptr(), self.sc.step_x.ptr(), h_b, 0, true)?;

            self.launch_rmsnorm(self.sc.step_x.ptr(), ly.ln2_w.ptr(), self.sc.normed_f32.ptr(), h_b, b, eps_b, 0)?;
            self.launch_linear(h_b, 2 * inter_b, b, self.sc.normed_f32.ptr(), h_b, false, ly.gate_up_w.ptr(), self.sc.gate_up.ptr(), 2 * inter_b, 0, false)?;
            let mut sa = TtsOpArgs {
                b0: self.sc.gate_up.ptr(), b1: self.sc.normed_f32.ptr(),
                a0: b as u32, a1: inter_b as u32, a2: 0,
                ..Default::default()
            };
            self.launch("c2_swiglu", [((b * inter_b) as u32).div_ceil(256), 1, 1], 256, &mut sa)?;
            self.launch_linear(inter_b, h_b, b, self.sc.normed_f32.ptr(), inter_b, false, ly.down_w.ptr(), self.sc.step_x.ptr(), h_b, 0, true)?;
        }
        self.launch_rmsnorm(self.sc.step_x.ptr(), self.norm_base.ptr(), self.sc.step_x.ptr(), h_b, b, eps_b, 0)?;

        // 4. FSQ: step_x -> fsq_in -> fsq_inplace -> fsq_out -> lm_h
        self.launch_linear(
            h_b, cfg.fsq_dim, b, self.sc.step_x.ptr(), h_b, false,
            self.fsq_in.w.ptr(), self.sc.fsq_h.ptr(), cfg.fsq_dim,
            self.fsq_in.b.as_ref().unwrap().ptr(), false,
        )?;
        let mut fa = TtsOpArgs {
            b0: self.sc.fsq_h.ptr(), a0: (b * cfg.fsq_dim) as u32, f0: cfg.fsq_scale,
            ..Default::default()
        };
        self.launch("c2_fsq_inplace", [((b * cfg.fsq_dim) as u32).div_ceil(256), 1, 1], 256, &mut fa)?;
        self.launch_linear(
            cfg.fsq_dim, h_b, b, self.sc.fsq_h.ptr(), cfg.fsq_dim, false,
            self.fsq_out.w.ptr(), self.sc.lm_h.ptr(), h_b,
            self.fsq_out.b.as_ref().unwrap().ptr(), false,
        )?;

        // 5. residual_lm 4 layers (M = b <= 4, RoPE = 0)
        let mut cc = TtsOpArgs {
            b0: self.sc.lm_h.ptr(), b1: self.sc.emb.ptr(), b2: self.sc.fusion_in.ptr(),
            a0: b as u32, a1: h_b as u32,
            ..Default::default()
        };
        self.launch("c2_concat_rows", [b as u32, 1, 1], 256, &mut cc)?;
        self.launch_linear(
            2 * h_b, h_b, b, self.sc.fusion_in.ptr(), 2 * h_b, false,
            self.fusion.w.ptr(), self.sc.res_x.ptr(), h_b,
            self.fusion.b.as_ref().unwrap().ptr(), false,
        )?;
        for (li, ly) in self.res.iter().enumerate() {
            let (kc, vc) = self.kv_ptrs(n_base + li, b, cache_len);
            self.launch_rmsnorm(self.sc.res_x.ptr(), ly.ln1_w.ptr(), self.sc.normed_f32.ptr(), h_b, b, eps_b, 0)?;
            self.launch_linear(h_b, 2560, b, self.sc.normed_f32.ptr(), h_b, false, ly.qkv_w.ptr(), self.sc.qkv.ptr(), 2560, 0, false)?;
            let mut da = TtsOpArgs {
                b0: self.sc.qkv.ptr(), b1: kc, b2: vc,
                b3: self.cos_lm.ptr(), b4: self.sin_lm.ptr(),
                b5: self.sc.attn_out.ptr(), b6: self.sc.d_aux.ptr(),
                a0: b as u32, a1: cache_len as u32, a2: 0, a3: AUX_POS, // no RoPE
                ..Default::default()
            };
            self.launch("c2_lm_rope_kv_attn_decode", [2, b as u32, 1], 256, &mut da)?;
            self.launch_linear(2048, h_b, b, self.sc.attn_out.ptr(), 2048, false, ly.o_w.ptr(), self.sc.res_x.ptr(), h_b, 0, true)?;

            self.launch_rmsnorm(self.sc.res_x.ptr(), ly.ln2_w.ptr(), self.sc.normed_f32.ptr(), h_b, b, eps_b, 0)?;
            self.launch_linear(h_b, 2 * inter_b, b, self.sc.normed_f32.ptr(), h_b, false, ly.gate_up_w.ptr(), self.sc.gate_up.ptr(), 2 * inter_b, 0, false)?;
            let mut sa = TtsOpArgs {
                b0: self.sc.gate_up.ptr(), b1: self.sc.normed_f32.ptr(),
                a0: b as u32, a1: inter_b as u32, a2: 0,
                ..Default::default()
            };
            self.launch("c2_swiglu", [((b * inter_b) as u32).div_ceil(256), 1, 1], 256, &mut sa)?;
            self.launch_linear(inter_b, h_b, b, self.sc.normed_f32.ptr(), inter_b, false, ly.down_w.ptr(), self.sc.res_x.ptr(), h_b, 0, true)?;
        }
        self.launch_rmsnorm(self.sc.res_x.ptr(), self.norm_res.ptr(), self.sc.res_h.ptr(), h_b, b, eps_b, 0)?;

        // 6. Save predicted patch x[b] -> patches[b, d_aux[AUX_PATCH]]
        let mut pc = TtsOpArgs {
            b0: self.sc.x.ptr(), b1: self.sc.patches.ptr(), b2: self.sc.d_aux.ptr(),
            a0: b as u32, a1: cap as u32, a2: AUX_PATCH, a3: 1,
            ..Default::default()
        };
        self.launch("c2_copy_patch", [b as u32, 1, 1], 256, &mut pc)?;
        Ok(())
    }

    fn ensure_graphs(&mut self, key: GraphKey) -> Result<()> {
        if !self.use_graph {
            return Ok(());
        }
        if self.graphs.as_ref().is_some_and(|g| g.key == key) {
            return Ok(());
        }
        self.stream.synchronize()?;
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        let cap_f = self.enqueue_flow_all(key.b, key.cap, key.steps, key.zero);
        let g_flow = cap.end()?;
        cap_f?;
        let flow_all = g_flow.instantiate(0)?;

        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        let cap_ar = self.enqueue_ar(key.b, key.cap, key.cache_len);
        let g_ar = cap.end()?;
        cap_ar?;
        let ar = g_ar.instantiate(0)?;

        self.graphs = Some(CapturedGraphs { key, flow_all, ar });
        Ok(())
    }

    fn prepare_request(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<(Plan, FlowSchedule)> {
        let res = self.prepare_request_inner(req, b, noise);
        if res.is_err() {
            let _ = self.stream.synchronize();
        }
        res
    }

    fn prepare_request_inner(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<(Plan, FlowSchedule)> {
        ensure!((2..=64).contains(&req.steps), "steps must be in 2..=64, got {}", req.steps);
        let ref_len = self.voice(req.voice)?.ref_len;
        let plan = plan_request(req.text_ids.len(), ref_len, req.max_patches, self.weights.cfg.max_length)?;
        let sched = tables::guidance_schedule(req.steps, &req.schedule)?;

        let mut sd = Vec::with_capacity(2 * req.steps);
        for j in 0..req.steps {
            sd.push(sched.ws[j]);
            sd.push(sched.dts[j]);
        }
        self.sc.sched.write(0, bytemuck::cast_slice(&sd))?;
        let key = (req.steps, req.schedule.clone());
        let temb = if let Some(cached) = self.temb_cache.get(&key) {
            cached.as_slice()
        } else {
            let computed = self.host.time_table(req.steps, &req.schedule)?.concat();
            self.temb_cache.entry(key).or_insert(computed).as_slice()
        };
        self.sc.temb.write(0, bytemuck::cast_slice(temb))?;

        let mut flat = Vec::with_capacity(b * plan.cap * 256);
        for nk in noise.iter().take(b) {
            ensure!(nk.len() >= plan.cap * 256, "noise take too short ({} < {})", nk.len(), plan.cap * 256);
            flat.extend_from_slice(&nk[..plan.cap * 256]);
        }
        self.sc.noise.write(0, bytemuck::cast_slice(&flat))?;
        self.prefill(&req.text_ids, req.voice, b, &plan)?;
        self.ensure_graphs(GraphKey {
            b,
            steps: req.steps,
            zero: sched.zero,
            cap: plan.cap,
            cache_len: plan.cache_len,
        })?;
        memset_zero_async(self.sc.x.ptr(), b * 256 * 4, &self.stream)?;
        self.stream.synchronize()?;
        Ok((plan, sched))
    }

    fn run_one_patch(&mut self, b: usize, cap: usize, steps: usize, zero: usize, cache_len: usize, pos: usize, patch: usize, copy_patch: bool) -> Result<([f32; 8], f64, f64)> {
        let aux_u32: &mut [u32] = bytemuck::cast_slice_mut(self.sc.h_aux.host_slice_mut());
        aux_u32[AUX_POS as usize] = pos as u32;
        aux_u32[AUX_PATCH as usize] = patch as u32;
        let res = (|| -> Result<([f32; 8], f64, f64)> {
            copy_uva_async(self.sc.d_aux.ptr(), self.sc.h_aux.ptr(), 8, &self.stream)?;
            self.ev0.record(&self.stream)?;
            if let Some(g) = &self.graphs {
                g.flow_all.launch(&self.stream)?;
            } else {
                self.enqueue_flow_all(b, cap, steps, zero)?;
            }
            self.ev1.record(&self.stream)?;
            if let Some(g) = &self.graphs {
                g.ar.launch(&self.stream)?;
            } else {
                self.enqueue_ar(b, cap, cache_len)?;
            }
            self.ev2.record(&self.stream)?;
            copy_uva_async(self.sc.h_stop.ptr(), self.sc.stop_logits.ptr(), b * 2 * 4, &self.stream)?;
            if copy_patch {
                copy_uva_async(self.sc.h_patch.ptr(), self.sc.x.ptr(), b * 256 * 4, &self.stream)?;
            }
            self.stream.synchronize()?;
            let flow_ms = self.ev1.elapsed_ms(&self.ev0)? as f64;
            let lm_ms = self.ev2.elapsed_ms(&self.ev1)? as f64;
            let mut logits = [0f32; 8];
            let src: &[f32] = bytemuck::cast_slice(self.sc.h_stop.host_slice());
            logits[..b * 2].copy_from_slice(&src[..b * 2]);
            Ok((logits, flow_ms, lm_ms))
        })();
        if res.is_err() {
            let _ = self.stream.synchronize();
        }
        res
    }

    fn run_takes(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<(Vec<(Vec<f32>, bool)>, CaramelTiming)> {
        self.ctx.bind()?;
        let t0 = Instant::now();
        let (plan, sched) = self.prepare_request(req, b, noise)?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut flow_ms = 0.0;
        let mut lm_ms = 0.0;
        let mut finished: Vec<Option<usize>> = vec![None; b];
        let mut i = 0usize;
        let deadline = req.deadline.map(|d| Instant::now() + d);

        while i < plan.cap {
            if req.cancel.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)) {
                bail!("cancelled");
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                bail!("deadline exceeded");
            }
            let (logits, fm, lm) = self.run_one_patch(b, plan.cap, req.steps, sched.zero, plan.cache_len, plan.prefix_len + i, i, false)?;
            flow_ms += fm;
            lm_ms += lm;
            for k in 0..b {
                if i > 2 && logits[k * 2 + 1] > logits[k * 2] && finished[k].is_none() {
                    finished[k] = Some(i + 1);
                }
            }
            i += 1;
            if finished.iter().all(|f| f.is_some()) || i >= batch_patch_budget(&finished, plan.cap, b) {
                break;
            }
        }
        let budget = batch_patch_budget(&finished, plan.cap, b).min(i);
        let mut takes = Vec::with_capacity(b);
        for (k, f) in finished.iter().enumerate() {
            let t = f.unwrap_or(budget);
            let mut patches = vec![0f32; t * 256];
            if !patches.is_empty() {
                self.sc.patches.read(k * plan.cap * 256 * 4, bytemuck::cast_slice_mut(&mut patches))?;
            }
            takes.push((patches, f.is_some()));
        }
        let timing = CaramelTiming {
            prep_ms,
            prefill_ms: prep_ms,
            flow_ms,
            lm_ms,
            ..Default::default()
        };
        Ok((takes, timing))
    }

    fn generate_inner(&mut self, req: &CaramelRequest) -> Result<(Vec<(Vec<f32>, bool)>, Vec<DecodedTake>, CaramelTiming, usize)> {
        let b = req.best_of.clamp(1, MAX_TAKES);
        let ref_len = self.voice(req.voice)?.ref_len;
        let plan = plan_request(req.text_ids.len(), ref_len, req.max_patches, self.weights.cfg.max_length)?;
        let noise = inject_or_draw_noise(req.seed, b, plan.cap, None);
        let (takes, mut timing) = self.run_takes(req, b, &noise)?;
        let t = Instant::now();
        let decoded: Vec<DecodedTake> = takes
            .iter()
            .map(|(p, s)| Ok(DecodedTake { patches: p.clone(), stopped: *s, wav: self.vocoder.decode(p, false)? }))
            .collect::<Result<_>>()?;
        timing.vocoder_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let cands: Vec<ScoreCandidate> = decoded
            .iter()
            .map(|d| ScoreCandidate { patches: &d.patches, wav: &d.wav, stopped: d.stopped })
            .collect();
        let best = score_candidates(&cands, &self.voices[req.voice].ref_vec, 48_000)?;
        timing.score_ms = t.elapsed().as_secs_f64() * 1e3;
        Ok((takes, decoded, timing, best))
    }

    /// Buffered synthesis: `best_of` takes, scored, winner vocoded and mastered.
    pub fn generate(&mut self, req: &CaramelRequest) -> Result<CaramelResult> {
        let (takes, decoded, mut timing, best) = self.generate_inner(req)?;
        let t = Instant::now();
        let pcm = master_audio(&decoded[best].wav, 48_000, TARGET_LUFS, self.ffmpeg.as_deref());
        timing.master_ms = t.elapsed().as_secs_f64() * 1e3;
        let patches = decoded[best].patches.len() / 256;
        Ok(CaramelResult {
            pcm,
            sample_rate: 48_000,
            timing,
            best: (takes.len() > 1).then_some(best),
            patches,
            stop: if takes[best].1 { CaramelStop::Eos } else { CaramelStop::MaxPatches },
        })
    }

    /// Winner's unmastered vocoder output (determinism & parity tests).
    pub fn generate_unmastered(&mut self, req: &CaramelRequest) -> Result<CaramelResult> {
        let (takes, decoded, timing, best) = self.generate_inner(req)?;
        let patches = decoded[best].patches.len() / 256;
        Ok(CaramelResult {
            pcm: decoded[best].wav.clone(),
            sample_rate: 48_000,
            timing,
            best: (takes.len() > 1).then_some(best),
            patches,
            stop: if takes[best].1 { CaramelStop::Eos } else { CaramelStop::MaxPatches },
        })
    }

    /// True incremental streaming synthesis: emits unmastered 48 kHz chunks via `on_chunk`
    /// every `chunk_frames / 4` patches *as they are generated* (low TTFA, immediate cancel).
    pub fn stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, req: &CaramelRequest, mut on_chunk: F) -> Result<CaramelResult> {
        self.ctx.bind()?;
        let start = Instant::now();
        let one = CaramelRequest {
            best_of: 1,
            steps: if req.steps == 0 { 7 } else { req.steps },
            ..req.clone()
        };
        let ref_len = self.voice(one.voice)?.ref_len;
        let plan = plan_request(one.text_ids.len(), ref_len, one.max_patches, self.weights.cfg.max_length)?;
        let noise = inject_or_draw_noise(one.seed, 1, plan.cap, None);
        let (plan, sched) = self.prepare_request(&one, 1, &noise)?;
        let prep_ms = start.elapsed().as_secs_f64() * 1e3;

        self.vocoder.reset_state()?;
        let per_chunk = (one.chunk_frames.max(4) / 4).max(1);
        let deadline = one.deadline.map(|d| Instant::now() + d);

        let mut pending = Vec::<f32>::with_capacity(per_chunk * 256);
        let mut flow_ms = 0.0;
        let mut lm_ms = 0.0;
        let mut vocoder_ms = 0.0;
        let mut ttfa_ms = 0.0;
        let mut sent = 0usize;
        let mut stop = CaramelStop::MaxPatches;

        for i in 0..plan.cap {
            if one.cancel.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)) {
                stop = CaramelStop::Cancelled;
                break;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                stop = CaramelStop::Deadline;
                break;
            }
            let (logits, fm, lm) = self.run_one_patch(1, plan.cap, one.steps, sched.zero, plan.cache_len, plan.prefix_len + i, i, true)?;
            flow_ms += fm;
            lm_ms += lm;
            let patch_slice: &[f32] = bytemuck::cast_slice(&self.sc.h_patch.host_slice()[..256 * 4]);
            pending.extend_from_slice(patch_slice);

            let eos = i > 2 && logits[1] > logits[0];
            let flush = (pending.len() / 256 >= per_chunk) || eos || (i + 1 == plan.cap);
            if flush && !pending.is_empty() {
                let tv = Instant::now();
                let wav = self.vocoder.decode(&pending, true)?;
                vocoder_ms += tv.elapsed().as_secs_f64() * 1e3;
                if ttfa_ms == 0.0 {
                    ttfa_ms = start.elapsed().as_secs_f64() * 1e3;
                }
                sent += pending.len() / 256;
                pending.clear();
                if !on_chunk(&wav)? {
                    stop = CaramelStop::ConsumerClosed;
                    break;
                }
            }
            if eos {
                stop = CaramelStop::Eos;
                break;
            }
        }
        Ok(CaramelResult {
            pcm: Vec::new(),
            sample_rate: 48_000,
            timing: CaramelTiming {
                prep_ms,
                prefill_ms: prep_ms,
                flow_ms,
                lm_ms,
                vocoder_ms,
                ttfa_ms,
                ..Default::default()
            },
            best: None,
            patches: sent,
            stop,
        })
    }

    #[doc(hidden)]
    pub fn debug_prefill(&mut self, ids: &[u32], voice: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        self.ctx.bind()?;
        let ref_len = self.voice(voice)?.ref_len;
        let plan = plan_request(ids.len(), ref_len, 0, self.weights.cfg.max_length)?;
        self.prefill(ids, voice, 1, &plan)?;
        self.stream.synchronize()?;
        let mut lm_h = vec![0f32; 2048];
        let mut res_h = vec![0f32; 2048];
        self.sc.lm_h.read(0, bytemuck::cast_slice_mut(&mut lm_h))?;
        self.sc.res_h.read(0, bytemuck::cast_slice_mut(&mut res_h))?;
        Ok((lm_h, res_h))
    }

    #[doc(hidden)]
    pub fn debug_run_takes(&mut self, req: &CaramelRequest, b: usize, noise: &[Vec<f32>]) -> Result<Vec<(Vec<f32>, bool)>> {
        Ok(self.run_takes(req, b, noise)?.0)
    }

    #[doc(hidden)]
    pub fn debug_ar_state(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.ctx.bind()?;
        let read = |buf: &DeviceBuffer, n: usize| -> Result<Vec<f32>> {
            let mut v = vec![0f32; n];
            buf.read(0, bytemuck::cast_slice_mut(&mut v))?;
            Ok(v)
        };
        Ok((
            read(&self.sc.emb, 2048)?,
            read(&self.sc.step_x, 2048)?,
            read(&self.sc.lm_h, 2048)?,
            read(&self.sc.res_h, 2048)?,
            read(&self.sc.stop_logits, 2)?,
        ))
    }
}
