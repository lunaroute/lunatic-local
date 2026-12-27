//! Native zero-`cuBLAS` NVIDIA CUDA engine and 48 kHz vocoder for **Caramel-2** (`naklecha/caramel-2`).
//!
//! - Model weights (`model.safetensors`, ~2.16 GiB BF16) are uploaded directly to VRAM with
//!   load-time fused `qkv` (`[2560, H]`) and `gate_up` (`[2*I, H]`) projections (zero extra VRAM).
//! - Vocoder weights (`vocoder.safetensors`, ~240 MiB F32) run in pure FP32 (`>115 dB` SNR vs MLX)
//!   with repacked multi-phase `ConvTranspose1d` weights (`[stride, C_out, 2*C_in]`) and GPU-resident
//!   causal history buffers for bit-identical streaming vs buffered decoding.

use crate::params::TtsOpArgs;
use crate::runtime::{copy_dtod_async, memset_zero_async, Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
use anyhow::{bail, ensure, Result};
use model::caramel::weights::CaramelWeights;
use std::sync::Arc;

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
