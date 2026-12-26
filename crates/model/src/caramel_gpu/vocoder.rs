//! Native Apple Silicon Metal vocoder for Caramel-2 (F32, Metal 4 MPP / M5 NAX + fallback).
//!
//! Decodes 25 Hz latent frames `[frames][64]` into 48 kHz mono samples (`1920` samples/frame)
//! in chunks of up to `MAX_VOC_FRAMES` frames with carried causal convolution context and
//! 1-frame transposed-conv overlap, matching the CPU vocoder bit-closely (~120 dB SNR vs MLX).

use super::*;
use crate::caramel::weights::CaramelWeights;
use anyhow::{bail, Result};

/// Maximum 25 Hz frames decoded per Metal pass (64 frames = 2.56 s = 122,880 samples).
/// Peak ping-pong buffer size: 3 × 122,880 × 32 × 4 B ≈ 45 MiB.
const MAX_VOC_FRAMES: usize = 64;
const PING_FLOATS: usize = MAX_VOC_FRAMES * 1920 * 32 + 2048 * 4;

struct UnitOffs {
    a0: usize,
    w1: usize,
    b1: usize,
    dil: usize,
    pad: usize,
    a2: usize,
    w3: usize,
    b3: usize,
    hist: usize, // offset in arena `v`
}

struct BlockOffs {
    sr_scale: usize,
    sr_bias: usize,
    up_a: usize,
    up_w: usize,
    up_b: usize,
    c_in: usize,
    c_out: usize,
    stride: usize,
    prev_x: usize, // 1-frame left context in arena `v`
    units: [UnitOffs; 3],
}

pub struct CaramelVocoderGpu {
    v: Buf,
    _w: Buf,
    // Arena offsets (floats)
    buf_a: usize,
    buf_b: usize,
    buf_c: usize,
    out_wav: usize,
    hist_scratch: usize,
    hist_in: usize,
    hist_out: usize,
    hist_start: usize,
    hist_total: usize,
    // Weight offsets (floats) in `_w`
    in0_w: usize,
    in0_b: usize,
    in1_w: usize,
    in1_b: usize,
    out_a: usize,
    out_w: usize,
    out_b: usize,
    blocks: Vec<BlockOffs>,
    // 5 compiled pipelines for the entire vocoder
    p_snake: Pipe,
    p_dw: Pipe,
    p_pw: Pipe,
    p_convt: Pipe,
    p_out: Pipe,
}

impl CaramelVocoderGpu {
    pub fn load(gpu: &Gpu, w: &CaramelWeights, disable_mpp: bool) -> Result<Self> {
        let mut w_data: Vec<f32> = Vec::with_capacity(48_000_000);
        let mut push_w = |name: &str, want: &[usize]| -> Result<usize> {
            let t = w.vocoder_tensor(name)?;
            if t.shape != want {
                bail!("vocoder tensor {name}: shape {:?}, expected {want:?}", t.shape);
            }
            let off = w_data.len();
            w_data.extend_from_slice(&t.as_f32()?);
            // Keep 4-float (16-byte) alignment for float4 loads.
            while w_data.len() % 4 != 0 {
                w_data.push(0.0);
            }
            Ok(off)
        };

        let in0_w = push_w("in0.w", &[64, 7, 1])?;
        let in0_b = push_w("in0.b", &[64])?;
        let in1_w = push_w("in1.w", &[2048, 1, 64])?;
        let in1_b = push_w("in1.b", &[2048])?;

        // Arena layout: 3 ping-pong buffers + output wav + hist scratch + all state histories.
        let mut ao = 0usize;
        let mut alloc_a = |n: usize| -> usize {
            let s = ao;
            ao += (n + 3) & !3;
            s
        };
        let buf_a = alloc_a(PING_FLOATS);
        let buf_b = alloc_a(PING_FLOATS);
        let buf_c = alloc_a(PING_FLOATS);
        let out_wav = alloc_a(MAX_VOC_FRAMES * 1920);
        let hist_scratch = alloc_a(64 * 1024);
        let hist_start = alloc_a(0);
        let hist_in = alloc_a(6 * 64);

        const C_IN: [usize; 6] = [2048, 1024, 512, 256, 128, 64];
        const C_OUT: [usize; 6] = [1024, 512, 256, 128, 64, 32];
        const K: [usize; 6] = [16, 12, 10, 4, 4, 4];
        let rates = w.cfg.vocoder_rates;
        let mut blocks = Vec::with_capacity(6);
        for (bi, &stride) in rates.iter().enumerate() {
            let (c_in, c_out, k) = (C_IN[bi], C_OUT[bi], K[bi]);
            let bp = format!("b{bi}");
            let prev_x = alloc_a(c_in);
            let mut units_v = Vec::with_capacity(3);
            for (ri, &dil) in [1usize, 3, 9].iter().enumerate() {
                let q = format!("{bp}.r{ri}");
                let pad = 6 * dil;
                units_v.push(UnitOffs {
                    a0: push_w(&format!("{q}.a0"), &[1, 1, c_out])?,
                    w1: push_w(&format!("{q}.w1"), &[c_out, 7, 1])?,
                    b1: push_w(&format!("{q}.b1"), &[c_out])?,
                    dil,
                    pad,
                    a2: push_w(&format!("{q}.a2"), &[1, 1, c_out])?,
                    w3: push_w(&format!("{q}.w3"), &[c_out, 1, c_out])?,
                    b3: push_w(&format!("{q}.b3"), &[c_out])?,
                    hist: alloc_a(pad * c_out),
                });
            }
            let units: [UnitOffs; 3] = units_v.try_into().ok().expect("3 units");
            blocks.push(BlockOffs {
                sr_scale: push_w(&format!("{bp}.sr_scale"), &[1, 1, c_in])?,
                sr_bias: push_w(&format!("{bp}.sr_bias"), &[1, 1, c_in])?,
                up_a: push_w(&format!("{bp}.up_a"), &[1, 1, c_in])?,
                up_w: push_w(&format!("{bp}.up_w"), &[c_out, k, c_in])?,
                up_b: push_w(&format!("{bp}.up_b"), &[c_out])?,
                c_in,
                c_out,
                stride,
                prev_x,
                units,
            });
        }
        let out_a = push_w("out.a", &[1, 1, 32])?;
        let out_w = push_w("out.w", &[1, 7, 32])?;
        let out_b = push_w("out.b", &[1])?;
        let hist_out = alloc_a(6 * 32);
        let total_a = alloc_a(0);
        let hist_total = total_a - hist_start;

        let v = alloc_f32(gpu, total_a)?;
        let w_buf = upload_f32(gpu, &w_data)?;
        let defs = if disable_mpp { "#define DISABLE_CARAMEL_MPP 1\n" } else { "" };
        let p_snake = compile_op(gpu, COps::VocSnake, &[&v, &w_buf], "")?;
        let p_dw = compile_op(gpu, COps::VocDwConv, &[&v, &w_buf], "")?;
        let p_pw = compile_op(gpu, COps::VocPwConv, &[&v, &w_buf], defs)?;
        let p_convt = compile_op(gpu, COps::VocConvT, &[&v, &w_buf], defs)?;
        let p_out = compile_op(gpu, COps::VocOutConv, &[&v, &w_buf], "")?;

        Ok(Self {
            v, _w: w_buf, buf_a, buf_b, buf_c, out_wav, hist_scratch, hist_in, hist_out, hist_start, hist_total,
            in0_w, in0_b, in1_w, in1_b, out_a, out_w, out_b, blocks,
            p_snake, p_dw, p_pw, p_convt, p_out,
        })
    }

    /// Zero all streaming convolution histories and overlap frames (start of a new utterance).
    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        gpu.run_items(&[Item::Fill(&self.v, (self.hist_start * 4) as u64, (self.hist_total * 4) as u64, 0, true)], 1)?;
        Ok(())
    }

    /// Decode `[frames][64]` latents into 48 kHz mono samples (`frames * 1920`).
    /// When `carry_state == false`, resets state first (buffered utterance decode).
    /// When `carry_state == true`, continues from the previous chunk's carried state (streaming).
    pub fn decode(&self, gpu: &Gpu, latents: &[f32], carry_state: bool) -> Result<Vec<f32>> {
        if latents.is_empty() || latents.len() % 64 != 0 {
            bail!("vocoder latents must be non-empty [frames][64]");
        }
        if !carry_state {
            self.reset_state(gpu)?;
        }
        let total_frames = latents.len() / 64;
        let mut out = Vec::with_capacity(total_frames * 1920);
        let mut off = 0usize;
        while off < total_frames {
            let chunk = (total_frames - off).min(MAX_VOC_FRAMES);
            self.decode_chunk(gpu, &latents[off * 64..(off + chunk) * 64], chunk, &mut out)?;
            off += chunk;
        }
        Ok(out)
    }

    fn decode_chunk(&self, gpu: &Gpu, chunk: &[f32], frames: usize, out: &mut Vec<f32>) -> Result<()> {
        write_f32_at(gpu, &self.v, self.buf_a, chunk)?;

        enum Op<'a> {
            D1(&'a Pipe, CaramelParams, u32),
            D2(&'a Pipe, CaramelParams, u32, u32),
            Copy(usize, usize, usize), // src_off, dst_off, n_floats
        }
        let mut ops: Vec<Op<'_>> = Vec::with_capacity(256);

        let push_hist_update = |ops: &mut Vec<Op<'_>>, x_off: usize, hist_off: usize, l: usize, pad: usize, c: usize| {
            if l >= pad {
                ops.push(Op::Copy(x_off + (l - pad) * c, hist_off, pad * c));
            } else {
                let keep = pad - l;
                ops.push(Op::Copy(hist_off + l * c, self.hist_scratch, keep * c));
                ops.push(Op::Copy(self.hist_scratch, hist_off, keep * c));
                ops.push(Op::Copy(x_off, hist_off + keep * c, l * c));
            }
        };

        // in0: depthwise k=7 on 64 ch (buf_a -> buf_b), update hist_in
        ops.push(Op::D1(
            &self.p_dw,
            CaramelParams::new(frames, 64, 1, 6).offsets(self.buf_a, self.buf_b, self.hist_in, self.in0_w, self.in0_b),
            ((frames * 64) as u32).div_ceil(256),
        ));
        push_hist_update(&mut ops, self.buf_a, self.hist_in, frames, 6, 64);

        // in1: pointwise 64 -> 2048 (buf_b -> buf_a)
        ops.push(Op::D2(
            &self.p_pw,
            CaramelParams::new(64, 2048, frames, 1).offsets(self.buf_b, self.buf_a, self.in1_w, self.in1_b, 0),
            2048u32.div_ceil(32),
            (frames as u32).div_ceil(64),
        ));

        let mut cur_frames = frames;
        // Invariant at loop entry: `x` lives in `buf_a` (`cur_frames × c_in`).
        for b in &self.blocks {
            // 1. snake(x * sr_scale + sr_bias, up_a) -> buf_b + c_in (leaving room for prev_x at buf_b)
            ops.push(Op::Copy(b.prev_x, self.buf_b, b.c_in));
            ops.push(Op::D1(
                &self.p_snake,
                CaramelParams::new(cur_frames * b.c_in, b.c_in, 0, 1)
                    .offsets(self.buf_a, self.buf_b + b.c_in, b.up_a, b.sr_scale, b.sr_bias),
                ((cur_frames * b.c_in) as u32).div_ceil(256),
            ));
            // Save last frame of snake output as prev_x for the next chunk.
            ops.push(Op::Copy(self.buf_b + cur_frames * b.c_in, b.prev_x, b.c_in));

            // 2. transposed conv1d (buf_b [cur_frames + 1, c_in] -> buf_a [cur_frames * stride, c_out])
            for phase in 0..b.stride {
                let mut p = CaramelParams::new(b.c_in, b.c_out, cur_frames, b.stride)
                    .offsets(self.buf_b, self.buf_a, b.up_w, b.up_b, 0);
                p.n4 = phase as u32;
                ops.push(Op::D2(
                    &self.p_convt,
                    p,
                    (b.c_out as u32).div_ceil(32),
                    (cur_frames as u32).div_ceil(64),
                ));
            }
            cur_frames *= b.stride;

            // 3. 3 residual units: y0 = snake(x, a0) -> dw(y0) -> y2 = snake(y1, a2) -> x += pw(y2)
            for u in &b.units {
                ops.push(Op::D1(
                    &self.p_snake,
                    CaramelParams::new(cur_frames * b.c_out, b.c_out, 0, 0)
                        .offsets(self.buf_a, self.buf_b, u.a0, 0, 0),
                    ((cur_frames * b.c_out) as u32).div_ceil(256),
                ));
                ops.push(Op::D1(
                    &self.p_dw,
                    CaramelParams::new(cur_frames, b.c_out, u.dil, u.pad)
                        .offsets(self.buf_b, self.buf_c, u.hist, u.w1, u.b1),
                    ((cur_frames * b.c_out) as u32).div_ceil(256),
                ));
                push_hist_update(&mut ops, self.buf_b, u.hist, cur_frames, u.pad, b.c_out);
                ops.push(Op::D1(
                    &self.p_snake,
                    CaramelParams::new(cur_frames * b.c_out, b.c_out, 0, 0)
                        .offsets(self.buf_c, self.buf_b, u.a2, 0, 0),
                    ((cur_frames * b.c_out) as u32).div_ceil(256),
                ));
                ops.push(Op::D2(
                    &self.p_pw,
                    CaramelParams::new(b.c_out, b.c_out, cur_frames, 3) // bias + residual add into buf_a
                        .offsets(self.buf_b, self.buf_a, u.w3, u.b3, 0),
                    (b.c_out as u32).div_ceil(32),
                    (cur_frames as u32).div_ceil(64),
                ));
            }
        }

        // Final snake (buf_a -> buf_b), out_conv + tanh (buf_b -> out_wav), update hist_out.
        ops.push(Op::D1(
            &self.p_snake,
            CaramelParams::new(cur_frames * 32, 32, 0, 0).offsets(self.buf_a, self.buf_b, self.out_a, 0, 0),
            ((cur_frames * 32) as u32).div_ceil(256),
        ));
        ops.push(Op::D1(
            &self.p_out,
            CaramelParams::new(cur_frames, 32, 0, 0)
                .offsets(self.buf_b, self.out_wav, self.hist_out, self.out_w, self.out_b),
            (cur_frames as u32).div_ceil(256),
        ));
        push_hist_update(&mut ops, self.buf_b, self.hist_out, cur_frames, 6, 32);

        // Lower to a single GPU submission.
        let mut params_store: Vec<CaramelParams> = Vec::with_capacity(ops.len());
        for op in &ops {
            match op {
                Op::D1(_, p, _) | Op::D2(_, p, _, _) => params_store.push(*p),
                Op::Copy(..) => {}
            }
        }
        let mut items: Vec<Item<'_>> = Vec::with_capacity(ops.len());
        let mut pi = 0usize;
        for op in &ops {
            match *op {
                Op::D1(pipe, _, gx) => {
                    items.push(Item::Dispatch(pipe, bytemuck::bytes_of(&params_store[pi]), gx));
                    pi += 1;
                }
                Op::D2(pipe, _, gx, gy) => {
                    items.push(Item::Dispatch2(pipe, bytemuck::bytes_of(&params_store[pi]), gx, gy, true));
                    pi += 1;
                }
                Op::Copy(src, dst, n) => {
                    items.push(Item::Copy(&self.v, (src * 4) as u64, &self.v, (dst * 4) as u64, (n * 4) as u64));
                }
            }
        }
        gpu.run_items(&items, 1)?;
        let samples = read_f32_at(gpu, &self.v, self.out_wav, cur_frames)?;
        out.extend_from_slice(&samples);
        Ok(())
    }
}
