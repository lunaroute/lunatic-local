//! GPU decode kernels: GEMV over the sidecar's two streams.

use anyhow::{anyhow, Result};
use quant::Canonical;
use sidecar::Sidecar;
use vk::{Buf, Gpu};

const GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv.spv"));

/// (FORMAT id, codes bytes per block, params bytes per block, weights per block)
/// as the shader expects. Formats whose block is not the kernel's weight group
/// are chunked to 32 weights (scalar, Q8).
pub fn layout(c: Canonical) -> Option<(u32, u32, u32, u32)> {
    use Canonical::*;
    Some(match c {
        F32 => (0, 128, 0, 32),
        F16 => (1, 64, 0, 32),
        Q8 => (2, 32, 2, 32),
        Q2K => (3, 64, 20, 256),
        Q3K => (4, 96, 14, 256),
        Q4K => (5, 128, 16, 256),
        Q5K => (6, 160, 16, 256),
        Q6K => (7, 192, 18, 256),
        Iq4Xs => (14, 128, 8, 256),
        // IQ2/IQ3 grid formats need their lookup tables in the kernel.
        Iq4Nl | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S => return None,
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Pc {
    n_rows: u32,
    blocks_per_row: u32,
    weights_per_row: u32,
}

/// The activation side of a GEMV: f32 source, int8 form and per-32 scales.
pub struct Act {
    pub x: Buf,
    pub q8: Buf,
    pub sa: Buf,
}

/// A tensor resident on the GPU, ready to be re-dispatched.
pub struct Resident {
    pub name: String,
    pub rows: u32,
    pub weights_per_row: u32,
    pub bytes: u64,
    pub fmt: u32,
    pub cb: u32,
    pub pb: u32,
    pub blocks_per_row: u32,
    codes: Buf,
    params: Buf,
    out: Buf,
}

impl Resident {
    pub fn upload(gpu: &Gpu, sc: &Sidecar, name: &str) -> Result<Resident> {
        let e = sc
            .tensor(name)
            .ok_or_else(|| anyhow!("no tensor {name} in sidecar"))?
            .clone();
        let (fmt, cb, pb, we) = layout(e.canonical)
            .ok_or_else(|| anyhow!("{}: format {:?} has no GPU kernel yet", e.name, e.canonical))?;
        // the sidecar's n_blocks counts the whole tensor; a row is what matters here
        let k = e.n_blocks * e.canonical.block_elems() / e.rows;
        if k % we as u64 != 0 {
            anyhow::bail!(
                "{}: k={k} is not a multiple of the kernel's {we}-weight group (1-D tensor?)",
                e.name
            );
        }
        let blocks_per_row = (k / we as u64) as u32;

        let codes = gpu.alloc(e.codes_len)?;
        gpu.write_buf(&codes, sc.codes(&e))?;
        let params = if e.params_len > 0 {
            let b = gpu.alloc(e.params_len)?;
            gpu.write_buf(&b, sc.params(&e))?;
            b
        } else {
            gpu.alloc(4)?
        };
        let out = gpu.alloc(e.rows * 4)?;
        // the activation buffer is per-call; bind a dummy here and rebind below
        Ok(Resident {
            name: e.name,
            rows: e.rows as u32,
            weights_per_row: k as u32,
            bytes: e.codes_len + e.params_len,
            fmt,
            cb,
            pb,
            blocks_per_row,
            codes,
            params,
            out,
        })
    }

    /// Dispatch against this tensor's streams and return seconds per iteration.
    pub fn run(&self, gpu: &Gpu, x: &Act, iters: u32) -> Result<f64> {
        let pipe = gpu.new_pipe(
            GEMV_SPV,
            &[&self.codes, &self.params, &x.x, &self.out, &x.q8, &x.sa],
            12,
            256,
            &[(0, self.fmt), (1, self.cb), (2, self.pb)],
        )?;
        let pc = Pc {
            n_rows: self.rows,
            blocks_per_row: self.blocks_per_row,
            weights_per_row: self.weights_per_row,
        };
        gpu.run(&pipe, bytemuck::bytes_of(&pc), self.rows.div_ceil(8), iters)
    }

    pub fn read_out(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.rows as usize];
        gpu.read_buf(&self.out, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    /// Quantize the activation row to int8 (one scale per 32 values) so the
    /// kernel moves one byte per weight instead of four.
    pub fn act(&self, gpu: &Gpu, x: &[f32]) -> Result<Act> {
        let k = self.weights_per_row as usize;
        let (q, scales) = quant::quantize_acts(&x[..k]);
        let mut packed = vec![0u32; k / 4];
        for (i, v) in q.iter().enumerate() {
            packed[i / 4] |= (*v as u8 as u32) << ((i % 4) * 8);
        }
        let qb = gpu.alloc((k / 4 * 4) as u64)?;
        gpu.write_buf(&qb, bytemuck::cast_slice(&packed))?;
        let sb = gpu.alloc(scales.len() as u64 * 4)?;
        gpu.write_buf(&sb, bytemuck::cast_slice(&scales))?;
        let xb = gpu.alloc(k as u64 * 4)?;
        gpu.write_buf(&xb, bytemuck::cast_slice(&x[..k]))?;
        Ok(Act { q8: qb, sa: sb, x: xb })
    }
}

/// Convenience: upload, run once, read back. Used by the parity tests.
pub fn gemv(gpu: &Gpu, sc: &Sidecar, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let r = Resident::upload(gpu, sc, name)?;
    let xb = r.act(gpu, x)?;
    r.run(gpu, &xb, 1)?;
    r.read_out(gpu)
}
