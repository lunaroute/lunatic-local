//! Metal engine for NVIDIA Dory 2.0 (see `dory2.rs` for the config and the
//! CPU reference). This file so far holds the engine-private DeltaProduct
//! kernels from `dory2.metal` and the per-visit recurrent state buffers.
//!
//! The DeltaProduct ops start from the six projected vectors (computed by the
//! shared multiply kernels) and produce the vector that feeds the output
//! projection:
//!
//! - OP 1 `conv`: causal depthwise convolution with SiLU, updating the tail.
//! - OP 2 `prep`: L2-normalise key and query heads in place; `exp(g)`, `β`.
//! - OP 3 `recur`: the state recurrence, every token of the chunk in order.
//! - OP 4 `gate_norm`: `o ⊙ silu(z)`, grouped RMSNorm, times `ssm_norm`.
//!
//! All buffers are f32 and token-major. Every dimension travels in
//! [`GdpFrame`], passed as the push constants of each dispatch.

// The kernels have no caller outside the tests until the engine is added;
// remove this when it is.
#![cfg_attr(not(test), allow(dead_code))]

use crate::dory2::{Dory2Config, L2_EPS};
use anyhow::{ensure, Result};
use vk::{Buf, Gpu, Item, Pipe};

const MSL: &str = include_str!("dory2.metal");
/// Threads per threadgroup for every DeltaProduct op.
const LOCAL: u32 = 64;

fn compile_op(gpu: &Gpu, op: u32, bufs: &[&Buf]) -> Result<Pipe> {
    let src = format!("#define OP {op}\n{MSL}");
    gpu.native_pipe(&src, bufs, std::mem::size_of::<GdpFrame>() as u32, LOCAL)
}

/// Dimensions and chunk length for one DeltaProduct dispatch. Matches
/// `struct GdpFrame` in `dory2.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GdpFrame {
    pub num_tokens: u32,
    pub conv_dim: u32,
    pub conv_kernel: u32,
    pub householder: u32,
    pub key_heads: u32,
    pub key_dim: u32,
    pub val_heads: u32,
    pub val_dim: u32,
    pub rms_eps: f32,
    pub l2_eps: f32,
    pub pad0: u32,
    pub pad1: u32,
}

impl GdpFrame {
    pub(crate) fn new(cfg: &Dory2Config, num_tokens: usize) -> Self {
        Self {
            num_tokens: num_tokens as u32,
            conv_dim: cfg.conv_dim() as u32,
            conv_kernel: cfg.gdp_conv_kernel as u32,
            householder: cfg.gdp_householder as u32,
            key_heads: cfg.gdp_key_heads as u32,
            key_dim: cfg.gdp_key_dim as u32,
            val_heads: cfg.gdp_val_heads as u32,
            val_dim: cfg.gdp_val_dim as u32,
            rms_eps: cfg.rms_eps,
            l2_eps: L2_EPS,
            pad0: 0,
            pad1: 0,
        }
    }

    fn total_threads(&self, op: GdpOp) -> u32 {
        let (n, m) = (self.num_tokens, self.householder);
        match op {
            GdpOp::Conv => self.conv_dim,
            GdpOp::Prep => n * ((m + 1) * self.key_heads + self.val_heads + m * self.val_heads),
            GdpOp::Recur => self.val_heads * self.val_dim,
            GdpOp::GateNorm => n * self.key_heads,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GdpOp {
    Conv = 1,
    Prep = 2,
    Recur = 3,
    GateNorm = 4,
}

/// One DeltaProduct op with its buffers bound.
pub(crate) struct Dory2Op {
    pipe: Pipe,
    op: GdpOp,
}

impl Dory2Op {
    /// The dispatch for a chunk described by `frame`.
    pub(crate) fn item<'a>(&'a self, frame: &'a GdpFrame) -> Item<'a> {
        let groups = frame.total_threads(self.op).div_ceil(LOCAL).max(1);
        Item::Dispatch(&self.pipe, bytemuck::bytes_of(frame), groups)
    }
}

/// The DeltaProduct kernels of `dory2.metal`. Pipelines bind their buffers
/// when built, so each method builds one op over the given buffers; `new`
/// compiles every op once so a source error shows at load.
pub(crate) struct Dory2Kernels {
    _private: (),
}

impl Dory2Kernels {
    pub(crate) fn new(gpu: &Gpu) -> Result<Self> {
        let dummy = gpu.alloc(16)?;
        for (op, n_bufs) in [(GdpOp::Conv, 6), (GdpOp::Prep, 7), (GdpOp::Recur, 5), (GdpOp::GateNorm, 4)] {
            let bufs: Vec<&Buf> = std::iter::repeat_n(&dummy, n_bufs).collect();
            compile_op(gpu, op as u32, &bufs)?;
        }
        Ok(Self { _private: () })
    }

    fn bind(&self, gpu: &Gpu, op: GdpOp, bufs: &[&Buf]) -> Result<Dory2Op> {
        Ok(Dory2Op { pipe: compile_op(gpu, op as u32, bufs)?, op })
    }

    /// OP 1. Reads `v` (`n × m·val_heads·val_dim`), `k` (`n × m·key_heads·key_dim`),
    /// `q` (`n × key_heads·key_dim`) as the concatenation `v | k | q`
    /// (`conv_dim` channels) and `conv_w` (`[channel][tap]`, last tap on the
    /// current token). `tail` (`(kernel − 1) × conv_dim`, oldest first) holds
    /// the previous pre-convolution vectors and is updated. Writes SiLU'd
    /// channels to `out` (`n × conv_dim`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv(&self, gpu: &Gpu, v: &Buf, k: &Buf, q: &Buf, conv_w: &Buf, tail: &Buf, out: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Conv, &[v, k, q, conv_w, tail, out])
    }

    /// OP 2. L2-normalises every key and query head of `conv` (OP 1's
    /// output) in place. From `a` (`n × val_heads`), `b` (`n × m·val_heads`),
    /// `ssm_a` and `dt_bias` (`val_heads`) writes `decay = exp(g)`
    /// (`n × val_heads`) and `beta` (`n × m·val_heads`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prep(
        &self,
        gpu: &Gpu,
        conv: &Buf,
        a: &Buf,
        b: &Buf,
        ssm_a: &Buf,
        dt_bias: &Buf,
        decay: &Buf,
        beta: &Buf,
    ) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Prep, &[conv, a, b, ssm_a, dt_bias, decay, beta])
    }

    /// OP 3. Runs the chunk's tokens in order through `state`
    /// (`val_heads × val_dim × key_dim`, value-major as `Dory2GdpState::s`),
    /// reading OP 2's `conv`, `decay` and `beta`; writes `o`
    /// (`n × val_heads·val_dim`).
    pub(crate) fn recur(&self, gpu: &Gpu, conv: &Buf, decay: &Buf, beta: &Buf, state: &Buf, o: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::Recur, &[conv, decay, beta, state, o])
    }

    /// OP 4. `out = rmsnorm_groups(o ⊙ silu(z)) ⊙ norm_w`, `key_heads` groups
    /// per token; `o`, `z`, `out` are `n × val_heads·val_dim`, `norm_w` is
    /// `val_heads·val_dim`.
    pub(crate) fn gate_norm(&self, gpu: &Gpu, o: &Buf, z: &Buf, norm_w: &Buf, out: &Buf) -> Result<Dory2Op> {
        self.bind(gpu, GdpOp::GateNorm, &[o, z, norm_w, out])
    }
}

/// One DeltaProduct visit's recurrent state on the GPU, layouts as
/// `Dory2GdpState`: `conv_tail` is `(kernel − 1) × conv_dim` f32 (oldest
/// first), `state` is `val_heads × val_dim × key_dim` f32.
pub(crate) struct GdpStateBufs {
    pub state: Buf,
    pub conv_tail: Buf,
}

impl GdpStateBufs {
    /// Zeroed state for `cfg`.
    pub(crate) fn new(gpu: &Gpu, cfg: &Dory2Config) -> Result<Self> {
        let state_len = cfg.gdp_val_heads * cfg.gdp_val_dim * cfg.gdp_key_dim * 4;
        let tail_len = cfg.gdp_conv_kernel.saturating_sub(1) * cfg.conv_dim() * 4;
        let alloc_zeroed = |len: usize| -> Result<Buf> {
            let b = gpu.alloc(len.max(16) as u64)?;
            gpu.write_buf(&b, &vec![0u8; len.max(16)])?;
            Ok(b)
        };
        Ok(Self { state: alloc_zeroed(state_len)?, conv_tail: alloc_zeroed(tail_len)? })
    }

    /// The device copies that make `dst` equal to `self`, for a command list.
    pub(crate) fn copy_items<'a>(&'a self, dst: &'a GdpStateBufs) -> [Item<'a>; 2] {
        [
            Item::Copy(&self.state, 0, &dst.state, 0, self.state.size),
            Item::Copy(&self.conv_tail, 0, &dst.conv_tail, 0, self.conv_tail.size),
        ]
    }

    fn check_same_shape(&self, other: &GdpStateBufs) -> Result<()> {
        ensure!(
            self.state.size == other.state.size && self.conv_tail.size == other.conv_tail.size,
            "DeltaProduct state buffers differ in size"
        );
        Ok(())
    }

    /// Copy this state into `dst`.
    pub(crate) fn snapshot_into(&self, gpu: &Gpu, dst: &GdpStateBufs) -> Result<()> {
        self.check_same_shape(dst)?;
        gpu.run_items(&self.copy_items(dst), 1)?;
        Ok(())
    }

    /// Overwrite this state with `src`.
    pub(crate) fn restore_from(&self, gpu: &Gpu, src: &GdpStateBufs) -> Result<()> {
        src.snapshot_into(gpu, self)
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;
    use crate::dory2::{cpu_gdp_mix, cpu_gdp_project, write_toy_dory2_gguf, Dory2ToyOpts, GdpProjF32, GdpWeightsF32};
    use gguf::Gguf;

    fn maybe_gpu() -> Option<Gpu> {
        Gpu::new().ok()
    }

    /// Deterministic uniform values in `[-scale, scale)`.
    struct Rng(u64);
    impl Rng {
        fn f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    fn upload(gpu: &Gpu, v: &[f32]) -> Buf {
        let b = gpu.alloc((v.len() * 4).max(16) as u64).unwrap();
        gpu.write_buf(&b, bytemuck::cast_slice(v)).unwrap();
        b
    }

    fn nan_buf(gpu: &Gpu, n: usize) -> Buf {
        upload(gpu, &vec![f32::NAN; n])
    }

    fn read(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        gpu.read_buf_at(b, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
        out
    }

    fn max_abs_diff(what: &str, gpu: &[f32], cpu: &[f32]) -> f32 {
        assert_eq!(gpu.len(), cpu.len(), "{what}: length");
        let mut m = 0f32;
        for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
            assert!(g.is_finite(), "{what}[{i}] = {g} on the GPU (CPU {c})");
            m = m.max((g - c).abs());
        }
        m
    }

    fn toy_cfg_and_weights(dir: &std::path::Path) -> (Dory2Config, GdpWeightsF32) {
        let path = dir.join("toy.gguf");
        let cfg = write_toy_dory2_gguf(&path, &Dory2ToyOpts { seed: 7, logit_bias: None }).unwrap();
        let g = Gguf::open(&path).unwrap();
        let layer = cfg.layers.iter().position(|&k| k == crate::dory2::Dory2LayerKind::Gdp).unwrap();
        let w = GdpWeightsF32::from_gguf(&g, &cfg, layer).unwrap();
        (cfg, w)
    }

    /// The toy config with the shipped model's DeltaProduct sizes, and random
    /// per-layer vectors (no projection matrices: the ops start after them).
    fn real_cfg_and_weights(toy: &Dory2Config, rng: &mut Rng) -> (Dory2Config, GdpWeightsF32) {
        let mut cfg = toy.clone();
        cfg.gdp_key_heads = 8;
        cfg.gdp_key_dim = 64;
        cfg.gdp_val_heads = 96;
        cfg.gdp_val_dim = 32;
        cfg.gdp_householder = 3;
        cfg.gdp_conv_kernel = 4;
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        let w = GdpWeightsF32 {
            wq: vec![],
            wk: vec![],
            wv: vec![],
            wz: vec![],
            wa: vec![],
            wb: vec![],
            ssm_a: rng.vec(hv, 1.0).into_iter().map(|x| -(x * 1.5).exp()).collect(),
            dt_bias: rng.vec(hv, 1.0),
            conv: rng.vec(cfg.conv_dim() * cfg.gdp_conv_kernel, 0.6),
            norm: rng.vec(vd, 0.5).into_iter().map(|x| 1.0 + x).collect(),
            wout: vec![],
        };
        (cfg, w)
    }

    fn random_proj(cfg: &Dory2Config, rng: &mut Rng) -> GdpProjF32 {
        let m = cfg.gdp_householder;
        let kd = cfg.gdp_key_heads * cfg.gdp_key_dim;
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        GdpProjF32 {
            q: rng.vec(kd, 1.0),
            k: rng.vec(m * kd, 1.0),
            v: rng.vec(m * vd, 1.0),
            z: rng.vec(vd, 2.0),
            a: rng.vec(hv, 2.0),
            b: rng.vec(m * hv, 3.0),
        }
    }

    /// GPU-side buffers for one DeltaProduct layer over a chunk of `n` tokens.
    struct Rig {
        frame: GdpFrame,
        // Kept alive for the bound pipelines.
        _inputs: Vec<Buf>,
        conv: Buf,
        decay: Buf,
        beta: Buf,
        o: Buf,
        out: Buf,
        ops: Vec<Dory2Op>,
    }

    /// Upload `proj` (one entry per token), NaN-fill every output and build
    /// OP 1–4 over `st`.
    fn rig(gpu: &Gpu, k: &Dory2Kernels, cfg: &Dory2Config, w: &GdpWeightsF32, proj: &[GdpProjF32], st: &GdpStateBufs) -> Rig {
        let n = proj.len();
        let cat = |f: fn(&GdpProjF32) -> &Vec<f32>| -> Vec<f32> { proj.iter().flat_map(|p| f(p).iter().copied()).collect() };
        let hv = cfg.gdp_val_heads;
        let vd = hv * cfg.gdp_val_dim;
        let m = cfg.gdp_householder;
        let inputs = vec![
            upload(gpu, &cat(|p| &p.v)),
            upload(gpu, &cat(|p| &p.k)),
            upload(gpu, &cat(|p| &p.q)),
            upload(gpu, &w.conv),
            upload(gpu, &cat(|p| &p.a)),
            upload(gpu, &cat(|p| &p.b)),
            upload(gpu, &w.ssm_a),
            upload(gpu, &w.dt_bias),
            upload(gpu, &cat(|p| &p.z)),
            upload(gpu, &w.norm),
        ];
        let conv = nan_buf(gpu, n * cfg.conv_dim());
        let decay = nan_buf(gpu, n * hv);
        let beta = nan_buf(gpu, n * m * hv);
        let o = nan_buf(gpu, n * vd);
        let out = nan_buf(gpu, n * vd);
        let i = &inputs;
        let ops = vec![
            k.conv(gpu, &i[0], &i[1], &i[2], &i[3], &st.conv_tail, &conv).unwrap(),
            k.prep(gpu, &conv, &i[4], &i[5], &i[6], &i[7], &decay, &beta).unwrap(),
            k.recur(gpu, &conv, &decay, &beta, &st.state, &o).unwrap(),
            k.gate_norm(gpu, &o, &i[8], &i[9], &out).unwrap(),
        ];
        Rig { frame: GdpFrame::new(cfg, n), _inputs: inputs, conv, decay, beta, o, out, ops }
    }

    impl Rig {
        fn run(&self, gpu: &Gpu) {
            let items: Vec<Item> = self.ops.iter().map(|op| op.item(&self.frame)).collect();
            gpu.run_items(&items, 1).unwrap();
        }
    }

    fn state_lens(cfg: &Dory2Config) -> (usize, usize) {
        (
            cfg.gdp_val_heads * cfg.gdp_val_dim * cfg.gdp_key_dim,
            (cfg.gdp_conv_kernel - 1) * cfg.conv_dim(),
        )
    }

    /// Run `proj` through OP 1–4 on the GPU and through `cpu_gdp_mix` token by
    /// token, both from the same random non-zero state; returns the worst
    /// difference over the outputs, the final state and the final tail.
    fn compare(gpu: &Gpu, cfg: &Dory2Config, w: &GdpWeightsF32, proj: &[GdpProjF32], rng: &mut Rng, label: &str) -> f32 {
        let k = Dory2Kernels::new(gpu).unwrap();
        let (s_len, t_len) = state_lens(cfg);
        let mut state = rng.vec(s_len, 0.3);
        let mut tail = rng.vec(t_len, 1.0);
        let st = GdpStateBufs::new(gpu, cfg).unwrap();
        gpu.write_buf(&st.state, bytemuck::cast_slice(&state)).unwrap();
        gpu.write_buf(&st.conv_tail, bytemuck::cast_slice(&tail)).unwrap();
        let r = rig(gpu, &k, cfg, w, proj, &st);
        r.run(gpu);
        let cpu_out: Vec<f32> = proj.iter().flat_map(|p| cpu_gdp_mix(cfg, w, p, &mut tail, &mut state)).collect();
        let n = proj.len();
        let vd = cfg.gdp_val_heads * cfg.gdp_val_dim;
        let d_out = max_abs_diff("out", &read(gpu, &r.out, n * vd), &cpu_out);
        let d_state = max_abs_diff("state", &read(gpu, &st.state, s_len), &state);
        let d_tail = max_abs_diff("conv_tail", &read(gpu, &st.conv_tail, t_len), &tail);
        // The scratch outputs of OP 1–3 were all written.
        for (what, b, len) in [
            ("conv", &r.conv, n * cfg.conv_dim()),
            ("decay", &r.decay, n * cfg.gdp_val_heads),
            ("beta", &r.beta, n * cfg.gdp_householder * cfg.gdp_val_heads),
            ("o", &r.o, n * vd),
        ] {
            assert!(read(gpu, b, len).iter().all(|x| x.is_finite()), "{label}: {what} not fully written");
        }
        // Not vacuous: the outputs vary and the state moved.
        assert!(cpu_out.iter().map(|x| x.abs()).fold(0f32, f32::max) > 0.1, "{label}: CPU output is near zero");
        println!("{label}: max abs diff out {d_out:e} state {d_state:e} conv_tail {d_tail:e}");
        d_out.max(d_state).max(d_tail)
    }

    const TOL: f32 = 1e-4;

    #[test]
    fn gdp_ops_match_cpu_toy_shapes() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (cfg, w) = toy_cfg_and_weights(dir.path());
        assert_eq!((cfg.gdp_key_heads, cfg.gdp_key_dim, cfg.gdp_val_heads, cfg.gdp_val_dim), (2, 8, 24, 4));
        let mut rng = Rng(11);
        for n in [1, 7] {
            let proj: Vec<GdpProjF32> = (0..n).map(|_| cpu_gdp_project(&w, &rng.vec(cfg.n_embd, 1.0))).collect();
            let d = compare(&gpu, &cfg, &w, &proj, &mut rng, &format!("toy n={n}"));
            assert!(d <= TOL, "toy n={n}: max abs diff {d}");
        }
    }

    #[test]
    fn gdp_ops_match_cpu_real_shapes() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (toy, _) = toy_cfg_and_weights(dir.path());
        let mut rng = Rng(12);
        let (cfg, w) = real_cfg_and_weights(&toy, &mut rng);
        assert_eq!(cfg.conv_dim(), 11264);
        for n in [1, 7] {
            let proj: Vec<GdpProjF32> = (0..n).map(|_| random_proj(&cfg, &mut rng)).collect();
            let d = compare(&gpu, &cfg, &w, &proj, &mut rng, &format!("real n={n}"));
            assert!(d <= TOL, "real n={n}: max abs diff {d}");
        }
    }

    #[test]
    fn snapshot_restores() {
        let Some(gpu) = maybe_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let (cfg, w) = toy_cfg_and_weights(dir.path());
        let mut rng = Rng(13);
        let proj: Vec<GdpProjF32> = (0..5).map(|_| cpu_gdp_project(&w, &rng.vec(cfg.n_embd, 1.0))).collect();
        let k = Dory2Kernels::new(&gpu).unwrap();
        let (s_len, t_len) = state_lens(&cfg);
        let live = GdpStateBufs::new(&gpu, &cfg).unwrap();
        let snap = GdpStateBufs::new(&gpu, &cfg).unwrap();
        let head = rig(&gpu, &k, &cfg, &w, &proj[..2], &live);
        let rest = rig(&gpu, &k, &cfg, &w, &proj[2..], &live);
        let read_state = |b: &GdpStateBufs| (read(&gpu, &b.state, s_len), read(&gpu, &b.conv_tail, t_len));

        head.run(&gpu);
        live.snapshot_into(&gpu, &snap).unwrap();
        let after2 = read_state(&live);
        rest.run(&gpu);
        let first = read_state(&live);
        let first_out = read(&gpu, &rest.out, 3 * cfg.gdp_val_heads * cfg.gdp_val_dim);
        assert!(first.0 != after2.0, "tokens 3-5 did not move the state");

        live.restore_from(&gpu, &snap).unwrap();
        assert!(read_state(&live) == after2, "restore did not bring back the token-2 state");
        rest.run(&gpu);
        let second = read_state(&live);
        let second_out = read(&gpu, &rest.out, 3 * cfg.gdp_val_heads * cfg.gdp_val_dim);
        assert!(first.0 == second.0 && first.1 == second.1, "state after the rerun differs");
        assert!(first_out == second_out, "outputs of the rerun differ");

        // And the run agrees with the CPU reference over all five tokens.
        let mut state = vec![0f32; s_len];
        let mut tail = vec![0f32; t_len];
        for p in &proj {
            cpu_gdp_mix(&cfg, &w, p, &mut tail, &mut state);
        }
        let d = max_abs_diff("state", &second.0, &state).max(max_abs_diff("conv_tail", &second.1, &tail));
        println!("snapshot_restores: max abs diff vs CPU after 5 tokens {d:e}");
        assert!(d <= TOL, "snapshot_restores: diff vs CPU {d}");
    }
}
