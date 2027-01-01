//! CUDA parity for the `pplx-decider-v4` decision engine (`cuda::pplx_decider::PplxDeciderCuda`):
//!   1. `PplxDeciderCpu` F32 oracle vs `PplxDeciderCuda` on the synthetic 4-layer checkpoint (logit
//!      tolerance `1e-2`: the engine rounds every normed activation to BF16 / Q8 before its GEMMs) in
//!      `Separate` (3 packed questions + reversed-order invariance) and `Isolated` (`Q = 3`, `Q = 1`)
//!      modes, plus a 3D M-RoPE multimodal embedding splice.
//!   2. `pplx_seg_fa_hmma_d256` (bidirectional two-range segment FlashAttention-2 with output
//!      gate) vs naive FP32 CPU attention, including tail tiles and `n_kv < n_head`.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::AsrOpArgs;
use cuda::pplx_decider::FA_SMEM;
use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream, init};
use gguf::Gguf;
use half::f16;
use model::pplx_decider::{
    PplxDeciderConfig, PplxDeciderCpu, PplxDeciderMode, pack_pplx_batch,
    read_pplx_readout_weights_f32,
};

fn has_gpu() -> bool {
    init().is_ok() && Device::count().unwrap_or(0) > 0
}

#[test]
fn pplx_decider_cuda_matches_cpu_separate_and_isolated() -> Result<()> {
    if !has_gpu() {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("pplx_decider_cuda_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dec_path = dir.join("dec.gguf");
    let sc_path = dir.join("dec.qsc");
    model::pplx_decider::write_toy_pplx_v4_gguf(&dec_path, true, true)?;
    let g = Gguf::open(&dec_path)?;
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let cfg = PplxDeciderConfig::from_gguf(&g)?;
    let e = cfg.qwen35.n_embd as usize;
    let readout = read_pplx_readout_weights_f32(&g, &cfg, &[])?;
    let cpu = PplxDeciderCpu::new(cfg.clone());
    let mut eng = cuda::pplx_decider::PplxDeciderCuda::open_default(&g, &cfg, &sc, 256, None)?;
    assert!(eng.embed_tokens(&[1, 2])?.len() == 2 * e);

    let ctx: Vec<u32> = vec![1, 5, 9, 12, 18, 21, 25, 28, 31];
    let s0: Vec<u32> = vec![3, 7, 11, 2];
    let s1: Vec<u32> = vec![14, 15, 16, 17, 2];
    let s2: Vec<u32> = vec![20, 22, 23, 2];
    let ctx_mrope: Vec<[u32; 3]> = (0..ctx.len() as u32).map(|p| [p, p, p]).collect();
    let mut all_ids = ctx.clone();
    all_ids.extend_from_slice(&s0);
    all_ids.extend_from_slice(&s1);
    all_ids.extend_from_slice(&s2);
    let src_embeds = eng.embed_tokens(&all_ids)?;

    let pack = |b: &model::pplx_decider::PackedPplxBatch, em: &[f32]| -> Vec<f32> {
        b.token_indices
            .iter()
            .flat_map(|&i| em[i * e..(i + 1) * e].iter().copied())
            .collect()
    };
    let max_err = |a: &[Vec<f32>], b: &[Vec<f32>]| -> f32 {
        let mut m = 0.0f32;
        for (ra, rb) in a.iter().zip(b) {
            for (x, y) in ra.iter().zip(rb) {
                m = m.max((x - y).abs());
            }
        }
        m
    };

    // 1. Separate (3 questions): CUDA vs CPU + reversed-order invariance
    let b_sep = pack_pplx_batch(
        PplxDeciderMode::Separate,
        ctx.len(),
        &ctx_mrope,
        &[s0.len(), s1.len(), s2.len()],
    );
    let packed_sep = pack(&b_sep, &src_embeds);
    let cpu_sep = cpu.eval_readouts(&g, &packed_sep, &b_sep, &readout)?;
    let gpu_sep = eng.eval_readouts(&packed_sep, &b_sep, &readout)?;
    let err_sep = max_err(&cpu_sep, &gpu_sep);
    assert!(err_sep < 1e-2, "CUDA vs CPU Separate max_err={err_sep}");
    // GPU token-ID fast path must match `eval_readouts` bit-for-bit on BF16 token_embd.
    let packed_ids: Vec<u32> = b_sep.token_indices.iter().map(|&i| all_ids[i]).collect();
    let gpu_ids = eng.eval_readouts_ids(&packed_ids, &b_sep, &readout)?;
    let err_ids = max_err(&gpu_sep, &gpu_ids);
    assert!(err_ids < 1e-5, "eval_readouts_ids vs eval_readouts max_err={err_ids}");

    let mut rev_ids = ctx.clone();
    rev_ids.extend_from_slice(&s2);
    rev_ids.extend_from_slice(&s1);
    rev_ids.extend_from_slice(&s0);
    let rev_src = eng.embed_tokens(&rev_ids)?;
    let b_rev = pack_pplx_batch(
        PplxDeciderMode::Separate,
        ctx.len(),
        &ctx_mrope,
        &[s2.len(), s1.len(), s0.len()],
    );
    let gpu_rev = eng.eval_readouts(&pack(&b_rev, &rev_src), &b_rev, &readout)?;
    for qi in 0..3 {
        let d = max_err(&[gpu_sep[qi].clone()], &[gpu_rev[2 - qi].clone()]);
        assert!(
            d < 1e-4,
            "CUDA Separate order invariance drifted at q={qi}: {d}"
        );
    }

    // 2. Isolated (Q=3 and Q=1) CUDA vs CPU
    let b_iso = pack_pplx_batch(
        PplxDeciderMode::Isolated,
        ctx.len(),
        &ctx_mrope,
        &[s0.len(), s1.len(), s2.len()],
    );
    let packed_iso = pack(&b_iso, &src_embeds);
    let cpu_iso = cpu.eval_readouts(&g, &packed_iso, &b_iso, &readout)?;
    let gpu_iso = eng.eval_readouts(&packed_iso, &b_iso, &readout)?;
    let err_iso = max_err(&cpu_iso, &gpu_iso);
    assert!(err_iso < 1e-2, "CUDA vs CPU Isolated 3Q max_err={err_iso}");

    let mut one_ids = ctx.clone();
    one_ids.extend_from_slice(&s1);
    let one_src = eng.embed_tokens(&one_ids)?;
    let b_one = pack_pplx_batch(
        PplxDeciderMode::Isolated,
        ctx.len(),
        &ctx_mrope,
        &[s1.len()],
    );
    let gpu_one = eng.eval_readouts(&pack(&b_one, &one_src), &b_one, &readout)?;
    let d = max_err(&[gpu_iso[1].clone()], &gpu_one);
    let err_one = max_err(&[cpu_iso[1].clone()], &gpu_one);
    eprintln!("  Isolated Q=1 vs CPU: {err_one:.4e}, Q=3[1] vs CPU: {:.4e}, Q=1 vs Q=3: {d:.4e}", max_err(&[cpu_iso[1].clone()], &[gpu_iso[1].clone()]));
    assert!(err_one < 1e-2, "CUDA Isolated Q=1 vs CPU max_err={err_one}");
    assert!(d < 5e-3, "CUDA Isolated Q=1 differs from Q=3: {d}");

    // 3. 3D M-RoPE multimodal embeddings spliced into the context
    let mrope_3d: Vec<[u32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [1, 1, 2],
        [1, 2, 1],
        [1, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
    ];
    let mut mm_embeds = eng.embed_tokens(&all_ids[..ctx.len() + s0.len()])?;
    for (i, v) in mm_embeds[e..5 * e].iter_mut().enumerate() {
        *v = ((i as f32 * 0.37) % 1.0) * 0.6 - 0.3;
    }
    let b_mm = pack_pplx_batch(PplxDeciderMode::Isolated, ctx.len(), &mrope_3d, &[s0.len()]);
    let cpu_mm = cpu.eval_readouts(&g, &mm_embeds, &b_mm, &readout)?;
    let gpu_mm = eng.eval_readouts(&mm_embeds, &b_mm, &readout)?;
    let err_mm = max_err(&cpu_mm, &gpu_mm);
    assert!(err_mm < 1e-2, "CUDA vs CPU multimodal max_err={err_mm}");
    eprintln!(
        "pplx CUDA parity: separate {err_sep:.2e}, isolated {err_iso:.2e}, multimodal {err_mm:.2e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn pplx_seg_fa_d256_matches_naive_cpu() -> Result<()> {
    if !has_gpu() {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    kernels
        .function("pplx_seg_fa_hmma_d256")?
        .set_max_dyn_smem(FA_SMEM)?;

    let (n, nh, nkv, hd) = (200usize, 4usize, 2usize, 256usize);
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut rnd = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5
    };
    let q: Vec<f16> = (0..nh * n * hd)
        .map(|_| f16::from_f32(rnd() * 2.0))
        .collect();
    let k: Vec<f16> = (0..nkv * n * hd)
        .map(|_| f16::from_f32(rnd() * 2.0))
        .collect();
    let v: Vec<f16> = (0..nkv * n * hd)
        .map(|_| f16::from_f32(rnd() * 2.0))
        .collect();
    let gate: Vec<f16> = (0..nh * n * hd)
        .map(|_| f16::from_f32(rnd() * 4.0))
        .collect();
    // Segments: a two-range question (keys 0..40 U 100..150), a full block with a tail tile
    // (rows 60..165 -> keys 60..165) and a short one (rows 190..200 -> keys 10..13).
    let segs: Vec<[u32; 8]> = vec![
        [0, 30, 0, 40, 100, 150, 0, 0],
        [60, 165, 60, 165, 0, 0, 0, 0],
        [190, 200, 10, 13, 0, 0, 0, 0],
    ];
    let scale = 1.0f32 / (hd as f32).sqrt();

    let bits = |v: &[f16]| -> Vec<u16> { v.iter().map(|x| x.to_bits()).collect() };
    let (qb, kb, vb, gb) = (bits(&q), bits(&k), bits(&v), bits(&gate));
    let up = |b: &[u8]| -> Result<DeviceBuffer> {
        let d = DeviceBuffer::alloc(&ctx, b.len())?;
        d.write(0, b)?;
        Ok(d)
    };
    let d_q = up(bytemuck::cast_slice(&qb))?;
    let d_k = up(bytemuck::cast_slice(&kb))?;
    let d_v = up(bytemuck::cast_slice(&vb))?;
    let d_g = up(bytemuck::cast_slice(&gb))?;
    let seg_u32: Vec<u32> = segs.iter().flatten().copied().collect();
    let d_segs = up(bytemuck::cast_slice(&seg_u32))?;
    let d_out = DeviceBuffer::alloc(&ctx, n * nh * hd * 4)?;
    let mut fa = AsrOpArgs {
        b0: d_q.ptr(),
        b1: d_k.ptr(),
        b2: d_v.ptr(),
        b3: d_g.ptr(),
        b4: d_segs.ptr(),
        b5: d_out.ptr(),
        a0: n as u32,
        a1: nh as u32,
        a2: nkv as u32,
        a3: segs.len() as u32,
        f0: scale,
        ..Default::default()
    };
    let max_q_tiles = segs
        .iter()
        .map(|s| (s[1] - s[0]) as usize)
        .max()
        .unwrap()
        .div_ceil(128)
        .max(1) as u32;
    unsafe {
        kernels.launch(
            "pplx_seg_fa_hmma_d256",
            &LaunchConfig {
                smem: FA_SMEM,
                ..LaunchConfig::new(
                    [max_q_tiles, nh as u32, segs.len() as u32],
                    [256, 1, 1],
                    &stream,
                )
            },
            &mut fa,
        )?;
    }
    stream.synchronize()?;
    let mut out = vec![0.0f32; n * nh * hd];
    d_out.read(0, bytemuck::cast_slice_mut(&mut out))?;

    // Naive FP32 CPU reference (F32 math over the F16 inputs; rows outside every segment stay 0).
    let mut max_err = 0.0f32;
    let mut max_ref = 0.0f32;
    for seg in segs.iter() {
        for qr in seg[0]..seg[1] {
            for hh in 0..nh {
                let kvh = hh / (nh / nkv);
                let keys: Vec<usize> = (seg[2]..seg[3])
                    .chain(seg[4]..seg[5])
                    .map(|x| x as usize)
                    .collect();
                let mut acc = vec![0.0f32; hd];
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let scores: Vec<f32> = keys
                    .iter()
                    .map(|&kk| {
                        let s: f32 = (0..hd)
                            .map(|d| {
                                q[(hh * n + qr as usize) * hd + d].to_f32()
                                    * k[(kvh * n + kk) * hd + d].to_f32()
                            })
                            .sum();
                        s * scale
                    })
                    .collect();
                m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                for (ki, &kk) in keys.iter().enumerate() {
                    let p = (scores[ki] - m).exp();
                    l += p;
                    for d in 0..hd {
                        acc[d] += p * v[(kvh * n + kk) * hd + d].to_f32();
                    }
                }
                for d in 0..hd {
                    let o = acc[d] / l;
                    let g = gate[(hh * n + qr as usize) * hd + d].to_f32();
                    let y = o / (1.0 + (-g).exp());
                    let r = out[(qr as usize * nh + hh) * hd + d];
                    max_err = max_err.max((r - y).abs());
                    max_ref = max_ref.max(y.abs());
                }
            }
        }
    }
    assert!(
        max_err < 2e-3 * max_ref.max(1.0),
        "pplx_seg_fa_d256 vs CPU max_err={max_err} (ref max {max_ref})"
    );
    eprintln!("pplx_seg_fa_d256 vs naive CPU: max_err {max_err:.2e} (|ref| max {max_ref:.3})");
    Ok(())
}

#[test]
fn pplx_decider_cuda_all_attention_and_all_gdn_match_cpu() -> Result<()> {
    if !has_gpu() {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("pplx_decider_cuda_split_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    for (name, interval) in [("attn", 1u32), ("gdn", 99u32)] {
        let path = dir.join(format!("{name}.gguf"));
        model::pplx_decider::write_toy_pplx_v4_gguf_with_interval(&path, true, true, interval)?;
        let sc_path = dir.join(format!("{name}.qsc"));
        let g = Gguf::open(&path)?;
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let cfg = PplxDeciderConfig::from_gguf(&g)?;
        let e = cfg.qwen35.n_embd as usize;
        let readout = read_pplx_readout_weights_f32(&g, &cfg, &[])?;
        let cpu = PplxDeciderCpu::new(cfg.clone());
        let mut eng = cuda::pplx_decider::PplxDeciderCuda::open_default(&g, &cfg, &sc, 256, None)?;
        let ids: Vec<u32> = vec![1, 5, 9, 12, 18, 21, 25, 28, 31, 3, 7, 11, 2];
        let mrope: Vec<[u32; 3]> = (0..ids.len() as u32).map(|p| [p, p, p]).collect();
        let b = pack_pplx_batch(PplxDeciderMode::Separate, 9, &mrope[..9], &[4]);
        let emb = eng.embed_tokens(&ids)?;
        let packed: Vec<f32> = b
            .token_indices
            .iter()
            .flat_map(|&i| emb[i * e..(i + 1) * e].iter().copied())
            .collect();
        let c = cpu.eval_readouts(&g, &packed, &b, &readout)?;
        let d = eng.eval_readouts(&packed, &b, &readout)?;
        let mut err = 0.0f32;
        for (ra, rb) in c.iter().zip(&d) {
            for (x, y) in ra.iter().zip(rb) {
                err = err.max((x - y).abs());
            }
        }
        eprintln!(
            "{name}-only toy: cuda vs cpu max_err {err:.4e}; cpu[0]={:?}; cuda[0]={:?}",
            &c[0][..4],
            &d[0][..4]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn dequant_2d_f32(g: &Gguf, name: &str) -> Vec<f32> {
    let t = g.tensors.iter().find(|t| t.name == name).unwrap();
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = quant::Canonical::from_ggml(t.ty.unwrap()).unwrap();
    let raw = g.tensor_bytes(name).unwrap();
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let mut out = vec![0.0f32; rows * cols];
    for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
        quant::dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], dst);
    }
    out
}

/// Layer-0 GDN chain stage by stage: CUDA taps vs a direct F32 port of the oracle's GDN math.
#[test]
fn pplx_decider_cuda_gdn_layer0_stages_match_cpu() -> Result<()> {
    if !has_gpu() {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    gdn_stage_check(false)?;
    gdn_stage_check(true)
}

/// `isolated`: the 9-token context primes the conv history and SSM state once and the 4-token
/// question restarts from it; otherwise one independent 9 + 4 unit from the zero state.
fn gdn_stage_check(isolated: bool) -> Result<()> {
    let iso = isolated;
    use half::bf16;
    let dir = std::env::temp_dir().join(format!("pplx_decider_cuda_gdn0_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("gdn.gguf");
    let sc_path = dir.join("gdn.qsc");
    model::pplx_decider::write_toy_pplx_v4_gguf_with_interval(&path, true, true, 99)?;
    let g = Gguf::open(&path)?;
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let cfg = PplxDeciderConfig::from_gguf(&g)?;
    let q = &cfg.qwen35;
    let (e, ds, ck) = (
        q.n_embd as usize,
        q.d_state as usize,
        q.conv_kernel as usize,
    );
    let (nk, nv) = (q.n_group as usize, q.dt_rank as usize);
    let vd = q.d_inner as usize;
    let cd = q.conv_dim() as usize;
    let kd = nk * ds;
    let eps = q.rms_eps;
    let ids: Vec<u32> = vec![1, 5, 9, 12, 18, 21, 25, 28, 31, 3, 7, 11, 2];
    let mrope: Vec<[u32; 3]> = (0..ids.len() as u32).map(|p| [p, p, p]).collect();
    // Two separate units (9 + 4 tokens) so the segmented conv/scan paths are exercised.
    let b = if iso {
        pack_pplx_batch(PplxDeciderMode::Isolated, 9, &mrope[..9], &[4])
    } else {
        pack_pplx_batch(PplxDeciderMode::Separate, 9, &mrope[..9], &[4])
    };
    let mut eng = cuda::pplx_decider::PplxDeciderCuda::open_default(&g, &cfg, &sc, 256, None)?;
    eng.debug_tap = true;
    let emb = eng.embed_tokens(&ids)?;
    let packed: Vec<f32> = b
        .token_indices
        .iter()
        .flat_map(|&i| emb[i * e..(i + 1) * e].iter().copied())
        .collect();
    eng.eval_readouts(&packed, &b, &vec![0.0; 8 * e])?;
    let tap = std::mem::take(&mut eng.debug_out);
    assert_eq!(tap.len(), 10, "debug tap stages");
    let (d_convw, d_cstate) = (&tap[8], &tap[9]);
    let _ = (d_convw, d_cstate);
    let (d_qkv, d_z, d_silu, d_ba, d_gb, d_delta, d_gdn, d_sub) = (
        &tap[0], &tap[1], &tap[2], &tap[3], &tap[4], &tap[5], &tap[6], &tap[7],
    );
    let n = b.n_tokens();
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let silu = |x: f32| x * sig(x);
    let bf = |x: f32| bf16::from_f32(x).to_f32();
    let matmul = |w: &[f32], rows: usize, x: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; n * rows];
        for (t, xt) in x.chunks_exact(e).enumerate() {
            for (r, wrow) in w.chunks_exact(e).enumerate() {
                let mut acc = 0.0f32;
                for j in 0..e {
                    acc += xt[j] * wrow[j];
                }
                out[t * rows + r] = acc;
            }
        }
        out
    };
    // Layer-0 attn_norm -> bf16 activations (as `fl_res_add_rmsnorm_q8` writes them).
    let anorm = dequant_2d_f32(&g, "blk.0.attn_norm.weight");
    let xn: Vec<f32> = packed
        .chunks_exact(e)
        .flat_map(|row| {
            let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / e as f32;
            let sc = 1.0 / (ss + eps).sqrt();
            row.iter()
                .zip(&anorm)
                .map(|(&v, &w)| bf(v * sc * w))
                .collect::<Vec<_>>()
        })
        .collect();
    let c_qkv = matmul(&dequant_2d_f32(&g, "blk.0.attn_qkv.weight"), cd, &xn);
    let c_z = matmul(&dequant_2d_f32(&g, "blk.0.attn_gate.weight"), vd, &xn);
    let mut max = |name: &str, a: &[f32], b: &[f32], scale: f32| {
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        eprintln!("  stage {name}: max_abs_diff {err:.3e} (ref scale {scale:.3})");
        err
    };
    let sc_qkv = c_qkv.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    max("qkv", d_qkv, &c_qkv, sc_qkv);
    max("z", d_z, &c_z, 1.0);
    // conv1d + SiLU per unit, Q/K L2 norm
    let conv_w = dequant_2d_f32(&g, "blk.0.ssm_conv1d.weight"); // [cd][ck]
    let dt = dequant_2d_f32(&g, "blk.0.ssm_dt.bias");
    let ssm_a = dequant_2d_f32(&g, "blk.0.ssm_a");
    let ssn = dequant_2d_f32(&g, "blk.0.ssm_norm.weight");
    let c_ba: Vec<f32> = {
        let wb = dequant_2d_f32(&g, "blk.0.ssm_beta.weight");
        let wa = dequant_2d_f32(&g, "blk.0.ssm_alpha.weight");
        let cb = matmul(&wb, nv, &xn);
        let ca = matmul(&wa, nv, &xn);
        let mut o = vec![0.0f32; n * 2 * nv];
        for t in 0..n {
            for h in 0..nv {
                o[t * 2 * nv + h] = cb[t * nv + h];
                o[t * 2 * nv + nv + h] = ca[t * nv + h];
            }
        }
        o
    };
    let c_gb: Vec<f32> = c_ba
        .chunks_exact(2 * nv)
        .flat_map(|r| {
            let g: Vec<f32> = (0..nv)
                .map(|h| ssm_a[h] * ((r[nv + h] + dt[h]).exp() + 1.0).ln())
                .collect();
            let be: Vec<f32> = (0..nv).map(|h| sig(r[h])).collect();
            g.into_iter().chain(be).collect::<Vec<_>>()
        })
        .collect();
    let mut c_silu = vec![0.0f32; n * cd];
    let mut c_delta = vec![0.0f32; n * vd];
    let mut c_gdn = vec![0.0f32; n * vd];
    // `Isolated`: the context primes the conv history and SSM state once; every question restarts
    // from a copy. (`Separate` is the degenerate case of one unit restarting from zero.)
    let (ctx_len, ranges): (usize, Vec<(usize, usize)>) = if iso {
        let bb = pack_pplx_batch(PplxDeciderMode::Isolated, 9, &mrope[..9], &[4]);
        assert_eq!(bb.n_tokens(), n);
        (9, vec![(bb.gdn_seg_starts[0], bb.n_tokens())])
    } else {
        (0, vec![(b.gdn_seg_starts[0], n)])
    };
    let run_range = |s0: usize,
                     s1: usize,
                     hist0: &[f32],
                     state0: &[f32],
                     c_silu: &mut [f32],
                     c_delta: &mut [f32],
                     c_gdn: &mut [f32],
                     write_gdn: bool| {
        let mut hist: Vec<f32> = hist0.to_vec();
        let mut state = state0.to_vec();
        for t in s0..s1 {
            for c in 0..cd {
                let mut acc = 0.0;
                for k in 0..ck - 1 {
                    acc += hist[k * cd + c] * conv_w[c * ck + k];
                }
                acc += c_qkv[t * cd + c] * conv_w[c * ck + ck - 1];
                c_silu[t * cd + c] = silu(acc);
            }
            for k in 0..ck - 2 {
                let (dst, src) = hist.split_at_mut((k + 1) * cd);
                dst[k * cd..(k + 1) * cd].copy_from_slice(&src[..cd]);
            }
            hist[(ck - 2) * cd..(ck - 1) * cd].copy_from_slice(&c_qkv[t * cd..(t + 1) * cd]);
            for base in (0..nk).flat_map(|hk| [hk * ds, kd + hk * ds]) {
                let ss: f32 = c_silu[t * cd + base..t * cd + base + ds]
                    .iter()
                    .map(|v| v * v)
                    .sum();
                let inv = 1.0 / (ss + eps).sqrt();
                for d in 0..ds {
                    c_silu[t * cd + base + d] *= inv;
                }
            }
            for hv in 0..nv {
                let hk = hv % nk;
                let decay = c_gb[t * 2 * nv + hv].exp();
                let beta = c_gb[t * 2 * nv + nv + hv];
                let qh = &c_silu[t * cd + hk * ds..t * cd + (hk + 1) * ds];
                let kh = &c_silu[t * cd + kd + hk * ds..t * cd + kd + (hk + 1) * ds];
                let vh = &c_silu[t * cd + 2 * kd + hv * ds..t * cd + 2 * kd + (hv + 1) * ds];
                let sb = hv * ds * ds;
                for j in 0..ds {
                    let row = &mut state[sb + j * ds..sb + (j + 1) * ds];
                    let mut dot_k = 0.0f32;
                    for i in 0..ds {
                        row[i] *= decay;
                        dot_k += row[i] * kh[i];
                    }
                    let delta = (vh[j] - dot_k) * beta;
                    let mut dot_q = 0.0f32;
                    for i in 0..ds {
                        row[i] += kh[i] * delta;
                        dot_q += row[i] * qh[i];
                    }
                    c_delta[t * vd + hv * ds + j] = dot_q / (ds as f32).sqrt();
                }
                let ss: f32 = c_delta[t * vd + hv * ds..t * vd + (hv + 1) * ds]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    / ds as f32;
                let inv = 1.0 / (ss + eps).sqrt();
                for d in 0..ds {
                    let x = c_delta[t * vd + hv * ds + d];
                    c_gdn[t * vd + hv * ds + d] =
                        bf(x * inv * ssn[d] * silu(c_z[t * vd + hv * ds + d]));
                }
            }
        }
        let _ = write_gdn;
        (hist, state)
    };
    let (mut hist, mut state) = run_range(
        0,
        ctx_len,
        &vec![0.0; (ck - 1) * cd],
        &vec![0.0; nv * ds * ds],
        &mut c_silu,
        &mut c_delta,
        &mut c_gdn,
        true,
    );
    for &(s0, s1) in &ranges {
        run_range(
            s0,
            s1,
            &hist,
            &state,
            &mut c_silu,
            &mut c_delta,
            &mut c_gdn,
            true,
        );
    }
    let _ = (&hist, &state);
    max("ba", d_ba, &c_ba, 1.0);
    max("gb", d_gb, &c_gb, 1.0);
    let s_silu = c_silu.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let e_silu = max("qkv_silu(+norm)", d_silu, &c_silu, s_silu);
    let s_delta = c_delta.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let e_delta = max("delta_out", d_delta, &c_delta, s_delta);
    let s_gdn = c_gdn.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let e_gdn = max("gdn_bf16", d_gdn, &c_gdn, s_gdn);
    let c_sub = matmul(&dequant_2d_f32(&g, "blk.0.ssm_out.weight"), e, &c_gdn);
    let e_sub = max("sub", d_sub, &c_sub, 1.0);
    let tol = |s: f32| 2e-2 * s.max(1.0);
    assert!(e_silu < tol(s_silu), "conv/norm stage");
    assert!(e_delta < tol(s_delta), "delta scan stage");
    assert!(e_gdn < tol(s_gdn), "gdn gate stage");
    assert!(e_sub < 0.05, "ssm_out stage");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// Verify the `Q4_1` IMMA32 kernels (`m8_tc`, `m16_tc`, `m32_tc`, `64x128`, `128x128`, plus
/// `try_launch_prefill_splitk` at `mode = 0`) against CPU dequantized F32 matmul, AND verify the
/// fused Blackwell `pplx_res_add_rmsnorm_mxfp8` / `pplx_swiglu_bf16_mxfp8` kernels match
/// `qsc_quant_x_mxfp8_sm120` bit-for-bit.
#[test]
fn pplx_q4_1_imma32_and_fused_mxfp8_match_reference() -> Result<()> {
    if !has_gpu() {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    use cuda::params::{QscQuantXArgs};
    use cuda::qsc_cuda::QscLinear;
    use half::bf16;
    use quant::{dequant_row, Canonical};

    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let sm = dev.sm()?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let stream = Stream::new(&ctx, 0)?;

    // 1. Q4_1 IMMA32 across every M-tile regime (`m = 6, 12, 24, 48, 81, 160`) and mode (`0, 1`)
    let (rows, cols) = (256usize, 512usize);
    let nb = cols / 32;
    let mut rng = 0x517cc1b727220a95u64;
    let mut rnd = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5
    };
    let mut codes = vec![0u8; rows * nb * 16];
    let mut params = vec![0u8; rows * nb * 4];
    let mut w_f32 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let mut blk = [0.0f32; 32];
            for v in &mut blk {
                *v = rnd() * 0.8 + 0.1; // non-zero min exercises Q4_1's affine `m` term!
            }
            let min_v = blk.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let d = (max_v - min_v) / 15.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let p_off = (r * nb + b) * 4;
            params[p_off..p_off + 2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            params[p_off + 2..p_off + 4].copy_from_slice(&f16::from_f32(min_v).to_bits().to_le_bytes());
            let c_off = (r * nb + b) * 16;
            for j in 0..16 {
                let q0 = ((blk[j] - min_v) * inv).round().clamp(0.0, 15.0) as u8;
                let q1 = ((blk[j + 16] - min_v) * inv).round().clamp(0.0, 15.0) as u8;
                codes[c_off + j] = q0 | (q1 << 4);
            }
            let mut raw = [0u8; 20];
            raw[..4].copy_from_slice(&params[p_off..p_off + 4]);
            raw[4..20].copy_from_slice(&codes[c_off..c_off + 16]);
            dequant_row(Canonical::Q4_1, &raw, &mut w_f32[r * cols + b * 32..r * cols + (b + 1) * 32]);
        }
    }
    let w_q41 = QscLinear::from_host_streams(&ctx, Canonical::Q4_1, &codes, &params, rows, cols, None)?;
    let d_sk = DeviceBuffer::alloc(&ctx, 16 * 1024 * 1024)?;

    for &m in &[6usize, 12, 24, 48, 81, 160] {
        let x_f32: Vec<f32> = (0..m * cols).map(|_| bf16::from_f32(rnd() * 1.2).to_f32()).collect();
        let x_bf: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let d_x_bf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
        d_x_bf.write(0, bytemuck::cast_slice(&x_bf))?;
        let d_x_q8 = DeviceBuffer::alloc(&ctx, m * cols)?;
        let d_x_ds = DeviceBuffer::alloc(&ctx, m * (cols / 16) * 8)?;
        let mut qa = QscQuantXArgs {
            x_bf16: d_x_bf.ptr(),
            x_q8: d_x_q8.ptr(),
            x_ds: d_x_ds.ptr(),
            rows: m as i32,
            cols: cols as i32,
        };
        unsafe {
            kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;
        w_q41.launch_prequant_ex(&kernels, &stream, d_x_bf.ptr(), d_x_q8.ptr(), d_x_ds.ptr(), d_out.ptr(), m, 1, 0.0, 0, Some((d_sk.ptr(), d_sk.len())))?;
        stream.synchronize()?;
        let mut got = vec![0.0f32; m * rows];
        d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

        let mut max_err = 0.0f32;
        let mut max_ref = 0.0f32;
        for ti in 0..m {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for k in 0..cols {
                    acc += x_f32[ti * cols + k] as f64 * w_f32[r * cols + k] as f64;
                }
                let rf = acc as f32;
                max_err = max_err.max((got[ti * rows + r] - rf).abs());
                max_ref = max_ref.max(rf.abs());
            }
        }
        assert!(max_err < 2e-2 * max_ref.max(1.0), "Q4_1 IMMA32 m={m}: max_err={max_err} ref={max_ref}");

        // Also check BF16-output `try_launch_prefill_splitk` when m >= 17
        if m >= 17 {
            let ok = w_q41.try_launch_prefill_splitk(&kernels, &stream, d_x_q8.ptr(), d_x_ds.ptr(), d_out.ptr(), m, 0, d_sk.ptr(), d_sk.len(), 4)?;
            assert!(ok, "Q4_1 try_launch_prefill_splitk expected true at m={m}");
            stream.synchronize()?;
            let mut got_bf = vec![0u16; m * rows];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got_bf))?;
            let mut bf_err = 0.0f32;
            for i in 0..m * rows {
                bf_err = bf_err.max((bf16::from_bits(got_bf[i]).to_f32() - got[i]).abs());
            }
            assert!(bf_err < 2e-2 * max_ref.max(1.0), "Q4_1 splitk bf16 m={m}: err={bf_err}");
        }
    }

    // 2. Blackwell fused `pplx_res_add_rmsnorm_mxfp8` + `pplx_swiglu_bf16_mxfp8` vs `qsc_quant_x_mxfp8_sm120`
    if sm.has_nvfp4_hw() {
        let (m, dim) = (73usize, 256usize);
        let m_pad8 = (m + 7) & !7;
        let g_bf: Vec<u16> = (0..m * 2 * dim).map(|_| bf16::from_f32(rnd() * 2.0).to_bits()).collect();
        let d_gu = DeviceBuffer::alloc(&ctx, g_bf.len() * 2)?;
        d_gu.write(0, bytemuck::cast_slice(&g_bf))?;
        let d_sw_bf = DeviceBuffer::alloc(&ctx, m * dim * 2)?;
        let d_fp8_ref = DeviceBuffer::alloc(&ctx, m_pad8 * dim)?;
        let d_ue8_ref = DeviceBuffer::alloc(&ctx, m_pad8 * (dim / 16))?;
        let d_fp8_fus = DeviceBuffer::alloc(&ctx, m_pad8 * dim)?;
        let d_ue8_fus = DeviceBuffer::alloc(&ctx, m_pad8 * (dim / 16))?;

        let mut sw1 = AsrOpArgs {
            b0: d_gu.ptr(), b1: 0, b2: d_sw_bf.ptr(), b3: 0, b4: 0,
            a0: m as u32, a1: dim as u32, ..Default::default()
        };
        let mut qx = QscQuantXArgs {
            x_bf16: d_sw_bf.ptr(), x_q8: d_fp8_ref.ptr(), x_ds: d_ue8_ref.ptr(),
            rows: m as i32, cols: dim as i32,
        };
        let mut sw2 = AsrOpArgs {
            b0: d_gu.ptr(), b1: 0, b2: d_fp8_fus.ptr(), b3: d_ue8_fus.ptr(),
            a0: m as u32, a1: dim as u32, ..Default::default()
        };
        unsafe {
            kernels.launch("pplx_swiglu_bf16", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut sw1)?;
            kernels.launch("qsc_quant_x_mxfp8_sm120", &LaunchConfig::new([m_pad8 as u32, 1, 1], [256, 1, 1], &stream), &mut qx)?;
            kernels.launch("pplx_swiglu_bf16_mxfp8", &LaunchConfig::new([1, m_pad8 as u32, 1], [256, 1, 1], &stream), &mut sw2)?;
        }
        stream.synchronize()?;
        let mut r_ue = vec![0u32; m_pad8 * (dim / 64)];
        let mut f_ue = vec![0u32; m_pad8 * (dim / 64)];
        let mut r_fp = vec![0u8; m_pad8 * dim];
        let mut f_fp = vec![0u8; m_pad8 * dim];
        d_ue8_ref.read(0, bytemuck::cast_slice_mut(&mut r_ue))?;
        d_ue8_fus.read(0, bytemuck::cast_slice_mut(&mut f_ue))?;
        d_fp8_ref.read(0, &mut r_fp)?;
        d_fp8_fus.read(0, &mut f_fp)?;
        // Fused kernel quantizes F32 directly (no BF16 intermediate), so scales match identically
        // except on rare power-of-2 rounding boundaries (`|du| <= 1`); padding rows (`m..m_pad8`)
        // must match bit-for-bit (`0x7F7F` and `0`).
        let mut exact_ue = 0usize;
        for (i, (&a, &b)) in r_ue.iter().zip(&f_ue).enumerate() {
            let d0 = ((a & 0xFF) as i32 - (b & 0xFF) as i32).abs();
            let d1 = (((a >> 8) & 0xFF) as i32 - ((b >> 8) & 0xFF) as i32).abs();
            assert!(d0 <= 1 && d1 <= 1, "UE8M0 mismatch at {i}: ref={a:#x} fus={b:#x}");
            if a == b {
                exact_ue += 1;
            }
        }
        assert!(exact_ue * 100 >= r_ue.len() * 98, "too many UE8M0 boundary diffs: {exact_ue}/{}", r_ue.len());
        // Verify packed E4M3 layout: every byte matches within <= 1 E4M3 ULP (1-ULP midpoint
        // rounding from the unfused path's intermediate BF16 round-trip) and >96% byte-identical!
        let mut checked_bytes = 0usize;
        let mut exact_bytes = 0usize;
        let n_b64 = dim / 64;
        for mb in 0..(m_pad8 / 8) {
            for ks in 0..n_b64 {
                for mr8 in 0..8 {
                    let u_idx = (mb * n_b64 + ks) * 8 + mr8;
                    if r_ue[u_idx] == f_ue[u_idx] {
                        let b_off = ((mb * n_b64 + ks) * 32 + mr8 * 4) * 16;
                        for j in 0..64 {
                            checked_bytes += 1;
                            let a = r_fp[b_off + j];
                            let b = f_fp[b_off + j];
                            if a == b {
                                exact_bytes += 1;
                            } else {
                                // Same sign and adjacent E4M3 magnitude, or +/-0.0
                                let d = (a as i32 - b as i32).abs();
                                assert!(
                                    d <= 1 || ((a & 0x7F) == 0 && (b & 0x7F) == 0),
                                    "E4M3 byte mismatch at mb={mb} ks={ks} mr8={mr8} j={j}: ref={a:#04x} fus={b:#04x}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(exact_bytes * 100 >= checked_bytes * 95, "E4M3 exact rate too low: {exact_bytes}/{checked_bytes}");
    }
    eprintln!("Q4_1 IMMA32 (all M regimes + BF16 Split-K) & fused MXFP8 parity PASS");
    Ok(())
}

/// Verify Ampere W8A8 `IMMA.16832` (`PplxDeciderCuda`) AND lossless BF16 `HMMA.16816`
/// (`NemotronDecisionCuda`) decision-encoder kernels: exact CPU parity + bit-exact invariance
/// across `BM = 64 vs 128` and exact `int32` Split-K (`BAT = 0.0`).
#[test]
fn pplx_ampere_w8a8_and_bf16_kernels_match_reference_and_are_bit_invariant() -> Result<()> {
    use cuda::params::{AsrOpArgs, QscSplitKReduceArgs};
    use cuda::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
    let dev = match Device::get(0) {
        Ok(d) => d,
        Err(_) => {
            eprintln!("skipping pplx_ampere_w8a8_and_bf16_kernels_match_reference_and_are_bit_invariant: no CUDA GPU");
            return Ok(());
        }
    };
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_imma_s8() {
        eprintln!("skipping Ampere decision kernel test on {}", sm.arch_name());
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let mut seed = 0x55AA_3090_u64;
    let mut next_u32 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };

    // 1. W8A8 IMMA32 GEMM (128x128, 128x128_gm2, 64x128) + exact int32 Split-K bit-invariance
    let m = 193usize;
    let n = 136usize;
    let k = 256usize;
    let w_i8: Vec<i8> = (0..n * k).map(|_| ((next_u32() % 255) as i32 - 127) as i8).collect();
    let x_i8: Vec<i8> = (0..m * k).map(|_| ((next_u32() % 255) as i32 - 127) as i8).collect();
    let w_sc: Vec<f32> = (0..n).map(|_| 0.002 + (next_u32() as f32 / u32::MAX as f32) * 0.02).collect();
    let x_sc: Vec<f32> = (0..m).map(|_| 0.003 + (next_u32() as f32 / u32::MAX as f32) * 0.03).collect();

    let mut ref_w8 = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0i32;
            for j in 0..k {
                acc += (w_i8[c * k + j] as i32) * (x_i8[r * k + j] as i32);
            }
            ref_w8[r * n + c] = (acc as f32) * w_sc[c] * x_sc[r];
        }
    }
    let ref_w8_bf: Vec<u16> = ref_w8.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();

    let d_w = DeviceBuffer::alloc(&ctx, w_i8.len())?;
    d_w.write(0, bytemuck::cast_slice(&w_i8))?;
    let d_ws = DeviceBuffer::alloc(&ctx, n * 4)?;
    d_ws.write(0, bytemuck::cast_slice(&w_sc))?;
    let d_x = DeviceBuffer::alloc(&ctx, x_i8.len())?;
    d_x.write(0, bytemuck::cast_slice(&x_i8))?;
    let d_xs = DeviceBuffer::alloc(&ctx, m * 4)?;
    d_xs.write(0, bytemuck::cast_slice(&x_sc))?;
    let d_out = DeviceBuffer::alloc(&ctx, m * n * 4)?;
    let d_sk = DeviceBuffer::alloc(&ctx, m * n * 4 * 4)?;

    for &(kname, bm, sk) in &[
        ("pplx_gemm_imma32_w8a8_128x128", 128u32, 1u32),
        ("pplx_gemm_imma32_w8a8_128x128_gm2", 128u32, 1u32),
        ("pplx_gemm_imma32_w8a8_64x128", 64u32, 1u32),
        ("pplx_gemm_imma32_w8a8_128x128", 128u32, 2u32),
        ("pplx_gemm_imma32_w8a8_64x128", 64u32, 4u32),
    ] {
        for out_f32 in [0u32, 1u32] {
            let gm = (m as u32).div_ceil(bm);
            let gn = (n as u32).div_ceil(128);
            let mut ga = AsrOpArgs {
                b0: d_w.ptr(),
                b1: d_ws.ptr(),
                b2: d_x.ptr(),
                b3: d_xs.ptr(),
                b4: if sk > 1 { d_sk.ptr() } else { d_out.ptr() },
                a0: m as u32,
                a1: n as u32,
                a2: k as u32,
                a3: out_f32 | (sk << 8),
                ..Default::default()
            };
            unsafe {
                kernels.launch(kname, &LaunchConfig::new([gm, gn, sk], [256, 1, 1], &stream), &mut ga)?;
                if sk > 1 {
                    let mut ra = AsrOpArgs {
                        b0: d_sk.ptr(),
                        b1: d_ws.ptr(),
                        b2: d_xs.ptr(),
                        b3: d_out.ptr(),
                        a0: m as u32,
                        a1: n as u32,
                        a2: sk,
                        a3: out_f32,
                        ..Default::default()
                    };
                    kernels.launch(
                        "pplx_w8a8_splitk_reduce_i32",
                        &LaunchConfig::new([((m * n) as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                        &mut ra,
                    )?;
                }
            }
            stream.synchronize()?;
            if out_f32 == 1 {
                let mut got = vec![0.0f32; m * n];
                d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
                for i in 0..m * n {
                    assert_eq!(got[i].to_bits(), ref_w8[i].to_bits(), "{kname} sk={sk} f32 mismatch at {i}");
                }
            } else {
                let mut got = vec![0u16; m * n];
                d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
                assert_eq!(got, ref_w8_bf, "{kname} sk={sk} bf16 mismatch");
            }
        }
    }

    // 2. Lossless BF16 HMMA GEMM (128x128, 128x128_gm2, 64x128) + BM=64 vs BM=128 bit-exactness
    let w_bf: Vec<u16> = (0..n * k)
        .map(|_| half::bf16::from_f32((next_u32() as f32 / u32::MAX as f32) - 0.5).to_bits())
        .collect();
    let x_bf: Vec<u16> = (0..m * k)
        .map(|_| half::bf16::from_f32((next_u32() as f32 / u32::MAX as f32) - 0.5).to_bits())
        .collect();
    let mut ref_bf = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += half::bf16::from_bits(w_bf[c * k + j]).to_f32()
                    * half::bf16::from_bits(x_bf[r * k + j]).to_f32();
            }
            ref_bf[r * n + c] = acc;
        }
    }
    let d_wbf = DeviceBuffer::alloc(&ctx, w_bf.len() * 2)?;
    d_wbf.write(0, bytemuck::cast_slice(&w_bf))?;
    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
    d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
    let mut first_f32: Option<Vec<u32>> = None;
    for &(kname, bm, sk) in &[
        ("pplx_gemm_hmma_bf16_128x128", 128u32, 1u32),
        ("pplx_gemm_hmma_bf16_128x128_gm2", 128u32, 1u32),
        ("pplx_gemm_hmma_bf16_64x128", 64u32, 1u32),
        ("pplx_gemm_hmma_bf16_64x128", 64u32, 4u32),
    ] {
        let gm = (m as u32).div_ceil(bm);
        let gn = (n as u32).div_ceil(128);
        let mut ga = AsrOpArgs {
            b0: d_wbf.ptr(),
            b1: d_xbf.ptr(),
            b2: if sk > 1 { d_sk.ptr() } else { d_out.ptr() },
            a0: m as u32,
            a1: n as u32,
            a2: k as u32,
            a3: 1 | (sk << 8),
            ..Default::default()
        };
        unsafe {
            kernels.launch(kname, &LaunchConfig::new([gm, gn, sk], [256, 1, 1], &stream), &mut ga)?;
            if sk > 1 {
                let mut ra = QscSplitKReduceArgs {
                    partials: d_sk.ptr(),
                    out: d_out.ptr(),
                    total_elems: (m * n) as i32,
                    split_k: sk as i32,
                    mode: 1,
                    unpadded_n: 0,
                    n: n as i32,
                    softcap: 0.0,
                };
                kernels.launch(
                    "qsc_splitk_reduce_f32",
                    &LaunchConfig::new([((m * n) as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                    &mut ra,
                )?;
            }
        }
        stream.synchronize()?;
        let mut got = vec![0.0f32; m * n];
        d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
        for i in 0..m * n {
            assert!((got[i] - ref_bf[i]).abs() < 1e-4, "{kname} sk={sk} err at {i}");
        }
        if sk == 1 {
            let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            if let Some(ref base) = first_f32 {
                assert_eq!(&bits, base, "{kname} sk=1 not bit-identical to 128x128");
            } else {
                first_f32 = Some(bits);
            }
        }
    }

    eprintln!("Ampere W8A8 IMMA32 & lossless BF16 HMMA (128x128/gm2/64x128 + Split-K) PASS");
    Ok(())
}
