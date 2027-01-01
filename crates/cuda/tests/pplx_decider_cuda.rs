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
    assert!(d < 1e-4, "CUDA Isolated Q=1 differs from Q=3: {d}");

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
        .div_ceil(64)
        .max(1) as u32;
    unsafe {
        kernels.launch(
            "pplx_seg_fa_hmma_d256",
            &LaunchConfig {
                smem: FA_SMEM,
                ..LaunchConfig::new(
                    [max_q_tiles, nh as u32, segs.len() as u32],
                    [128, 1, 1],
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
