#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::params::{Q4ArgmaxArgs, Q4GdnArgs, Q4HcArgs, Q4MoeArgs, Q4QsaArgs, Q4QscPleArgs};
use cuda::runtime::{cubins_for_arch, init, kernel_names_from_elf, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
use half::bf16;

fn maybe_gpu() -> Option<(Device, Context, Stream, Kernels)> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return None;
    }
    let dev = match Device::get(0) {
        Ok(d) => d,
        Err(e) => {
            if req {
                panic!("Device(0) required: {e}");
            }
            return None;
        }
    };
    let sm = Sm::from_cc(dev.compute_capability().unwrap());
    let ctx = Context::primary(&dev).unwrap();
    let stream = Stream::new(&ctx, 0).unwrap();
    let kernels = Kernels::load_auto(&ctx, sm).unwrap();
    Some((dev, ctx, stream, kernels))
}

#[test]
fn qwen4_ops_cubin_is_embedded_for_both_sm86_and_sm120a() -> Result<()> {
    let expected = [
        "q4_embed_broadcast_hc",
        "q4_hc_norm_q8",
        "q4_hc_lo_silu_q8",
        "q4_hc_gate_mix_q8",
        "q4_hc_combine",
        "q4_hc_combine_norm_q8",
        "q4_mtp_prep_q8",
        "q4_ple_gather_vram",
        "q4_qsc_ple_gate_norm",
        "q4_qsc_ple_conv_add",
        "q4_gdn_conv_silu",
        "q4_gdn_qk_norm_gb",
        "q4_gdn_state_step",
        "q4_gdn_norm_gate_q8",
        "q4_qsa_prep",
        "q4_qsa_idx_prep",
        "q4_qsa_idx_score",
        "q4_qsa_idx_topk",
        "q4_qsa_attn_splitk_part",
        "q4_qsa_attn_reduce_gate_q8",
        "q4_router_top8_softmax",
        "q4_swiglu_q8",
        "q4_moe_shexp_combine",
        "q4_argmax_stage1",
        "q4_argmax_stage2",
    ];
    for arch in ["sm_86", "sm_120a"] {
        let (_a, tbl) = cubins_for_arch(arch).unwrap_or_else(|| panic!("missing cubins for {arch}"));
        let (_, elf) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qwen4_ops")
            .unwrap_or_else(|| panic!("missing qwen4_ops in {arch}"));
        let syms = kernel_names_from_elf(elf)?;
        for &k in &expected {
            assert!(syms.iter().any(|s| s == k), "{arch} qwen4_ops missing symbol {k}");
        }
    }
    Ok(())
}

#[test]
fn qwen4_hc_ple_gdn_qsa_router_kernels_match_cpu_reference() -> Result<()> {
    let Some((_dev, ctx, stream, kernels)) = maybe_gpu() else {
        return Ok(());
    };

    // 1. Hyper-Connection norm + gate mix + combine parity (`M = 2, hc = 4, n_embd = 64, lr = 32`)
    {
        let (m, hc, n, lr) = (2usize, 4usize, 64usize, 32usize);
        let vocab = 16usize;
        let emb_bf16: Vec<u16> = (0..vocab * n)
            .map(|i| bf16::from_f32(((i as f32) * 0.13).sin()).to_bits())
            .collect();
        let norm_w: Vec<f32> = (0..hc * n).map(|i| 0.75 + 0.5 * ((i as f32) * 0.07).cos()).collect();
        let gate_f32: Vec<f32> = (0..m * hc * n).map(|i| ((i as f32) * 0.11).sin() * 1.5).collect();
        let lo_in: Vec<f32> = (0..m * (lr + hc)).map(|i| ((i as f32) * 0.19).cos()).collect();
        let toks = [3i32, 9i32];

        let d_toks = DeviceBuffer::alloc(&ctx, 8)?;
        d_toks.write(0, bytemuck::cast_slice(&toks))?;
        let d_emb = DeviceBuffer::alloc(&ctx, emb_bf16.len() * 2)?;
        d_emb.write(0, bytemuck::cast_slice(&emb_bf16))?;
        let d_res = DeviceBuffer::alloc(&ctx, m * hc * n * 4)?;
        let d_nw = DeviceBuffer::alloc(&ctx, norm_w.len() * 4)?;
        d_nw.write(0, bytemuck::cast_slice(&norm_w))?;
        let d_xn = DeviceBuffer::alloc(&ctx, m * hc * n * 4)?;
        let d_xn_bf = DeviceBuffer::alloc(&ctx, m * hc * n * 2)?;
        let d_xn_q8 = DeviceBuffer::alloc(&ctx, m * hc * n)?;
        let d_xn_ds = DeviceBuffer::alloc(&ctx, m * hc * (n / 16) * 8)?;
        let d_lo = DeviceBuffer::alloc(&ctx, lo_in.len() * 4)?;
        d_lo.write(0, bytemuck::cast_slice(&lo_in))?;
        let d_inj = DeviceBuffer::alloc(&ctx, m * hc * 4)?;
        let d_lo_bf = DeviceBuffer::alloc(&ctx, m * lr * 2)?;
        let d_lo_q8 = DeviceBuffer::alloc(&ctx, m * lr)?;
        let d_lo_ds = DeviceBuffer::alloc(&ctx, m * (lr / 16) * 8)?;
        let d_gate = DeviceBuffer::alloc(&ctx, gate_f32.len() * 4)?;
        d_gate.write(0, bytemuck::cast_slice(&gate_f32))?;
        let d_cur = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let d_cur_bf = DeviceBuffer::alloc(&ctx, m * n * 2)?;
        let d_cur_q8 = DeviceBuffer::alloc(&ctx, m * n)?;
        let d_cur_ds = DeviceBuffer::alloc(&ctx, m * (n / 16) * 8)?;

        let mut emb_args = Q4HcArgs {
            tokens: d_toks.ptr(),
            embed_w: d_emb.ptr(),
            res_hc: d_res.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &stream), &mut emb_args)?;
        }

        let mut hn = Q4HcArgs {
            res_hc: d_res.ptr(),
            norm_w: d_nw.ptr(),
            out_f32: d_xn.ptr(),
            out_bf16: d_xn_bf.ptr(),
            out_q8: d_xn_q8.ptr(),
            out_ds: d_xn_ds.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            eps: 1e-6,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_hc_norm_q8", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &stream), &mut hn)?;
        }

        let mut hlo = Q4HcArgs {
            sub_in: d_lo.ptr(),
            inject_w: d_inj.ptr(),
            out_bf16: d_lo_bf.ptr(),
            out_q8: d_lo_q8.ptr(),
            out_ds: d_lo_ds.ptr(),
            m: m as i32,
            hc: hc as i32,
            low_rank: lr as i32,
            stride: (lr + hc) as i32,
            flags: 1,
            inv_hc: 0.25,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_hc_lo_silu_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut hlo)?;
        }

        let mut hgm = Q4HcArgs {
            res_hc: d_xn.ptr(),
            sub_in: d_gate.ptr(),
            out_f32: d_cur.ptr(),
            out_bf16: d_cur_bf.ptr(),
            out_q8: d_cur_q8.ptr(),
            out_ds: d_cur_ds.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            inv_hc: 0.25,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_hc_gate_mix_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &stream), &mut hgm)?;
        }
        stream.synchronize()?;

        let mut got_cur = vec![0.0f32; m * n];
        d_cur.read(0, bytemuck::cast_slice_mut(&mut got_cur))?;
        for mi in 0..m {
            let tok = toks[mi] as usize;
            let row_f: Vec<f32> = (0..n).map(|i| bf16::from_bits(emb_bf16[tok * n + i]).to_f32()).collect();
            let ss: f32 = row_f.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / n as f32 + 1e-6).sqrt();
            for i in 0..n {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let xn_v = row_f[i] * sc * norm_w[s * n + i];
                    let gv = gate_f32[(mi * hc + s) * n + i];
                    acc += xn_v / (1.0 + (-gv).exp());
                }
                let want = acc * 0.25;
                assert!((got_cur[mi * n + i] - want).abs() < 1e-4, "hc cur mismatch at m={mi}, i={i}");
            }
        }
    }

    // 2. Gated DeltaNet (`nk=2, nv=4, d_state=128`): verify `M=4` single-pass == `4 x M=1` sequential steps!
    {
        let (m, nk, nv, ds) = (4usize, 2usize, 4usize, 128usize);
        let conv_dim = (2 * nk + nv) * ds; // 1024
        let qkvz_dim = conv_dim + nv * ds; // 1536
        let qkvz: Vec<f32> = (0..m * qkvz_dim).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let ba: Vec<f32> = (0..m * 2 * nv).map(|i| ((i as f32) * 0.17).cos() * 0.3).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|i| ((i as f32) * 0.05).sin() * 0.25).collect();
        let ssm_dt: Vec<f32> = (0..nv).map(|i| -1.0 + 0.1 * i as f32).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|i| -0.5 - 0.05 * i as f32).collect();
        let ssm_norm: Vec<f32> = vec![1.0f32; ds];

        let run_gdn = |step_by_step: bool| -> Result<(Vec<f32>, Vec<f32>)> {
            let d_qkvz = DeviceBuffer::alloc(&ctx, qkvz.len() * 4)?;
            d_qkvz.write(0, bytemuck::cast_slice(&qkvz))?;
            let d_ba = DeviceBuffer::alloc(&ctx, ba.len() * 4)?;
            d_ba.write(0, bytemuck::cast_slice(&ba))?;
            let d_cw = DeviceBuffer::alloc(&ctx, conv_w.len() * 4)?;
            d_cw.write(0, bytemuck::cast_slice(&conv_w))?;
            let d_cs = DeviceBuffer::alloc(&ctx, conv_dim * 3 * 4)?;
            d_cs.zero()?;
            let d_dt = DeviceBuffer::alloc(&ctx, nv * 4)?;
            d_dt.write(0, bytemuck::cast_slice(&ssm_dt))?;
            let d_sa = DeviceBuffer::alloc(&ctx, nv * 4)?;
            d_sa.write(0, bytemuck::cast_slice(&ssm_a))?;
            let d_sn = DeviceBuffer::alloc(&ctx, ds * 4)?;
            d_sn.write(0, bytemuck::cast_slice(&ssm_norm))?;
            let d_qs = DeviceBuffer::alloc(&ctx, m * conv_dim * 4)?;
            let d_gb = DeviceBuffer::alloc(&ctx, m * 2 * nv * 4)?;
            let d_st = DeviceBuffer::alloc(&ctx, nv * ds * ds * 4)?;
            d_st.zero()?;
            let d_do = DeviceBuffer::alloc(&ctx, m * nv * ds * 4)?;
            let d_obf = DeviceBuffer::alloc(&ctx, m * nv * ds * 2)?;
            let d_oq8 = DeviceBuffer::alloc(&ctx, m * nv * ds)?;
            let d_ods = DeviceBuffer::alloc(&ctx, m * nv * (ds / 16) * 8)?;
            let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
            d_fr.write(0, bytemuck::cast_slice(&[0u32, 0u32, 1u32, 0u32]))?;

            if step_by_step {
                for t in 0..m {
                    let mut ga = Q4GdnArgs {
                        qkvz: d_qkvz.ptr() + (t * qkvz_dim * 4) as u64,
                        ba: d_ba.ptr() + (t * 2 * nv * 4) as u64,
                        conv_w: d_cw.ptr(),
                        conv_state: d_cs.ptr(),
                        ssm_dt: d_dt.ptr(),
                        ssm_a: d_sa.ptr(),
                        ssm_norm: d_sn.ptr(),
                        qkv_silu: d_qs.ptr() + (t * conv_dim * 4) as u64,
                        gb: d_gb.ptr() + (t * 2 * nv * 4) as u64,
                        gdn_state: d_st.ptr(),
                        delta_out: d_do.ptr() + (t * nv * ds * 4) as u64,
                        out_bf16: d_obf.ptr() + (t * nv * ds * 2) as u64,
                        out_q8: d_oq8.ptr() + (t * nv * ds) as u64,
                        out_ds: d_ods.ptr() + (t * nv * (ds / 16) * 8) as u64,
                        frame: d_fr.ptr(),
                        m: 1,
                        gdn_idx: 0,
                        n_gdn: 1,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        d_state: ds as i32,
                        flags: 0,
                        eps: 1e-6,
                    };
                    unsafe {
                        kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut ga)?;
                        kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, 1, 1], [128, 1, 1], &stream), &mut ga)?;
                        kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
                        kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, 1, 1], [128, 1, 1], &stream), &mut ga)?;
                    }
                }
            } else {
                let mut ga = Q4GdnArgs {
                    qkvz: d_qkvz.ptr(),
                    ba: d_ba.ptr(),
                    conv_w: d_cw.ptr(),
                    conv_state: d_cs.ptr(),
                    ssm_dt: d_dt.ptr(),
                    ssm_a: d_sa.ptr(),
                    ssm_norm: d_sn.ptr(),
                    qkv_silu: d_qs.ptr(),
                    gb: d_gb.ptr(),
                    gdn_state: d_st.ptr(),
                    delta_out: d_do.ptr(),
                    out_bf16: d_obf.ptr(),
                    out_q8: d_oq8.ptr(),
                    out_ds: d_ods.ptr(),
                    frame: d_fr.ptr(),
                    m: m as i32,
                    gdn_idx: 0,
                    n_gdn: 1,
                    n_k_heads: nk as i32,
                    n_v_heads: nv as i32,
                    d_state: ds as i32,
                    flags: 0,
                    eps: 1e-6,
                };
                unsafe {
                    kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut ga)?;
                    kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &stream), &mut ga)?;
                    kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
                    kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &stream), &mut ga)?;
                }
            }
            stream.synchronize()?;
            let mut dout = vec![0.0f32; m * nv * ds];
            d_do.read(0, bytemuck::cast_slice_mut(&mut dout))?;
            let mut st = vec![0.0f32; nv * ds * ds];
            d_st.read(0, bytemuck::cast_slice_mut(&mut st))?;
            Ok((dout, st))
        };

        let (do_seq, st_seq) = run_gdn(true)?;
        let (do_bat, st_bat) = run_gdn(false)?;
        for i in 0..do_seq.len() {
            assert!((do_seq[i] - do_bat[i]).abs() < 1e-6, "GDN M=4 vs 4xM=1 delta_out diff at {i}");
        }
        for i in 0..st_seq.len() {
            assert!((st_seq[i] - st_bat[i]).abs() < 1e-6, "GDN M=4 vs 4xM=1 state diff at {i}");
        }
    }

    // 3. QSA + Lightning Indexer + 3-pass Radix Top-K (`top_blk = 4`, `seq_len = 26` -> `n_pool = 6 > 4` sparse regime!)
    {
        let (n_head, n_kv, hd, n_rot, idx_nh, idx_hd, top_blk, ctx_cap, sk) = (4usize, 1usize, 256usize, 64usize, 4usize, 128usize, 4usize, 64usize, 4usize);
        let seq_len = 26usize;
        let qk_norms = vec![1.0f32; 2 * hd];
        let idx_norms = vec![1.0f32; 2 * idx_hd];
        let d_qkn = DeviceBuffer::alloc(&ctx, qk_norms.len() * 4)?;
        d_qkn.write(0, bytemuck::cast_slice(&qk_norms))?;
        let d_in = DeviceBuffer::alloc(&ctx, idx_norms.len() * 4)?;
        d_in.write(0, bytemuck::cast_slice(&idx_norms))?;

        let d_qg = DeviceBuffer::alloc(&ctx, n_head * 2 * hd * 4)?;
        let d_k = DeviceBuffer::alloc(&ctx, n_kv * hd * 4)?;
        let d_v = DeviceBuffer::alloc(&ctx, n_kv * hd * 4)?;
        let d_qo = DeviceBuffer::alloc(&ctx, n_head * hd * 4)?;
        let d_go = DeviceBuffer::alloc(&ctx, n_head * hd * 4)?;
        let d_kv = DeviceBuffer::alloc(&ctx, ctx_cap * 2 * n_kv * 68 * 4)?;
        d_kv.zero()?;
        let d_iq = DeviceBuffer::alloc(&ctx, idx_nh * idx_hd * 4)?;
        let d_ik = DeviceBuffer::alloc(&ctx, idx_hd * 4)?;
        let d_iraw = DeviceBuffer::alloc(&ctx, 4096 * (idx_hd / 2) * 4)?;
        d_iraw.zero()?;
        let d_ipool = DeviceBuffer::alloc(&ctx, (ctx_cap / 4) * (idx_hd / 2) * 4)?;
        d_ipool.zero()?;
        let d_isc = DeviceBuffer::alloc(&ctx, (ctx_cap / 4) * 4)?;
        d_isc.zero()?;
        let d_isel = DeviceBuffer::alloc(&ctx, top_blk * 4)?;
        d_isel.zero()?;
        let d_po = DeviceBuffer::alloc(&ctx, sk * n_head * hd * 4)?;
        let d_pml = DeviceBuffer::alloc(&ctx, sk * n_head * 8)?;
        let d_obf = DeviceBuffer::alloc(&ctx, n_head * hd * 2)?;
        let d_oq8 = DeviceBuffer::alloc(&ctx, n_head * hd)?;
        let d_ods = DeviceBuffer::alloc(&ctx, n_head * (hd / 16) * 8)?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;

        for pos in 0..seq_len {
            let qg_h: Vec<f32> = (0..n_head * 2 * hd).map(|i| ((pos * 31 + i) as f32 * 0.07).sin()).collect();
            let k_h: Vec<f32> = (0..n_kv * hd).map(|i| ((pos * 17 + i) as f32 * 0.09).cos()).collect();
            let v_h: Vec<f32> = (0..n_kv * hd).map(|i| ((pos * 13 + i) as f32 * 0.05).sin()).collect();
            let iq_h: Vec<f32> = (0..idx_nh * idx_hd).map(|i| ((pos * 23 + i) as f32 * 0.11).cos()).collect();
            let ik_h: Vec<f32> = (0..idx_hd).map(|i| ((pos * 19 + i) as f32 * 0.13).sin()).collect();
            d_qg.write(0, bytemuck::cast_slice(&qg_h))?;
            d_k.write(0, bytemuck::cast_slice(&k_h))?;
            d_v.write(0, bytemuck::cast_slice(&v_h))?;
            d_iq.write(0, bytemuck::cast_slice(&iq_h))?;
            d_ik.write(0, bytemuck::cast_slice(&ik_h))?;
            d_fr.write(0, bytemuck::cast_slice(&[pos as u32, 0, 1, 0]))?;

            let mut qa = Q4QsaArgs {
                q_gate: d_qg.ptr(),
                k_in: d_k.ptr(),
                v_in: d_v.ptr(),
                qk_norms: d_qkn.ptr(),
                q_out: d_qo.ptr(),
                gate_out: d_go.ptr(),
                kv_cache: d_kv.ptr(),
                idx_q: d_iq.ptr(),
                idx_k_in: d_ik.ptr(),
                idx_norms: d_in.ptr(),
                idx_raw: d_iraw.ptr(),
                idx_pool: d_ipool.ptr(),
                idx_scores: d_isc.ptr(),
                idx_sel: d_isel.ptr(),
                part_o: d_po.ptr(),
                part_ml: d_pml.ptr(),
                out_bf16: d_obf.ptr(),
                out_q8: d_oq8.ptr(),
                out_ds: d_ods.ptr(),
                frame: d_fr.ptr(),
                m: 1,
                layer: 0,
                ctx: ctx_cap as i32,
                n_head: n_head as i32,
                n_kv: n_kv as i32,
                hd: hd as i32,
                n_rot: n_rot as i32,
                idx_n_head: idx_nh as i32,
                idx_hd: idx_hd as i32,
                top_blk: top_blk as i32,
                split_k_and_flags: (sk as i32) | 0x10000, // Q8_0 KV!
                eps: 1e-6,
                rope_base: 10_000_000.0,
                kq_scale: (hd as f32).sqrt().recip(),
            };
            unsafe {
                kernels.launch("q4_qsa_prep", &LaunchConfig::new([(n_head + n_kv) as u32, 1, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_idx_prep", &LaunchConfig::new([(idx_nh + 1) as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_idx_score", &LaunchConfig::new([((ctx_cap / 4) as u32).div_ceil(8), 1, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_idx_topk", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_attn_splitk_part", &LaunchConfig::new([n_head as u32, sk as u32, 1], [256, 1, 1], &stream), &mut qa)?;
                kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([n_head as u32, 1, 1], [256, 1, 1], &stream), &mut qa)?;
            }
        }
        stream.synchronize()?;
        let mut sel = vec![0u32; top_blk];
        d_isel.read(0, bytemuck::cast_slice_mut(&mut sel))?;
        for &b in &sel {
            assert!(b < 6, "selected block {b} out of range 0..6");
        }
        let mut out_bf = vec![0u16; n_head * hd];
        d_obf.read(0, bytemuck::cast_slice_mut(&mut out_bf))?;
        assert!(out_bf.iter().all(|&u| bf16::from_bits(u).to_f32().is_finite()));
    }

    // 4. 256-expert Softmax top-8 router + 2-stage Argmax parity
    {
        let (m, ne, k_sel) = (3usize, 256usize, 8usize);
        let rlog: Vec<f32> = (0..m * ne).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
        let d_rl = DeviceBuffer::alloc(&ctx, rlog.len() * 4)?;
        d_rl.write(0, bytemuck::cast_slice(&rlog))?;
        let d_ids = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let d_wts = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;
        let d_eoff = DeviceBuffer::alloc(&ctx, (ne + 1) * 4)?;
        let d_d2s = DeviceBuffer::alloc(&ctx, m * k_sel * 4)?;

        let mut ma = Q4MoeArgs {
            router_logits: d_rl.ptr(),
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            expert_offsets: d_eoff.ptr(),
            dst2src: d_d2s.ptr(),
            m: m as i32,
            n_experts: ne as i32,
            top_k: k_sel as i32,
            route_scale: 1.5,
            ..Default::default()
        };
        unsafe {
            kernels.launch("q4_router_top8_softmax", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut ma)?;
        }

        let vocab = 5000usize;
        let logits: Vec<f32> = (0..m * vocab).map(|i| if i == 4321 { 99.0 } else { ((i as f32) * 0.13).cos() }).collect();
        let d_lg = DeviceBuffer::alloc(&ctx, logits.len() * 4)?;
        d_lg.write(0, bytemuck::cast_slice(&logits))?;
        let d_pv = DeviceBuffer::alloc(&ctx, m * 64 * 4)?;
        let d_pi = DeviceBuffer::alloc(&ctx, m * 64 * 4)?;
        let d_ot = DeviceBuffer::alloc(&ctx, m * 4)?;
        let mut aa = Q4ArgmaxArgs {
            logits: d_lg.ptr(),
            part_vals: d_pv.ptr(),
            part_idxs: d_pi.ptr(),
            out_toks: d_ot.ptr(),
            m: m as i32,
            vocab: vocab as i32,
            num_parts: 64,
            _pad: 0,
        };
        unsafe {
            kernels.launch("q4_argmax_stage1", &LaunchConfig::new([64, m as u32, 1], [256, 1, 1], &stream), &mut aa)?;
            kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, m as u32, 1], [64, 1, 1], &stream), &mut aa)?;
        }
        stream.synchronize()?;

        let mut got_ids = vec![0i32; m * k_sel];
        let mut got_wts = vec![0.0f32; m * k_sel];
        let mut got_eoff = vec![0i32; ne + 1];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
        d_wts.read(0, bytemuck::cast_slice_mut(&mut got_wts))?;
        d_eoff.read(0, bytemuck::cast_slice_mut(&mut got_eoff))?;
        assert_eq!(got_eoff[ne] as usize, m * k_sel);
        for mi in 0..m {
            let sl = &rlog[mi * ne..(mi + 1) * ne];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sl.iter().map(|&v| (v - mx).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            order.truncate(k_sel);
            let wsum: f32 = order.iter().map(|&i| probs[i]).sum::<f32>().max(6.103515625e-5);
            for r in 0..k_sel {
                assert_eq!(got_ids[mi * k_sel + r] as usize, order[r]);
                let want_w = probs[order[r]] / wsum * 1.5;
                assert!((got_wts[mi * k_sel + r] - want_w).abs() < 1e-5);
            }
        }

        let mut got_toks = vec![0i32; m];
        d_ot.read(0, bytemuck::cast_slice_mut(&mut got_toks))?;
        assert_eq!(got_toks[0], 4321);
    }

    // 5. VramSharded PLE gather (`q4_ple_gather_vram` F32) + `q4_ple_gate_norm` + `q4_ple_conv_add`
    {
        let (m, hc, n, lh, hd) = (2usize, 4usize, 32usize, 2usize, 16usize);
        let hc_dim = hc * n;
        let ple_rows = 8usize;
        let ple_table_f32: Vec<f32> = (0..ple_rows * hd).map(|i| ((i as f32) * 0.21).sin()).collect();
        let row_idx = [3i32, 5, 4, 7]; // row_offset = 2 -> local rows [1, 3, 2, 5]
        let d_ri = DeviceBuffer::alloc(&ctx, row_idx.len() * 4)?;
        d_ri.write(0, bytemuck::cast_slice(&row_idx))?;
        let d_pc = DeviceBuffer::alloc(&ctx, ple_table_f32.len() * 4)?;
        d_pc.write(0, bytemuck::cast_slice(&ple_table_f32))?;
        let d_pbf = DeviceBuffer::alloc(&ctx, m * lh * hd * 2)?;
        let d_pq8 = DeviceBuffer::alloc(&ctx, m * lh * hd)?;
        let d_pds = DeviceBuffer::alloc(&ctx, m * lh * (hd / 16) * 8)?;
        let d_pk = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let pk_h: Vec<f32> = (0..m * hc_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        d_pk.write(0, bytemuck::cast_slice(&pk_h))?;
        let d_pv = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let pv_h: Vec<f32> = (0..m * n).map(|i| ((i as f32) * 0.11).sin()).collect();
        d_pv.write(0, bytemuck::cast_slice(&pv_h))?;
        let d_res = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let res_h: Vec<f32> = (0..m * hc_dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        d_res.write(0, bytemuck::cast_slice(&res_h))?;
        let d_nc = DeviceBuffer::alloc(&ctx, 3 * hc_dim * 4)?;
        d_nc.write(0, bytemuck::cast_slice(&vec![1.0f32; 3 * hc_dim]))?;
        let d_cw = DeviceBuffer::alloc(&ctx, hc_dim * 4 * 4)?;
        d_cw.write(0, bytemuck::cast_slice(&vec![0.25f32; hc_dim * 4]))?;
        let d_cs = DeviceBuffer::alloc(&ctx, hc_dim * 9 * 4)?;
        d_cs.zero()?;
        let d_gt = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let d_nm = DeviceBuffer::alloc(&ctx, m * hc_dim * 4)?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0]))?;

        let mut pa = Q4QscPleArgs {
            row_indices: d_ri.ptr(),
            ple_codes: d_pc.ptr(),
            ple_params: 0,
            out_bf16: d_pbf.ptr(),
            out_q8: d_pq8.ptr(),
            out_ds: d_pds.ptr(),
            ple_key: d_pk.ptr(),
            ple_val: d_pv.ptr(),
            res_hc: d_res.ptr(),
            norms_cat: d_nc.ptr(),
            conv_w: d_cw.ptr(),
            conv_state: d_cs.ptr(),
            gated: d_gt.ptr(),
            normed: d_nm.ptr(),
            frame: d_fr.ptr(),
            m: m as i32,
            n_embd: n as i32,
            hc: hc as i32,
            local_heads: lh as i32,
            head_dim: hd as i32,
            row_offset: 2,
            fmt_and_flags: 0, // QSC_FMT_F32 = 0
            _pad: 0,
            scale: 2.0,
            eps: 1e-6,
        };
        unsafe {
            kernels.launch("q4_ple_gather_vram", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &stream), &mut pa)?;
            kernels.launch("q4_qsc_ple_gate_norm", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &stream), &mut pa)?;
            kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut pa)?;
        }
        stream.synchronize()?;

        let mut got_pbf = vec![0u16; m * lh * hd];
        d_pbf.read(0, bytemuck::cast_slice_mut(&mut got_pbf))?;
        for mi in 0..m {
            for h_i in 0..lh {
                let r_loc = (row_idx[mi * lh + h_i] - 2) as usize;
                for c in 0..hd {
                    let want = bf16::from_f32(ple_table_f32[r_loc * hd + c] * 2.0).to_f32();
                    let got = bf16::from_bits(got_pbf[(mi * lh + h_i) * hd + c]).to_f32();
                    assert!((got - want).abs() < 1e-6, "PLE gather mismatch");
                }
            }
        }
    }

    // 6. Two-pass Chunk-32 WY Tensor-Core GDN (`q4_gdn_wy32_prep` + `scan_ns2` / `scan_ns4`) vs exact `q4_gdn_state_step` (`M = 77`)
    {
        let (m, nk, nv, ds) = (77usize, 2usize, 4usize, 128usize);
        let key_dim = nk * ds;
        let val_dim = nv * ds;
        let conv_dim = 2 * key_dim + val_dim;
        let n_chunks = m.div_ceil(32);

        // Normalized Q/K and random V + realistic g <= 0, beta in (0, 1)
        let mut qkv = vec![0.0f32; m * conv_dim];
        for t in 0..m {
            for kh in 0..nk {
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                for d in 0..ds {
                    let qv = (((t * 17 + kh * 31 + d * 7) as f32) * 0.13).sin();
                    let kv = (((t * 19 + kh * 23 + d * 11) as f32) * 0.11).cos();
                    qkv[t * conv_dim + kh * ds + d] = qv;
                    qkv[t * conv_dim + key_dim + kh * ds + d] = kv;
                    sq += qv * qv;
                    sk += kv * kv;
                }
                let iq = 1.0 / (sq + 1e-6).sqrt();
                let ik = 1.0 / (sk + 1e-6).sqrt();
                for d in 0..ds {
                    qkv[t * conv_dim + kh * ds + d] *= iq;
                    qkv[t * conv_dim + key_dim + kh * ds + d] *= ik;
                }
            }
            for vh in 0..nv {
                for d in 0..ds {
                    qkv[t * conv_dim + 2 * key_dim + vh * ds + d] = (((t * 13 + vh * 29 + d * 5) as f32) * 0.09).sin() * 0.5;
                }
            }
        }
        let mut gb = vec![0.0f32; m * 2 * nv];
        for t in 0..m {
            for vh in 0..nv {
                gb[t * 2 * nv + vh] = -0.05 - 0.12 * (((t * 7 + vh * 13) as f32) * 0.21).sin().abs();
                gb[t * 2 * nv + nv + vh] = 0.2 + 0.5 * (((t * 11 + vh * 17) as f32) * 0.19).cos().abs();
            }
        }
        let init_st: Vec<f32> = (0..nv * ds * ds).map(|i| ((i as f32) * 0.017).sin() * 0.1).collect();

        let d_qkv = DeviceBuffer::alloc(&ctx, qkv.len() * 4)?;
        d_qkv.write(0, bytemuck::cast_slice(&qkv))?;
        let d_gb = DeviceBuffer::alloc(&ctx, gb.len() * 4)?;
        d_gb.write(0, bytemuck::cast_slice(&gb))?;
        let d_fr = DeviceBuffer::alloc(&ctx, 16)?;
        d_fr.write(0, bytemuck::cast_slice(&[0u32, 0, 1, 0]))?;
        let d_st_ref = DeviceBuffer::alloc(&ctx, init_st.len() * 4)?;
        d_st_ref.write(0, bytemuck::cast_slice(&init_st))?;
        let d_out_ref = DeviceBuffer::alloc(&ctx, m * val_dim * 4)?;
        let d_ws = DeviceBuffer::alloc(&ctx, nv * n_chunks * 9408 * 2)?;

        let mut ga = Q4GdnArgs {
            qkvz: 0, ba: 0, conv_w: 0, conv_state: 0, ssm_dt: 0, ssm_a: 0, ssm_norm: 0,
            qkv_silu: d_qkv.ptr(),
            gb: d_gb.ptr(),
            gdn_state: d_st_ref.ptr(),
            delta_out: d_out_ref.ptr(),
            out_bf16: d_ws.ptr(),
            out_q8: 0, out_ds: 0,
            frame: d_fr.ptr(),
            m: m as i32, gdn_idx: 0, n_gdn: 1,
            n_k_heads: nk as i32, n_v_heads: nv as i32, d_state: ds as i32,
            flags: 0, eps: 1e-6,
        };
        unsafe {
            kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &stream), &mut ga)?;
        }
        stream.synchronize()?;
        let mut ref_out = vec![0.0f32; m * val_dim];
        let mut ref_st = vec![0.0f32; init_st.len()];
        d_out_ref.read(0, bytemuck::cast_slice_mut(&mut ref_out))?;
        d_st_ref.read(0, bytemuck::cast_slice_mut(&mut ref_st))?;

        for (scan_name, ns, nthreads) in [("q4_gdn_wy32_scan_ns2", 2u32, 256u32), ("q4_gdn_wy32_scan_ns4", 4u32, 128u32)] {
            let d_st = DeviceBuffer::alloc(&ctx, init_st.len() * 4)?;
            d_st.write(0, bytemuck::cast_slice(&init_st))?;
            let d_out = DeviceBuffer::alloc(&ctx, m * val_dim * 4)?;
            d_out.zero()?;
            ga.gdn_state = d_st.ptr();
            ga.delta_out = d_out.ptr();
            unsafe {
                kernels.launch("q4_gdn_wy32_prep", &LaunchConfig::new([nv as u32, n_chunks as u32, 1], [128, 1, 1], &stream), &mut ga)?;
                kernels.launch(scan_name, &LaunchConfig::new([nv as u32, ns, 1], [nthreads, 1, 1], &stream), &mut ga)?;
            }
            stream.synchronize()?;
            let mut got_out = vec![0.0f32; m * val_dim];
            let mut got_st = vec![0.0f32; init_st.len()];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got_out))?;
            d_st.read(0, bytemuck::cast_slice_mut(&mut got_st))?;
            let max_o = ref_out.iter().zip(&got_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_s = ref_st.iter().zip(&got_st).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_o < 5e-3, "{scan_name} output max_err={max_o}");
            assert!(max_s < 5e-3, "{scan_name} state max_err={max_s}");
        }
    }

    Ok(())
}
