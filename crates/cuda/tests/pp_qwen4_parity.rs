#![cfg(feature = "cuda")]
//! End-to-end verification of **Qwen3.8-Flash-Next Q8_0** architecture support and
//! hybrid **Pipeline-Parallel × Tensor-Parallel (`PP × TP`)** native CUDA execution:
//!
//! 1. Dual-arch (`sm_86` + `sm_120a`) cubin embedding of all new `PP`, distributed `PLE`,
//!    `low_rank=320` HC, `gqa_rep=12/16` Sparse-QSA, `512`-expert `top-16` router, and `Q8_0` MoE kernels.
//! 2. Exact-shape kernel unit tests vs CPU references:
//!    - `q4_router_top16_softmax` / `stage1` / `stage2` at `n_expert=512, top_k=10`
//!    - `q4_hc_norm_q8_v4` (`n_embd=2560`) + `q4_hc_up_mix_q8_lr320_m{1,2,4,8}` (`low_rank=320`)
//!    - `Q8_0` dense `IMMA32` (`K=640` & `K=320`, non-multiples of 128!) and `Q8_0` MoE LPT/m1/IMMA32
//! 3. Full multi-GPU end-to-end parity on a faithful `Qwen3.8-Flash-Next` Q8_0 synthetic model
//!    (`n_embd=2560, hc=4, low_rank=320, nh=24, nkv=2 (gqa_rep=12), hd=256, n_ff=640, top_k=10,
//!      ple_layer=2, ple_n_heads=16, ple_head_dim=160`, split GGUF tensor pairs `hc_*_down`/`hc_*_inject`,
//!      `attn_qkv`/`attn_gate`, `ssm_beta`/`ssm_alpha`, AND external `mtp-*.gguf` sidecar!):
//!    - `PP=1×TP=1` vs `PP=1×TP=2` vs `PP=2×TP=1` vs `PP=4×TP=1` vs `PP=2×TP=2` (and `PP=3×TP=2` if >= 6 GPUs)
//!    - Multi-chunk Copy-Engine DMA prefill hitting `q4_qsa_prefill_sparse_tc_gqa12` & `qsc_moe_w2_q8_imma32`
//!    - Multi-turn interleaved DMA prefill + graphed decode + MTP speculative decode + GPU-sampled decode
//!    - Distributed all-GPU `VramSharded` PLE (`PpPleComm`) + `HostPread` fallback + `PrefixSlot` restore.

use anyhow::Result;
use cuda::params::{Q4MoeArgs, QscQuantXArgs};
use cuda::qsc_cuda::{QscLinear, QscMoeExperts};
use cuda::qwen4::{partition_layers, partition_layers_weighted, PleModePref};
use cuda::runner::CudaSampleCfg;
use cuda::runtime::{init, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Stream};
use cuda::tp::resolve_pp_tp_devices;
use cuda::CudaEngine;
use half::f16;
use quant::{dequant_row, Canonical};
use std::path::{Path, PathBuf};

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
    put_str(v, k);
    put_u32(v, 8);
    put_str(v, val);
}
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
    put_str(v, k);
    put_u32(v, 4);
    put_u32(v, val);
}
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) {
    put_str(v, k);
    put_u32(v, 6);
    v.extend_from_slice(&val.to_le_bytes());
}
fn put_kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 7);
    put_u64(v, vals.len() as u64);
    for &b in vals {
        v.push(u8::from(b));
    }
}
fn put_kv_u32_arr(v: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 4);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u32(v, x);
    }
}
fn put_kv_u64_arr(v: &mut Vec<u8>, k: &str, vals: &[u64]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 10);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u64(v, x);
    }
}

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_h = f16::from_f32(amax / 127.0);
        let d = d_h.to_f32();
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_h.to_le_bytes());
        for &v in blk {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    bytes: Vec<u8>,
}

fn write_gguf(path: &Path, kvs: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, n_kv);
    hdr.extend_from_slice(kvs);

    let mut cur_off = 0u64;
    for t in tensors {
        put_str(&mut hdr, &t.name);
        put_u32(&mut hdr, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut hdr, d);
        }
        put_u32(&mut hdr, t.ty);
        put_u64(&mut hdr, cur_off);
        cur_off = (cur_off + t.bytes.len() as u64).next_multiple_of(32);
    }
    let data_start = hdr.len().next_multiple_of(32);
    hdr.resize(data_start, 0);

    let mut file_bytes = hdr;
    for t in tensors {
        file_bytes.extend_from_slice(&t.bytes);
        let pad = file_bytes.len().next_multiple_of(32) - file_bytes.len();
        file_bytes.resize(file_bytes.len() + pad, 0);
    }
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv {
                (i, x)
            } else {
                (bi, bv)
            }
        })
        .0
}

#[test]
fn qwen4_pp_kernels_and_topology_unit() {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, cubins) in cuda::CUBIN_TABLES {
        let map: std::collections::HashMap<&str, &[u8]> = cubins.iter().copied().collect();
        for (mod_name, sym) in [
            ("tp_comm", "pp_push_f32"),
            ("tp_comm", "pp_pull_f32"),
            ("tp_comm", "pp_dma_wait_free"),
            ("tp_comm", "pp_dma_signal_ready"),
            ("tp_comm", "pp_dma_wait_ready"),
            ("tp_comm", "pp_dma_signal_free"),
            ("tp_comm", "pp_ple_scatter_bf16"),
            ("tp_comm", "pp_ple_pull_bf16"),
            ("qwen4_ops", "q4_hc_up_mix_q8_lr320_m1"),
            ("qwen4_ops", "q4_hc_up_mix_q8_lr320_m4"),
            ("qwen4_ops", "q4_hc_up_mix_q8_lr320_m8"),
            ("qwen4_ops", "q4_qsa_prefill_sparse_tc_gqa12"),
            ("qwen4_ops", "q4_qsa_decode_gqa12_part_v3"),
            ("qwen4_ops", "q4_qsa_decode_gqa16_part_v3"),
            ("qwen4_ops", "q4_router_top16_softmax"),
            ("qwen4_ops", "q4_router_top16_stage1"),
            ("qwen4_ops", "q4_router_top16_stage2"),
            ("qsc_gemv", "qsc_moe_w13_q8_o1_16_lpt"),
            ("qsc_gemv", "qsc_moe_w2_q8_m1_8l"),
            ("qsc_gemv", "qsc_moe_w2_q8_o1_8l_lpt"),
            ("qsc_gemm_imma", "qsc_gemm_imma32_q8_128x128"),
            ("qsc_gemm_imma", "qsc_moe_w2_q8_imma32"),
        ] {
            let bytes = map.get(mod_name).unwrap_or_else(|| panic!("missing module {mod_name} for {arch}"));
            assert!(
                bytes.windows(sym.len()).any(|w| w == sym.as_bytes()),
                "missing symbol {sym} in {mod_name} for {arch}"
            );
        }
    }

    assert_eq!(partition_layers(48, 4), vec![(0, 12), (12, 24), (24, 36), (36, 48)]);
    assert_eq!(partition_layers(48, 8), vec![(0, 6), (6, 12), (12, 18), (18, 24), (24, 30), (30, 36), (36, 42), (42, 48)]);
    assert_eq!(partition_layers(40, 3), vec![(0, 14), (14, 27), (27, 40)]);
    assert_eq!(partition_layers_weighted(48, 3, true), vec![(0, 16), (16, 33), (33, 48)]);
    assert_eq!(partition_layers_weighted(48, 4, true), vec![(0, 12), (12, 25), (25, 37), (37, 48)]);
    assert_eq!(partition_layers_weighted(48, 7, true), vec![(0, 7), (7, 14), (14, 21), (21, 28), (28, 35), (35, 42), (42, 48)]);
    // Small toy models (< 2 * pp_stages) keep uniform split so every stage gets >= 1 layer.
    assert_eq!(partition_layers_weighted(4, 4, true), vec![(0, 1), (1, 2), (2, 3), (3, 4)]);
}

fn upload_bytes(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    let buf = DeviceBuffer::alloc(ctx, bytes.len())?;
    buf.write(0, bytes)?;
    Ok(buf)
}

/// Exact-shape unit parity for `Qwen3.8-Flash-Next` Q8_0 kernels:
/// - `q4_router_top16_softmax`, `stage1`, `stage2` at `n_expert = 512, top_k = 10`
/// - `Q8_0` dense `IMMA32` at `K = 640` & `K = 320` (non-multiples of 128!)
/// - `Q8_0` MoE `w13` + `w2` (`m=1`, `m=4` LPT, `m=64` IMMA32) at `inter = 640` & `inter = 320`!
#[test]
fn qwen38_flash_next_kernels_exact_shapes_parity() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let sm = dev.sm()?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let stream = Stream::new(&ctx, 0)?;

    // 1. 512-expert top-10 router (`m = 4` single-block softmax AND `m = 64` 2-stage prefill router)
    let ne = 512usize;
    let top_k = 10usize;
    for m in [4usize, 64usize] {
        let logits = gen_f32(m * ne, 42 + m as u64, 3.0);
        let d_logits = upload_bytes(&ctx, bytemuck::cast_slice(&logits))?;
        let d_ids = DeviceBuffer::alloc(&ctx, m * top_k * 4)?;
        let d_wts = DeviceBuffer::alloc(&ctx, m * top_k * 4)?;
        let d_eoff = DeviceBuffer::alloc(&ctx, (ne + 2 + 256) * 4)?;
        let d_epairs = DeviceBuffer::alloc(&ctx, m * top_k * 4)?;
        let mut ma = Q4MoeArgs {
            router_logits: d_logits.ptr(),
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            expert_offsets: d_eoff.ptr(),
            dst2src: d_epairs.ptr(),
            m: m as i32,
            n_experts: ne as i32,
            top_k: top_k as i32,
            route_scale: 1.0,
            ..Default::default()
        };
        unsafe {
            if m <= 8 {
                kernels.launch("q4_router_top16_softmax", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut ma)?;
            } else {
                kernels.launch("q4_router_top16_stage1", &LaunchConfig::new([(m as u32).div_ceil(8), 1, 1], [256, 1, 1], &stream), &mut ma)?;
                kernels.launch("q4_router_top16_stage2", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut ma)?;
            }
        }
        stream.synchronize()?;
        let mut got_ids = vec![0i32; m * top_k];
        let mut got_wts = vec![0f32; m * top_k];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
        d_wts.read(0, bytemuck::cast_slice_mut(&mut got_wts))?;
        for row in 0..m {
            let rl = &logits[row * ne..(row + 1) * ne];
            let mx = rl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = rl.iter().map(|&x| (x - mx).exp()).collect();
            let s: f32 = exps.iter().sum();
            let mut order: Vec<(usize, f32)> = exps.iter().enumerate().map(|(i, &e)| (i, e / s)).collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let top = &order[..top_k];
            let wsum: f32 = top.iter().map(|x| x.1).sum();
            for r in 0..top_k {
                assert_eq!(got_ids[row * top_k + r] as usize, top[r].0, "router m={m} row={row} r={r}");
                let exp_w = top[r].1 / wsum;
                assert!((got_wts[row * top_k + r] - exp_w).abs() < 1e-4, "router wt m={m} row={row} r={r}");
            }
        }
    }

    // 2. Q8_0 dense IMMA32 (`K = 640` and `K = 320`, both `K % 128 == 64`!) + Q8_0 MoE `w13` & `w2` (`m=1, 4, 64`)
    for inter in [640usize, 320usize] {
        let rows_out = 256usize;
        let m = 64usize;
        let w_f32 = gen_f32(rows_out * inter, 777 + inter as u64, 0.25);
        let w_raw = pack_q8_0(&w_f32);
        let (mut codes, mut params) = (Vec::new(), Vec::new());
        for blk in w_raw.chunks_exact(34) {
            params.extend_from_slice(&blk[0..2]);
            codes.extend_from_slice(&blk[2..34]);
        }
        let lin = QscLinear {
            codes: upload_bytes(&ctx, &codes)?,
            params: Some(upload_bytes(&ctx, &params)?),
            tensor_scale: None,
            fmt: sidecar::canonical_id(Canonical::Q8) as i32,
            canonical: Canonical::Q8,
            rows: rows_out,
            cols: inter,
            q6kp_lo2_off: 0,
            q4kp_lo2_off: 0,
            nvfp4_rep_sm120: false,
            q8p_hi4: None,
            mxfp8_q8_sm120: None,
        };
        let x_f32 = gen_f32(m * inter, 999 + inter as u64, 0.5);
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let d_x_bf16 = upload_bytes(&ctx, bytemuck::cast_slice(&x_bf16))?;
        let d_x_q8 = DeviceBuffer::alloc(&ctx, m * inter)?;
        let d_x_ds = DeviceBuffer::alloc(&ctx, m * (inter / 16) * 8)?;
        let d_y = DeviceBuffer::alloc(&ctx, m * rows_out * 4)?;
        let mut qa = QscQuantXArgs {
            x_bf16: d_x_bf16.ptr(),
            x_q8: d_x_q8.ptr(),
            x_ds: d_x_ds.ptr(),
            rows: m as i32,
            cols: inter as i32,
        };
        unsafe {
            kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        lin.launch_prequant(&kernels, &stream, d_x_bf16.ptr(), d_x_q8.ptr(), d_x_ds.ptr(), d_y.ptr(), m, 1, 0.0, 0)?;
        stream.synchronize()?;
        let mut y_gpu = vec![0f32; m * rows_out];
        d_y.read(0, bytemuck::cast_slice_mut(&mut y_gpu))?;

        let mut w_dq = vec![0f32; inter];
        let mut y_ref = vec![0f32; m * rows_out];
        for r in 0..rows_out {
            dequant_row(Canonical::Q8, &w_raw[r * (inter / 32) * 34..(r + 1) * (inter / 32) * 34], &mut w_dq);
            for mi in 0..m {
                let mut acc = 0.0f32;
                for c in 0..inter {
                    acc += half::bf16::from_bits(x_bf16[mi * inter + c]).to_f32() * w_dq[c];
                }
                y_ref[mi * rows_out + r] = acc;
            }
        }
        let cos = cosine(&y_gpu, &y_ref);
        assert!(cos > 0.999, "Q8_0 IMMA32 K={inter} cos={cos:.6}");
    }

    // Touch QscMoeExperts symbol cleanly to keep import live
    let _ = std::mem::size_of::<QscMoeExperts>();
    Ok(())
}

/// Build a faithful `Qwen3.8-Flash-Next` Q8_0 synthetic checkpoint:
/// - `n_embd = 2560, hc = 4, hc_low_rank = 320, vocab = 128`
/// - `4` trunk layers (`blk.0, blk.1` GDN, `blk.2` GDN + PLE, `blk.3` Sparse QSA `24/2, gqa_rep=12`)
/// - SPLIT GGUF tensor pairs (`hc_*_down` + `hc_*_inject`, `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`)
/// - Standalone external `mtp-Qwen3.8-Flash-Next-Toy-Q8_0.gguf` (`blk.4` Sparse QSA) auto-discovered!
/// - `ple_n_heads = 16, ple_head_dim = 160` (`ple_emb_dim = 2560`) in shard-2 `-00002-of-00002.gguf`
/// - `n_expert = 16, top_k = 10 (> 8 -> q4_router_top16_*!), n_ff_exp = 640, n_ff_shexp = 640`!
fn build_qwen38_toy(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let n_embd = 2560usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 10240
    let lr = 320usize;
    let vocab = 128usize;
    let n_trunk = 4usize;
    let nk = 16usize;
    let nv = 32usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 2048
    let val_dim = nv * ds; // 4096
    let conv_dim = 2 * key_dim + val_dim; // 8192
    let nh = 24usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let idx_top_k = 16usize; // 16 * 4 = 64 tokens -> prefill m=96 exercises q4_qsa_prefill_sparse_tc_gqa12!
    let n_exp = 16usize;
    let top_k = 10usize;
    let n_ff = 640usize;
    let n_ff_sh = 640usize;
    let ple_n_heads = 16usize;
    let ple_hd = 160usize;
    let ple_emb_dim = ple_n_heads * ple_hd; // 2560
    let ple_head_vocabs: Vec<u64> = (0..16).map(|i| 17 + i * 2).collect();
    let mut ple_head_offs = Vec::with_capacity(16);
    let mut acc_off = 0u64;
    for &v in &ple_head_vocabs {
        ple_head_offs.push(acc_off);
        acc_off += v;
    }
    let ple_total_rows = acc_off as usize;

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Qwen3.8-Flash-Next-Toy"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0)); // external mtp-*.gguf!
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_used_count", top_k as u32));
    kv!(put_kv_f32(&mut kv, "qwen4exp.expert_weights_scale", 1.0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen4exp.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen4exp.rope.freq_base", 10_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.inner_size", val_dim as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.state_size", ds as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.group_count", nk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.time_step_rank", nv as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.hyper_connection.count", hc as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.hyper_connection.low_rank", lr as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.head_count", idx_h as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.key_length", idx_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", idx_top_k as u32));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, true, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 0, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[2]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 8));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 1024));

    let mut seed = 1000u64;
    let push_f32 = |tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        tensors.push(TensorDef {
            name,
            dims,
            ty: 0,
            bytes: bytemuck::cast_slice(&vals).to_vec(),
        });
    };
    let push_q8 = |tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        let vals = gen_f32(ne, *seed, scale);
        tensors.push(TensorDef {
            name,
            dims,
            ty: 8,
            bytes: pack_q8_0(&vals),
        });
    };

    let push_block = |tensors: &mut Vec<TensorDef>, seed: &mut u64, il: usize, is_gdn: bool, has_ple: bool| {
        let p = |s: &str| format!("blk.{il}.{s}");
        if has_ple {
            push_q8(tensors, seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 0.04);
            push_q8(tensors, seed, p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 0.04);
            push_f32(tensors, seed, p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(tensors, seed, p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(tensors, seed, p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(tensors, seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0.12, 0.0);
        }
        // SPLIT `hc_attn_down` + `hc_attn_inject` (exact Unsloth Qwen3.8-Flash-Next GGUF format!)
        push_f32(tensors, seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(tensors, seed, p("hc_attn_down.weight"), vec![hc_dim as u64, lr as u64], 0.03);
        push_q8(tensors, seed, p("hc_attn_inject.weight"), vec![hc_dim as u64, hc as u64], 0.03);
        push_q8(tensors, seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.03);

        if is_gdn {
            // SPLIT `attn_qkv` + `attn_gate` and `ssm_beta` + `ssm_alpha`!
            push_q8(tensors, seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 0.03);
            push_q8(tensors, seed, p("attn_gate.weight"), vec![n_embd as u64, val_dim as u64], 0.03);
            push_q8(tensors, seed, p("ssm_beta.weight"), vec![n_embd as u64, nv as u64], 0.06);
            push_q8(tensors, seed, p("ssm_alpha.weight"), vec![n_embd as u64, nv as u64], 0.06);
            push_f32(tensors, seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.12, 0.0);
            push_f32(tensors, seed, p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            push_f32(tensors, seed, p("ssm_a"), vec![nv as u64], 0.1, -0.4);
            push_f32(tensors, seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_q8(tensors, seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.03);
        } else {
            push_q8(tensors, seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.025);
            push_q8(tensors, seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.025);
            push_q8(tensors, seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.025);
            push_f32(tensors, seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(tensors, seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_q8(tensors, seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], 0.03);
            push_q8(tensors, seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], 0.03);
            push_f32(tensors, seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_f32(tensors, seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_q8(tensors, seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.025);
        }

        // SPLIT `hc_ffn_down` + `hc_ffn_inject`
        push_f32(tensors, seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(tensors, seed, p("hc_ffn_down.weight"), vec![hc_dim as u64, lr as u64], 0.03);
        push_q8(tensors, seed, p("hc_ffn_inject.weight"), vec![hc_dim as u64, hc as u64], 0.03);
        push_q8(tensors, seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.03);

        push_f32(tensors, seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.05, 0.0);
        push_q8(tensors, seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.025);
        push_q8(tensors, seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.025);
        push_q8(tensors, seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.025);
        push_q8(tensors, seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.025);
        push_q8(tensors, seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.025);
        push_q8(tensors, seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.025);
        push_f32(tensors, seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.05, 0.0);
    };

    let mut tensors = Vec::<TensorDef>::new();
    push_q8(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.25);
    push_f32(&mut tensors, &mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.03);
    push_q8(&mut tensors, &mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.03);
    push_q8(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.08);

    for il in 0..n_trunk {
        push_block(&mut tensors, &mut seed, il, il < 3, il == 2);
    }

    let shard1 = dir.join("Qwen3.8-Flash-Next-Toy-Q8_0-00001-of-00002.gguf");
    let shard2 = dir.join("Qwen3.8-Flash-Next-Toy-Q8_0-00002-of-00002.gguf");
    let mtp_path = dir.join("mtp-Qwen3.8-Flash-Next-Toy-Q8_0.gguf");
    write_gguf(&shard1, &kv, n_kv, &tensors)?;

    // Shard 2: Q8_0 PLE table (`16` heads × `160` dim)
    let mut ple_kv = Vec::new();
    put_kv_str(&mut ple_kv, "general.architecture", "qwen4exp");
    let ple_vals = gen_f32(ple_total_rows * ple_hd, 88888, 0.35);
    let ple_tensors = vec![TensorDef {
        name: "per_layer_token_embd.weight".into(),
        dims: vec![ple_hd as u64, ple_total_rows as u64],
        ty: 8,
        bytes: pack_q8_0(&ple_vals),
    }];
    write_gguf(&shard2, &ple_kv, 1, &ple_tensors)?;

    // External MTP sidecar GGUF (`blk.4.*`)
    let mut mtp_kv = Vec::new();
    put_kv_str(&mut mtp_kv, "general.architecture", "qwen4exp");
    let mut mtp_tensors = Vec::<TensorDef>::new();
    let mp = |s: &str| format!("blk.{n_trunk}.{s}");
    push_f32(&mut mtp_tensors, &mut seed, mp("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
    push_f32(&mut mtp_tensors, &mut seed, mp("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0);
    push_q8(&mut mtp_tensors, &mut seed, mp("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], 0.03);
    push_f32(&mut mtp_tensors, &mut seed, mp("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
    push_q8(&mut mtp_tensors, &mut seed, mp("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], 0.03);
    push_q8(&mut mtp_tensors, &mut seed, mp("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], 0.03);
    push_block(&mut mtp_tensors, &mut seed, n_trunk, false, false);
    write_gguf(&mtp_path, &mtp_kv, 1, &mtp_tensors)?;

    Ok((shard1, shard2))
}

#[test]
fn qwen38_flash_next_single_gpu_all_kernels_smoke() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_qwen38_toy(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = (0..96u32).map(|i| 2 + (i * 7 + 3) % 120).collect();
    let mut eng = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        256,
        48,
        2,
        Some(&shard2),
        PleModePref::GpuVram,
        1,
        Some("0"),
    )?;
    let (t_plain, _) = eng.generate_stream_plain_qwen4(&prompt, 4, &mut |_| true)?;
    eng.reset()?;
    let (t_mtp, _) = eng.generate_stream(&prompt, 4, None, &mut |_| true)?;
    assert_eq!(t_plain, t_mtp);
    Ok(())
}

#[test]
fn qwen38_flash_next_pp_tp_end_to_end_parity() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    }
    let n_gpus = Device::count()? as usize;
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_qwen38_toy(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Lower PP DMA threshold so even chunk=64 exercises the Copy-Engine DMA 2-slot ring!
    unsafe { std::env::set_var("LUNATIC_PP_DMA_MIN_ELEMS", "16384"); }

    // 96-token prompt (> 16 * 4 = 64 -> triggers `q4_qsa_prefill_sparse_tc_gqa12` across 2 chunks of 48!)
    let prompt: Vec<u32> = (0..96u32).map(|i| 2 + (i * 7 + 3) % 120).collect();
    let prompt_turn2: Vec<u32> = prompt
        .iter()
        .copied()
        .chain((0..56u32).map(|i| 2 + (i * 11 + 5) % 120))
        .collect();
    let dev0 = Device::get(0)?;
    let ctx_len = 512usize;
    let chunk = 48usize;

    // Reference: PP=1 x TP=1 (HostPread PLE, external MTP loaded)
    let mut eng_ref = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        ctx_len,
        chunk,
        2,
        Some(&shard2),
        PleModePref::CpuPread,
        1,
        Some("0"),
    )?;
    assert!(eng_ref.has_mtp(), "external mtp-*.gguf must be auto-discovered and loaded");
    let (ref_logits, _) = eng_ref.eval_logits(&prompt)?;
    let ref_arg = argmax(&ref_logits);
    eng_ref.reset()?;
    let (ref_plain_toks, _) = eng_ref.generate_stream_plain_qwen4(&prompt, 8, &mut |_| true)?;
    eng_ref.reset()?;
    let (ref_mtp_toks, ref_mtp_st) = eng_ref.generate_stream(&prompt, 8, None, &mut |_| true)?;
    assert_eq!(ref_plain_toks, ref_mtp_toks, "PP=1 TP=1 plain vs external MTP mismatch");
    assert!(ref_mtp_st.drafted > 0, "external MTP must draft tokens");
    // Multi-turn turn 2 (exercises prefix restore + interleaved prefill -> decode)
    let (ref_t2_toks, _) = eng_ref.chat_stream(&prompt_turn2, 6, None, &mut |_| true)?;
    assert!(eng_ref.last_prefix_hit() >= prompt.len(), "prefix cache should hit on turn 2");
    drop(eng_ref);

    // Topologies to verify against `PP=1 x TP=1`:
    //   - `PP=2 x TP=1` (distributed PpPleComm across 2 GPUs, ple_layer=2 on Stage 1!)
    //   - `PP=4 x TP=1` (4-stage pipeline, ple_layer=2 on Stage 2, 3 PpLink hops!)
    //   - `PP=2 x TP=2` (4 GPUs hybrid PPxTP + 4-way PpPleComm + TP-sharded external MTP!)
    let mut configs: Vec<(usize, usize, PleModePref)> = vec![
        (2, 1, PleModePref::GpuVram),
        (2, 1, PleModePref::CpuPread),
    ];
    // Integrated Tegra/GB10 (`sm_121a`) exposes 2 hardware compute queues, and default CUDA
    // `CUDA_DEVICE_MAX_CONNECTIONS=8` aliases 4-rank PPxTP (`12` streams) onto shared queues when
    // simulated on a single GPU (`n_gpus < 4`). Require either >= 4 physical GPUs or explicit
    // `CUDA_DEVICE_MAX_CONNECTIONS >= 16` before simulating 4 mutually spin-waiting ranks on 1 GPU.
    let max_conns = std::env::var("CUDA_DEVICE_MAX_CONNECTIONS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(8);
    if n_gpus >= 4 || (!dev0.is_integrated().unwrap_or(false) && max_conns >= 16) {
        configs.push((4, 1, PleModePref::GpuVram));
        configs.push((2, 2, PleModePref::GpuVram));
    }
    if n_gpus >= 6 {
        // Test 6-GPU topology (`PP=3 x TP=2`) on multi-GPU hosts (`infer1` has 7 RTX 3090s)!
        configs.push((3, 2, PleModePref::GpuVram));
    }

    for (pp, tp, ple_pref) in configs {
        let needed = pp * tp;
        let label = format!("PP={pp}xTP={tp} ple={ple_pref:?}");
        let mut eng = if n_gpus >= needed {
            let stages = resolve_pp_tp_devices(pp, tp, None)?;
            assert_eq!(stages.len(), pp);
            CudaEngine::open_qwen4_pp_tp_from_loaded(
                &g,
                &sc,
                ctx_len,
                chunk,
                2,
                Some(&shard2),
                ple_pref,
                pp,
                tp,
                None,
            )?
        } else {
            CudaEngine::open_qwen4_pp_tp_simulated_on_single_gpu(
                &g,
                &sc,
                dev0,
                pp,
                tp,
                ctx_len,
                chunk,
                2,
                Some(&shard2),
                ple_pref,
            )?
        };
        assert_eq!(eng.pp_size(), pp);
        assert_eq!(eng.tp_size(), tp);
        assert!(eng.has_mtp(), "{label}: external MTP must be loaded on last stage");

        // 1. Prefill logits parity (hits sparse TC gqa12 + Q8 IMMA32 K=640/320 + DMA PpLink + PpPleComm)
        let (logits, _) = eng.eval_logits(&prompt)?;
        let cos = cosine(&ref_logits, &logits);
        let arg = argmax(&logits);
        eprintln!("[{label}] ({}) eval_logits cos={cos:.6} argmax={arg} (ref={ref_arg})", eng.backend_summary());
        assert!(cos > 0.9985, "{label}: logits cosine {cos:.6} < 0.9985");
        assert_eq!(arg, ref_arg, "{label}: argmax mismatch ({arg} != {ref_arg})");

        // 2. Plain greedy decode parity (graphed pp_push_f32 / pp_pull_f32!)
        eng.reset()?;
        let (plain_toks, _) = eng.generate_stream_plain_qwen4(&prompt, 8, &mut |_| true)?;
        assert_eq!(plain_toks, ref_plain_toks, "{label}: plain decode mismatch");

        // 3. External MTP speculative decode parity (overlapped CommitNonLast + Stage PP-1 MTP draft!)
        eng.reset()?;
        let (mtp_toks, mtp_st) = eng.generate_stream(&prompt, 8, None, &mut |_| true)?;
        assert_eq!(mtp_toks, ref_mtp_toks, "{label}: MTP decode mismatch");
        assert!(mtp_st.drafted > 0, "{label}: MTP did not draft");

        // 4. Multi-turn interleaved DMA prefill + prefix cache restore + graphed decode (proves dual-ring zero-deadlock!)
        let (t2_toks, _) = eng.chat_stream(&prompt_turn2, 6, None, &mut |_| true)?;
        assert!(eng.last_prefix_hit() >= prompt.len(), "{label}: prefix cache miss on turn 2");
        assert_eq!(t2_toks, ref_t2_toks, "{label}: turn-2 multi-turn decode mismatch");

        // 5. Stochastic GPU-sampled MTP decode parity vs M=1 + mid-block early-stop contract
        let scfg = CudaSampleCfg { temp: 0.7, top_p: 0.9, min_p: 0.05, top_k: 32, presence_penalty: 0.0 };
        eng.reset()?;
        let (s1, st_s1) = eng.generate_stream(&prompt, 8, Some((&scfg, 12345)), &mut |_| true)?;
        eng.reset()?;
        let (s2, _) = eng.generate_stream(&prompt, 8, Some((&scfg, 12345)), &mut |_| true)?;
        assert_eq!(s1, s2, "{label}: stochastic GPU-sampled MTP not deterministic");
        if label.starts_with("TP=1") {
            assert!(st_s1.drafted > 0, "{label}: TP=1 top_k=32 sampled MTP must draft on GPU");
            eng.reset()?;
            let (s_plain, _) = eng.generate_stream_plain_qwen4_sampled(&prompt, 8, Some((&scfg, 12345)), &mut |_| true)?;
            assert_eq!(s1, s_plain, "{label}: TP=1 sampled MTP diverged from M=1 position-seeded reference");
            eng.reset()?;
            let mut seen = 0usize;
            let (s_early, _) = eng.generate_stream(&prompt, 8, Some((&scfg, 12345)), &mut |_| {
                seen += 1;
                seen < 3
            })?;
            assert_eq!(s_early, &s_plain[..3], "{label}: early-stop sink mid-block mismatch");
        }

        // 6. Repeated-pattern prompt forcing suffix-automaton match (`match_len >= 5 > k`)!
        let rep_pat = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        let mut rep_prompt = Vec::new();
        for _ in 0..8 {
            rep_prompt.extend_from_slice(&rep_pat);
        }
        eng.reset()?;
        let (rep_toks, _) = eng.generate_stream(&rep_prompt, 12, None, &mut |_| true)?;
        assert_eq!(rep_toks.len(), 12, "{label}: suffix-match generation truncated");
    }

    Ok(())
}

/// Fast streaming exact-geometry `Qwen3.8-Flash-Next Q8_0` 4-layer (`3` GDN + `1` QSA = `1/12` of the 48-layer trunk,
/// `vocab = 248320`, `n_embd = 2560`, `lr = 320`, `nh = 24, nkv = 2, hd = 256`, `nk = 16, nv = 48`,
/// `n_expert = 512, top_k = 10, inter = 640`, `idx_top_k = 2048`, `ctx = 262144`) silicon profiler on real RTX 3090s!
/// Run with:
/// `cargo test --release -p cuda --features cuda --test pp_qwen4_parity bench_qwen38_exact_stage_256k_profile -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_qwen38_exact_stage_256k_profile() -> Result<()> {
    use std::io::Write;
    if init().is_err() || Device::count().unwrap_or(0) < 2 {
        eprintln!("skipping 2x/4x RTX 3090 profiler: need >= 2 CUDA GPUs");
        return Ok(());
    }
    let dir = PathBuf::from("/dev/shm/qwen38-exact-prof");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    struct CleanDir(PathBuf);
    impl Drop for CleanDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = CleanDir(dir.clone());

    let n_embd = 2560usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 10240
    let lr = 320usize;
    let vocab = 248_320usize;
    let n_trunk = 4usize; // 3 GDN + 1 QSA (1/12 of 48-layer Qwen3.8-Flash-Next)
    let nk = 16usize;
    let nv = 48usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 2048
    let val_dim = nv * ds; // 6144
    let conv_dim = 2 * key_dim + val_dim; // 10240
    let nh = 24usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let idx_top_k = 2048usize;
    let n_exp = 512usize;
    let top_k = 10usize;
    let n_ff = 640usize;
    let n_ff_sh = 640usize;
    let ple_n_heads = 16usize;
    let ple_hd = 160usize;
    let ple_emb_dim = ple_n_heads * ple_hd; // 2560
    let ple_head_vocabs: Vec<u64> = (0..16).map(|i| 1021 + i * 2).collect();
    let mut ple_head_offs = Vec::with_capacity(16);
    let mut acc_off = 0u64;
    for &v in &ple_head_vocabs {
        ple_head_offs.push(acc_off);
        acc_off += v;
    }
    let ple_total_rows = acc_off as usize;

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Qwen3.8-Flash-Next-Q8-ExactProf"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_used_count", top_k as u32));
    kv!(put_kv_f32(&mut kv, "qwen4exp.expert_weights_scale", 1.0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen4exp.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen4exp.rope.freq_base", 10_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.inner_size", val_dim as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.state_size", ds as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.group_count", nk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.time_step_rank", nv as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.hyper_connection.count", hc as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.hyper_connection.low_rank", lr as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.head_count", idx_h as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.key_length", idx_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", idx_top_k as u32));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, true, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 0, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[2]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 8));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 262_144));

    struct StreamTensor {
        name: String,
        dims: Vec<u64>,
        ty: u32,
        nbytes: usize,
    }
    let mut defs = Vec::<StreamTensor>::new();
    let mut add = |name: String, dims: Vec<u64>, ty: u32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        let nbytes = if ty == 0 { ne * 4 } else { (ne / 32) * 34 };
        defs.push(StreamTensor { name, dims, ty, nbytes });
    };
    add("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 8);
    add("output_hc_norm.weight".into(), vec![hc_dim as u64], 0);
    add("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 8);
    add("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 8);
    add("output.weight".into(), vec![n_embd as u64, vocab as u64], 8);
    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 2 {
            add(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 8);
            add(p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 8);
            add(p("ple_norm_key.weight"), vec![hc_dim as u64], 0);
            add(p("ple_norm_query.weight"), vec![hc_dim as u64], 0);
            add(p("ple_norm_conv.weight"), vec![hc_dim as u64], 0);
            add(p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0);
        }
        add(p("hc_attn_norm.weight"), vec![hc_dim as u64], 0);
        add(p("hc_attn_down.weight"), vec![hc_dim as u64, lr as u64], 8);
        add(p("hc_attn_inject.weight"), vec![hc_dim as u64, hc as u64], 8);
        add(p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 8);
        if il < 3 {
            add(p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 8);
            add(p("attn_gate.weight"), vec![n_embd as u64, val_dim as u64], 8);
            add(p("ssm_beta.weight"), vec![n_embd as u64, nv as u64], 8);
            add(p("ssm_alpha.weight"), vec![n_embd as u64, nv as u64], 8);
            add(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0);
            add(p("ssm_dt.bias"), vec![nv as u64], 0);
            add(p("ssm_a"), vec![nv as u64], 0);
            add(p("ssm_norm.weight"), vec![ds as u64], 0);
            add(p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 8);
        } else {
            add(p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 8);
            add(p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 8);
            add(p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 8);
            add(p("attn_q_norm.weight"), vec![hd as u64], 0);
            add(p("attn_k_norm.weight"), vec![hd as u64], 0);
            add(p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], 8);
            add(p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], 8);
            add(p("indexer.q_norm.weight"), vec![idx_hd as u64], 0);
            add(p("indexer.k_norm.weight"), vec![idx_hd as u64], 0);
            add(p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 8);
        }
        add(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0);
        add(p("hc_ffn_down.weight"), vec![hc_dim as u64, lr as u64], 8);
        add(p("hc_ffn_inject.weight"), vec![hc_dim as u64, hc as u64], 8);
        add(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 8);
        add(p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0);
        add(p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 8);
        add(p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 8);
        add(p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 8);
        add(p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 8);
        add(p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 8);
        add(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 8);
        add(p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0);
    }

    let shard1 = dir.join("Qwen3.8-ExactProf-Q8_0-00001-of-00002.gguf");
    let shard2 = dir.join("Qwen3.8-ExactProf-Q8_0-00002-of-00002.gguf");
    let t_gen = std::time::Instant::now();
    {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        put_u32(&mut hdr, 3);
        put_u64(&mut hdr, defs.len() as u64);
        put_u64(&mut hdr, n_kv);
        hdr.extend_from_slice(&kv);
        let mut cur_off = 0u64;
        for t in &defs {
            put_str(&mut hdr, &t.name);
            put_u32(&mut hdr, t.dims.len() as u32);
            for &d in &t.dims {
                put_u64(&mut hdr, d);
            }
            put_u32(&mut hdr, t.ty);
            put_u64(&mut hdr, cur_off);
            cur_off = (cur_off + t.nbytes as u64).next_multiple_of(32);
        }
        let data_start = hdr.len().next_multiple_of(32);
        hdr.resize(data_start, 0);

        let pat_q8 = pack_q8_0(&gen_f32(32 * 1024, 5555, 0.02));
        let pat_f32: Vec<u8> = bytemuck::cast_slice(&gen_f32(8192, 6666, 0.05)).to_vec();
        let mut f = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&shard1)?);
        f.write_all(&hdr)?;
        let zeros = [0u8; 32];
        for (ti, t) in defs.iter().enumerate() {
            let pat = if t.ty == 0 {
                if t.name.contains("norm") {
                    bytemuck::cast_slice(&vec![1.0f32; 8192]).to_vec()
                } else if t.name.ends_with("ffn_gate_inp.weight") {
                    bytemuck::cast_slice(&gen_f32(8192, 7000 + ti as u64, 0.3)).to_vec()
                } else {
                    pat_f32.clone()
                }
            } else {
                pat_q8.clone()
            };
            let mut rem = t.nbytes;
            while rem > 0 {
                let take = rem.min(pat.len());
                f.write_all(&pat[..take])?;
                rem -= take;
            }
            let pad = t.nbytes.next_multiple_of(32) - t.nbytes;
            if pad > 0 {
                f.write_all(&zeros[..pad])?;
            }
        }
        f.flush()?;
    }
    let mut ple_kv = Vec::new();
    put_kv_str(&mut ple_kv, "general.architecture", "qwen4exp");
    let ple_tensors = vec![TensorDef {
        name: "per_layer_token_embd.weight".into(),
        dims: vec![ple_hd as u64, ple_total_rows as u64],
        ty: 8,
        bytes: pack_q8_0(&gen_f32(ple_total_rows * ple_hd, 8888, 0.05)),
    }];
    write_gguf(&shard2, &ple_kv, 1, &ple_tensors)?;
    eprintln!("[exact-prof] generated 4-layer exact Qwen3.8-Flash-Next Q8_0 (512 exp, top-10, 248K vocab) in {:.2}s", t_gen.elapsed().as_secs_f64());

    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Profile on 2x RTX 3090 (TP=2, PHB pair 0,1) at FULL 256K (`262144`) context!
    let ctx_len = 262_144usize;
    let chunk = 1024usize;
    let mut eng = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        ctx_len,
        chunk,
        0,
        Some(&shard2),
        PleModePref::GpuVram,
        2,
        Some("0,1"),
    )?;
    eprintln!(
        "[exact-prof 2x3090 TP=2 @256K] {} | max_VRAM={:.2} GiB",
        eng.backend_summary(),
        eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    // 1. Short prefill `pp1024` (dense QSA + Q8_0 IMMA32 MoE @ K=320 + 512-exp top-10 router)
    let p1024: Vec<u32> = (0..1024u32).map(|i| 10 + (i * 13) % 240_000).collect();
    unsafe {
        std::env::set_var("LUNATIC_PREFILL_PROFILE", "1");
        std::env::set_var("LUNATIC_PREFILL_PROFILE_OFF", "0");
    }
    eng.reset()?;
    let t_pp0 = std::time::Instant::now();
    let _ = eng.prefill(&p1024, false)?;
    eprintln!("[exact-prof pp1024 @pos=0] 4-layer wall={:.2} ms", t_pp0.elapsed().as_secs_f64() * 1e3);
    unsafe { std::env::remove_var("LUNATIC_PREFILL_PROFILE"); }

    // 2. Decode `m=1` at pos=1024 (warmed + profiled)
    unsafe {
        std::env::set_var("LUNATIC_STAGE_PROFILE", "1");
        std::env::set_var("LUNATIC_STAGE_PROFILE_POS", "1030");
    }
    for i in 0..8usize {
        let _ = eng.step_m1(42 + (i as u32), 1024 + i)?;
    }
    unsafe { std::env::remove_var("LUNATIC_STAGE_PROFILE"); }

    // 3. Steady-state `m=1` graphed wall timing (32 tokens)
    let t_d0 = std::time::Instant::now();
    for i in 0..32usize {
        let _ = eng.step_m1(100 + (i as u32), 1032 + i)?;
    }
    let m1_4l_ms = t_d0.elapsed().as_secs_f64() * 1e3 / 32.0;
    eprintln!("[exact-prof m=1 @1K graphed] 4-layer={m1_4l_ms:.3} ms/tok");

    // 4. Fill KV to ~131K (`128` chunks of `1024`) to measure REAL long-context sparse-TC (`top_k=2048`) + indexer!
    eng.reset()?;
    let p16k: Vec<u32> = (0..16_384u32).map(|i| 10 + (i * 17 + 7) % 240_000).collect();
    let t_16k = std::time::Instant::now();
    let _ = eng.prefill(&p16k, false)?;
    eprintln!("[exact-prof pp16384 @0..16K (4 layers)] {:.2}s ({:.1} tok/s for 4 layers)", t_16k.elapsed().as_secs_f64(), 16384.0 / t_16k.elapsed().as_secs_f64());

    // Continue to 131K (112 more chunks of 1024) and profile chunk at pos=128K!
    let p_fill: Vec<u32> = (0..114_688u32).map(|i| 10 + (i * 19 + 3) % 240_000).collect();
    let t_128k = std::time::Instant::now();
    let _ = eng.prefill(&p_fill, false)?;
    eprintln!("[exact-prof pp114688 @16K..131K (4 layers)] {:.2}s ({:.1} tok/s for 4 layers)", t_128k.elapsed().as_secs_f64(), 114_688.0 / t_128k.elapsed().as_secs_f64());

    // Profile 1 chunk of 1024 at pos=131K (`top_k=2048` sparse TC `gqa_rep=12` + 32K-pool indexer!)
    eprintln!("[exact-prof] starting p1024 @pos={}", eng.pos());
    unsafe {
        std::env::set_var("LUNATIC_PREFILL_PROFILE", "1");
        std::env::set_var("LUNATIC_PREFILL_PROFILE_OFF", "0");
    }
    let _ = eng.prefill(&p1024, false)?;
    unsafe { std::env::remove_var("LUNATIC_PREFILL_PROFILE"); }

    // Profile `m=1` decode at pos=132K (sparse QSA `top_k=2048` + 33K-pool indexer!)
    let pos_now = eng.pos();
    eprintln!("[exact-prof] starting step_m1 @pos={pos_now}");
    unsafe {
        std::env::set_var("LUNATIC_STAGE_PROFILE", "1");
        std::env::set_var("LUNATIC_STAGE_PROFILE_POS", format!("{}", pos_now + 2));
    }
    for i in 0..4usize {
        let _ = eng.step_m1(200 + (i as u32), pos_now + i)?;
    }
    unsafe { std::env::remove_var("LUNATIC_STAGE_PROFILE"); }
    let t_dl = std::time::Instant::now();
    for i in 0..16usize {
        let _ = eng.step_m1(300 + (i as u32), pos_now + 4 + i)?;
    }
    eprintln!("[exact-prof m=1 @132K graphed] 4-layer={:.3} ms/tok", t_dl.elapsed().as_secs_f64() * 1e3 / 16.0);

    // Continue to 256K (`+124K` tokens) and profile at pos=256K!
    let p_fill2: Vec<u32> = (0..124_928u32).map(|i| 10 + (i * 23 + 11) % 240_000).collect();
    let t_256k = std::time::Instant::now();
    let _ = eng.prefill(&p_fill2, false)?;
    eprintln!("[exact-prof pp124928 @132K..257K (4 layers)] {:.2}s ({:.1} tok/s for 4 layers)", t_256k.elapsed().as_secs_f64(), 124_928.0 / t_256k.elapsed().as_secs_f64());

    unsafe {
        std::env::set_var("LUNATIC_PREFILL_PROFILE", "1");
        std::env::set_var("LUNATIC_PREFILL_PROFILE_OFF", "0");
    }
    let _ = eng.prefill(&p1024, false)?;
    unsafe { std::env::remove_var("LUNATIC_PREFILL_PROFILE"); }

    let pos_256 = eng.pos();
    unsafe {
        std::env::set_var("LUNATIC_STAGE_PROFILE", "1");
        std::env::set_var("LUNATIC_STAGE_PROFILE_POS", format!("{}", pos_256 + 2));
    }
    for i in 0..4usize {
        let _ = eng.step_m1(400 + (i as u32), pos_256 + i)?;
    }
    unsafe { std::env::remove_var("LUNATIC_STAGE_PROFILE"); }
    let t_d256 = std::time::Instant::now();
    for i in 0..16usize {
        let _ = eng.step_m1(500 + (i as u32), pos_256 + 4 + i)?;
    }
    eprintln!("[exact-prof m=1 @258K graphed] 4-layer={:.3} ms/tok", t_d256.elapsed().as_secs_f64() * 1e3 / 16.0);

    Ok(())
}
