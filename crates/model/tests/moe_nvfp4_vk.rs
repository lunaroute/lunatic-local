#![cfg(feature = "vulkan")]

//! Synthetic GPU-vs-CPU parity tests for NVFP4 GGUFs (including per-expert and scalar
//! companion `.scale` tensors and mixed `F8_E4M3` + `.scale` projections) on Vulkan & macOS Metal:
//! - `qwen35` dense (`Qwen35Gpu` vs `Qwen35Cpu`: prefill, M=1 decode, M=2 multislot decode).
//! - `qwen35moe` (`Qwen35Gpu` vs `Qwen35Cpu`: prefill, M=1 decode, M=2/M=4 multislot decode,
//!   scale-sensitivity, and wrong-length `.scale` fail-closed check).
//! - `qwen4exp` (`Qwen4Gpu`: prefill vs M=1 decode, M=2/M=4 multislot decode vs M=1 decode,
//!   and per-expert `.scale` sensitivity).

const SC_ALIGN: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };

use std::ffi::OsString;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use anyhow::Result;
use gguf::Gguf;
use model::qwen35::{qwen35_cpu_step, Qwen35Config, Qwen35CpuState};
use model::qwen35_gpu::Qwen35Gpu;
use model::qwen4::Qwen4Config;
use model::qwen4_gpu::Qwen4Gpu;
use sidecar::Sidecar;
use vk::Gpu;

// Engine construction reads both settings even in cases that never change them.
// Keep the lock through teardown and restore the caller's settings before unlocking.
struct SlotEnv {
    _guard: MutexGuard<'static, ()>,
    slots: Option<OsString>,
    no_prefix: Option<OsString>,
}

impl SlotEnv {
    fn acquire() -> Self {
        static LOCK: Mutex<()> = Mutex::new(());
        let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = Self {
            _guard: guard,
            slots: std::env::var_os("LUNATIC_SLOTS"),
            no_prefix: std::env::var_os("LUNATIC_NO_BATCH_PREFIX"),
        };
        unsafe {
            std::env::remove_var("LUNATIC_SLOTS");
            std::env::remove_var("LUNATIC_NO_BATCH_PREFIX");
        }
        saved
    }
}

impl Drop for SlotEnv {
    fn drop(&mut self) {
        for (key, value) in [("LUNATIC_SLOTS", &self.slots), ("LUNATIC_NO_BATCH_PREFIX", &self.no_prefix)] {
            unsafe {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    bytes: Vec<u8>,
}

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

fn write_gguf(path: &Path, kv: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    put_u32(&mut out, 3);
    put_u64(&mut out, tensors.len() as u64);
    put_u64(&mut out, n_kv);
    out.extend_from_slice(kv);

    let mut off = 0u64;
    for t in tensors {
        put_str(&mut out, &t.name);
        put_u32(&mut out, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut out, d);
        }
        put_u32(&mut out, t.ty);
        put_u64(&mut out, off);
        off = (off + t.bytes.len() as u64 + 31) & !31;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_start = out.len();
    let mut cur = 0usize;
    for t in tensors {
        while cur % 32 != 0 {
            out.push(0);
            cur += 1;
        }
        out.extend_from_slice(&t.bytes);
        cur += t.bytes.len();
    }
    assert_eq!(out.len() - data_start, cur);
    std::fs::write(path, &out)?;
    Ok(())
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let x = ((*s >> 40) as f32) / (1u32 << 24) as f32;
    x * 2.0 - 1.0
}

fn f32_bytes(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<u8> {
    let mut s = seed;
    let vals: Vec<f32> = (0..n).map(|_| lcg(&mut s) * scale + bias).collect();
    bytemuck::cast_slice(&vals).to_vec()
}

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for ch in vals.chunks_exact(32) {
        let amax = ch.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &v in ch {
            out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

fn q8_bytes(n: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed;
    let vals: Vec<f32> = (0..n).map(|_| lcg(&mut s) * scale).collect();
    pack_q8_0(&vals)
}

fn nvfp4_bytes(n: usize, seed: u64) -> Vec<u8> {
    assert_eq!(n % 64, 0);
    let nb = n / 64;
    let mut s = seed;
    let mut out = Vec::with_capacity(nb * 36);
    for _ in 0..nb {
        // 4 UE4M3 block scales (0x20..0x3f ≈ 0.25..1.875, finite & non-zero)
        for _ in 0..4 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push(0x28u8 + ((s >> 56) as u8 & 0x0f));
        }
        for _ in 0..32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 48) as u8);
        }
    }
    out
}

fn f8e4m3_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let sign = ((s >> 63) as u8) << 7;
        let mag = 0x20u8 + (((s >> 56) as u8) % 0x38);
        out.push(sign | mag);
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-30)) as f32
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn build_qwen35moe_nvfp4_toy(
    path: &Path,
    down_exp_scale_mul: f32,
    corrupt_scale_len: bool,
    fused_gu: bool,
) -> Result<()> {
    let n_embd = 256usize;
    let vocab = 256usize;
    let hd = 256usize;
    let nh = 2usize;
    let nkv = 2usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 2usize;
    let d_inner = dt_rank * d_state; // 256
    let key_dim = n_group * d_state; // 256
    let conv_dim = 2 * key_dim + d_inner; // 768
    let n_ff = 256usize;
    let experts = 16usize;
    let n_trunk = 2usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35MoE-NVFP4-Vk"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", 8));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_shared_feed_forward_length", n_ff as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.expert_weights_scale", 0.5));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35moe.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35moe.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.inner_size", d_inner as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.state_size", d_state as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.group_count", n_group as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.time_step_rank", dt_rank as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.full_attention_interval", 2));
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 1000u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 8, bytes: q8_bytes(ne, *sd, scale) });
    };
    let push_nvfp4 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scales: Vec<f32>| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: nvfp4_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef {
            name: sname,
            dims: vec![scales.len() as u64],
            ty: 0,
            bytes: bytemuck::cast_slice(&scales).to_vec(),
        });
    };
    let push_f8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 43, bytes: f8e4m3_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![1], ty: 0, bytes: scale.to_le_bytes().to_vec() });
    };

    push_nvfp4(
        &mut tensors,
        &mut seed,
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        vec![0.045],
    );
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_nvfp4(
        &mut tensors,
        &mut seed,
        "output.weight".into(),
        vec![n_embd as u64, vocab as u64],
        vec![0.032],
    );

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 2 != 0 {
            // Layer 0 GDN: exercise F8_E4M3 + `.scale` (folded in sidecar, must NOT be double-scaled) + NVFP4
            push_f8(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 0.015);
            push_nvfp4(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], vec![0.021]);
            push_f32(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], 0.12, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], 0.12, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.2, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.4);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_f8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], 0.018);
        } else {
            // Layer 1 FullAttn: NVFP4 projections with distinct non-unit `.scale`
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("attn_q.weight"),
                vec![n_embd as u64, (nh * 2 * hd) as u64],
                vec![0.014],
            );
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("attn_k.weight"),
                vec![n_embd as u64, (nkv * hd) as u64],
                vec![0.017],
            );
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("attn_v.weight"),
                vec![n_embd as u64, (nkv * hd) as u64],
                vec![0.019],
            );
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("attn_output.weight"),
                vec![(nh * hd) as u64, n_embd as u64],
                vec![0.023],
            );
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, experts as u64], 0.15);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.12, 0.0);

        let gate_s: Vec<f32> = (0..experts).map(|e| 0.02 + 0.015 * ((e % 5) as f32 + 1.0)).collect();
        let up_s: Vec<f32> = (0..experts).map(|e| 0.03 + 0.012 * (((e + 2) % 7) as f32 + 1.0)).collect();
        let mut down_s: Vec<f32> = (0..experts)
            .map(|e| (0.04 + 0.02 * (((e + 1) % 4) as f32 + 1.0)) * down_exp_scale_mul)
            .collect();
        if corrupt_scale_len && il == 0 {
            down_s.truncate(3);
        }
        if fused_gu {
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("ffn_gate_up_exps.weight"),
                vec![n_embd as u64, (2 * n_ff) as u64, experts as u64],
                gate_s,
            );
        } else {
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("ffn_gate_exps.weight"),
                vec![n_embd as u64, n_ff as u64, experts as u64],
                gate_s,
            );
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("ffn_up_exps.weight"),
                vec![n_embd as u64, n_ff as u64, experts as u64],
                up_s,
            );
        }
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_down_exps.weight"),
            vec![n_ff as u64, n_embd as u64, experts as u64],
            down_s,
        );
        // Distinct gate/up shared-expert `.scale` values exercise the non-merge guard.
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_gate_shexp.weight"),
            vec![n_embd as u64, n_ff as u64],
            vec![0.025],
        );
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_up_shexp.weight"),
            vec![n_embd as u64, n_ff as u64],
            vec![0.065],
        );
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_down_shexp.weight"),
            vec![n_ff as u64, n_embd as u64],
            vec![0.041],
        );
    }

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn build_qwen4exp_nvfp4_toy(path: &Path, down_exp_scale_mul: f32) -> Result<()> {
    let n_embd = 256usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 1024
    let lr = 32usize;
    let vocab = 256usize;
    let n_trunk = 2usize;
    let nk = 2usize;
    let nv = 4usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 256
    let val_dim = nv * ds; // 512
    let conv_dim = 2 * key_dim + val_dim; // 1024
    let qkvz_dim = conv_dim + val_dim; // 1536
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let n_exp = 16usize;
    let top_k = 8usize;
    let n_ff = 256usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-NVFP4-Vk"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 16));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 4]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 2000u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 8, bytes: q8_bytes(ne, *sd, scale) });
    };
    let push_nvfp4 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scales: Vec<f32>| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: nvfp4_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef {
            name: sname,
            dims: vec![scales.len() as u64],
            ty: 0,
            bytes: bytemuck::cast_slice(&scales).to_vec(),
        });
    };

    push_nvfp4(
        &mut tensors,
        &mut seed,
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        vec![0.04],
    );
    push_f32(&mut tensors, &mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.08);
    push_q8(&mut tensors, &mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.08);
    push_nvfp4(
        &mut tensors,
        &mut seed,
        "output.weight".into(),
        vec![n_embd as u64, vocab as u64],
        vec![0.035],
    );

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);

        if il == 0 {
            push_nvfp4(
                &mut tensors,
                &mut seed,
                p("attn_qkv_gate.weight"),
                vec![n_embd as u64, qkvz_dim as u64],
                vec![0.02],
            );
            push_q8(&mut tensors, &mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.15, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![nv as u64], 0.1, -0.4);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], vec![0.022]);
        } else {
            push_nvfp4(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], vec![0.015]);
            push_nvfp4(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], vec![0.017]);
            push_nvfp4(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], vec![0.019]);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], vec![0.021]);
            push_nvfp4(&mut tensors, &mut seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], vec![0.023]);
            push_f32(&mut tensors, &mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], vec![0.018]);
        }

        push_f32(&mut tensors, &mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);

        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0);
        let gate_s: Vec<f32> = (0..n_exp).map(|e| 0.02 + 0.015 * ((e % 5) as f32 + 1.0)).collect();
        let up_s: Vec<f32> = (0..n_exp).map(|e| 0.03 + 0.012 * (((e + 2) % 7) as f32 + 1.0)).collect();
        let down_s: Vec<f32> = (0..n_exp)
            .map(|e| (0.05 + 0.025 * (((e + 1) % 4) as f32 + 1.0)) * down_exp_scale_mul)
            .collect();
        push_nvfp4(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], gate_s);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], up_s);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], down_s);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff as u64], vec![0.025]);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff as u64], vec![0.065]);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff as u64, n_embd as u64], vec![0.041]);
    }

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

#[test]
fn qwen35moe_nvfp4_scales_match_cpu_prefill_decode_and_multislot() -> Result<()> {
    let _env = SlotEnv::acquire();
    let Ok(gpu) = Gpu::new() else {
        eprintln!("no Vulkan GPU available; skipping qwen35moe NVFP4 parity test");
        return Ok(());
    };
    if gpu.coopmat.f16_m == 0 {
        eprintln!("GPU lacks cooperative-matrix support; skipping");
        return Ok(());
    }

    let tmp = std::env::temp_dir().join(format!("lunatic-q35moe-nvfp4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let gguf_path = tmp.join("toy-q35moe-nvfp4.gguf");
    let qsc_path = tmp.join("toy-q35moe-nvfp4.qsc");
    build_qwen35moe_nvfp4_toy(&gguf_path, 1.0, false, false)?;

    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, SC_ALIGN)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen35Config::from_gguf(&g)?;

    // 1. CPU oracle reference on two prompts.
    let prompt_a: Vec<u32> = vec![1, 7, 19, 42, 88, 123, 200, 15, 63, 91];
    let prompt_b: Vec<u32> = vec![5, 31, 77, 111, 205, 18];

    let mut cpu = Qwen35CpuState::new(&cfg);
    let mut cpu_a = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        cpu_a = qwen35_cpu_step(&g, &cfg, &mut cpu, tok, pos as u32)?;
    }
    let next_a = argmax(&cpu_a) as u32;
    let cpu_a_step = qwen35_cpu_step(&g, &cfg, &mut cpu, next_a, prompt_a.len() as u32)?;
    let next_a2 = argmax(&cpu_a_step) as u32;

    let mut cpu2 = Qwen35CpuState::new(&cfg);
    let mut cpu_b = Vec::new();
    for (pos, &tok) in prompt_b.iter().enumerate() {
        cpu_b = qwen35_cpu_step(&g, &cfg, &mut cpu2, tok, pos as u32)?;
    }
    let next_b = argmax(&cpu_b) as u32;
    let cpu_b_step = qwen35_cpu_step(&g, &cfg, &mut cpu2, next_b, prompt_b.len() as u32)?;
    let next_b2 = argmax(&cpu_b_step) as u32;

    // 2. Vulkan GPU slots=1: sequential M=1 decode AND chunked prefill + M=1 decode.
    unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
    let mut eng = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;

    eng.reset_state(&gpu)?;
    let mut gpu_m1 = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        let (_, l, _) = eng.step_logits(&gpu, tok, pos as u32)?;
        gpu_m1 = l;
    }
    let cos_m1 = cosine(&cpu_a, &gpu_m1);
    assert!(cos_m1 > 0.995, "qwen35moe NVFP4 M=1 decode cosine too low: {cos_m1}");
    assert_eq!(argmax(&cpu_a), argmax(&gpu_m1), "qwen35moe NVFP4 M=1 top-1 mismatch");

    eng.reset_state(&gpu)?;
    let (gpu_pf, _) = eng.eval_logits(&gpu, &prompt_a)?;
    let cos_pf = cosine(&cpu_a, &gpu_pf);
    assert!(cos_pf > 0.995, "qwen35moe NVFP4 prefill cosine too low: {cos_pf}");
    assert_eq!(argmax(&cpu_a), argmax(&gpu_pf), "qwen35moe NVFP4 prefill top-1 mismatch");

    let (_, gpu_pf_step, _) = eng.step_logits(&gpu, next_a, prompt_a.len() as u32)?;
    let cos_pf_step = cosine(&cpu_a_step, &gpu_pf_step);
    assert!(cos_pf_step > 0.995, "qwen35moe NVFP4 post-prefill decode cosine too low: {cos_pf_step}");
    assert_eq!(argmax(&cpu_a_step), argmax(&gpu_pf_step), "qwen35moe NVFP4 post-prefill top-1 mismatch");

    // 3. Vulkan GPU slots=4: exercises M=2 AND M=4 batched decode (`EXTRA_ROWS=1/3` dense NVFP4 +
    //    `gemv_nvfp4_id` M>1 deduplicated expert path).
    unsafe { std::env::set_var("LUNATIC_SLOTS", "4") };
    let mut eng2 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    let pf_slots = eng2.prefill_ragged_slots(&gpu, &[(0, &prompt_a), (1, &prompt_b)])?;
    assert_eq!(pf_slots, vec![next_a, next_b], "qwen35moe NVFP4 multislot prefill mismatch");
    let step_slots = eng2.step_decode_slots(&gpu, &[0, 1], &[next_a, next_b], &[prompt_a.len(), prompt_b.len()])?;
    assert_eq!(step_slots, vec![next_a2, next_b2], "qwen35moe NVFP4 M=2 decode mismatch");

    let pf_slots4 = eng2.prefill_ragged_slots(
        &gpu,
        &[(0, &prompt_a), (1, &prompt_b), (2, &prompt_a), (3, &prompt_b)],
    )?;
    assert_eq!(pf_slots4, vec![next_a, next_b, next_a, next_b], "qwen35moe NVFP4 4-slot prefill mismatch");
    let step_slots4 = eng2.step_decode_slots(
        &gpu,
        &[0, 1, 2, 3],
        &[next_a, next_b, next_a, next_b],
        &[prompt_a.len(), prompt_b.len(), prompt_a.len(), prompt_b.len()],
    )?;
    assert_eq!(step_slots4, vec![next_a2, next_b2, next_a2, next_b2], "qwen35moe NVFP4 M=4 decode mismatch");

    // 4. Scale-sensitivity check: scaling `ffn_down_exps.scale` by 50x must strongly move GPU logits
    //    AND still match the CPU oracle built from that scaled checkpoint.
    let gguf_scaled = tmp.join("toy-q35moe-nvfp4-scaled.gguf");
    let qsc_scaled = tmp.join("toy-q35moe-nvfp4-scaled.qsc");
    build_qwen35moe_nvfp4_toy(&gguf_scaled, 50.0, false, false)?;
    let gs = Gguf::open(&gguf_scaled)?;
    sidecar::build(&gs, &qsc_scaled, SC_ALIGN)?;
    let scs = Sidecar::open(&qsc_scaled)?;
    let cfgs = Qwen35Config::from_gguf(&gs)?;
    let mut cpu_s = Qwen35CpuState::new(&cfgs);
    let mut cpu_s_logits = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        cpu_s_logits = qwen35_cpu_step(&gs, &cfgs, &mut cpu_s, tok, pos as u32)?;
    }
    unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
    let mut eng_s = Qwen35Gpu::new(&gs, &cfgs, &scs, &gpu, 128, 1, false)?;
    let (gpu_s_pf, _) = eng_s.eval_logits(&gpu, &prompt_a)?;
    let max_diff_scaled = gpu_pf
        .iter()
        .zip(&gpu_s_pf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_scaled > 0.1, "per-expert .scale did not affect GPU logits: diff={max_diff_scaled}");
    let cos_s = cosine(&cpu_s_logits, &gpu_s_pf);
    assert!(cos_s > 0.995, "scaled qwen35moe NVFP4 prefill cosine too low: {cos_s}");

    // 5. Fail-closed check: mismatched per-expert `.scale` length must return Err.
    let gguf_bad = tmp.join("toy-q35moe-nvfp4-bad.gguf");
    let qsc_bad = tmp.join("toy-q35moe-nvfp4-bad.qsc");
    build_qwen35moe_nvfp4_toy(&gguf_bad, 1.0, true, false)?;
    let gb = Gguf::open(&gguf_bad)?;
    sidecar::build(&gb, &qsc_bad, SC_ALIGN)?;
    let scb = Sidecar::open(&qsc_bad)?;
    let cfgb = Qwen35Config::from_gguf(&gb)?;
    assert!(
        Qwen35Gpu::new(&gb, &cfgb, &scb, &gpu, 128, 1, false).is_err(),
        "wrong-length per-expert .scale must be rejected"
    );

    // 6. Fused `ffn_gate_up_exps.weight` NVFP4 (exercises PF_OP_SWIGLU_F16 BF16 mid-output + FMT=3 MODE=2).
    let gguf_fgu = tmp.join("toy-q35moe-nvfp4-fgu.gguf");
    let qsc_fgu = tmp.join("toy-q35moe-nvfp4-fgu.qsc");
    build_qwen35moe_nvfp4_toy(&gguf_fgu, 1.0, false, true)?;
    let gf = Gguf::open(&gguf_fgu)?;
    sidecar::build(&gf, &qsc_fgu, SC_ALIGN)?;
    let scf = Sidecar::open(&qsc_fgu)?;
    let cfgf = Qwen35Config::from_gguf(&gf)?;
    let mut cpu_f = Qwen35CpuState::new(&cfgf);
    let mut cpu_f_logits = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        cpu_f_logits = qwen35_cpu_step(&gf, &cfgf, &mut cpu_f, tok, pos as u32)?;
    }
    unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
    let mut eng_f = Qwen35Gpu::new(&gf, &cfgf, &scf, &gpu, 128, 1, false)?;
    let (gpu_f_pf, _) = eng_f.eval_logits(&gpu, &prompt_a)?;
    let cos_fgu = cosine(&cpu_f_logits, &gpu_f_pf);
    assert!(cos_fgu > 0.995, "fused gate_up NVFP4 prefill cosine too low: {cos_fgu}");
    assert_eq!(argmax(&cpu_f_logits), argmax(&gpu_f_pf), "fused gate_up NVFP4 prefill top-1 mismatch");

    eprintln!(
        "qwen35moe NVFP4 PASS: cos_m1={cos_m1:.6} cos_pf={cos_pf:.6} cos_pf_step={cos_pf_step:.6} cos_scaled={cos_s:.6} cos_fgu={cos_fgu:.6} max_diff_scaled={max_diff_scaled:.3}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4exp_nvfp4_scales_prefill_decode_and_multislot_match() -> Result<()> {
    let _env = SlotEnv::acquire();
    let Ok(gpu) = Gpu::new() else {
        eprintln!("no Vulkan GPU available; skipping qwen4exp NVFP4 parity test");
        return Ok(());
    };
    if gpu.coopmat.f16_m == 0 {
        eprintln!("GPU lacks cooperative-matrix support; skipping");
        return Ok(());
    }

    let tmp = std::env::temp_dir().join(format!("lunatic-q4-nvfp4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let gguf_path = tmp.join("toy-q4-nvfp4.gguf");
    let qsc_path = tmp.join("toy-q4-nvfp4.qsc");
    build_qwen4exp_nvfp4_toy(&gguf_path, 1.0)?;

    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, SC_ALIGN)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let prompt_a: Vec<u32> = vec![2, 9, 21, 55, 102, 177, 13, 44];
    let prompt_b: Vec<u32> = vec![4, 17, 83, 140, 222];

    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 128, 1, None, false, None, 1)?;

    // Sequential M=1 decode vs chunked prefill.
    eng.reset_state(&gpu)?;
    let mut m1_a = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        let (_, l, _) = eng.step_logits(&gpu, tok, pos as u32)?;
        m1_a = l;
    }
    let next_a = argmax(&m1_a) as u32;
    let (_, m1_a_step, _) = eng.step_logits(&gpu, next_a, prompt_a.len() as u32)?;
    let next_a2 = argmax(&m1_a_step) as u32;

    eng.reset_state(&gpu)?;
    let mut m1_b = Vec::new();
    for (pos, &tok) in prompt_b.iter().enumerate() {
        let (_, l, _) = eng.step_logits(&gpu, tok, pos as u32)?;
        m1_b = l;
    }
    let next_b = argmax(&m1_b) as u32;
    let (_, m1_b_step, _) = eng.step_logits(&gpu, next_b, prompt_b.len() as u32)?;
    let next_b2 = argmax(&m1_b_step) as u32;

    eng.reset_state(&gpu)?;
    let (pf_a, _) = eng.eval_logits(&gpu, &prompt_a)?;
    let cos_pf = cosine(&m1_a, &pf_a);
    assert!(cos_pf > 0.995, "qwen4exp NVFP4 prefill vs M=1 cosine too low: {cos_pf}");
    assert_eq!(argmax(&m1_a), argmax(&pf_a), "qwen4exp NVFP4 prefill vs M=1 top-1 mismatch");

    // M=2 and M=4 multislot decode vs sequential M=1 decode (exercises EXTRA_ROWS=1/3 + M=2/4 MoE NVFP4).
    let mut eng2 = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 128, 4, None, false, None, 4)?;
    let pf_slots = eng2.prefill_ragged_slots(&gpu, &[(0, &prompt_a), (1, &prompt_b)])?;
    assert_eq!(pf_slots, vec![next_a, next_b], "qwen4exp NVFP4 multislot prefill mismatch");
    let step_slots = eng2.step_decode_slots(&gpu, &[0, 1], &[next_a, next_b], &[prompt_a.len(), prompt_b.len()])?;
    assert_eq!(step_slots, vec![next_a2, next_b2], "qwen4exp NVFP4 M=2 decode mismatch");
    let pf_slots4 = eng2.prefill_ragged_slots(
        &gpu,
        &[(0, &prompt_a), (1, &prompt_b), (2, &prompt_a), (3, &prompt_b)],
    )?;
    assert_eq!(pf_slots4, vec![next_a, next_b, next_a, next_b], "qwen4exp NVFP4 4-slot prefill mismatch");
    let step_slots4 = eng2.step_decode_slots(
        &gpu,
        &[0, 1, 2, 3],
        &[next_a, next_b, next_a, next_b],
        &[prompt_a.len(), prompt_b.len(), prompt_a.len(), prompt_b.len()],
    )?;
    assert_eq!(step_slots4, vec![next_a2, next_b2, next_a2, next_b2], "qwen4exp NVFP4 M=4 decode mismatch");

    // Scale sensitivity on `ffn_down_exps.scale`.
    let gguf_scaled = tmp.join("toy-q4-nvfp4-scaled.gguf");
    let qsc_scaled = tmp.join("toy-q4-nvfp4-scaled.qsc");
    build_qwen4exp_nvfp4_toy(&gguf_scaled, 50.0)?;
    let gs = Gguf::open(&gguf_scaled)?;
    sidecar::build(&gs, &qsc_scaled, SC_ALIGN)?;
    let scs = Sidecar::open(&qsc_scaled)?;
    let cfgs = Qwen4Config::from_gguf(&gs)?;
    let mut eng_s = Qwen4Gpu::new_with_slots(&gs, &cfgs, &scs, &gpu, 128, 1, None, false, None, 1)?;
    let (pf_s, _) = eng_s.eval_logits(&gpu, &prompt_a)?;
    let max_diff_scaled = pf_a
        .iter()
        .zip(&pf_s)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_scaled > 0.1, "qwen4exp per-expert .scale did not affect GPU logits: diff={max_diff_scaled}");

    eprintln!("qwen4exp NVFP4 PASS: cos_pf={cos_pf:.6} max_diff_scaled={max_diff_scaled:.3}");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen35moe_batched_slot_prefix_reuse_and_hint() -> Result<()> {
    let _env = SlotEnv::acquire();
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if gpu.coopmat.f16_m == 0 {
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("lunatic-q35-bprefix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = tmp.join("toy.gguf");
    let qsc_path = tmp.join("toy.qsc");
    build_qwen35moe_nvfp4_toy(&gguf_path, 1.0, false, false)?;
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, SC_ALIGN)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen35Config::from_gguf(&g)?;

    // Two distinct conversations, both length 39 (non-multiple of 4), plus Turn-2 (+10 tok, >= 8)
    // and Turn-3 (+3 tok, < 8) extensions.
    let conv_a1: Vec<u32> = (0..39).map(|i| ((i * 7 + 3) % 250) as u32 + 1).collect();
    let mut conv_a2 = conv_a1.clone();
    conv_a2.extend([11, 22, 33, 44, 55, 66, 77, 88, 99, 101]);
    let mut conv_a3 = conv_a2.clone();
    conv_a3.extend([14, 28, 42]);

    let conv_b1: Vec<u32> = (0..39).map(|i| ((i * 11 + 19) % 250) as u32 + 1).collect();
    let mut conv_b2 = conv_b1.clone();
    conv_b2.extend([5, 15, 25, 35, 45, 55, 65, 75, 85, 95]);

    // Cold single-sequence references for Turn-2 and Turn-3 (first token + 4 decode steps).
    let cold_run = |prompt: &[u32]| -> Result<Vec<u32>> {
        unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
        let mut e = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
        let (t0, _) = e.prefill_fast(&gpu, prompt, false, false)?;
        let mut seq = vec![t0];
        let mut cur = t0;
        for step in 0..4 {
            let (nxt, _) = e.step(&gpu, cur, (prompt.len() + step) as u32)?;
            seq.push(nxt);
            cur = nxt;
        }
        Ok(seq)
    };
    let ref_a2 = cold_run(&conv_a2)?;
    let ref_b2 = cold_run(&conv_b2)?;

    unsafe { std::env::set_var("LUNATIC_SLOTS", "2") };
    let mut eng = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;

    // Turn 1: cold prefill into slots 0 & 1, then decode 6 steps (mutates live state & KV past len=39).
    let mut cur = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a1), (1, &conv_b1)])?;
    assert_eq!(eng.last_batch_prefix_hit(), 0);
    for s in 0..6 {
        cur = eng.step_decode_slots(&gpu, &[0, 1], &cur, &[conv_a1.len() + s, conv_b1.len() + s])?;
    }

    // Hint routing: matches each conversation to its slot, ignores busy slots, rejects exact retry.
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[0, 1]), Some(0));
    assert_eq!(eng.batched_slot_hint(&conv_b2, &[0, 1]), Some(1));
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[1]), None);
    assert_eq!(eng.batched_slot_hint(&conv_a1, &[0, 1]), None);

    // Turn 2 (>= 8 suffix): reset_seq_slot preserves snapshots; prefill hits len=39 on both slots.
    eng.reset_seq_slot(&gpu, 0)?;
    eng.reset_seq_slot(&gpu, 1)?;
    let t0_a2 = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a2)])?[0];
    assert_eq!(eng.last_batch_prefix_hit(), conv_a1.len());
    let t0_b2 = eng.prefill_ragged_slots(&gpu, &[(1, &conv_b2)])?[0];
    assert_eq!(eng.last_batch_prefix_hit(), conv_b1.len());
    let mut got_a2 = vec![t0_a2];
    let mut got_b2 = vec![t0_b2];
    let mut pair = vec![t0_a2, t0_b2];
    for s in 0..4 {
        pair = eng.step_decode_slots(&gpu, &[0, 1], &pair, &[conv_a2.len() + s, conv_b2.len() + s])?;
        got_a2.push(pair[0]);
        got_b2.push(pair[1]);
    }
    assert_eq!(got_a2, ref_a2, "Qwen35 Turn-2 warm prefix output diverged from cold");
    assert_eq!(got_b2, ref_b2, "Qwen35 Turn-2 slot 1 warm prefix output diverged from cold");

    // Turn 3 (< 8 suffix, exercises step loop + incremental KV slice copy): hits len=49.
    // Match against cold prefill of conv_a2 followed by the same 3 single-token steps so both
    // sides use the identical WMMA/Q8 kernel sequence (avoids near-tie flips on random weights).
    let ref_a3_step = {
        unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
        let mut e = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
        let _ = e.prefill_fast(&gpu, &conv_a2, false, false)?;
        let mut t0 = 0u32;
        for (i, &tok) in conv_a3[conv_a2.len()..].iter().enumerate() {
            t0 = e.step(&gpu, tok, (conv_a2.len() + i) as u32)?.0;
        }
        let mut seq = vec![t0];
        let mut cur = t0;
        for s in 0..4 {
            cur = e.step(&gpu, cur, (conv_a3.len() + s) as u32)?.0;
            seq.push(cur);
        }
        seq
    };
    eng.reset_seq_slot(&gpu, 0)?;
    let t0_a3 = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a3)])?[0];
    assert_eq!(eng.last_batch_prefix_hit(), conv_a2.len());
    let mut got_a3 = vec![t0_a3];
    let mut c3 = t0_a3;
    for s in 0..4 {
        c3 = eng.step_decode_slots(&gpu, &[0], &[c3], &[conv_a3.len() + s])?[0];
        got_a3.push(c3);
    }
    assert_eq!(got_a3, ref_a3_step, "Qwen35 Turn-3 short-suffix warm prefix output diverged from cold");

    // Exact-same-length retry misses cleanly (`hit == 0`).
    eng.reset_seq_slot(&gpu, 0)?;
    let _ = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a3)])?;
    assert_eq!(eng.last_batch_prefix_hit(), 0);

    // Full reset_state wipes batched snapshots.
    eng.reset_state(&gpu)?;
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[0, 1]), None);

    // LUNATIC_NO_BATCH_PREFIX=1 disables snapshots and reuse cleanly.
    unsafe {
        std::env::set_var("LUNATIC_SLOTS", "2");
        std::env::set_var("LUNATIC_NO_BATCH_PREFIX", "1");
    }
    let mut eng_off = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    let _ = eng_off.prefill_ragged_slots(&gpu, &[(0, &conv_a1)])?;
    assert_eq!(eng_off.batched_slot_hint(&conv_a2, &[0, 1]), None);
    eng_off.reset_seq_slot(&gpu, 0)?;
    let t0_off = eng_off.prefill_ragged_slots(&gpu, &[(0, &conv_a2)])?[0];
    assert_eq!(eng_off.last_batch_prefix_hit(), 0);
    assert_eq!(t0_off, ref_a2[0]);

    eprintln!("qwen35moe batched prefix reuse PASS (Turn2 hit=39, Turn3 short-suffix hit=49, opt-out verified)");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4exp_batched_slot_prefix_reuse_and_hint() -> Result<()> {
    let _env = SlotEnv::acquire();
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if gpu.coopmat.f16_m == 0 {
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("lunatic-q4-bprefix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = tmp.join("toy.gguf");
    let qsc_path = tmp.join("toy.qsc");
    build_qwen4exp_nvfp4_toy(&gguf_path, 1.0)?;
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, SC_ALIGN)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    // Non-multiple-of-4 length 39 (tail = 3 in idx_raw_tail!), Turn-2 (+10 tok, >= 8), Turn-3 (+3 tok, < 8).
    let conv_a1: Vec<u32> = (0..39).map(|i| ((i * 7 + 3) % 250) as u32 + 1).collect();
    let mut conv_a2 = conv_a1.clone();
    conv_a2.extend([11, 22, 33, 44, 55, 66, 77, 88, 99, 101]);
    let mut conv_a3 = conv_a2.clone();
    conv_a3.extend([14, 28, 42]);

    let conv_b1: Vec<u32> = (0..39).map(|i| ((i * 11 + 19) % 250) as u32 + 1).collect();
    let mut conv_b2 = conv_b1.clone();
    conv_b2.extend([5, 15, 25, 35, 45, 55, 65, 75, 85, 95]);

    let cold_run = |prompt: &[u32]| -> Result<Vec<u32>> {
        let mut e = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 128, 1, None, false, None, 1)?;
        let (t0, _) = e.prefill_fast(&gpu, prompt, false)?;
        let mut seq = vec![t0];
        let mut cur = t0;
        for step in 0..4 {
            let (nxt, _) = e.step(&gpu, cur, (prompt.len() + step) as u32)?;
            seq.push(nxt);
            cur = nxt;
        }
        Ok(seq)
    };
    let ref_a2 = cold_run(&conv_a2)?;
    let ref_a3 = cold_run(&conv_a3)?;
    let ref_b2 = cold_run(&conv_b2)?;

    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 128, 2, None, false, None, 2)?;

    // Turn 1: cold prefill into slots 0 & 1, then decode 6 steps (mutates live state, idx_pool[9], idx_raw).
    let mut cur = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a1), (1, &conv_b1)])?;
    assert_eq!(eng.last_batch_prefix_hit(), 0);
    for s in 0..6 {
        cur = eng.step_decode_slots(&gpu, &[0, 1], &cur, &[conv_a1.len() + s, conv_b1.len() + s])?;
    }

    assert_eq!(eng.batched_slot_hint(&conv_a2, &[0, 1]), Some(0));
    assert_eq!(eng.batched_slot_hint(&conv_b2, &[0, 1]), Some(1));
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[1]), None);
    assert_eq!(eng.batched_slot_hint(&conv_a1, &[0, 1]), None);

    // Turn 2 (>= 8 suffix): restores i_idx_tail (tail=3 at pos0=39), GDN/conv/PLE, KV & idx_pool.
    eng.reset_seq_slot(&gpu, 0)?;
    eng.reset_seq_slot(&gpu, 1)?;
    let t0_a2 = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a2)])?[0];
    assert_eq!(eng.last_batch_prefix_hit(), conv_a1.len());
    let t0_b2 = eng.prefill_ragged_slots(&gpu, &[(1, &conv_b2)])?[0];
    assert_eq!(eng.last_batch_prefix_hit(), conv_b1.len());
    let mut got_a2 = vec![t0_a2];
    let mut got_b2 = vec![t0_b2];
    let mut pair = vec![t0_a2, t0_b2];
    for s in 0..4 {
        pair = eng.step_decode_slots(&gpu, &[0, 1], &pair, &[conv_a2.len() + s, conv_b2.len() + s])?;
        got_a2.push(pair[0]);
        got_b2.push(pair[1]);
    }
    assert_eq!(got_a2, ref_a2, "Qwen4 Turn-2 warm prefix output diverged from cold");
    assert_eq!(got_b2, ref_b2, "Qwen4 Turn-2 slot 1 warm prefix output diverged from cold");

    // Turn 3 (< 8 suffix, exercises step loop + sub-block idx_raw_tail): hits len=49 (tail=1 -> end=52).
    eng.reset_seq_slot(&gpu, 0)?;
    let t0_a3 = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a3)])?[0];
    assert_eq!(eng.last_batch_prefix_hit(), conv_a2.len());
    let mut got_a3 = vec![t0_a3];
    let mut c3 = t0_a3;
    for s in 0..4 {
        c3 = eng.step_decode_slots(&gpu, &[0], &[c3], &[conv_a3.len() + s])?[0];
        got_a3.push(c3);
    }
    assert_eq!(got_a3, ref_a3, "Qwen4 Turn-3 short-suffix warm prefix output diverged from cold");

    // Exact-same-length retry misses cleanly.
    eng.reset_seq_slot(&gpu, 0)?;
    let _ = eng.prefill_ragged_slots(&gpu, &[(0, &conv_a3)])?;
    assert_eq!(eng.last_batch_prefix_hit(), 0);

    // Full reset_state wipes batched snapshots.
    eng.reset_state(&gpu)?;
    assert_eq!(eng.batched_slot_hint(&conv_a2, &[0, 1]), None);

    // LUNATIC_NO_BATCH_PREFIX=1 disables snapshots and reuse cleanly.
    unsafe { std::env::set_var("LUNATIC_NO_BATCH_PREFIX", "1") };
    let mut eng_off = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 128, 2, None, false, None, 2)?;
    let _ = eng_off.prefill_ragged_slots(&gpu, &[(0, &conv_a1)])?;
    assert_eq!(eng_off.batched_slot_hint(&conv_a2, &[0, 1]), None);
    eng_off.reset_seq_slot(&gpu, 0)?;
    let t0_off = eng_off.prefill_ragged_slots(&gpu, &[(0, &conv_a2)])?[0];
    assert_eq!(eng_off.last_batch_prefix_hit(), 0);
    assert_eq!(t0_off, ref_a2[0]);

    eprintln!("qwen4exp batched prefix reuse PASS (Turn2 hit=39, Turn3 short-suffix hit=49, opt-out verified)");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Verifies `Qwen35Gpu::save_kv_snapshot` + `restore_kv_snapshot` across BOTH:
/// 1. Single-slot banked history cache (`--slots 1`, `Q35HistoryCache` banks + anchors), and
/// 2. Multi-slot batched snapshots (`--slots 2`, `Q35BatchSlotSnap` + per-slot KV regions),
/// plus header-mismatch/corruption rejection.
#[test]
fn qwen35moe_kv_snapshot_round_trip_banked_and_batched() -> Result<()> {
    let _env = SlotEnv::acquire();
    let Ok(gpu) = Gpu::new() else {
        eprintln!("skipping: no Vulkan GPU available");
        return Ok(());
    };
    if !Qwen35Gpu::supports_prefill(&gpu) {
        eprintln!("skipping: device lacks Qwen35 prefill support");
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("lunatic_q35_kvsnap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = tmp.join("toy_q35_snap.gguf");
    let sc_path = tmp.join("toy_q35_snap.qsc");
    let snap_banked = tmp.join("q35_banked.kv");
    let snap_batched = tmp.join("q35_batched.kv");
    build_qwen35moe_nvfp4_toy(&gguf_path, 1.0, false, false)?;
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &sc_path, SC_ALIGN)?;
    let sc = Sidecar::open(&sc_path)?;
    let cfg = Qwen35Config::from_gguf(&g)?;

    let p1: Vec<u32> = (0..39).map(|i| ((i * 7 + 3) % 63 + 1) as u32).collect();
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[5, 11, 17, 23, 29, 31, 37, 41, 43, 47]);
    let pb1: Vec<u32> = (0..39).map(|i| ((i * 11 + 5) % 63 + 1) as u32).collect();
    let mut pb2 = pb1.clone();
    pb2.extend_from_slice(&[9, 13, 19, 25, 33, 39, 45, 51, 55, 59]);

    // --- 1. Single-slot banked mode (`--slots 1`) ---
    unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
    let mut cold = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    let (ref_logits, _) = cold.eval_logits(&gpu, &p2)?;
    drop(cold);

    let mut eng1 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    assert_eq!(eng1.n_conc_slots(), 0);
    eng1.set_kv_snapshot(Some(snap_banked.clone()), &gguf_path);
    let _ = eng1.eval_logits(&gpu, &p1)?;
    assert!(eng1.save_kv_snapshot(&gpu)?, "expected banked snapshot write");
    assert!(snap_banked.is_file());
    let (in_mem_logits, _) = eng1.eval_logits(&gpu, &p2)?;
    assert_eq!(eng1.last_prefix_hit, p1.len());
    drop(eng1);

    let mut eng2 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    eng2.set_kv_snapshot(Some(snap_banked.clone()), &gguf_path);
    assert!(eng2.restore_kv_snapshot(&gpu)?, "expected banked snapshot restore");
    let (warm_logits, _) = eng2.eval_logits(&gpu, &p2)?;
    assert_eq!(eng2.last_prefix_hit, p1.len());
    let max_diff_mem = in_mem_logits
        .iter()
        .zip(&warm_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos_cold = cosine(&ref_logits, &warm_logits);
    assert!(max_diff_mem < 1e-3, "banked kv_snapshot vs in-memory bank max_diff={max_diff_mem}");
    assert!(cos_cold > 0.999, "banked kv_snapshot vs cold cos={cos_cold}");
    assert_eq!(argmax(&in_mem_logits), argmax(&warm_logits));
    assert_eq!(argmax(&ref_logits), argmax(&warm_logits));

    // Corrupt header byte -> ignored cleanly (returns Ok(false)).
    let mut bad = std::fs::read(&snap_banked)?;
    bad[0] ^= 0xff;
    // Keep the valid banked snapshot for the slot-count mismatch check below.
    let corrupt = tmp.join("q35_corrupt.kv");
    std::fs::write(&corrupt, &bad)?;
    let mut eng_bad = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    eng_bad.set_kv_snapshot(Some(corrupt), &gguf_path);
    assert!(!eng_bad.restore_kv_snapshot(&gpu)?);
    drop(eng_bad);
    drop(eng2);

    // --- 2. Multi-slot batched mode (`--slots 2`) ---
    unsafe { std::env::set_var("LUNATIC_SLOTS", "2") };
    let mut cold_b = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 2, false)?;
    let ref_a = cold_b.prefill_ragged_slots(&gpu, &[(0, &p2)])?[0];
    let ref_b = cold_b.prefill_ragged_slots(&gpu, &[(1, &pb2)])?[0];
    let mut ref_a_seq = vec![ref_a];
    let mut ref_b_seq = vec![ref_b];
    let mut pair = vec![ref_a, ref_b];
    for s in 0..4 {
        pair = cold_b.step_decode_slots(&gpu, &[0, 1], &pair, &[p2.len() + s, pb2.len() + s])?;
        ref_a_seq.push(pair[0]);
        ref_b_seq.push(pair[1]);
    }
    drop(cold_b);

    let mut b1 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 2, false)?;
    b1.set_kv_snapshot(Some(snap_batched.clone()), &gguf_path);
    let _ = b1.prefill_ragged_slots(&gpu, &[(0, &p1), (1, &pb1)])?;
    assert!(b1.save_kv_snapshot(&gpu)?, "expected batched snapshot write");
    let mem_t0s = b1.prefill_ragged_slots(&gpu, &[(1, &pb2), (0, &p2)])?;
    let mut mem_a_seq = vec![mem_t0s[1]];
    let mut mem_b_seq = vec![mem_t0s[0]];
    let mut mem_pair = vec![mem_t0s[1], mem_t0s[0]];
    for s in 0..4 {
        mem_pair = b1.step_decode_slots(&gpu, &[0, 1], &mem_pair, &[p2.len() + s, pb2.len() + s])?;
        mem_a_seq.push(mem_pair[0]);
        mem_b_seq.push(mem_pair[1]);
    }
    drop(b1);

    let mut b2 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 2, false)?;
    b2.set_kv_snapshot(Some(snap_batched.clone()), &gguf_path);
    assert!(b2.restore_kv_snapshot(&gpu)?, "expected batched snapshot restore");
    assert_eq!(b2.batched_slot_hint(&p2, &[0, 1]), Some(0));
    assert_eq!(b2.batched_slot_hint(&pb2, &[0, 1]), Some(1));
    let t0s = b2.prefill_ragged_slots(&gpu, &[(1, &pb2), (0, &p2)])?;
    assert_eq!(b2.last_batch_prefix_hits(), &[pb1.len(), p1.len()]);
    let mut got_a_seq = vec![t0s[1]];
    let mut got_b_seq = vec![t0s[0]];
    let mut pair = vec![t0s[1], t0s[0]];
    for s in 0..4 {
        pair = b2.step_decode_slots(&gpu, &[0, 1], &pair, &[p2.len() + s, pb2.len() + s])?;
        got_a_seq.push(pair[0]);
        got_b_seq.push(pair[1]);
    }
    assert_eq!(got_a_seq, mem_a_seq, "batched kv_snapshot slot 0 diverged from in-memory prefix reuse");
    assert_eq!(got_b_seq, mem_b_seq, "batched kv_snapshot slot 1 diverged from in-memory prefix reuse");
    // On RDNA Linux Vulkan, cold 45-tok prefill also matches 39+6 prefix reuse on all 5 tokens; on
    // macOS Metal, splitting 45 tokens at 39+6 changes the GDN chunk boundary (1e-4 logit drift on
    // this random-weight toy can flip a near-tie at step 2/3), so check exact match against
    // in-memory above and exact match of the first 3 tokens against cold prefill. On Intel Xe the
    // dense projections of this toy (F8_E4M3 -> Q8_0 in the sidecar) run int8 XMX prefill with Q8
    // activations, so the cold-vs-split drift is ~1e-2 and can flip earlier tokens; snapshot
    // fidelity is pinned exactly by the in-memory comparisons above.
    if cfg!(target_os = "macos") {
        assert_eq!(&got_a_seq[..3], &ref_a_seq[..3], "batched kv_snapshot slot 0 diverged from cold");
        assert_eq!(got_b_seq, ref_b_seq, "batched kv_snapshot slot 1 diverged from cold");
    } else if !gpu.coop_mat_i8_xmx {
        assert_eq!(got_a_seq, ref_a_seq, "batched kv_snapshot slot 0 diverged from cold");
        assert_eq!(got_b_seq, ref_b_seq, "batched kv_snapshot slot 1 diverged from cold");
    }

    // Banked snapshot rejected when loaded into batched engine (n_conc_slots mismatch in header).
    let mut b_mismatch = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 2, false)?;
    assert_eq!(b_mismatch.n_conc_slots(), 2);
    b_mismatch.set_kv_snapshot(Some(snap_banked), &gguf_path);
    assert!(!b_mismatch.restore_kv_snapshot(&gpu)?);

    eprintln!("qwen35moe kv_snapshot round-trip PASS (banked vs in-mem max_diff={max_diff_mem:.2e}, cos_cold={cos_cold:.6}, batched 2-slot exact)");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

fn build_qwen35_dense_nvfp4_toy(path: &Path) -> Result<()> {
    let n_embd = 256usize;
    let vocab = 256usize;
    let n_layer = 2usize; // layer 0 = GDN, layer 1 = full attn
    let nk = 2usize;
    let nv = 4usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 256
    let val_dim = nv * ds; // 512
    let conv_dim = 2 * key_dim + val_dim; // 1024
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let n_ff = 256usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-Dense-NVFP4"));
    kv!(put_kv_u32(&mut kv, "qwen35.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen35.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35.full_attention_interval", 2));
    kv!(put_kv_u32(&mut kv, "qwen35.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35.rope.freq_base", 10_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.inner_size", val_dim as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.state_size", ds as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.group_count", nk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.time_step_rank", nv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 3100u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 8, bytes: q8_bytes(ne, *sd, scale) });
    };
    let push_nvfp4 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: nvfp4_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![1], ty: 0, bytes: scale.to_le_bytes().to_vec() });
    };
    let push_f8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 43, bytes: f8e4m3_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![1], ty: 0, bytes: scale.to_le_bytes().to_vec() });
    };

    push_nvfp4(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.04);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_nvfp4(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.035);

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if il == 0 {
            push_f8(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 0.05);
            push_nvfp4(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, val_dim as u64], 0.025);
            push_q8(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, nv as u64], 0.1);
            push_q8(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, nv as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.15, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![nv as u64], 0.1, -0.4);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.022);
        } else {
            push_nvfp4(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (2 * nh * hd) as u64], 0.015);
            push_nvfp4(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.017);
            push_nvfp4(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.019);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.018);
        }
        push_nvfp4(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.03);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.035);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.04);
    }
    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

#[test]
fn qwen35_dense_nvfp4_scales_match_cpu_prefill_decode_and_multislot() -> Result<()> {
    let _env = SlotEnv::acquire();
    let Ok(gpu) = Gpu::new() else {
        return Ok(());
    };
    if gpu.coopmat.f16_m == 0 {
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("lunatic-q35-dense-nvfp4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = tmp.join("toy-q35-dense-nvfp4.gguf");
    let qsc_path = tmp.join("toy-q35-dense-nvfp4.qsc");
    build_qwen35_dense_nvfp4_toy(&gguf_path)?;

    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, SC_ALIGN)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen35Config::from_gguf(&g)?;

    let prompt_a: Vec<u32> = vec![1, 7, 19, 42, 88, 123, 200, 15, 63, 91];
    let prompt_b: Vec<u32> = vec![5, 31, 77, 111, 205, 18];

    let mut cpu = Qwen35CpuState::new(&cfg);
    let mut cpu_a = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        cpu_a = qwen35_cpu_step(&g, &cfg, &mut cpu, tok, pos as u32)?;
    }
    let next_a = argmax(&cpu_a) as u32;
    let cpu_a_step = qwen35_cpu_step(&g, &cfg, &mut cpu, next_a, prompt_a.len() as u32)?;
    let next_a2 = argmax(&cpu_a_step) as u32;

    let mut cpu2 = Qwen35CpuState::new(&cfg);
    let mut cpu_b = Vec::new();
    for (pos, &tok) in prompt_b.iter().enumerate() {
        cpu_b = qwen35_cpu_step(&g, &cfg, &mut cpu2, tok, pos as u32)?;
    }
    let next_b = argmax(&cpu_b) as u32;
    let cpu_b_step = qwen35_cpu_step(&g, &cfg, &mut cpu2, next_b, prompt_b.len() as u32)?;
    let next_b2 = argmax(&cpu_b_step) as u32;

    unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
    let mut eng = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    eng.reset_state(&gpu)?;
    let mut gpu_m1 = Vec::new();
    for (pos, &tok) in prompt_a.iter().enumerate() {
        let (_, l, _) = eng.step_logits(&gpu, tok, pos as u32)?;
        gpu_m1 = l;
    }
    let cos_m1 = cosine(&cpu_a, &gpu_m1);
    assert!(cos_m1 > 0.995, "qwen35 dense NVFP4 M=1 cosine too low: {cos_m1}");
    assert_eq!(argmax(&cpu_a), argmax(&gpu_m1), "qwen35 dense NVFP4 M=1 top-1 mismatch");

    eng.reset_state(&gpu)?;
    let (gpu_pf, _) = eng.eval_logits(&gpu, &prompt_a)?;
    let cos_pf = cosine(&cpu_a, &gpu_pf);
    assert!(cos_pf > 0.995, "qwen35 dense NVFP4 prefill cosine too low: {cos_pf}");
    assert_eq!(argmax(&cpu_a), argmax(&gpu_pf), "qwen35 dense NVFP4 prefill top-1 mismatch");

    let (_, gpu_pf_step, _) = eng.step_logits(&gpu, next_a, prompt_a.len() as u32)?;
    let cos_pf_step = cosine(&cpu_a_step, &gpu_pf_step);
    assert!(cos_pf_step > 0.995, "qwen35 dense NVFP4 post-prefill decode cosine too low: {cos_pf_step}");
    assert_eq!(argmax(&cpu_a_step), argmax(&gpu_pf_step), "qwen35 dense NVFP4 post-prefill top-1 mismatch");

    unsafe { std::env::set_var("LUNATIC_SLOTS", "4") };
    let mut eng2 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    let pf_slots = eng2.prefill_ragged_slots(&gpu, &[(0, &prompt_a), (1, &prompt_b)])?;
    assert_eq!(pf_slots, vec![next_a, next_b], "qwen35 dense NVFP4 multislot prefill mismatch");
    let step_slots = eng2.step_decode_slots(&gpu, &[0, 1], &[next_a, next_b], &[prompt_a.len(), prompt_b.len()])?;
    assert_eq!(step_slots, vec![next_a2, next_b2], "qwen35 dense NVFP4 M=2 decode mismatch");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
