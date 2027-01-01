#![cfg(feature = "cuda")]
//! Task 1 parity test: GGUF `NVFP4` `.scale` folding, `F8_E4M3` (`id = 43`) -> `Q8_0` sidecar conversion,
//! pre-fused `ggml-org` GDN tensors (`attn_qkv_gate.weight`, `ssm_beta_alpha.weight`) and Blackwell
//! `enable_nvfp4_rep_sm120` parity (`TP=1` and `TP=2`) against the F32 CPU oracle.

use anyhow::Result;
mod common;
use cuda::runtime::{init, Device};
use cuda::CudaEngine;
use quant::Canonical;
use std::path::Path;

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

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32, // 0 = F32, 30 = BF16, 40 = NVFP4, 43 = F8_E4M3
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

fn nvfp4_bytes(ne: usize, seed: u64) -> Vec<u8> {
    common::finite_quant_blocks(Canonical::Nvfp4, ne / 64, seed)
}

fn f8e4m3_bytes(ne: usize, seed: u64) -> Vec<u8> {
    // Finite OCP E4M3FN values only (0x7F / 0xFF are NaN encodings).
    gen_f32(ne, seed, 1.0)
        .into_iter()
        .map(|v| {
            let x = ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            if x & 0x7F == 0x7F { x ^ 1 } else { x }
        })
        .collect()
}

fn bf16_bytes(ne: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(ne * 2);
    for v in gen_f32(ne, seed, scale) {
        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn f32_bytes(ne: usize, seed: u64, scale: f32, bias: f32) -> Vec<u8> {
    let vals: Vec<f32> = gen_f32(ne, seed, scale).into_iter().map(|v| v + bias).collect();
    bytemuck::cast_slice(&vals).to_vec()
}

fn f32_scalar(v: f32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn f32_vec(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

/// 2-layer `qwen35moe` toy with pre-fused GDN tensors, `F8_E4M3` + `.scale` projections, `NVFP4` +
/// scalar/expert `.scale` weights, and distinct shared-expert gate/up scales (must not row-merge).
fn build_nvfp4_toy(path: &Path) -> Result<()> {
    let n_embd = 256usize;
    let vocab = 512usize;
    let hd = 256usize;
    let nh = 2usize;
    let nkv = 2usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 2usize;
    let d_inner = dt_rank * d_state;
    let key_dim = n_group * d_state;
    let conv_dim = 2 * key_dim + d_inner;
    let n_ff = 128usize;
    let experts = 4u64;
    let n_trunk = 2usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-NVFP4"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", 2));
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
    let mut seed = 700u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_bf16 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 30, bytes: bf16_bytes(ne, *sd, scale) });
    };
    let push_nvfp4 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: Vec<f32>| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: nvfp4_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![scale.len() as u64], ty: 0, bytes: f32_vec(&scale) });
    };
    let push_f8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 43, bytes: f8e4m3_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![1], ty: 0, bytes: f32_scalar(scale) });
    };

    let emb_dims = vec![n_embd as u64, vocab as u64];
    push_nvfp4(&mut tensors, &mut seed, "token_embd.weight".into(), emb_dims.clone(), vec![0.03125]);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_nvfp4(&mut tensors, &mut seed, "output.weight".into(), emb_dims, vec![0.025]);

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 2 != 0 {
            // Layer 0 GDN: pre-fused `attn_qkv_gate` (F8_E4M3) + `ssm_beta_alpha` (BF16).
            push_f8(
                &mut tensors,
                &mut seed,
                p("attn_qkv_gate.weight"),
                vec![n_embd as u64, (conv_dim + d_inner) as u64],
                0.0125,
            );
            push_bf16(&mut tensors, &mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * dt_rank) as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_f8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], 0.02);
        } else {
            // Layer 1 FullAttn: NVFP4 projections with distinct `.scale` scalars.
            push_nvfp4(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], vec![0.011]);
            push_nvfp4(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], vec![0.013]);
            push_nvfp4(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], vec![0.017]);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], vec![0.019]);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let (h, ff) = (n_embd as u64, n_ff as u64);
        let ls = if il == 0 { 1.0f32 } else { 1.1f32 };
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![h, experts], 0.08, 0.0);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![h], 0.08, 0.0);
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_gate_exps.weight"),
            vec![h, ff, experts],
            vec![0.03 * ls, 0.05 * ls, 0.07 * ls, 0.11 * ls],
        );
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_up_exps.weight"),
            vec![h, ff, experts],
            vec![0.02 * ls, 0.04 * ls, 0.06 * ls, 0.08 * ls],
        );
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_down_exps.weight"),
            vec![ff, h, experts],
            vec![0.05 * ls, 0.06 * ls, 0.07 * ls, 0.09 * ls],
        );
        // Distinct shared-expert gate/up scales must keep them as split (non-merged) matrices.
        push_nvfp4(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![h, ff], vec![0.04 * ls]);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![h, ff], vec![0.09 * ls]);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![ff, h], vec![0.05 * ls]);
    }

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn cpu_logits(g: &gguf::Gguf, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    use model::qwen35::{qwen35_cpu_step, Qwen35Config, Qwen35CpuState};
    let cfg = Qwen35Config::from_gguf(g)?;
    let mut state = Qwen35CpuState::new(&cfg);
    let mut out = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        out.push(qwen35_cpu_step(g, &cfg, &mut state, tok, pos as u32)?);
    }
    Ok(out)
}

fn cosine(a: &[f32], b: &[f32]) -> (f64, f32) {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    let md = a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
    (dot / (na * nb), md)
}

#[test]
fn gguf_nvfp4_and_f8e4m3_scales_match_cpu_oracle() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req {
            panic!("CUDA device required");
        }
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-qwen35-nvfp4.gguf");
    build_nvfp4_toy(&gg_path)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = vec![5, 37, 91, 211, 400];
    let decode: Vec<u32> = vec![17, 88, 300];
    let all: Vec<u32> = prompt.iter().copied().chain(decode.iter().copied()).collect();
    let cpu = cpu_logits(&g, &all)?;
    let cpu_step = &cpu[prompt.len() - 1..];

    // TP=1
    let mut eng1 = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 0, 1, Some("0"))?;
    let (prefill_logits, _) = eng1.eval_logits(&prompt)?;
    let mut gpu1 = vec![prefill_logits];
    for (i, &tok) in decode.iter().enumerate() {
        let (_, l) = eng1.step_logits(tok, prompt.len() + i)?;
        gpu1.push(l);
    }

    // TP=2 on `[dev0, dev0]` (or real devices when present)
    let mut eng2 = if count >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 0, 2, None)?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 512, 32, 0)?
    };
    let (prefill_logits2, _) = eng2.eval_logits(&prompt)?;
    let mut gpu2 = vec![prefill_logits2];
    for (i, &tok) in decode.iter().enumerate() {
        let (_, l) = eng2.step_logits(tok, prompt.len() + i)?;
        gpu2.push(l);
    }

    for (step, (cpu_l, (g1, g2))) in cpu_step.iter().zip(gpu1.iter().zip(gpu2.iter())).enumerate() {
        let (c1, md1) = cosine(cpu_l, g1);
        let (c2, md2) = cosine(cpu_l, g2);
        let (c12, md12) = cosine(g1, g2);
        assert!(c1 >= 0.998 && md1 < 0.15, "step {step} CPU vs TP1: cos={c1:.6} md={md1:.5}");
        assert!(c2 >= 0.998 && md2 < 0.15, "step {step} CPU vs TP2: cos={c2:.6} md={md2:.5}");
        assert!(c12 >= 0.9995 && md12 < 0.1, "step {step} TP1 vs TP2: cos={c12:.6} md={md12:.5}");
    }
    Ok(())
}

// =============================================================================================
// Task 2: Direct HF NVFP4 safetensors directory importer tests
// =============================================================================================

use anyhow::Context as _;
use cuda::qwen35_hf::{estimate_hf_budget, is_qwen35_hf_dir, open_or_build_hf_cache};
use cuda::safetensors::{write_safetensors, Dtype as SfDtype, Safetensors};
use quant::{dequant_block, fp8_e4m3_to_f32};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::Mutex;

const HF_H: usize = 256;
const HF_HD: usize = 256;
const HF_NH: usize = 2;
const HF_NKV: usize = 2;
const HF_NK: usize = 2;
const HF_NV: usize = 4;
const HF_DS: usize = 128;
const HF_CK: usize = 4;
const HF_KD: usize = HF_NK * HF_DS;
const HF_VD: usize = HF_NV * HF_DS;
const HF_CD: usize = 2 * HF_KD + HF_VD;
const HF_VOCAB: usize = 128;
const HF_LAYERS: usize = 2;
const HF_INTER: usize = 128;
const HF_EXPERTS: usize = 4;
const HF_TOPK: usize = 2;
const HF_SHEXP: usize = 128;
const HF_ROPE_DIMS: usize = 64;
const HF_ROPE_THETA: f32 = 10_000_000.0;
const HF_RMS_EPS: f32 = 1e-6;

static HF_ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}
impl EnvGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var_os(key);
        unsafe { std::env::set_var(key, val) };
        Self { key, prev }
    }
    fn unset(key: &'static str) -> Self {
        let prev = std::env::var_os(key);
        unsafe { std::env::remove_var(key) };
        Self { key, prev }
    }
}
impl Drop for EnvGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => unsafe { std::env::set_var(self.key, v) },
            None => unsafe { std::env::remove_var(self.key) },
        }
    }
}

fn rnd_u8(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        out.push((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u8);
    }
    out
}

fn fp8_weights(n: usize, seed: u64) -> Vec<u8> {
    gen_f32(n, seed, 1.0)
        .into_iter()
        .map(|v| {
            let u = ((v + 1.0) * 0.5).clamp(0.0, 0.9999);
            let b = 0x30u8.wrapping_add((u * 0x28u8 as f32) as u8);
            if v < 0.0 { b | 0x80 } else { b }
        })
        .collect()
}

fn fp8_scales(n: usize, seed: u64) -> Vec<u8> {
    gen_f32(n, seed, 1.0)
        .into_iter()
        .map(|v| {
            let u = ((v + 1.0) * 0.5).clamp(0.0, 0.9999);
            0x30u8.wrapping_add((u * 0x17u8 as f32) as u8)
        })
        .collect()
}

fn bf16_positive_scales(n: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for v in gen_f32(n, seed, 0.004) {
        let x = 0.008 + v.abs();
        out.extend_from_slice(&half::bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

struct Tlist(Vec<(String, &'static str, Vec<usize>, Vec<u8>)>);

impl Tlist {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn add(&mut self, name: String, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>) {
        self.0.push((name, dtype, shape, bytes));
    }
    fn bf16(&mut self, name: String, dims: Vec<usize>, seed: u64, scale: f32) {
        let ne: usize = dims.iter().product();
        self.add(name, "BF16", dims, bf16_bytes(ne, seed, scale));
    }
    fn bf16_raw(&mut self, name: String, dims: Vec<usize>, bytes: Vec<u8>) {
        self.add(name, "BF16", dims, bytes);
    }
    fn bf16_vals(&mut self, name: String, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
        self.add(name, "BF16", vec![vals.len()], bytes);
    }
    fn f32(&mut self, name: String, dims: Vec<usize>, seed: u64, scale: f32, bias: f32) {
        let ne: usize = dims.iter().product();
        self.add(name, "F32", dims, f32_bytes(ne, seed, scale, bias));
    }
    fn bf16_dims_vals(&mut self, name: String, dims: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
        self.add(name, "BF16", dims, bytes);
    }
    fn fp8_scalar(&mut self, name: String, rows: usize, cols: usize, seed: u64, scale: f32) {
        self.add(format!("{name}.weight"), "F8_E4M3", vec![rows, cols], fp8_weights(rows * cols, seed));
        self.add(format!("{name}.weight_scale"), "F32", vec![1], f32_scalar(scale));
    }
    fn fp8_per_channel(&mut self, name: String, rows: usize, cols: usize, seed: u64) {
        self.add(format!("{name}.weight"), "F8_E4M3", vec![rows, cols], fp8_weights(rows * cols, seed));
        self.add(
            format!("{name}.weight_scale"),
            "BF16",
            vec![rows, 1],
            bf16_positive_scales(rows, seed ^ 0x5A5A),
        );
    }
    fn nvfp4_modelopt(&mut self, name: String, rows: usize, cols: usize, seed: u64, gs: f32) {
        self.add(format!("{name}.weight"), "U8", vec![rows, cols / 2], rnd_u8(rows * cols / 2, seed));
        self.add(
            format!("{name}.weight_scale"),
            "F8_E4M3",
            vec![rows, cols / 16],
            fp8_scales(rows * cols / 16, seed ^ 0x1111),
        );
        self.add(format!("{name}.weight_scale_2"), "F32", vec![1], f32_scalar(gs));
    }
    fn nvfp4_compressed(&mut self, name: String, rows: usize, cols: usize, seed: u64, global_scale: f32) {
        self.add(
            format!("{name}.weight_packed"),
            "U8",
            vec![rows, cols / 2],
            rnd_u8(rows * cols / 2, seed),
        );
        self.add(
            format!("{name}.weight_scale"),
            "F8_E4M3",
            vec![rows, cols / 16],
            fp8_scales(rows * cols / 16, seed ^ 0x2222),
        );
        self.add(
            format!("{name}.weight_global_scale"),
            "F32",
            vec![1],
            f32_scalar(global_scale),
        );
    }
}

fn hf_config_json(moe: bool) -> serde_json::Value {
    let mut tc = serde_json::json!({
        "model_type": if moe { "qwen3_5_moe_text" } else { "qwen3_5_text" },
        "hidden_size": HF_H,
        "num_hidden_layers": HF_LAYERS,
        "vocab_size": HF_VOCAB,
        "num_attention_heads": HF_NH,
        "num_key_value_heads": HF_NKV,
        "head_dim": HF_HD,
        "linear_num_key_heads": HF_NK,
        "linear_num_value_heads": HF_NV,
        "linear_key_head_dim": HF_DS,
        "linear_value_head_dim": HF_DS,
        "linear_conv_kernel_dim": HF_CK,
        "layer_types": ["linear_attention", "full_attention"],
        "rms_norm_eps": HF_RMS_EPS,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": HF_ROPE_THETA,
            "partial_rotary_factor": 0.25
        },
        "max_position_embeddings": 4096,
        "mtp_num_hidden_layers": 1,
        "tie_word_embeddings": false
    });
    let map = tc.as_object_mut().unwrap();
    if moe {
        map.insert("num_experts".into(), HF_EXPERTS.into());
        map.insert("num_experts_per_tok".into(), HF_TOPK.into());
        map.insert("moe_intermediate_size".into(), HF_INTER.into());
        map.insert("shared_expert_intermediate_size".into(), HF_SHEXP.into());
    } else {
        map.insert("intermediate_size".into(), HF_INTER.into());
    }
    serde_json::json!({
        "model_type": if moe { "qwen3_5_moe" } else { "qwen3_5" },
        "text_config": tc
    })
}

fn write_shard(path: &Path, tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)]) -> Result<()> {
    let refs: Vec<(&str, &str, &[usize], &[u8])> = tensors
        .iter()
        .map(|(n, d, sh, b)| (n.as_str(), *d, sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors(path, &refs)
}

/// Dir A: `modelopt` `qwen3_5_moe` with `model.language_model.` multimodal prefix, two index-sharded
/// safetensors files, FP8 scalar-scaled GDN/attention, NVFP4 experts/shared-expert/lm_head, zero-centered
/// trunk norms vs unshifted `linear_attn.norm`, and BF16 3D MoE `mtp.*` (bare `experts.gate_up_proj`).
fn build_dir_a_modelopt_moe(dir: &Path) -> Result<()> {
    let p = |s: &str| format!("model.language_model.{}", s.strip_prefix("model.").unwrap_or(s));
    let mut t = Tlist::new();
    t.bf16(p("model.embed_tokens.weight"), vec![HF_VOCAB, HF_H], 101, 0.2);
    t.bf16(p("model.norm.weight"), vec![HF_H], 102, 0.12);
    t.nvfp4_modelopt("lm_head".into(), HF_VOCAB, HF_H, 103, 0.02);

    for i in 0..HF_LAYERS {
        let lp = |s: &str| p(&format!("model.layers.{i}.{s}"));
        let sd = 1000 + (i as u64) * 500;
        t.bf16(lp("input_layernorm.weight"), vec![HF_H], sd + 1, 0.12);
        if i == 0 {
            t.fp8_scalar(lp("linear_attn.in_proj_qkv"), HF_CD, HF_H, sd + 2, 0.01);
            t.fp8_scalar(lp("linear_attn.in_proj_z"), HF_VD, HF_H, sd + 3, 0.008);
            t.bf16(lp("linear_attn.in_proj_b.weight"), vec![HF_NV, HF_H], sd + 4, 0.2);
            t.bf16(lp("linear_attn.in_proj_a.weight"), vec![HF_NV, HF_H], sd + 5, 0.2);
            t.bf16(lp("linear_attn.conv1d.weight"), vec![HF_CD, 1, HF_CK], sd + 6, 0.2);
            t.f32(lp("linear_attn.dt_bias"), vec![HF_NV], sd + 7, 0.2, 0.0);
            t.f32(lp("linear_attn.A_log"), vec![HF_NV], sd + 8, 0.4, -0.2);
            t.f32(lp("linear_attn.norm.weight"), vec![HF_DS], sd + 9, 0.1, 0.88);
            t.fp8_scalar(lp("linear_attn.out_proj"), HF_H, HF_VD, sd + 10, 0.009);
        } else {
            t.fp8_scalar(lp("self_attn.q_proj"), 2 * HF_NH * HF_HD, HF_H, sd + 2, 0.011);
            t.fp8_scalar(lp("self_attn.k_proj"), HF_NKV * HF_HD, HF_H, sd + 3, 0.012);
            t.fp8_scalar(lp("self_attn.v_proj"), HF_NKV * HF_HD, HF_H, sd + 4, 0.013);
            t.fp8_scalar(lp("self_attn.o_proj"), HF_H, HF_NH * HF_HD, sd + 5, 0.014);
            t.bf16(lp("self_attn.q_norm.weight"), vec![HF_HD], sd + 6, 0.12);
            t.bf16(lp("self_attn.k_norm.weight"), vec![HF_HD], sd + 7, 0.12);
        }
        t.bf16(lp("post_attention_layernorm.weight"), vec![HF_H], sd + 11, 0.12);
        // MoE MLP: NVFP4 routed (distinct per-expert global scales) + shared expert + BF16 router.
        t.bf16(lp("mlp.gate.weight"), vec![HF_EXPERTS, HF_H], sd + 12, 0.2);
        t.bf16(lp("mlp.shared_expert_gate.weight"), vec![1, HF_H], sd + 13, 0.2);
        t.nvfp4_modelopt(lp("mlp.shared_expert.gate_proj"), HF_SHEXP, HF_H, sd + 14, 0.0060);
        t.nvfp4_modelopt(lp("mlp.shared_expert.up_proj"), HF_SHEXP, HF_H, sd + 15, 0.0070);
        t.nvfp4_modelopt(lp("mlp.shared_expert.down_proj"), HF_H, HF_SHEXP, sd + 16, 0.0055);
        let gs_g = [0.0045f32, 0.0050, 0.0055, 0.0060];
        let gs_u = [0.0048f32, 0.0053, 0.0058, 0.0063];
        let gs_d = [0.0050f32, 0.0055, 0.0060, 0.0065];
        for e in 0..HF_EXPERTS {
            t.nvfp4_modelopt(lp(&format!("mlp.experts.{e}.gate_proj")), HF_INTER, HF_H, sd + 20 + e as u64, gs_g[e]);
            t.nvfp4_modelopt(lp(&format!("mlp.experts.{e}.up_proj")), HF_INTER, HF_H, sd + 30 + e as u64, gs_u[e]);
            t.nvfp4_modelopt(lp(&format!("mlp.experts.{e}.down_proj")), HF_H, HF_INTER, sd + 40 + e as u64, gs_d[e]);
        }
    }

    // Embedded MoE MTP (BF16, 3D `experts.{gate_up_proj,down_proj}`).
    let m = "mtp";
    t.bf16(format!("{m}.pre_fc_norm_embedding.weight"), vec![HF_H], 2001, 0.12);
    t.bf16(format!("{m}.pre_fc_norm_hidden.weight"), vec![HF_H], 2002, 0.12);
    t.bf16(format!("{m}.fc.weight"), vec![HF_H, 2 * HF_H], 2003, 0.05);
    t.bf16(format!("{m}.norm.weight"), vec![HF_H], 2004, 0.12);
    t.bf16(format!("{m}.layers.0.input_layernorm.weight"), vec![HF_H], 2005, 0.12);
    t.bf16(format!("{m}.layers.0.post_attention_layernorm.weight"), vec![HF_H], 2006, 0.12);
    t.bf16(format!("{m}.layers.0.self_attn.q_proj.weight"), vec![2 * HF_NH * HF_HD, HF_H], 2007, 0.03);
    t.bf16(format!("{m}.layers.0.self_attn.k_proj.weight"), vec![HF_NKV * HF_HD, HF_H], 2008, 0.03);
    t.bf16(format!("{m}.layers.0.self_attn.v_proj.weight"), vec![HF_NKV * HF_HD, HF_H], 2009, 0.03);
    t.bf16(format!("{m}.layers.0.self_attn.o_proj.weight"), vec![HF_H, HF_NH * HF_HD], 2010, 0.03);
    t.bf16(format!("{m}.layers.0.self_attn.q_norm.weight"), vec![HF_HD], 2011, 0.12);
    t.bf16(format!("{m}.layers.0.self_attn.k_norm.weight"), vec![HF_HD], 2012, 0.12);
    t.bf16(format!("{m}.layers.0.mlp.gate.weight"), vec![HF_EXPERTS, HF_H], 2013, 0.2);
    t.bf16(format!("{m}.layers.0.mlp.shared_expert_gate.weight"), vec![1, HF_H], 2014, 0.2);
    t.bf16(format!("{m}.layers.0.mlp.shared_expert.gate_proj.weight"), vec![HF_SHEXP, HF_H], 2015, 0.03);
    t.bf16(format!("{m}.layers.0.mlp.shared_expert.up_proj.weight"), vec![HF_SHEXP, HF_H], 2016, 0.03);
    t.bf16(format!("{m}.layers.0.mlp.shared_expert.down_proj.weight"), vec![HF_H, HF_SHEXP], 2017, 0.03);
    t.bf16(format!("{m}.layers.0.mlp.experts.gate_up_proj"), vec![HF_EXPERTS, 2 * HF_INTER, HF_H], 2018, 0.03);
    t.bf16(format!("{m}.layers.0.mlp.experts.down_proj"), vec![HF_EXPERTS, HF_H, HF_INTER], 2019, 0.03);

    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&hf_config_json(true))?)?;
    // Split across two shards listed in `model.safetensors.index.json`.
    let all = t.0;
    let mid = all.len() / 2;
    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";
    write_shard(&dir.join(shard1), &all[..mid])?;
    write_shard(&dir.join(shard2), &all[mid..])?;
    let mut wmap = serde_json::Map::new();
    for (n, _, _, _) in &all[..mid] {
        wmap.insert(n.clone(), serde_json::Value::String(shard1.to_string()));
    }
    for (n, _, _, _) in &all[mid..] {
        wmap.insert(n.clone(), serde_json::Value::String(shard2.to_string()));
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&serde_json::json!({ "metadata": {}, "weight_map": wmap }))?,
    )?;
    Ok(())
}

/// Dir B: `compressed-tensors` `qwen3_5` dense with per-channel FP8 attention/GDN/lm_head, NVFP4 dense
/// MLP (`weight_packed` + `weight_global_scale = [25000.0]`), and BF16 dense `mtp.*`.
fn build_dir_b_compressed_dense(dir: &Path) -> Result<()> {
    let mut t = Tlist::new();
    t.bf16("model.embed_tokens.weight".into(), vec![HF_VOCAB, HF_H], 301, 0.2);
    t.bf16("model.norm.weight".into(), vec![HF_H], 302, 0.12);
    t.fp8_per_channel("lm_head".into(), HF_VOCAB, HF_H, 303);

    for i in 0..HF_LAYERS {
        let lp = |s: &str| format!("model.layers.{i}.{s}");
        let sd = 3000 + (i as u64) * 500;
        t.bf16(lp("input_layernorm.weight"), vec![HF_H], sd + 1, 0.12);
        if i == 0 {
            t.fp8_per_channel(lp("linear_attn.in_proj_qkv"), HF_CD, HF_H, sd + 2);
            t.fp8_per_channel(lp("linear_attn.in_proj_z"), HF_VD, HF_H, sd + 3);
            t.bf16(lp("linear_attn.in_proj_b.weight"), vec![HF_NV, HF_H], sd + 4, 0.2);
            t.bf16(lp("linear_attn.in_proj_a.weight"), vec![HF_NV, HF_H], sd + 5, 0.2);
            t.bf16(lp("linear_attn.conv1d.weight"), vec![HF_CD, 1, HF_CK], sd + 6, 0.2);
            t.f32(lp("linear_attn.dt_bias"), vec![HF_NV], sd + 7, 0.2, 0.0);
            t.f32(lp("linear_attn.A_log"), vec![HF_NV], sd + 8, 0.4, -0.2);
            t.f32(lp("linear_attn.norm.weight"), vec![HF_DS], sd + 9, 0.1, 0.88);
            t.fp8_per_channel(lp("linear_attn.out_proj"), HF_H, HF_VD, sd + 10);
        } else {
            t.fp8_per_channel(lp("self_attn.q_proj"), 2 * HF_NH * HF_HD, HF_H, sd + 2);
            t.fp8_per_channel(lp("self_attn.k_proj"), HF_NKV * HF_HD, HF_H, sd + 3);
            t.fp8_per_channel(lp("self_attn.v_proj"), HF_NKV * HF_HD, HF_H, sd + 4);
            t.fp8_per_channel(lp("self_attn.o_proj"), HF_H, HF_NH * HF_HD, sd + 5);
            t.bf16(lp("self_attn.q_norm.weight"), vec![HF_HD], sd + 6, 0.12);
            t.bf16(lp("self_attn.k_norm.weight"), vec![HF_HD], sd + 7, 0.12);
        }
        t.bf16(lp("post_attention_layernorm.weight"), vec![HF_H], sd + 11, 0.12);
        // NVFP4 compressed-tensors dense MLP with `weight_global_scale = [25000.0]`.
        t.nvfp4_compressed(lp("mlp.gate_proj"), HF_INTER, HF_H, sd + 12, 25000.0);
        t.nvfp4_compressed(lp("mlp.up_proj"), HF_INTER, HF_H, sd + 13, 25000.0);
        t.nvfp4_compressed(lp("mlp.down_proj"), HF_H, HF_INTER, sd + 14, 25000.0);
    }

    // Dense BF16 MTP built as an exact mirror of the trunk head: `mtp.fc = [0 | I]`, zero attention `o_proj`
    // and zero `down_proj`, uniform `pre_fc_norm_hidden = 0`, `mtp.norm == model.norm` so the MTP logits
    // equal the trunk's next-token logits and the drafted token matches the HF reference's MTP draft.
    let model_norm_raw = t
        .0
        .iter()
        .find(|(n, _, _, _)| n == "model.norm.weight")
        .unwrap()
        .3
        .clone();
    t.bf16("mtp.pre_fc_norm_embedding.weight".into(), vec![HF_H], 4001, 0.12);
    t.bf16_vals("mtp.pre_fc_norm_hidden.weight".into(), &vec![0.0f32; HF_H]);
    let mut fc = vec![0.0f32; HF_H * 2 * HF_H];
    for r in 0..HF_H {
        fc[r * 2 * HF_H + HF_H + r] = 1.0;
    }
    t.bf16_dims_vals("mtp.fc.weight".into(), vec![HF_H, 2 * HF_H], &fc);
    t.bf16_raw("mtp.norm.weight".into(), vec![HF_H], model_norm_raw);
    t.bf16("mtp.layers.0.input_layernorm.weight".into(), vec![HF_H], 4002, 0.12);
    t.bf16("mtp.layers.0.post_attention_layernorm.weight".into(), vec![HF_H], 4003, 0.12);
    t.bf16("mtp.layers.0.self_attn.q_proj.weight".into(), vec![2 * HF_NH * HF_HD, HF_H], 4004, 0.03);
    t.bf16("mtp.layers.0.self_attn.k_proj.weight".into(), vec![HF_NKV * HF_HD, HF_H], 4005, 0.03);
    t.bf16("mtp.layers.0.self_attn.v_proj.weight".into(), vec![HF_NKV * HF_HD, HF_H], 4006, 0.03);
    t.bf16_dims_vals(
        "mtp.layers.0.self_attn.o_proj.weight".into(),
        vec![HF_H, HF_NH * HF_HD],
        &vec![0.0f32; HF_H * HF_NH * HF_HD],
    );
    t.bf16("mtp.layers.0.self_attn.q_norm.weight".into(), vec![HF_HD], 4007, 0.12);
    t.bf16("mtp.layers.0.self_attn.k_norm.weight".into(), vec![HF_HD], 4008, 0.12);
    t.bf16("mtp.layers.0.mlp.gate_proj.weight".into(), vec![HF_INTER, HF_H], 4009, 0.03);
    t.bf16("mtp.layers.0.mlp.up_proj.weight".into(), vec![HF_INTER, HF_H], 4010, 0.03);
    t.bf16_dims_vals(
        "mtp.layers.0.mlp.down_proj.weight".into(),
        vec![HF_H, HF_INTER],
        &vec![0.0f32; HF_H * HF_INTER],
    );

    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&hf_config_json(false))?)?;
    write_shard(&dir.join("model.safetensors"), &t.0)?;
    Ok(())
}

// ---- Standalone pure-Rust HF F32 reference (HF grouped GDN, `(1 + w)` RMSNorms, MTP layer) ----

#[derive(Clone)]
struct RMat {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
}
impl RMat {
    fn mv(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        for r in 0..self.rows {
            let row = &self.w[r * self.cols..(r + 1) * self.cols];
            let mut s = 0.0f64;
            for c in 0..self.cols {
                s += row[c] as f64 * x[c] as f64;
            }
            out[r] = s as f32;
        }
        out
    }
}

#[derive(Clone)]
enum RScale {
    Scalar(f32),
    PerChannel(Vec<f32>),
    Block { n_col_blocks: usize, vals: Vec<f32> },
}
impl RScale {
    fn at(&self, row: usize, col: usize) -> f32 {
        match self {
            RScale::Scalar(s) => *s,
            RScale::PerChannel(v) => v[row],
            RScale::Block { n_col_blocks, vals } => vals[(row / 128) * n_col_blocks + col / 128],
        }
    }
}

fn hf_raw(prefix: &str, logical: &str) -> String {
    match logical.strip_prefix("model.") {
        Some(rest) => format!("{prefix}{rest}"),
        None => logical.to_string(),
    }
}

fn decode_hf_nvfp4(bytes: &[u8], sbytes: &[u8], rows: usize, cols: usize, gs: f32) -> Vec<f32> {
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let b = bytes[r * (cols / 2) + c / 2];
            let nib = if c % 2 == 0 { b & 0x0F } else { b >> 4 };
            let sc = sbytes[r * (cols / 16) + c / 16] & 0x7F;
            out[r * cols + c] = E2M1[nib as usize] * fp8_e4m3_to_f32(sc) * gs;
        }
    }
    out
}

fn load_hf_scale(st: &Safetensors, name: &str, rows: usize, cols: usize) -> Result<RScale> {
    let v = st.info(name).with_context(|| format!("missing {name}"))?;
    let vals = st.read_f32(name)?;
    let sh = v.shape.as_slice();
    if sh.is_empty() || (sh.len() == 1 && sh[0] == 1) {
        Ok(RScale::Scalar(vals[0]))
    } else if (sh.len() == 1 && sh[0] == rows) || (sh.len() == 2 && sh[0] == rows && sh[1] == 1) {
        Ok(RScale::PerChannel(vals))
    } else {
        assert_eq!(sh.len(), 2, "{name}: unexpected scale shape {sh:?}");
        let n_cb = cols.div_ceil(128);
        assert_eq!(sh, &[rows.div_ceil(128), n_cb], "{name}: unexpected block scale shape");
        Ok(RScale::Block { n_col_blocks: n_cb, vals })
    }
}

fn load_hf_mat(st: &Safetensors, prefix: &str, logical: &str, rows: usize, cols: usize) -> Result<RMat> {
    let hp = hf_raw(prefix, logical);
    let packed = format!("{hp}.weight_packed");
    if st.has(&packed) {
        let (v, bytes) = st.raw(&packed)?;
        assert_eq!(v.dtype, SfDtype::U8);
        let (_, sbytes) = st.raw(&format!("{hp}.weight_scale"))?;
        let gs = 1.0f32 / st.read_f32(&format!("{hp}.weight_global_scale"))?[0];
        return Ok(RMat { rows, cols, w: decode_hf_nvfp4(bytes, sbytes, rows, cols, gs) });
    }
    let wname = format!("{hp}.weight");
    let (v, bytes) = st.raw(&wname)?;
    match v.dtype {
        SfDtype::U8 => {
            let (_, sbytes) = st.raw(&format!("{hp}.weight_scale"))?;
            let gs = st.read_f32(&format!("{hp}.weight_scale_2"))?[0];
            Ok(RMat { rows, cols, w: decode_hf_nvfp4(bytes, sbytes, rows, cols, gs) })
        }
        SfDtype::F8E4M3 => {
            let sname = format!("{hp}.weight_scale");
            let scale = if st.has(&sname) { Some(load_hf_scale(st, &sname, rows, cols)?) } else { None };
            let mut w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let s = scale.as_ref().map(|s| s.at(r, c)).unwrap_or(1.0);
                    w[r * cols + c] = fp8_e4m3_to_f32(bytes[r * cols + c]) * s;
                }
            }
            Ok(RMat { rows, cols, w })
        }
        SfDtype::Bf16 => Ok(RMat {
            rows,
            cols,
            w: bytes.chunks_exact(2).map(|ch| half::bf16::from_le_bytes([ch[0], ch[1]]).to_f32()).collect(),
        }),
        SfDtype::F16 => Ok(RMat {
            rows,
            cols,
            w: bytes.chunks_exact(2).map(|ch| half::f16::from_le_bytes([ch[0], ch[1]]).to_f32()).collect(),
        }),
        SfDtype::F32 => Ok(RMat {
            rows,
            cols,
            w: bytes.chunks_exact(4).map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])).collect(),
        }),
        other => panic!("{wname}: unexpected HF dtype {other:?}"),
    }
}

fn fold_one(vals: Vec<f32>) -> Vec<f32> {
    vals.into_iter().map(|w| (1.0f64 + w as f64) as f32).collect()
}

#[derive(Clone)]
struct RefFullAttn {
    q: RMat,
    k: RMat,
    v: RMat,
    o: RMat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

#[derive(Clone)]
enum RefAttn {
    Gdn {
        qkv: RMat,
        z: RMat,
        beta: RMat,
        alpha: RMat,
        conv_w: Vec<f32>,
        dt_bias: Vec<f32>,
        a_log: Vec<f32>,
        norm_w: Vec<f32>,
        out_proj: RMat,
    },
    Full(RefFullAttn),
}

#[derive(Clone)]
enum RefFfn {
    Dense { gate: RMat, up: RMat, down: RMat },
    Moe {
        router: RMat,
        experts_g: Vec<RMat>,
        experts_u: Vec<RMat>,
        experts_d: Vec<RMat>,
        shared_g: RMat,
        shared_u: RMat,
        shared_d: RMat,
        shared_gate: Vec<f32>,
    },
}

#[derive(Clone)]
struct RefLayer {
    attn_norm: Vec<f32>,
    attn: RefAttn,
    post_norm: Vec<f32>,
    ffn: RefFfn,
}

#[derive(Clone)]
struct RefMtp {
    pre_norm_embed: Vec<f32>,
    pre_norm_hidden: Vec<f32>,
    fc: RMat,
    norm: Vec<f32>,
    attn_norm: Vec<f32>,
    attn: RefFullAttn,
    post_norm: Vec<f32>,
    ffn: RefFfn,
    kv: (Vec<Vec<f32>>, Vec<Vec<f32>>),
}

struct HfRef {
    embed: Vec<f32>,
    norm_w: Vec<f32>,
    lm_head: RMat,
    layers: Vec<RefLayer>,
    gdn_state: Vec<Vec<f32>>,
    gdn_conv: Vec<Vec<f32>>,
    attn_kv: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    mtp: Option<RefMtp>,
}

fn rms_norm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = ((ss / x.len() as f64) + eps as f64).sqrt().recip() as f32;
    x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
}

fn silu_ref(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn softplus_ref(v: f32) -> f32 {
    if v > 20.0 { v } else { (1.0 + v.exp()).ln() }
}

fn rope_ref(v: &mut [f32], pos: usize, n_rot: usize, base: f32) {
    let half = n_rot / 2;
    for pair in 0..half {
        let freq = (base as f64).powf(-2.0 * pair as f64 / n_rot as f64);
        let ang = pos as f64 * freq;
        let (s, c) = (ang.sin(), ang.cos());
        let x0 = v[pair] as f64;
        let x1 = v[pair + half] as f64;
        v[pair] = (x0 * c - x1 * s) as f32;
        v[pair + half] = (x0 * s + x1 * c) as f32;
    }
}

fn argmax_ref(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

fn full_attn_ref(
    xn: &[f32],
    pos: usize,
    a: &RefFullAttn,
    kv: &mut (Vec<Vec<f32>>, Vec<Vec<f32>>),
) -> Vec<f32> {
    let qg = a.q.mv(xn);
    let mut k = a.k.mv(xn);
    let v = a.v.mv(xn);
    let mut q = vec![0.0f32; HF_NH * HF_HD];
    let mut gate = vec![0.0f32; HF_NH * HF_HD];
    for hi in 0..HF_NH {
        let mut qh = rms_norm_ref(&qg[hi * 2 * HF_HD..hi * 2 * HF_HD + HF_HD], &a.q_norm, HF_RMS_EPS);
        rope_ref(&mut qh, pos, HF_ROPE_DIMS, HF_ROPE_THETA);
        q[hi * HF_HD..(hi + 1) * HF_HD].copy_from_slice(&qh);
        gate[hi * HF_HD..(hi + 1) * HF_HD].copy_from_slice(&qg[hi * 2 * HF_HD + HF_HD..(hi + 1) * 2 * HF_HD]);
    }
    for kh in 0..HF_NKV {
        let mut kh_v = rms_norm_ref(&k[kh * HF_HD..(kh + 1) * HF_HD], &a.k_norm, HF_RMS_EPS);
        rope_ref(&mut kh_v, pos, HF_ROPE_DIMS, HF_ROPE_THETA);
        k[kh * HF_HD..(kh + 1) * HF_HD].copy_from_slice(&kh_v);
    }
    kv.0.push(k);
    kv.1.push(v);
    let t_len = kv.0.len();
    let gqa = HF_NH / HF_NKV;
    let scale = (HF_HD as f64).sqrt().recip();
    let mut attn_out = vec![0.0f32; HF_NH * HF_HD];
    for hi in 0..HF_NH {
        let kh = hi / gqa;
        let mut scores = vec![0.0f64; t_len];
        let mut mx = f64::NEG_INFINITY;
        for p in 0..t_len {
            let mut d = 0.0f64;
            for j in 0..HF_HD {
                d += q[hi * HF_HD + j] as f64 * kv.0[p][kh * HF_HD + j] as f64;
            }
            scores[p] = d * scale;
            mx = mx.max(scores[p]);
        }
        let mut denom = 0.0f64;
        for s in &mut scores {
            *s = (*s - mx).exp();
            denom += *s;
        }
        for j in 0..HF_HD {
            let mut acc = 0.0f64;
            for p in 0..t_len {
                acc += (scores[p] / denom) * kv.1[p][kh * HF_HD + j] as f64;
            }
            let gsig = 1.0 / (1.0 + (-gate[hi * HF_HD + j]).exp());
            attn_out[hi * HF_HD + j] = (acc as f32) * gsig;
        }
    }
    a.o.mv(&attn_out)
}

fn ffn_ref(ffn: &RefFfn, x: &[f32]) -> Vec<f32> {
    match ffn {
        RefFfn::Dense { gate, up, down } => {
            let g = gate.mv(x);
            let u = up.mv(x);
            let mid: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu_ref(a) * b).collect();
            down.mv(&mid)
        }
        RefFfn::Moe { router, experts_g, experts_u, experts_d, shared_g, shared_u, shared_d, shared_gate } => {
            let logits = router.mv(x);
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = logits.iter().map(|&v| ((v - mx) as f64).exp()).collect();
            let sum: f64 = exps.iter().sum();
            let probs: Vec<f64> = exps.iter().map(|&v| v / sum).collect();
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            let top = &order[..HF_TOPK];
            let top_sum: f64 = top.iter().map(|&e| probs[e]).sum();
            let mut acc = vec![0.0f32; HF_H];
            for &e in top {
                let w = (probs[e] / top_sum) as f32;
                let g = experts_g[e].mv(x);
                let u = experts_u[e].mv(x);
                let mid: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu_ref(a) * b).collect();
                let d = experts_d[e].mv(&mid);
                for i in 0..HF_H {
                    acc[i] += d[i] * w;
                }
            }
            let sg = shared_g.mv(x);
            let su = shared_u.mv(x);
            let smid: Vec<f32> = sg.iter().zip(&su).map(|(&a, &b)| silu_ref(a) * b).collect();
            let sd = shared_d.mv(&smid);
            let dot: f32 = x.iter().zip(shared_gate.iter()).map(|(&a, &b)| a * b).sum();
            let sh_gate = 1.0 / (1.0 + (-dot).exp());
            for i in 0..HF_H {
                acc[i] += sd[i] * sh_gate;
            }
            acc
        }
    }
}

impl HfRef {
    fn load(dir: &Path, prefix: &'static str, moe: bool) -> Result<Self> {
        let st = Safetensors::open_dir(dir)?;
        let embed = st.read_f32(&hf_raw(prefix, "model.embed_tokens.weight"))?;
        let norm_w = fold_one(st.read_f32(&hf_raw(prefix, "model.norm.weight"))?);
        let lm_head = load_hf_mat(&st, prefix, "lm_head", HF_VOCAB, HF_H)?;
        let mut layers = Vec::new();
        for i in 0..HF_LAYERS {
            let lp = |s: &str| format!("model.layers.{i}.{s}");
            let attn_norm = fold_one(st.read_f32(&hf_raw(prefix, &lp("input_layernorm.weight")))?);
            let post_norm = fold_one(st.read_f32(&hf_raw(prefix, &lp("post_attention_layernorm.weight")))?);
            let attn = if i == 0 {
                RefAttn::Gdn {
                    qkv: load_hf_mat(&st, prefix, &lp("linear_attn.in_proj_qkv"), HF_CD, HF_H)?,
                    z: load_hf_mat(&st, prefix, &lp("linear_attn.in_proj_z"), HF_VD, HF_H)?,
                    beta: load_hf_mat(&st, prefix, &lp("linear_attn.in_proj_b"), HF_NV, HF_H)?,
                    alpha: load_hf_mat(&st, prefix, &lp("linear_attn.in_proj_a"), HF_NV, HF_H)?,
                    conv_w: st.read_f32(&hf_raw(prefix, &lp("linear_attn.conv1d.weight")))?,
                    dt_bias: st.read_f32(&hf_raw(prefix, &lp("linear_attn.dt_bias")))?,
                    a_log: st.read_f32(&hf_raw(prefix, &lp("linear_attn.A_log")))?,
                    norm_w: st.read_f32(&hf_raw(prefix, &lp("linear_attn.norm.weight")))?,
                    out_proj: load_hf_mat(&st, prefix, &lp("linear_attn.out_proj"), HF_H, HF_VD)?,
                }
            } else {
                RefAttn::Full(RefFullAttn {
                    q: load_hf_mat(&st, prefix, &lp("self_attn.q_proj"), 2 * HF_NH * HF_HD, HF_H)?,
                    k: load_hf_mat(&st, prefix, &lp("self_attn.k_proj"), HF_NKV * HF_HD, HF_H)?,
                    v: load_hf_mat(&st, prefix, &lp("self_attn.v_proj"), HF_NKV * HF_HD, HF_H)?,
                    o: load_hf_mat(&st, prefix, &lp("self_attn.o_proj"), HF_H, HF_NH * HF_HD)?,
                    q_norm: fold_one(st.read_f32(&hf_raw(prefix, &lp("self_attn.q_norm.weight")))?),
                    k_norm: fold_one(st.read_f32(&hf_raw(prefix, &lp("self_attn.k_norm.weight")))?),
                })
            };
            let ffn = if moe {
                let lp_e = |s: &str| format!("model.layers.{i}.{s}");
                let mut eg = Vec::new();
                let mut eu = Vec::new();
                let mut ed = Vec::new();
                for e in 0..HF_EXPERTS {
                    eg.push(load_hf_mat(&st, prefix, &lp_e(&format!("mlp.experts.{e}.gate_proj")), HF_INTER, HF_H)?);
                    eu.push(load_hf_mat(&st, prefix, &lp_e(&format!("mlp.experts.{e}.up_proj")), HF_INTER, HF_H)?);
                    ed.push(load_hf_mat(&st, prefix, &lp_e(&format!("mlp.experts.{e}.down_proj")), HF_H, HF_INTER)?);
                }
                RefFfn::Moe {
                    router: load_hf_mat(&st, prefix, &lp("mlp.gate"), HF_EXPERTS, HF_H)?,
                    experts_g: eg,
                    experts_u: eu,
                    experts_d: ed,
                    shared_g: load_hf_mat(&st, prefix, &lp("mlp.shared_expert.gate_proj"), HF_SHEXP, HF_H)?,
                    shared_u: load_hf_mat(&st, prefix, &lp("mlp.shared_expert.up_proj"), HF_SHEXP, HF_H)?,
                    shared_d: load_hf_mat(&st, prefix, &lp("mlp.shared_expert.down_proj"), HF_H, HF_SHEXP)?,
                    shared_gate: st.read_f32(&hf_raw(prefix, &lp("mlp.shared_expert_gate.weight")))?,
                }
            } else {
                RefFfn::Dense {
                    gate: load_hf_mat(&st, prefix, &lp("mlp.gate_proj"), HF_INTER, HF_H)?,
                    up: load_hf_mat(&st, prefix, &lp("mlp.up_proj"), HF_INTER, HF_H)?,
                    down: load_hf_mat(&st, prefix, &lp("mlp.down_proj"), HF_H, HF_INTER)?,
                }
            };
            layers.push(RefLayer { attn_norm, attn, post_norm, ffn });
        }
        let mtp = if st.has("mtp.fc.weight") || st.has("mtp.fc.weight_packed") {
            let m = "mtp.layers.0";
            let attn = RefFullAttn {
                q: load_hf_mat(&st, prefix, &format!("{m}.self_attn.q_proj"), 2 * HF_NH * HF_HD, HF_H)?,
                k: load_hf_mat(&st, prefix, &format!("{m}.self_attn.k_proj"), HF_NKV * HF_HD, HF_H)?,
                v: load_hf_mat(&st, prefix, &format!("{m}.self_attn.v_proj"), HF_NKV * HF_HD, HF_H)?,
                o: load_hf_mat(&st, prefix, &format!("{m}.self_attn.o_proj"), HF_H, HF_NH * HF_HD)?,
                q_norm: fold_one(st.read_f32(&format!("{m}.self_attn.q_norm.weight"))?),
                k_norm: fold_one(st.read_f32(&format!("{m}.self_attn.k_norm.weight"))?),
            };
            let ffn = if moe {
                let stacked = [format!("{m}.mlp.experts.gate_up_proj"), format!("{m}.mlp.experts.gate_up_proj.weight")]
                    .into_iter()
                    .find(|n| st.has(n));
                let (eg, eu, ed) = if let Some(gu_name) = stacked {
                    let gu = st.read_f32(&gu_name)?;
                    let dn = st.read_f32(&gu_name.replace("gate_up_proj", "down_proj"))?;
                    let mut eg = Vec::new();
                    let mut eu = Vec::new();
                    let mut ed = Vec::new();
                    for e in 0..HF_EXPERTS {
                        let mut gw = vec![0.0f32; HF_INTER * HF_H];
                        let mut uw = vec![0.0f32; HF_INTER * HF_H];
                        for r in 0..HF_INTER {
                            let go = e * (2 * HF_INTER) * HF_H + r * HF_H;
                            let uo = e * (2 * HF_INTER) * HF_H + (HF_INTER + r) * HF_H;
                            gw[r * HF_H..(r + 1) * HF_H].copy_from_slice(&gu[go..go + HF_H]);
                            uw[r * HF_H..(r + 1) * HF_H].copy_from_slice(&gu[uo..uo + HF_H]);
                        }
                        let mut dw = vec![0.0f32; HF_H * HF_INTER];
                        for r in 0..HF_H {
                            let off = e * HF_H * HF_INTER + r * HF_INTER;
                            dw[r * HF_INTER..(r + 1) * HF_INTER].copy_from_slice(&dn[off..off + HF_INTER]);
                        }
                        eg.push(RMat { rows: HF_INTER, cols: HF_H, w: gw });
                        eu.push(RMat { rows: HF_INTER, cols: HF_H, w: uw });
                        ed.push(RMat { rows: HF_H, cols: HF_INTER, w: dw });
                    }
                    (eg, eu, ed)
                } else {
                    let mut eg = Vec::new();
                    let mut eu = Vec::new();
                    let mut ed = Vec::new();
                    for e in 0..HF_EXPERTS {
                        eg.push(load_hf_mat(&st, prefix, &format!("{m}.mlp.experts.{e}.gate_proj"), HF_INTER, HF_H)?);
                        eu.push(load_hf_mat(&st, prefix, &format!("{m}.mlp.experts.{e}.up_proj"), HF_INTER, HF_H)?);
                        ed.push(load_hf_mat(&st, prefix, &format!("{m}.mlp.experts.{e}.down_proj"), HF_H, HF_INTER)?);
                    }
                    (eg, eu, ed)
                };
                RefFfn::Moe {
                    router: load_hf_mat(&st, prefix, &format!("{m}.mlp.gate"), HF_EXPERTS, HF_H)?,
                    experts_g: eg,
                    experts_u: eu,
                    experts_d: ed,
                    shared_g: load_hf_mat(&st, prefix, &format!("{m}.mlp.shared_expert.gate_proj"), HF_SHEXP, HF_H)?,
                    shared_u: load_hf_mat(&st, prefix, &format!("{m}.mlp.shared_expert.up_proj"), HF_SHEXP, HF_H)?,
                    shared_d: load_hf_mat(&st, prefix, &format!("{m}.mlp.shared_expert.down_proj"), HF_H, HF_SHEXP)?,
                    shared_gate: st.read_f32(&format!("{m}.mlp.shared_expert_gate.weight"))?,
                }
            } else {
                RefFfn::Dense {
                    gate: load_hf_mat(&st, prefix, &format!("{m}.mlp.gate_proj"), HF_INTER, HF_H)?,
                    up: load_hf_mat(&st, prefix, &format!("{m}.mlp.up_proj"), HF_INTER, HF_H)?,
                    down: load_hf_mat(&st, prefix, &format!("{m}.mlp.down_proj"), HF_H, HF_INTER)?,
                }
            };
            Some(RefMtp {
                pre_norm_embed: fold_one(st.read_f32("mtp.pre_fc_norm_embedding.weight")?),
                pre_norm_hidden: fold_one(st.read_f32("mtp.pre_fc_norm_hidden.weight")?),
                fc: load_hf_mat(&st, prefix, "mtp.fc", HF_H, 2 * HF_H)?,
                norm: fold_one(st.read_f32("mtp.norm.weight")?),
                attn_norm: fold_one(st.read_f32(&format!("{m}.input_layernorm.weight"))?),
                attn,
                post_norm: fold_one(st.read_f32(&format!("{m}.post_attention_layernorm.weight"))?),
                ffn,
                kv: (Vec::new(), Vec::new()),
            })
        } else {
            None
        };
        let n_gdn = layers.iter().filter(|l| matches!(l.attn, RefAttn::Gdn { .. })).count();
        let n_attn = layers.len() - n_gdn;
        Ok(Self {
            embed,
            norm_w,
            lm_head,
            layers,
            gdn_state: vec![vec![0.0f32; HF_NV * HF_DS * HF_DS]; n_gdn],
            gdn_conv: vec![vec![0.0f32; (HF_CK - 1) * HF_CD]; n_gdn],
            attn_kv: vec![(Vec::new(), Vec::new()); n_attn],
            mtp,
        })
    }

    fn reset(&mut self) {
        for s in &mut self.gdn_state {
            s.fill(0.0);
        }
        for c in &mut self.gdn_conv {
            c.fill(0.0);
        }
        for kv in &mut self.attn_kv {
            kv.0.clear();
            kv.1.clear();
        }
        if let Some(m) = &mut self.mtp {
            m.kv.0.clear();
            m.kv.1.clear();
        }
    }

    fn step_trunk(&mut self, tok: u32, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let Self { embed, norm_w, lm_head, layers, gdn_state, gdn_conv, attn_kv, .. } = self;
        let mut h = embed[tok as usize * HF_H..(tok as usize + 1) * HF_H].to_vec();
        let mut gdn_idx = 0usize;
        let mut attn_idx = 0usize;
        for layer in layers.iter() {
            let xn = rms_norm_ref(&h, &layer.attn_norm, HF_RMS_EPS);
            let sub = match &layer.attn {
                RefAttn::Gdn { qkv, z, beta, alpha, conv_w, dt_bias, a_log, norm_w: lnorm, out_proj } => {
                    let gi = gdn_idx;
                    gdn_idx += 1;
                    let qkv_raw = qkv.mv(&xn);
                    let zv = z.mv(&xn);
                    let beta_raw = beta.mv(&xn);
                    let alpha_raw = alpha.mv(&xn);
                    let hist = &mut gdn_conv[gi];
                    let mut conv_out = vec![0.0f32; HF_CD];
                    for ch in 0..HF_CD {
                        let mut acc = 0.0f32;
                        for k in 0..HF_CK - 1 {
                            acc += hist[k * HF_CD + ch] * conv_w[ch * HF_CK + k];
                        }
                        acc += qkv_raw[ch] * conv_w[ch * HF_CK + (HF_CK - 1)];
                        conv_out[ch] = silu_ref(acc);
                    }
                    for k in 0..HF_CK - 2 {
                        let (dst, src) = hist.split_at_mut((k + 1) * HF_CD);
                        dst[k * HF_CD..(k + 1) * HF_CD].copy_from_slice(&src[..HF_CD]);
                    }
                    hist[(HF_CK - 2) * HF_CD..(HF_CK - 1) * HF_CD].copy_from_slice(&qkv_raw);
                    for hk in 0..HF_NK {
                        for base in [hk * HF_DS, HF_KD + hk * HF_DS] {
                            let ss: f64 = conv_out[base..base + HF_DS]
                                .iter()
                                .map(|&v| (v as f64) * (v as f64))
                                .sum();
                            let inv = (ss + HF_RMS_EPS as f64).sqrt().recip() as f32;
                            for d in 0..HF_DS {
                                conv_out[base + d] *= inv;
                            }
                        }
                    }
                    let rep = HF_NV / HF_NK;
                    let scale = (HF_DS as f32).sqrt().recip();
                    let mut gdn_out = vec![0.0f32; HF_NV * HF_DS];
                    let state = &mut gdn_state[gi];
                    for hv in 0..HF_NV {
                        let hk = hv / rep;
                        let decay = (-(a_log[hv] as f64).exp()
                            * softplus_ref(alpha_raw[hv] + dt_bias[hv]) as f64)
                            .exp() as f32;
                        let beta_g = 1.0 / (1.0 + (-beta_raw[hv]).exp());
                        let qh = &conv_out[hk * HF_DS..(hk + 1) * HF_DS];
                        let kh = &conv_out[HF_KD + hk * HF_DS..HF_KD + (hk + 1) * HF_DS];
                        let vh = &conv_out[2 * HF_KD + hv * HF_DS..2 * HF_KD + (hv + 1) * HF_DS];
                        let sb = hv * HF_DS * HF_DS;
                        for j in 0..HF_DS {
                            let row = &mut state[sb + j * HF_DS..sb + (j + 1) * HF_DS];
                            let mut dot_k = 0.0f64;
                            for i in 0..HF_DS {
                                row[i] *= decay;
                                dot_k += row[i] as f64 * kh[i] as f64;
                            }
                            let delta = (vh[j] - dot_k as f32) * beta_g;
                            let mut dot_q = 0.0f64;
                            for i in 0..HF_DS {
                                row[i] += kh[i] * delta;
                                dot_q += row[i] as f64 * qh[i] as f64;
                            }
                            gdn_out[hv * HF_DS + j] = (dot_q as f32) * scale;
                        }
                        let normed = rms_norm_ref(&gdn_out[hv * HF_DS..(hv + 1) * HF_DS], lnorm, HF_RMS_EPS);
                        for j in 0..HF_DS {
                            gdn_out[hv * HF_DS + j] = normed[j] * silu_ref(zv[hv * HF_DS + j]);
                        }
                    }
                    out_proj.mv(&gdn_out)
                }
                RefAttn::Full(a) => {
                    let ai = attn_idx;
                    attn_idx += 1;
                    full_attn_ref(&xn, pos, a, &mut attn_kv[ai])
                }
            };
            for i in 0..HF_H {
                h[i] += sub[i];
            }
            let fn_x = rms_norm_ref(&h, &layer.post_norm, HF_RMS_EPS);
            let fo = ffn_ref(&layer.ffn, &fn_x);
            for i in 0..HF_H {
                h[i] += fo[i];
            }
        }
        let hn = rms_norm_ref(&h, norm_w, HF_RMS_EPS);
        (lm_head.mv(&hn), h)
    }

    fn mtp_forward(&mut self, tok_embed: &[f32], h_src: &[f32], pos: usize) -> Vec<f32> {
        let Self { mtp, lm_head, .. } = self;
        let m = mtp.as_mut().expect("MTP present");
        let xe = rms_norm_ref(tok_embed, &m.pre_norm_embed, HF_RMS_EPS);
        let xh = rms_norm_ref(h_src, &m.pre_norm_hidden, HF_RMS_EPS);
        let mut cat = Vec::with_capacity(2 * HF_H);
        cat.extend_from_slice(&xe);
        cat.extend_from_slice(&xh);
        let eh = m.fc.mv(&cat);
        let xn = rms_norm_ref(&eh, &m.attn_norm, HF_RMS_EPS);
        let ao = full_attn_ref(&xn, pos, &m.attn, &mut m.kv);
        let mut hm = vec![0.0f32; HF_H];
        for i in 0..HF_H {
            hm[i] = eh[i] + ao[i];
        }
        let fx = rms_norm_ref(&hm, &m.post_norm, HF_RMS_EPS);
        let fo = ffn_ref(&m.ffn, &fx);
        for i in 0..HF_H {
            hm[i] += fo[i];
        }
        let hn = rms_norm_ref(&hm, &m.norm, HF_RMS_EPS);
        lm_head.mv(&hn)
    }

    fn logits_seq(&mut self, ids: &[u32]) -> Vec<Vec<f32>> {
        self.reset();
        ids.iter().enumerate().map(|(pos, &tok)| self.step_trunk(tok, pos).0).collect()
    }

    fn greedy_from(&mut self, prompt: &[u32], n: usize) -> Vec<u32> {
        self.reset();
        let mut last = Vec::new();
        let mut pos = 0usize;
        for &tok in prompt {
            last = self.step_trunk(tok, pos).0;
            pos += 1;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let t = argmax_ref(&last);
            out.push(t);
            last = self.step_trunk(t, pos).0;
            pos += 1;
        }
        out
    }

    fn embed_row(&self, tok: u32) -> Vec<f32> {
        self.embed[tok as usize * HF_H..(tok as usize + 1) * HF_H].to_vec()
    }

    /// `(first trunk greedy token after prompt, HF MTP draft token for that step)`.
    fn first_mtp_draft(&mut self, prompt: &[u32]) -> (u32, u32) {
        self.reset();
        let mut hiddens = Vec::with_capacity(prompt.len());
        let mut last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            let (l, h) = self.step_trunk(tok, pos);
            hiddens.push(h);
            last = l;
        }
        let cur = argmax_ref(&last);
        let n = prompt.len();
        for j in 0..n - 1 {
            let e = self.embed_row(prompt[j + 1]);
            let _ = self.mtp_forward(&e, &hiddens[j], j);
        }
        let e = self.embed_row(cur);
        let draft_logits = self.mtp_forward(&e, &hiddens[n - 1], n - 1);
        (cur, argmax_ref(&draft_logits))
    }
}

// ---- Sidecar / GGUF cache inspection helpers ----

fn dequant_sidecar_entry(sc: &sidecar::Sidecar, g: &gguf::Gguf, name: &str) -> Result<Vec<f32>> {
    let e = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
    let be = e.canonical.block_elems() as usize;
    let bb = e.canonical.block_bytes() as usize;
    let mut out = vec![0.0f32; e.n_blocks as usize * be];
    let mut codes = sc.codes(e);
    let mut params = sc.params(e);
    let mut blk = vec![0u8; bb];
    for b in 0..e.n_blocks as usize {
        for (stream, start, len) in quant::segments(e.canonical) {
            let (s, l) = (*start as usize, *len as usize);
            if *stream == quant::STREAM_CODES {
                blk[s..s + l].copy_from_slice(&codes[..l]);
                codes = &codes[l..];
            } else {
                blk[s..s + l].copy_from_slice(&params[..l]);
                params = &params[l..];
            }
        }
        dequant_block(e.canonical, &blk, &mut out[b * be..(b + 1) * be]);
    }
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    if t.ty == Some(gguf::GgufType::Nvfp4) {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let sname = format!("{stem}.scale");
        let sb = g.tensor_bytes(&sname)?;
        let scales: Vec<f32> = sb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(!scales.is_empty(), "{name}: empty NVFP4 .scale");
        if scales.len() > 1 {
            let per_expert = t.dims[0] as usize * t.dims[1] as usize;
            assert_eq!(scales.len(), out.len() / per_expert, "{name}: .scale len vs experts");
            for (i, v) in out.iter_mut().enumerate() {
                *v *= scales[i / per_expert];
            }
        } else {
            let s = scales[0];
            for v in out.iter_mut() {
                *v *= s;
            }
        }
    }
    Ok(out)
}

fn gdn_hf_from_gguf(hv_gguf: usize) -> usize {
    let rep = HF_NV / HF_NK;
    let hk = hv_gguf % HF_NK;
    let r = hv_gguf / HF_NK;
    hk * rep + r
}

fn permute_rows_mat(m: &RMat, src_rows: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src_rows.len() * m.cols);
    for &r in src_rows {
        out.extend_from_slice(&m.w[r * m.cols..(r + 1) * m.cols]);
    }
    out
}

fn gdn_head_src_rows() -> Vec<usize> {
    (0..HF_NV).map(gdn_hf_from_gguf).collect()
}

fn gdn_qkv_src_rows() -> Vec<usize> {
    let mut rows: Vec<usize> = (0..2 * HF_KD).collect();
    for hv in 0..HF_NV {
        let s = gdn_hf_from_gguf(hv);
        for j in 0..HF_DS {
            rows.push(2 * HF_KD + s * HF_DS + j);
        }
    }
    rows
}

fn gdn_z_src_rows() -> Vec<usize> {
    let mut rows = Vec::with_capacity(HF_VD);
    for hv in 0..HF_NV {
        let s = gdn_hf_from_gguf(hv);
        for j in 0..HF_DS {
            rows.push(s * HF_DS + j);
        }
    }
    rows
}

fn gdn_out_col_permuted(m: &RMat) -> Vec<f32> {
    let mut out = vec![0.0f32; m.rows * m.cols];
    for r in 0..m.rows {
        for c in 0..m.cols {
            let src = gdn_hf_from_gguf(c / HF_DS) * HF_DS + (c % HF_DS);
            out[r * m.cols + c] = m.w[r * m.cols + src];
        }
    }
    out
}

fn assert_flat_close(label: &str, actual: &[f32], expected: &[f32], tol_frac_of_max: f32, min_cos: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: len {} vs {}", actual.len(), expected.len());
    let max_exp = expected.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
    let mut md = 0.0f32;
    for (a, e) in actual.iter().zip(expected) {
        md = md.max((a - e).abs());
    }
    assert!(
        md <= tol_frac_of_max * max_exp + 1e-7,
        "{label}: max_abs_diff {md} > {tol_frac_of_max} * {max_exp}"
    );
    let norm_exp = expected.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if min_cos > 0.0 && norm_exp > 1e-6 {
        let (c, _) = cosine(actual, expected);
        assert!(c >= min_cos, "{label}: cos {c:.6} < {min_cos}");
    }
}

fn read_gguf_f32(g: &gguf::Gguf, name: &str) -> Result<Vec<f32>> {
    let b = g.tensor_bytes(name)?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn expected_nvfp4_gs(g: &gguf::Gguf, weight_name: &str) -> Result<Vec<f32>> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    read_gguf_f32(g, &format!("{stem}.scale"))
}

fn check_dir_a_cache(g: &gguf::Gguf, sc: &sidecar::Sidecar, bf16_mtp: bool, st: &Safetensors) -> Result<()> {
    assert_eq!(g.meta.get_str("general.architecture"), Some("qwen35moe"));
    assert_eq!(g.meta.get_u32("qwen35moe.block_count"), Some(3));
    assert_eq!(g.meta.get_u32("qwen35moe.nextn_predict_layers"), Some(1));
    assert_eq!(g.meta.get_u32("qwen35moe.expert_count"), Some(HF_EXPERTS as u32));
    // Embed exact BF16 copy.
    let emb_expected = st.raw("model.language_model.embed_tokens.weight")?.1;
    assert_eq!(g.tensor_bytes("token_embd.weight")?, emb_expected, "token_embd.weight mismatch");
    // `(1 + w)` folding on `input_layernorm` vs unshifted `linear_attn.norm`.
    let in_ln = fold_one(st.read_f32("model.language_model.layers.0.input_layernorm.weight")?);
    assert_flat_close("blk.0.attn_norm.weight", &read_gguf_f32(g, "blk.0.attn_norm.weight")?, &in_ln, 1e-6, 0.0);
    let lnorm = st.read_f32("model.language_model.layers.0.linear_attn.norm.weight")?;
    assert_flat_close("blk.0.ssm_norm.weight", &read_gguf_f32(g, "blk.0.ssm_norm.weight")?, &lnorm, 1e-6, 0.0);
    // `ssm_a = -exp(A_log)` with GDN V-head permutation; `ssm_conv1d` channel permutation.
    let a_log = st.read_f32("model.language_model.layers.0.linear_attn.A_log")?;
    let exp_a: Vec<f32> = (0..HF_NV).map(|hv| (-(a_log[gdn_hf_from_gguf(hv)] as f64).exp()) as f32).collect();
    assert_flat_close("blk.0.ssm_a", &read_gguf_f32(g, "blk.0.ssm_a")?, &exp_a, 1e-6, 0.0);
    let conv_w = st.read_f32("model.language_model.layers.0.linear_attn.conv1d.weight")?;
    let mut exp_conv = Vec::with_capacity(HF_CD * HF_CK);
    for c in 0..HF_CD {
        let src = if c < 2 * HF_KD {
            c
        } else {
            let v = c - 2 * HF_KD;
            2 * HF_KD + gdn_hf_from_gguf(v / HF_DS) * HF_DS + (v % HF_DS)
        };
        exp_conv.extend_from_slice(&conv_w[src * HF_CK..(src + 1) * HF_CK]);
    }
    assert_flat_close("blk.0.ssm_conv1d.weight", &read_gguf_f32(g, "blk.0.ssm_conv1d.weight")?, &exp_conv, 1e-6, 0.0);

    // FP8 scalar-scaled GDN matrices (Q8 sidecar) with V-head permutations.
    let qkv = load_hf_mat(st, "model.language_model.", "model.layers.0.linear_attn.in_proj_qkv", HF_CD, HF_H)?;
    assert_flat_close(
        "blk.0.attn_qkv.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.attn_qkv.weight")?,
        &permute_rows_mat(&qkv, &gdn_qkv_src_rows()),
        0.02,
        0.999,
    );
    let z = load_hf_mat(st, "model.language_model.", "model.layers.0.linear_attn.in_proj_z", HF_VD, HF_H)?;
    assert_flat_close(
        "blk.0.attn_gate.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.attn_gate.weight")?,
        &permute_rows_mat(&z, &gdn_z_src_rows()),
        0.02,
        0.999,
    );
    let out_p = load_hf_mat(st, "model.language_model.", "model.layers.0.linear_attn.out_proj", HF_H, HF_VD)?;
    assert_flat_close(
        "blk.0.ssm_out.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ssm_out.weight")?,
        &gdn_out_col_permuted(&out_p),
        0.02,
        0.999,
    );
    // FP8 scalar-scaled FullAttn.
    let q1 = load_hf_mat(st, "model.language_model.", "model.layers.1.self_attn.q_proj", 2 * HF_NH * HF_HD, HF_H)?;
    assert_flat_close("blk.1.attn_q.weight", &dequant_sidecar_entry(sc, g, "blk.1.attn_q.weight")?, &q1.w, 0.02, 0.999);

    // NVFP4 routed experts: per-expert global scales must be preserved in order.
    let exp_scales = expected_nvfp4_gs(g, "blk.0.ffn_gate_exps.weight")?;
    assert_eq!(exp_scales.len(), HF_EXPERTS, "blk.0.ffn_gate_exps.weight: expected per-expert .scale");
    let exp_gate_scales = [0.0045f32, 0.0050, 0.0055, 0.0060];
    for (a, b) in exp_scales.iter().zip(&exp_gate_scales) {
        assert!((a - b).abs() < 1e-7, "per-expert gate scale {a} != {b}");
    }
    let mut exp_gate_exps = Vec::with_capacity(HF_EXPERTS * HF_INTER * HF_H);
    for e in 0..HF_EXPERTS {
        let m = load_hf_mat(
            st,
            "model.language_model.",
            &format!("model.layers.0.mlp.experts.{e}.gate_proj"),
            HF_INTER,
            HF_H,
        )?;
        exp_gate_exps.extend_from_slice(&m.w);
    }
    assert_flat_close(
        "blk.0.ffn_gate_exps.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ffn_gate_exps.weight")?,
        &exp_gate_exps,
        1e-5,
        0.9999,
    );
    let shexp = load_hf_mat(
        st,
        "model.language_model.",
        "model.layers.0.mlp.shared_expert.up_proj",
        HF_SHEXP,
        HF_H,
    )?;
    assert_flat_close(
        "blk.0.ffn_up_shexp.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ffn_up_shexp.weight")?,
        &shexp.w,
        1e-5,
        0.9999,
    );
    // NVFP4 lm_head.
    let lm = load_hf_mat(st, "model.language_model.", "lm_head", HF_VOCAB, HF_H)?;
    assert_flat_close("output.weight", &dequant_sidecar_entry(sc, g, "output.weight")?, &lm.w, 1e-5, 0.9999);

    // Remaining trunk tensors: check every sidecar matrix + GGUF f32 payload for Dir A.
    let gdn_side = |gguf_name: &str, hf_part: &str, rows: usize, cols: usize, rows_perm: Option<Vec<usize>>| -> Result<()> {
        let m = load_hf_mat(
            st,
            "model.language_model.",
            &format!("model.layers.0.linear_attn.{hf_part}"),
            rows,
            cols,
        )?;
        let expected: Vec<f32> = if let Some(rp) = &rows_perm {
            permute_rows_mat(&m, rp)
        } else if hf_part == "out_proj" {
            gdn_out_col_permuted(&m)
        } else {
            m.w.clone()
        };
        let act = dequant_sidecar_entry(sc, g, gguf_name)?;
        let e = sc.tensor(gguf_name).unwrap();
        let (tol, min_cos) = match e.canonical {
            Canonical::Nvfp4 => (1e-5, 0.9999),
            Canonical::Q8 => (0.02, 0.999),
            _ => (0.006, 0.999),
        };
        assert_flat_close(gguf_name, &act, &expected, tol, min_cos);
        Ok(())
    };
    gdn_side("blk.0.ssm_beta.weight", "in_proj_b", HF_NV, HF_H, Some(gdn_head_src_rows()))?;
    gdn_side("blk.0.ssm_alpha.weight", "in_proj_a", HF_NV, HF_H, Some(gdn_head_src_rows()))?;
    gdn_side("blk.0.ssm_out.weight", "out_proj", HF_H, HF_VD, None)?;
    for (gguf_name, hf_part, rows, cols) in [
        ("blk.1.attn_k.weight", "self_attn.k_proj", HF_NKV * HF_HD, HF_H),
        ("blk.1.attn_v.weight", "self_attn.v_proj", HF_NKV * HF_HD, HF_H),
        ("blk.1.attn_output.weight", "self_attn.o_proj", HF_H, HF_NH * HF_HD),
    ] {
        let m = load_hf_mat(st, "model.language_model.", &format!("model.layers.1.{hf_part}"), rows, cols)?;
        assert_flat_close(gguf_name, &dequant_sidecar_entry(sc, g, gguf_name)?, &m.w, 0.02, 0.999);
    }
    // Shared-expert & routed down experts.
    let shared_mat = |part: &str, rows: usize, cols: usize| {
        load_hf_mat(st, "model.language_model.", &format!("model.layers.0.mlp.shared_expert.{part}"), rows, cols)
    };
    for (gguf_name, part, rows, cols) in [
        ("blk.0.ffn_gate_shexp.weight", "gate_proj", HF_SHEXP, HF_H),
        ("blk.0.ffn_up_shexp.weight", "up_proj", HF_SHEXP, HF_H),
        ("blk.0.ffn_down_shexp.weight", "down_proj", HF_H, HF_SHEXP),
    ] {
        let m = shared_mat(part, rows, cols)?;
        assert_flat_close(gguf_name, &dequant_sidecar_entry(sc, g, gguf_name)?, &m.w, 1e-5, 0.9999);
    }
    for (gguf_name, part, rows, cols) in [
        ("blk.0.ffn_up_exps.weight", "up_proj", HF_INTER, HF_H),
        ("blk.0.ffn_down_exps.weight", "down_proj", HF_H, HF_INTER),
    ] {
        let mut exp = Vec::new();
        let mut exp_scales = Vec::new();
        for e in 0..HF_EXPERTS {
            let m = load_hf_mat(
                st,
                "model.language_model.",
                &format!("model.layers.0.mlp.experts.{e}.{part}"),
                rows,
                cols,
            )?;
            exp.extend_from_slice(&m.w);
            exp_scales.push(st.read_f32(&format!("model.language_model.layers.0.mlp.experts.{e}.{part}.weight_scale_2"))?[0]);
        }
        let got_scales = expected_nvfp4_gs(g, gguf_name)?;
        assert_eq!(got_scales.len(), HF_EXPERTS);
        for (a, b) in got_scales.iter().zip(&exp_scales) {
            assert!((a - b).abs() < 1e-7, "{gguf_name}: scale {a} != {b}");
        }
        assert_flat_close(gguf_name, &dequant_sidecar_entry(sc, g, gguf_name)?, &exp, 1e-5, 0.9999);
    }
    let router = load_hf_mat(st, "model.language_model.", "model.layers.0.mlp.gate", HF_EXPERTS, HF_H)?;
    assert_flat_close(
        "blk.0.ffn_gate_inp.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ffn_gate_inp.weight")?,
        &router.w,
        0.006,
        0.999,
    );
    // Layer 1 routed experts (NVFP4) & shared expert, plus norms and GGUF f32 payloads.
    let gate_exps_1 = load_hf_mat(st, "model.language_model.", "model.layers.1.mlp.experts.0.gate_proj", HF_INTER, HF_H)?;
    assert_flat_close(
        "blk.1.ffn_gate_exps.weight",
        &dequant_sidecar_entry(sc, g, "blk.1.ffn_gate_exps.weight")?[..HF_INTER * HF_H],
        &gate_exps_1.w,
        1e-5,
        0.9999,
    );
    for (gguf_name, hf_name, dim) in [
        ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight", HF_H),
        ("blk.1.attn_norm.weight", "model.layers.1.input_layernorm.weight", HF_H),
        ("blk.0.post_attention_norm.weight", "model.layers.0.post_attention_layernorm.weight", HF_H),
        ("blk.1.post_attention_norm.weight", "model.layers.1.post_attention_layernorm.weight", HF_H),
        ("blk.1.attn_q_norm.weight", "model.layers.1.self_attn.q_norm.weight", HF_HD),
        ("blk.1.attn_k_norm.weight", "model.layers.1.self_attn.k_norm.weight", HF_HD),
        ("output_norm.weight", "model.norm.weight", HF_H),
    ] {
        let raw = st.read_f32(&format!("model.language_model.{}", hf_name.strip_prefix("model.").unwrap()))?;
        let exp = fold_one(raw);
        assert!(exp.len() == dim);
        assert_flat_close(gguf_name, &read_gguf_f32(g, gguf_name)?, &exp, 1e-6, 0.0);
    }
    let dt = st.read_f32("model.language_model.layers.0.linear_attn.dt_bias")?;
    let exp_dt: Vec<f32> = (0..HF_NV).map(|hv| dt[gdn_hf_from_gguf(hv)]).collect();
    assert_flat_close("blk.0.ssm_dt.bias", &read_gguf_f32(g, "blk.0.ssm_dt.bias")?, &exp_dt, 1e-6, 0.0);

    // MTP export (MoE): names, dims, canonicals and values (BF16 -> Q8 by default, Bf16 with bf16_mtp).
    let eh = sc.tensor("blk.2.nextn.eh_proj.weight").context("missing MTP eh_proj")?;
    assert_eq!(eh.dims, vec![(2 * HF_H) as u64, HF_H as u64]);
    assert_eq!(eh.canonical, if bf16_mtp { Canonical::Bf16 } else { Canonical::Q8 });
    let fc = load_hf_mat(st, "model.language_model.", "mtp.fc", HF_H, 2 * HF_H)?;
    assert_flat_close(
        "blk.2.nextn.eh_proj.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.nextn.eh_proj.weight")?,
        &fc.w,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    let gu_flat = st.read_f32("mtp.layers.0.mlp.experts.gate_up_proj")?;
    let dn_flat = st.read_f32("mtp.layers.0.mlp.experts.down_proj")?;
    let mut exp_gate = Vec::with_capacity(HF_EXPERTS * HF_INTER * HF_H);
    let mut exp_up = Vec::with_capacity(HF_EXPERTS * HF_INTER * HF_H);
    for e in 0..HF_EXPERTS {
        for r in 0..HF_INTER {
            let go = e * (2 * HF_INTER) * HF_H + r * HF_H;
            let uo = e * (2 * HF_INTER) * HF_H + (HF_INTER + r) * HF_H;
            exp_gate.extend_from_slice(&gu_flat[go..go + HF_H]);
            exp_up.extend_from_slice(&gu_flat[uo..uo + HF_H]);
        }
    }
    let gate_ent = sc.tensor("blk.2.ffn_gate_exps.weight").context("missing MTP gate_exps")?;
    assert_eq!(gate_ent.dims, vec![HF_H as u64, HF_INTER as u64, HF_EXPERTS as u64]);
    assert_eq!(gate_ent.canonical, if bf16_mtp { Canonical::Bf16 } else { Canonical::Q8 });
    assert_flat_close(
        "blk.2.ffn_gate_exps.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.ffn_gate_exps.weight")?,
        &exp_gate,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    assert_flat_close(
        "blk.2.ffn_up_exps.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.ffn_up_exps.weight")?,
        &exp_up,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    let dn_ent = sc.tensor("blk.2.ffn_down_exps.weight").context("missing MTP down_exps")?;
    assert_eq!(dn_ent.dims, vec![HF_INTER as u64, HF_H as u64, HF_EXPERTS as u64]);
    assert_flat_close(
        "blk.2.ffn_down_exps.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.ffn_down_exps.weight")?,
        &dn_flat,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    assert!(sc.tensor("blk.2.ffn_gate_inp.weight").is_some());
    assert!(sc.tensor("blk.2.ffn_gate_shexp.weight").is_some());
    assert!(sc.tensor("blk.2.attn_q.weight").is_some());
    Ok(())
}

fn check_dir_b_cache(g: &gguf::Gguf, sc: &sidecar::Sidecar, bf16_mtp: bool, st: &Safetensors) -> Result<()> {
    assert_eq!(g.meta.get_str("general.architecture"), Some("qwen35"));
    assert_eq!(g.meta.get_u32("qwen35.block_count"), Some(3));
    assert_eq!(g.meta.get_u32("qwen35.nextn_predict_layers"), Some(1));
    // Per-channel FP8 GDN/attention + V-head permutations.
    let qkv = load_hf_mat(st, "model.", "model.layers.0.linear_attn.in_proj_qkv", HF_CD, HF_H)?;
    assert_flat_close(
        "blk.0.attn_qkv.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.attn_qkv.weight")?,
        &permute_rows_mat(&qkv, &gdn_qkv_src_rows()),
        0.02,
        0.999,
    );
    let out_p = load_hf_mat(st, "model.", "model.layers.0.linear_attn.out_proj", HF_H, HF_VD)?;
    assert_flat_close(
        "blk.0.ssm_out.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ssm_out.weight")?,
        &gdn_out_col_permuted(&out_p),
        0.02,
        0.999,
    );
    let o1 = load_hf_mat(st, "model.", "model.layers.1.self_attn.o_proj", HF_H, HF_NH * HF_HD)?;
    assert_flat_close(
        "blk.1.attn_output.weight",
        &dequant_sidecar_entry(sc, g, "blk.1.attn_output.weight")?,
        &o1.w,
        0.02,
        0.999,
    );
    // FP8 per-channel lm_head.
    let lm = load_hf_mat(st, "model.", "lm_head", HF_VOCAB, HF_H)?;
    assert_flat_close("output.weight", &dequant_sidecar_entry(sc, g, "output.weight")?, &lm.w, 0.02, 0.999);
    // NVFP4 compressed-tensors dense MLP (`weight_global_scale = [25000.0]`).
    let gs = expected_nvfp4_gs(g, "blk.0.ffn_gate.weight")?;
    assert_eq!(gs.len(), 1);
    assert!((gs[0] - 1.0 / 25000.0).abs() < 1e-9, "unexpected global scale {}", gs[0]);
    let gate0 = load_hf_mat(st, "model.", "model.layers.0.mlp.gate_proj", HF_INTER, HF_H)?;
    assert_flat_close(
        "blk.0.ffn_gate.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ffn_gate.weight")?,
        &gate0.w,
        1e-5,
        0.9999,
    );
    let down0 = load_hf_mat(st, "model.", "model.layers.0.mlp.down_proj", HF_H, HF_INTER)?;
    assert_flat_close(
        "blk.0.ffn_down.weight",
        &dequant_sidecar_entry(sc, g, "blk.0.ffn_down.weight")?,
        &down0.w,
        1e-5,
        0.9999,
    );
    // Dense BF16 MTP exported as Q8 (default) or Bf16 (`bf16_mtp = true`).
    let fc = load_hf_mat(st, "model.", "mtp.fc", HF_H, 2 * HF_H)?;
    let eh = sc.tensor("blk.2.nextn.eh_proj.weight").context("missing MTP eh_proj")?;
    assert_eq!(eh.dims, vec![(2 * HF_H) as u64, HF_H as u64]);
    assert_eq!(eh.canonical, if bf16_mtp { Canonical::Bf16 } else { Canonical::Q8 });
    assert_flat_close(
        "blk.2.nextn.eh_proj.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.nextn.eh_proj.weight")?,
        &fc.w,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    let mg = load_hf_mat(st, "model.", "mtp.layers.0.mlp.gate_proj", HF_INTER, HF_H)?;
    assert_flat_close(
        "blk.2.ffn_gate.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.ffn_gate.weight")?,
        &mg.w,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    let md = load_hf_mat(st, "model.", "mtp.layers.0.mlp.down_proj", HF_H, HF_INTER)?;
    assert_flat_close(
        "blk.2.ffn_down.weight",
        &dequant_sidecar_entry(sc, g, "blk.2.ffn_down.weight")?,
        &md.w,
        if bf16_mtp { 0.006 } else { 0.02 },
        0.999,
    );
    // Unshifted `linear_attn.norm` vs folded trunk norms.
    let l0 = st.read_f32("model.layers.0.linear_attn.norm.weight")?;
    assert_flat_close("blk.0.ssm_norm.weight", &read_gguf_f32(g, "blk.0.ssm_norm.weight")?, &l0, 1e-6, 0.0);
    let n0 = fold_one(st.read_f32("model.layers.0.input_layernorm.weight")?);
    assert_flat_close("blk.0.attn_norm.weight", &read_gguf_f32(g, "blk.0.attn_norm.weight")?, &n0, 1e-6, 0.0);
    let out_norm = fold_one(st.read_f32("model.norm.weight")?);
    assert_flat_close("output_norm.weight", &read_gguf_f32(g, "output_norm.weight")?, &out_norm, 1e-6, 0.0);
    // MTP norms are folded `1 + w` (and `hnorm` raw zeros -> 1.0).
    let enorm = fold_one(st.read_f32("mtp.pre_fc_norm_embedding.weight")?);
    assert_flat_close("blk.2.nextn.enorm.weight", &read_gguf_f32(g, "blk.2.nextn.enorm.weight")?, &enorm, 1e-6, 0.0);
    let hnorm = read_gguf_f32(g, "blk.2.nextn.hnorm.weight")?;
    assert!(hnorm.iter().all(|&v| (v - 1.0).abs() < 1e-6), "hnorm must fold zero weights to 1.0");
    Ok(())
}

#[test]
fn hf_nvfp4_modelopt_and_compressed_tensors_match_hf_f32_oracle() -> Result<()> {
    let _guard = HF_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req {
            panic!("CUDA device required");
        }
        return Ok(());
    }
    let _ = EnvGuard::unset("LUNATIC_QSC_CACHE_DIR");
    let tmp = tempfile::tempdir()?;
    let dir_a = tmp.path().join("dir-a-modelopt-moe");
    let dir_b = tmp.path().join("dir-b-compressed-dense");
    std::fs::create_dir_all(&dir_a)?;
    std::fs::create_dir_all(&dir_b)?;
    build_dir_a_modelopt_moe(&dir_a)?;
    build_dir_b_compressed_dense(&dir_b)?;

    assert!(is_qwen35_hf_dir(&dir_a));
    assert!(is_qwen35_hf_dir(&dir_b));
    let est_a = estimate_hf_budget(&dir_a, 256, 1, 1, false)?;
    assert_eq!(est_a.arch, "qwen35moe");
    assert_eq!((est_a.n_blocks, est_a.n_attn, est_a.n_gdn, est_a.hidden), (3, 1, 1, HF_H));
    assert!(est_a.has_mtp && est_a.weights_bytes > 0 && est_a.kv_bytes > 0 && est_a.state_bytes > 0);
    let est_b = estimate_hf_budget(&dir_b, 256, 1, 1, false)?;
    assert_eq!(est_b.arch, "qwen35");
    assert_eq!((est_b.n_blocks, est_b.n_attn, est_b.n_gdn, est_b.hidden), (3, 1, 1, HF_H));
    assert!(est_b.has_mtp);

    let prompt: Vec<u32> = vec![5, 37, 91, 12];
    let decode: Vec<u32> = vec![44, 7, 88];
    let all: Vec<u32> = prompt.iter().copied().chain(decode.iter().copied()).collect();

    for (label, dir, prefix, moe) in [
        ("dir-a", dir_a.as_path(), "model.language_model.", true),
        ("dir-b", dir_b.as_path(), "model.", false),
    ] {
        let mut oracle = HfRef::load(dir, prefix, moe)?;
        let ref_logits = oracle.logits_seq(&all);
        let ref_step = &ref_logits[prompt.len() - 1..];

        for bf16_mtp in [false, true] {
            let (g, sc) = open_or_build_hf_cache(dir, bf16_mtp)?;
            let st = Safetensors::open_dir(dir)?;
            if moe {
                check_dir_a_cache(&g, &sc, bf16_mtp, &st)?;
            } else {
                check_dir_b_cache(&g, &sc, bf16_mtp, &st)?;
            }

            let n_draft = if moe { 0 } else { 1 };
            let mut eng = CudaEngine::open_qwen35_hf(dir, 256, 32, n_draft, 1, bf16_mtp, Some("0"))?;
            let (logits0, _) = eng.eval_logits(&prompt)?;
            let mut gpu_logits = vec![logits0];
            for (i, &tok) in decode.iter().enumerate() {
                let (_, l) = eng.step_logits(tok, prompt.len() + i)?;
                gpu_logits.push(l);
            }
            let has_nvfp4_hw = Device::get(0).ok().and_then(|d| d.sm().ok()).is_some_and(|sm| sm.has_nvfp4_hw());
            let min_cos = if bf16_mtp { 0.9998 } else { 0.999 };
            for (step, (ref_l, gpu_l)) in ref_step.iter().zip(&gpu_logits).enumerate() {
                let (c, md) = cosine(ref_l, gpu_l);
                assert!(
                    c >= min_cos,
                    "{label} bf16_mtp={bf16_mtp} step {step}: logit cos {c:.6} < {min_cos} (md={md:.5})"
                );
                let want = argmax_ref(ref_l);
                let got = argmax_ref(gpu_l);
                if want != got {
                    let gap = ref_l[want as usize] - ref_l[got as usize];
                    assert!(
                        !has_nvfp4_hw && gap < 1e-2,
                        "{label} bf16_mtp={bf16_mtp} step {step}: greedy argmax mismatch vs HF reference (want={want}, got={got}, ref_gap={gap:.4e}, cos={c:.6}, md={md:.5})"
                    );
                }
            }

            if !moe {
                // Exact MTP drafted token match: pick a prompt whose greedy tokens repeat (t0 == t1),
                // so the mirror MTP drafts `t0` and the first verify accepts it.
                let mut chosen = Vec::new();
                let mut ref_t0 = 0u32;
                let mut ref_t1 = 0u32;
                let mut ref_draft = 0u32;
                for seed in 0..512u64 {
                    let cand: Vec<u32> = (0..4).map(|j| ((seed * 37 + j * 53 + 11) % HF_VOCAB as u64) as u32).collect();
                    let greedy = oracle.greedy_from(&cand, 2);
                    let (t0, draft) = oracle.first_mtp_draft(&cand);
                    if greedy[0] == greedy[1] && t0 == greedy[0] && draft == greedy[0] {
                        chosen = cand;
                        ref_t0 = greedy[0];
                        ref_t1 = greedy[1];
                        ref_draft = draft;
                        break;
                    }
                }
                assert!(!chosen.is_empty(), "{label}: no prompt with repeated greedy tokens found");
                assert_eq!(ref_draft, ref_t0, "HF MTP draft must mirror the trunk next token");

                // Plain (`n_draft = 0`) two-token generation matches HF greedy.
                let mut eng_plain = CudaEngine::open_qwen35_hf(dir, 256, 32, 0, 1, bf16_mtp, Some("0"))?;
                eng_plain.reset()?;
                let (out_plain, _) = eng_plain.generate_stream(&chosen, 2, None, &mut |_| true)?;
                assert_eq!(out_plain, vec![ref_t0, ref_t1], "{label} bf16_mtp={bf16_mtp}: plain tokens vs HF greedy");

                // MTP (`n_draft = 1`): the drafted token is emitted second and must equal the HF reference draft.
                eng.reset()?;
                let (out_mtp, st_mtp) = eng.generate_stream(&chosen, 2, None, &mut |_| true)?;
                assert_eq!(st_mtp.drafted, 1, "{label} bf16_mtp={bf16_mtp}: MTP did not draft");
                assert_eq!(st_mtp.accepted, 1, "{label} bf16_mtp={bf16_mtp}: MTP draft was rejected");
                assert_eq!(out_mtp.len(), 2);
                assert_eq!(out_mtp[0], ref_t0);
                assert_eq!(out_mtp[1], ref_draft, "{label} bf16_mtp={bf16_mtp}: MTP drafted token mismatch vs HF reference");

                // Longer horizon: MTP generation is lossless vs plain decode.
                eng_plain.reset()?;
                let (long_plain, _) = eng_plain.generate_stream(&chosen, 8, None, &mut |_| true)?;
                eng.reset()?;
                let (long_mtp, st_long) = eng.generate_stream(&chosen, 8, None, &mut |_| true)?;
                assert_eq!(long_plain, long_mtp, "{label} bf16_mtp={bf16_mtp}: MTP vs plain token diverge");
                assert!(st_long.drafted > 0, "{label} bf16_mtp={bf16_mtp}: MTP did not run on longer horizon");
            }
        }
    }

    // Cache reuse & automatic rebuild when `config.json` changes.
    let cache_gguf_b = dir_b.join(".lunatic-qwen35-v1.gguf");
    let cache_qsc_b = dir_b.join(".lunatic-qwen35-v1.qsc");
    assert!(cache_gguf_b.is_file() && cache_qsc_b.is_file(), "Dir B cache files missing");
    let ino1 = std::fs::metadata(&cache_gguf_b)?.ino();
    let (g1, _) = open_or_build_hf_cache(&dir_b, false)?;
    let fp1 = g1.meta.get_str("lunatic.hf_fingerprint").unwrap_or_default().to_string();
    assert_eq!(std::fs::metadata(&cache_gguf_b)?.ino(), ino1, "second open must reuse the cache");
    // Touch `config.json` by appending whitespace (size + mtime change).
    let cfg_path = dir_b.join("config.json");
    let mut raw = std::fs::read_to_string(&cfg_path)?;
    raw.push(' ');
    std::fs::write(&cfg_path, raw)?;
    let (g2, _) = open_or_build_hf_cache(&dir_b, false)?;
    let fp2 = g2.meta.get_str("lunatic.hf_fingerprint").unwrap_or_default().to_string();
    assert_ne!(fp1, fp2, "config.json change must rebuild the cache fingerprint");
    assert_ne!(std::fs::metadata(&cache_gguf_b)?.ino(), ino1, "config.json change must rebuild the cache files");
    // Separate `-bf16` cache tag coexists with the default cache.
    assert!(dir_b.join(".lunatic-qwen35-v1-bf16.gguf").is_file());
    assert!(dir_b.join(".lunatic-qwen35-v1-bf16.qsc").is_file());
    Ok(())
}

#[test]
fn hf_nvfp4_readonly_dir_and_zero_scale_guard() -> Result<()> {
    let _guard = HF_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir()?;
    let dir_b = tmp.path().join("dir-b-ro");
    std::fs::create_dir_all(&dir_b)?;
    build_dir_b_compressed_dense(&dir_b)?;

    let orig_perm = std::fs::metadata(&dir_b)?.permissions();
    {
        let mut ro = orig_perm.clone();
        ro.set_mode(0o555);
        std::fs::set_permissions(&dir_b, ro)?;
    }

    // 1. Read-only checkpoint dir + XDG_CACHE_HOME fallback (no explicit override).
    let xdg = tmp.path().join("xdg-cache");
    let _xdg_guard = EnvGuard::set("XDG_CACHE_HOME", xdg.to_str().unwrap());
    let _override_guard = EnvGuard::unset("LUNATIC_QSC_CACHE_DIR");
    let (g, _) = open_or_build_hf_cache(&dir_b, false)?;
    assert_eq!(g.meta.get_str("general.architecture"), Some("qwen35"));
    let found: Vec<String> = walk_files(&xdg)
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    assert!(
        found.iter().any(|p| p.ends_with(".lunatic-qwen35-v1.gguf")),
        "cache gguf not written under XDG_CACHE_HOME: {found:?}"
    );
    assert!(
        found.iter().any(|p| p.ends_with(".lunatic-qwen35-v1.qsc")),
        "cache qsc not written under XDG_CACHE_HOME: {found:?}"
    );
    let in_dir: Vec<_> = std::fs::read_dir(&dir_b)?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    assert!(
        !in_dir.iter().any(|n| n.starts_with(".lunatic-")),
        "read-only checkpoint dir must not contain cache files: {in_dir:?}"
    );

    // 2. Explicit `LUNATIC_QSC_CACHE_DIR` override (distinct `-bf16` tag avoids cross-mode reuse).
    let override_dir = tmp.path().join("qsc-override");
    std::fs::create_dir_all(&override_dir)?;
    let _override_guard2 = EnvGuard::set("LUNATIC_QSC_CACHE_DIR", override_dir.to_str().unwrap());
    let (g2, _) = open_or_build_hf_cache(&dir_b, true)?;
    assert_eq!(g2.meta.get_str("general.architecture"), Some("qwen35"));
    let override_files = walk_files(&override_dir);
    let override_gguf = override_files.iter().find(|p| p.ends_with(".lunatic-qwen35-v1-bf16.gguf"));
    let override_qsc = override_files.iter().find(|p| p.ends_with(".lunatic-qwen35-v1-bf16.qsc"));
    assert!(override_gguf.is_some(), "override cache gguf missing: {override_files:?}");
    assert!(override_qsc.is_some(), "override cache qsc missing: {override_files:?}");
    assert_ne!(
        override_gguf.unwrap().parent(),
        Some(override_dir.as_path()),
        "override cache must use a per-model hash subdir"
    );

    // Restore directory permissions before the zero-scale fixture.
    std::fs::set_permissions(&dir_b, orig_perm)?;

    // 3. Zero / non-finite `weight_global_scale` must fail with a clear error instead of inf/NaN weights.
    for (bad_value, label) in [(0.0f32, "zero"), (f32::NAN, "nan")] {
        let corrupt = tmp.path().join(format!("dir-b-bad-scale-{label}"));
        std::fs::create_dir_all(&corrupt)?;
        build_corrupt_global_scale_dir(&corrupt, bad_value)?;
        let err = match open_or_build_hf_cache(&corrupt, false) {
            Ok(_) => panic!("{label} weight_global_scale must fail"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("weight_global_scale"),
            "{label} weight_global_scale error must mention weight_global_scale, got: {msg}"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&corrupt)?
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".lunatic-"))
            .collect();
        assert!(leftovers.is_empty(), "{label}: failed build left cache files: {leftovers:?}");
    }
    Ok(())
}

fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_files(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// Dir B with `model.layers.0.mlp.gate_proj.weight_global_scale` set to `bad_value`.
fn build_corrupt_global_scale_dir(dir: &Path, bad_value: f32) -> Result<()> {
    build_dir_b_compressed_dense(dir)?;
    let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    // Rebuild the single safetensors file with one tampered global scale.
    let path = dir.join("model.safetensors");
    let bytes = std::fs::read(&path)?;
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes[8..8 + hlen])?;
    let data = &bytes[8 + hlen..];
    let mut keys: Vec<String> = hdr.keys().filter(|k| *k != "__metadata__").cloned().collect();
    keys.sort();
    for k in keys {
        let obj = hdr[&k].as_object().unwrap();
        let dtype = obj["dtype"].as_str().unwrap();
        let shape: Vec<usize> = obj["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let offs = obj["data_offsets"].as_array().unwrap();
        let s = offs[0].as_u64().unwrap() as usize;
        let e = offs[1].as_u64().unwrap() as usize;
        let mut tb = data[s..e].to_vec();
        if k == "model.layers.0.mlp.gate_proj.weight_global_scale" {
            tb = f32_scalar(bad_value);
        }
        let dt: &'static str = match dtype {
            "BF16" => "BF16",
            "F32" => "F32",
            "F8_E4M3" => "F8_E4M3",
            "U8" => "U8",
            "F16" => "F16",
            other => panic!("unexpected dtype {other}"),
        };
        entries.push((k, dt, shape, tb));
    }
    write_shard(&path, &entries)?;
    Ok(())
}

// =============================================================================================
// Task 3: M<=16 Q8P/Q6KP verify, GPU T>0 DFlash/MTP, MoE/ext MTP, DFlash+BurstEdit
// =============================================================================================

use cuda::qwen35::{discover_qwen35_external_mtp, Qwen35Cuda};
use cuda::{CudaSampleCfg, CudaSpecStats};

fn put_kv_u32_arr(v: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 4);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u32(v, x);
    }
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

fn qbytes(c: Canonical, ne: usize, seed: u64) -> Vec<u8> {
    let be = c.block_elems() as usize;
    assert_eq!(ne % be, 0, "ne={ne} not divisible by block_elems={be}");
    common::finite_quant_blocks(c, ne / be, seed)
}

fn push_mat(
    ts: &mut Vec<TensorDef>,
    sd: &mut u64,
    name: String,
    rows: usize,
    cols: usize,
    ty: u32,
    scale: f32,
) {
    *sd += 1;
    let ne = rows * cols;
    let dims = vec![cols as u64, rows as u64];
    match ty {
        0 => ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, 0.0) }),
        30 => ts.push(TensorDef { name, dims, ty: 30, bytes: bf16_bytes(ne, *sd, scale) }),
        8 => ts.push(TensorDef { name, dims, ty: 8, bytes: qbytes(Canonical::Q8, ne, *sd) }),
        14 => ts.push(TensorDef { name, dims, ty: 14, bytes: qbytes(Canonical::Q6K, ne, *sd) }),
        40 => {
            let stem = name.strip_suffix(".weight").unwrap_or(&name).to_string();
            ts.push(TensorDef { name, dims, ty: 40, bytes: qbytes(Canonical::Nvfp4, ne, *sd) });
            ts.push(TensorDef { name: format!("{stem}.scale"), dims: vec![1], ty: 0, bytes: f32_scalar(scale) });
        }
        other => panic!("unsupported toy matrix ty {other}"),
    }
}

fn push_vec(
    ts: &mut Vec<TensorDef>,
    sd: &mut u64,
    name: String,
    ne: usize,
    scale: f32,
    bias: f32,
) {
    *sd += 1;
    ts.push(TensorDef { name, dims: vec![ne as u64], ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
}

fn push_mat3(
    ts: &mut Vec<TensorDef>,
    sd: &mut u64,
    name: String,
    dims: Vec<u64>,
    scale: f32,
) {
    *sd += 1;
    let ne: usize = dims.iter().product::<u64>() as usize;
    ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, 0.0) });
}

const T3_H: usize = 256;
const T3_HD: usize = 256;
const T3_NH: usize = 2;
const T3_NKV: usize = 2;
const T3_NG: usize = 2;
const T3_DS: usize = 128;
const T3_DTR: usize = 2;
const T3_DINNER: usize = T3_DTR * T3_DS;
const T3_KD: usize = T3_NG * T3_DS;
const T3_CD: usize = 2 * T3_KD + T3_DINNER;
const T3_FF: usize = 128;
const T3_LAYERS: usize = 2;

fn push_t3_trunk_norm_and_gdn(
    ts: &mut Vec<TensorDef>,
    sd: &mut u64,
    pfx: &dyn Fn(&str) -> String,
    is_gdn: bool,
    gdn_scale: f32,
) {
    let h = T3_H;
    push_vec(ts, sd, pfx("attn_norm.weight"), h, 0.1, 1.0);
    if is_gdn {
        push_mat(ts, sd, pfx("attn_qkv_gate.weight"), T3_CD + T3_DINNER, h, 0, gdn_scale);
        push_mat(ts, sd, pfx("ssm_beta_alpha.weight"), 2 * T3_DTR, h, 0, 0.08);
        push_mat(ts, sd, pfx("ssm_out.weight"), h, T3_DINNER, 0, gdn_scale);
        *sd += 1;
        ts.push(TensorDef {
            name: pfx("ssm_conv1d.weight"),
            dims: vec![4, T3_CD as u64],
            ty: 0,
            bytes: f32_bytes(4 * T3_CD, *sd, 0.25, 0.0),
        });
        push_vec(ts, sd, pfx("ssm_dt.bias"), T3_DTR, 0.2, -0.5);
        push_vec(ts, sd, pfx("ssm_a"), T3_DTR, 0.1, -0.5);
        push_vec(ts, sd, pfx("ssm_norm.weight"), T3_DS, 0.1, 1.0);
    } else {
        push_mat(ts, sd, pfx("attn_q.weight"), T3_NH * 2 * T3_HD, h, 0, gdn_scale);
        push_mat(ts, sd, pfx("attn_k.weight"), T3_NKV * T3_HD, h, 0, gdn_scale);
        push_mat(ts, sd, pfx("attn_v.weight"), T3_NKV * T3_HD, h, 0, gdn_scale);
        push_mat(ts, sd, pfx("attn_output.weight"), h, T3_NH * T3_HD, 0, gdn_scale);
        push_vec(ts, sd, pfx("attn_q_norm.weight"), T3_HD, 0.1, 1.0);
        push_vec(ts, sd, pfx("attn_k_norm.weight"), T3_HD, 0.1, 1.0);
    }
    push_vec(ts, sd, pfx("post_attention_norm.weight"), h, 0.1, 1.0);
}

fn build_dense_qwen35_toy(path: &Path, vocab: usize, out_ty: u32) -> Result<()> {
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-Dense"));
    kv!(put_kv_u32(&mut kv, "qwen35.block_count", T3_LAYERS as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.embedding_length", T3_H as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.feed_forward_length", T3_FF as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count", T3_NH as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count_kv", T3_NKV as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.key_length", T3_HD as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.value_length", T3_HD as u32));
    kv!(put_kv_f32(&mut kv, "qwen35.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.inner_size", T3_DINNER as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.state_size", T3_DS as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.group_count", T3_NG as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.time_step_rank", T3_DTR as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.full_attention_interval", 2));
    kv!(put_kv_u32(&mut kv, "qwen35.context_length", 512));

    let mut ts = Vec::new();
    let mut sd = 3000u64;
    push_mat(&mut ts, &mut sd, "token_embd.weight".into(), vocab, T3_H, 30, 0.12);
    push_vec(&mut ts, &mut sd, "output_norm.weight".into(), T3_H, 0.1, 1.0);
    let out_scale = match out_ty {
        0 => 20.0,
        40 => 50.0,
        _ => 0.5,
    };
    push_mat(&mut ts, &mut sd, "output.weight".into(), vocab, T3_H, out_ty, out_scale);
    let h = T3_H;
    for il in 0..T3_LAYERS {
        let pfx = |s: &str| format!("blk.{il}.{s}");
        let is_gdn = il == 0;
        push_t3_trunk_norm_and_gdn(&mut ts, &mut sd, &pfx, is_gdn, 0.08);
        push_mat(&mut ts, &mut sd, pfx("ffn_gate.weight"), T3_FF, h, 0, 0.08);
        push_mat(&mut ts, &mut sd, pfx("ffn_up.weight"), T3_FF, h, 0, 0.08);
        push_mat(&mut ts, &mut sd, pfx("ffn_down.weight"), h, T3_FF, 0, 0.08);
    }
    write_gguf(path, &kv, n_kv, &ts)
}

fn build_moe_qwen35_toy(path: &Path, vocab: usize, with_mtp: bool) -> Result<()> {
    let experts = 4u64;
    let n_trunk = T3_LAYERS;
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-MoE"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", (n_trunk + usize::from(with_mtp)) as u32));
    if with_mtp {
        kv!(put_kv_u32(&mut kv, "qwen35moe.nextn_predict_layers", 1));
    }
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", T3_H as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", 2));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", T3_FF as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_shared_feed_forward_length", T3_FF as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.expert_weights_scale", 0.5));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count", T3_NH as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count_kv", T3_NKV as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.key_length", T3_HD as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.value_length", T3_HD as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35moe.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35moe.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.inner_size", T3_DINNER as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.state_size", T3_DS as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.group_count", T3_NG as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.time_step_rank", T3_DTR as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.full_attention_interval", 2));
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", 512));

    let mut ts = Vec::new();
    let mut sd = 4000u64;
    push_mat(&mut ts, &mut sd, "token_embd.weight".into(), vocab, T3_H, 30, 0.12);
    push_vec(&mut ts, &mut sd, "output_norm.weight".into(), T3_H, 0.1, 1.0);
    push_mat(&mut ts, &mut sd, "output.weight".into(), vocab, T3_H, 0, 20.0);
    for il in 0..n_trunk {
        let pfx = |s: &str| format!("blk.{il}.{s}");
        let is_gdn = il == 0;
        push_t3_trunk_norm_and_gdn(&mut ts, &mut sd, &pfx, is_gdn, 0.08);
        sd += 1;
        ts.push(TensorDef {
            name: pfx("ffn_gate_inp.weight"),
            dims: vec![T3_H as u64, experts],
            ty: 0,
            bytes: f32_bytes(T3_H * experts as usize, sd, 0.5, 0.0),
        });
        push_vec(&mut ts, &mut sd, pfx("ffn_gate_inp_shexp.weight"), T3_H, 0.1, 0.0);
        push_mat(&mut ts, &mut sd, pfx("ffn_gate_shexp.weight"), T3_FF, T3_H, 0, 0.08);
        push_mat(&mut ts, &mut sd, pfx("ffn_up_shexp.weight"), T3_FF, T3_H, 0, 0.08);
        push_mat(&mut ts, &mut sd, pfx("ffn_down_shexp.weight"), T3_H, T3_FF, 0, 0.08);
        push_mat3(&mut ts, &mut sd, pfx("ffn_gate_exps.weight"), vec![T3_H as u64, T3_FF as u64, experts], 0.08);
        push_mat3(&mut ts, &mut sd, pfx("ffn_up_exps.weight"), vec![T3_H as u64, T3_FF as u64, experts], 0.08);
        push_mat3(&mut ts, &mut sd, pfx("ffn_down_exps.weight"), vec![T3_FF as u64, T3_H as u64, experts], 0.08);
    }
    if with_mtp {
        push_mtp_block_tensors(&mut ts, &mut sd, n_trunk, experts as usize, true);
    }
    write_gguf(path, &kv, n_kv, &ts)
}

fn push_mtp_block_tensors(ts: &mut Vec<TensorDef>, sd: &mut u64, mi: usize, experts: usize, routed: bool) {
    let pfx = |s: &str| format!("blk.{mi}.{s}");
    let h = T3_H;
    push_vec(ts, sd, pfx("nextn.enorm.weight"), h, 0.1, 1.0);
    push_vec(ts, sd, pfx("nextn.hnorm.weight"), h, 0.1, 1.0);
    push_mat(ts, sd, pfx("nextn.eh_proj.weight"), h, 2 * h, 0, 0.08);
    push_vec(ts, sd, pfx("nextn.shared_head_norm.weight"), h, 0.1, 1.0);
    push_vec(ts, sd, pfx("attn_norm.weight"), h, 0.1, 1.0);
    push_mat(ts, sd, pfx("attn_q.weight"), T3_NH * 2 * T3_HD, h, 0, 0.08);
    push_mat(ts, sd, pfx("attn_k.weight"), T3_NKV * T3_HD, h, 0, 0.08);
    push_mat(ts, sd, pfx("attn_v.weight"), T3_NKV * T3_HD, h, 0, 0.08);
    push_mat(ts, sd, pfx("attn_output.weight"), h, T3_NH * T3_HD, 0, 0.08);
    push_vec(ts, sd, pfx("attn_q_norm.weight"), T3_HD, 0.1, 1.0);
    push_vec(ts, sd, pfx("attn_k_norm.weight"), T3_HD, 0.1, 1.0);
    push_vec(ts, sd, pfx("post_attention_norm.weight"), h, 0.1, 1.0);
    if routed {
        *sd += 1;
        ts.push(TensorDef {
            name: pfx("ffn_gate_inp.weight"),
            dims: vec![h as u64, experts as u64],
            ty: 0,
            bytes: f32_bytes(h * experts, *sd, 0.5, 0.0),
        });
        push_vec(ts, sd, pfx("ffn_gate_inp_shexp.weight"), h, 0.1, 0.0);
        push_mat(ts, sd, pfx("ffn_gate_shexp.weight"), T3_FF, h, 0, 0.08);
        push_mat(ts, sd, pfx("ffn_up_shexp.weight"), T3_FF, h, 0, 0.08);
        push_mat(ts, sd, pfx("ffn_down_shexp.weight"), h, T3_FF, 0, 0.08);
        push_mat3(ts, sd, pfx("ffn_gate_exps.weight"), vec![h as u64, T3_FF as u64, experts as u64], 0.08);
        push_mat3(ts, sd, pfx("ffn_up_exps.weight"), vec![h as u64, T3_FF as u64, experts as u64], 0.08);
        push_mat3(ts, sd, pfx("ffn_down_exps.weight"), vec![T3_FF as u64, h as u64, experts as u64], 0.08);
    } else {
        push_mat(ts, sd, pfx("ffn_gate.weight"), T3_FF, h, 0, 0.08);
        push_mat(ts, sd, pfx("ffn_up.weight"), T3_FF, h, 0, 0.08);
        push_mat(ts, sd, pfx("ffn_down.weight"), h, T3_FF, 0, 0.08);
    }
}

fn build_external_mtp_toy(path: &Path, block_idx: usize, embd: usize) -> Result<()> {
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-MTP"));
    let mut ts = Vec::new();
    let mut sd = 5000u64;
    if embd == T3_H {
        push_mtp_block_tensors(&mut ts, &mut sd, block_idx, 4, false);
    } else {
        // Decoy with mismatched `eh_proj` hidden size.
        sd += 1;
        ts.push(TensorDef {
            name: format!("blk.{block_idx}.nextn.eh_proj.weight"),
            dims: vec![(2 * embd) as u64, embd as u64],
            ty: 0,
            bytes: f32_bytes(2 * embd * embd, sd, 0.05, 0.0),
        });
    }
    write_gguf(path, &kv, n_kv, &ts)
}

fn build_dflash_toy(
    path: &Path,
    h: usize,
    n_ff: usize,
    target_layers: &[u32],
    block_size: usize,
) -> Result<()> {
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 128usize;
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "dflash"));
    kv!(put_kv_u32(&mut kv, "dflash.block_count", 1));
    kv!(put_kv_u32(&mut kv, "dflash.embedding_length", h as u32));
    kv!(put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "dflash.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "dflash.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "dflash.attention.sliding_window", 64));
    kv!(put_kv_bool_arr(&mut kv, "dflash.attention.sliding_window_pattern", &[true]));
    kv!(put_kv_u32(&mut kv, "dflash.block_size", block_size as u32));
    kv!(put_kv_u32_arr(&mut kv, "dflash.target_layers", target_layers));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", 3));

    let mut ts = Vec::new();
    let mut sd = 6000u64;
    let taps = target_layers.len() * h;
    push_mat(&mut ts, &mut sd, "fc.weight".into(), h, taps, 0, 0.05);
    push_vec(&mut ts, &mut sd, "enc.output_norm.weight".into(), h, 0.1, 1.0);
    push_vec(&mut ts, &mut sd, "output_norm.weight".into(), h, 0.1, 1.0);
    let pfx = |s: &str| format!("blk.0.{s}");
    push_vec(&mut ts, &mut sd, pfx("attn_norm.weight"), h, 0.1, 1.0);
    push_vec(&mut ts, &mut sd, pfx("ffn_norm.weight"), h, 0.1, 1.0);
    push_vec(&mut ts, &mut sd, pfx("attn_q_norm.weight"), hd, 0.1, 1.0);
    push_vec(&mut ts, &mut sd, pfx("attn_k_norm.weight"), hd, 0.1, 1.0);
    push_mat(&mut ts, &mut sd, pfx("attn_q.weight"), nh * hd, h, 0, 0.05);
    push_mat(&mut ts, &mut sd, pfx("attn_k.weight"), nkv * hd, h, 0, 0.05);
    push_mat(&mut ts, &mut sd, pfx("attn_v.weight"), nkv * hd, h, 0, 0.05);
    push_mat(&mut ts, &mut sd, pfx("attn_output.weight"), h, nh * hd, 0, 0.05);
    push_mat(&mut ts, &mut sd, pfx("ffn_gate.weight"), n_ff, h, 0, 0.05);
    push_mat(&mut ts, &mut sd, pfx("ffn_up.weight"), n_ff, h, 0, 0.05);
    push_mat(&mut ts, &mut sd, pfx("ffn_down.weight"), h, n_ff, 0, 0.05);
    write_gguf(path, &kv, n_kv, &ts)
}

fn q35_generate(
    eng: &mut Qwen35Cuda,
    prompt: &[u32],
    max_new: usize,
    sample: Option<(&CudaSampleCfg, u64)>,
) -> Result<(Vec<u32>, CudaSpecStats)> {
    let mut out = Vec::new();
    let st = eng.generate_stream_with_burst(prompt, max_new, sample, None, &[], &mut |t| {
        out.push(t);
        true
    })?;
    Ok((out, st))
}

fn q35_generate_pred(
    eng: &mut Qwen35Cuda,
    prompt: &[u32],
    max_new: usize,
    prediction: &[u32],
) -> Result<(Vec<u32>, CudaSpecStats)> {
    let mut out = Vec::new();
    let st = eng.generate_stream_with_burst(prompt, max_new, None, Some(prediction), &[], &mut |t| {
        out.push(t);
        true
    })?;
    Ok((out, st))
}

fn t3_gpu_ready(req: bool) -> bool {
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return false;
    }
    if Device::count().unwrap_or(0) == 0 {
        if req {
            panic!("CUDA device required");
        }
        return false;
    }
    true
}

#[test]
fn qwen35_q8p_and_q6kp_m1_to_m16_exact_argmax_parity() -> Result<()> {
    let _guard = HF_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !t3_gpu_ready(req) {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let tokens: Vec<u32> = (0..32).map(|i| ((7 + i * 131 + (i * i) % 17) % 16384) as u32).collect();
    for (out_ty, no_env, label, expect_q8) in
        [(8u32, "LUNATIC_NO_Q8P", "q8p", true), (14u32, "LUNATIC_NO_Q6KP", "q6kp", false)]
    {
        let dir = tmp.path().join(label);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("toy.gguf");
        build_dense_qwen35_toy(&path, 16384, out_ty)?;
        let draft_path = dir.join("dflash.gguf");
        build_dflash_toy(&draft_path, T3_H, T3_FF, &[1], 8)?;
        let g = gguf::Gguf::open(&path)?;
        let sc_path = path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;

        let mut results: [Vec<(usize, Vec<u32>)>; 2] = [Vec::new(), Vec::new()];
        for mode in 0..2 {
            let _env = if mode == 1 { EnvGuard::set(no_env, "1") } else { EnvGuard::unset(no_env) };
            let _nb = EnvGuard::unset("LUNATIC_NO_BURST");
            let mut eng = Qwen35Cuda::open_on_device_with_path(
                Device::get(0)?,
                &g,
                &sc,
                512,
                32,
                true,
                Some(&path),
            )?;
            if mode == 0 {
                if expect_q8 {
                    assert!(eng.lm_head_is_q8p(), "{label}: Q8P should be enabled");
                    assert!(!eng.lm_head_is_q6kp(), "{label}: Q6KP must not be enabled");
                } else {
                    assert!(eng.lm_head_is_q6kp(), "{label}: Q6KP should be enabled");
                    assert!(!eng.lm_head_is_q8p(), "{label}: Q8P must not be enabled");
                }
            } else {
                assert!(!eng.lm_head_is_q8p() && !eng.lm_head_is_q6kp(), "{label}: screen must be disabled");
            }
            eng.attach_dflash(&draft_path, &g, &sc)?;
            if mode == 0 && !expect_q8 {
                assert!(eng.lm_head_is_q6kp(), "{label}: Q6KP must remain enabled after attach_dflash");
                assert!(eng.dflash_has_unpacked_lm_head(), "{label}: dflash_w_out must be retained");
            }
            let mut out = Vec::new();
            eng.reset()?;
            out.push((1usize, vec![eng.step_m1(tokens[0], 0)?]));
            for &m in &[2usize, 4, 8, 16] {
                eng.reset()?;
                out.push((m, eng.verify_dflash(&tokens[..m], 0)?));
                if m <= 4 {
                    eng.reset()?;
                    out.push((100 + m, eng.verify_batch(&tokens[..m], 0)?));
                }
            }
            results[mode] = out;
        }
        assert_eq!(results[0].len(), results[1].len(), "{label}: mode result count");
        for ((m, on), (m2, off)) in results[0].iter().zip(&results[1]) {
            assert_eq!(m, m2);
            assert_eq!(on, off, "{label}: screened vs unscreened argmax mismatch at m={m}: {on:?} vs {off:?}");
        }
    }
    Ok(())
}

#[test]
fn qwen35_dflash_retains_q6kp_and_nvfp4_with_exact_greedy_and_sampled_parity() -> Result<()> {
    let _guard = HF_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !t3_gpu_ready(req) {
        return Ok(());
    }
    let _e1 = EnvGuard::unset("LUNATIC_NO_Q6KP");
    let _e2 = EnvGuard::unset("LUNATIC_NO_Q8P");
    let _e3 = EnvGuard::unset("LUNATIC_NO_BURST");
    let _e4 = EnvGuard::unset("LUNATIC_GPU_ROW_SAMPLE");
    let _e5 = EnvGuard::unset("LUNATIC_NO_NVFP4_REP");
    let cfg = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let seed = 42u64;
    let tmp = tempfile::tempdir()?;
    for (out_ty, vocab, is_q6k, label) in
        [(14u32, 16384usize, true, "q6kp"), (40u32, 512usize, false, "nvfp4")]
    {
        let dir = tmp.path().join(label);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("toy.gguf");
        build_dense_qwen35_toy(&path, vocab, out_ty)?;
        let draft_path = dir.join("dflash.gguf");
        build_dflash_toy(&draft_path, T3_H, T3_FF, &[1], 8)?;
        let g = gguf::Gguf::open(&path)?;
        let sc_path = path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;

        let mut eng = Qwen35Cuda::open_on_device_with_path(
            Device::get(0)?,
            &g,
            &sc,
            512,
            32,
            false,
            Some(&path),
        )?;
        let nvfp4_hw = eng.sm.has_nvfp4_hw();
        if is_q6k {
            assert!(eng.lm_head_is_q6kp(), "{label}: Q6KP should be enabled");
        } else if nvfp4_hw {
            assert!(eng.lm_head_is_nvfp4_rep(), "{label}: nvfp4_rep_sm120 should be enabled");
        }
        eng.attach_dflash(&draft_path, &g, &sc)?;
        if is_q6k {
            assert!(eng.lm_head_is_q6kp(), "{label}: Q6KP must remain enabled after attach_dflash");
        } else if nvfp4_hw {
            assert!(eng.lm_head_is_nvfp4_rep(), "{label}: nvfp4_rep_sm120 must remain enabled after attach_dflash");
        }
        if is_q6k || nvfp4_hw {
            assert!(eng.dflash_has_unpacked_lm_head(), "{label}: dflash_w_out must be retained next to screened/repacked w_output");
        }

        let mut plain = Qwen35Cuda::open_on_device_with_path(
            Device::get(0)?,
            &g,
            &sc,
            512,
            32,
            false,
            Some(&path),
        )?;
        let prompt: Vec<u32> = (0..8).map(|i| ((i * 151 + 29 + i * i * 7) % vocab) as u32).collect();
        let n = 24usize;

        plain.reset()?;
        let (plain_greedy, _) = q35_generate(&mut plain, &prompt, n, None)?;
        eng.reset()?;
        let (df_greedy, st_g) = q35_generate(&mut eng, &prompt, n, None)?;
        assert!(st_g.drafted > 0, "{label}: greedy DFlash did not draft");
        assert_eq!(plain_greedy, df_greedy, "{label}: greedy DFlash parity mismatch");

        plain.reset()?;
        let (plain_sampled, _) = q35_generate(&mut plain, &prompt, n, Some((&cfg, seed)))?;
        eng.reset()?;
        let (df_sampled, st_s) = q35_generate(&mut eng, &prompt, n, Some((&cfg, seed)))?;
        assert!(st_s.drafted > 0, "{label}: sampled DFlash did not draft");
        assert_eq!(plain_sampled, df_sampled, "{label}: sampled T=0.6 DFlash parity mismatch");

        let mut prediction = vec![prompt[prompt.len() - 2], prompt[prompt.len() - 1]];
        prediction.extend_from_slice(&df_greedy);
        eng.reset()?;
        let (burst_out, st_b) = q35_generate_pred(&mut eng, &prompt, n, &prediction)?;
        assert_eq!(burst_out, df_greedy, "{label}: DFlash+BurstEdit parity mismatch");
        assert!(st_b.drafted >= 6, "{label}: DFlash+BurstEdit did not draft a wide burst (drafted={})", st_b.drafted);
    }
    Ok(())
}

#[test]
fn qwen35_external_mtp_discovery_and_moe_mtp_parity() -> Result<()> {
    let _guard = HF_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !t3_gpu_ready(req) {
        return Ok(());
    }
    let cfg = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let seed = 42u64;
    let n = 24usize;
    let prompt: Vec<u32> = vec![5, 37, 91, 12, 44, 7, 88, 101];
    let tmp = tempfile::tempdir()?;

    // 1. qwen35moe with inline routed-MoE `blk.2.nextn.*` MTP.
    {
        let dir = tmp.path().join("moe-inline");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("toy-moe.gguf");
        build_moe_qwen35_toy(&path, 512, true)?;
        let g = gguf::Gguf::open(&path)?;
        let sc_path = path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let mut plain = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 0, 1, Some("0"))?;
        let mut mtp = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 1, 1, Some("0"))?;
        assert!(mtp.has_mtp(), "MoE inline MTP must load");
        plain.reset()?;
        let (plain_g, _) = plain.generate_stream(&prompt, n, None, &mut |_| true)?;
        mtp.reset()?;
        let (mtp_g, st_g) = mtp.generate_stream(&prompt, n, None, &mut |_| true)?;
        assert!(st_g.drafted > 0, "MoE MTP greedy did not draft");
        assert_eq!(plain_g, mtp_g, "MoE MTP greedy parity mismatch");
        plain.reset()?;
        let (plain_s, _) = plain.generate_stream(&prompt, n, Some((&cfg, seed)), &mut |_| true)?;
        mtp.reset()?;
        let (mtp_s, st_s) = mtp.generate_stream(&prompt, n, Some((&cfg, seed)), &mut |_| true)?;
        assert!(st_s.drafted > 0, "MoE MTP sampled did not draft");
        assert_eq!(plain_s, mtp_s, "MoE MTP sampled parity mismatch");

        mtp.reset()?;
        let (_, st_chat) = mtp.chat_stream(&prompt, n, Some((&cfg, seed)), &mut |_| true)?;
        assert!(st_chat.drafted > 0, "unpenalized MoE chat did not draft");

        for (temp, presence_penalty) in [(0.0, 1.5), (0.6, -0.5)] {
            let penalized = CudaSampleCfg { temp, presence_penalty, ..cfg };
            let sample = Some((&penalized, seed));

            // Construct the reference from single-step logits. Penalize each distinct
            // reply ID once, excluding the prompt, independently of the MTP routing.
            plain.reset()?;
            let (mut logits, hit) = plain.eval_logits(&prompt)?;
            assert_eq!(hit, 0);
            let mut expected = Vec::with_capacity(n);
            let mut rng = seed;
            for i in 0..n {
                for (id, logit) in logits.iter_mut().enumerate() {
                    if expected.contains(&(id as u32)) {
                        *logit -= presence_penalty;
                    }
                }
                let tok = cuda::runner::sample_host_logits(&logits, &penalized, &mut rng);
                expected.push(tok);
                if i + 1 < n {
                    logits = plain.step_logits(tok, prompt.len() + i)?.1;
                }
            }

            mtp.reset()?;
            let (chat, stats) = mtp.chat_stream(&prompt, n, sample, &mut |_| true)?;
            assert_eq!(stats.drafted, 0, "penalized chat used MTP at temp={temp}");
            assert_eq!(chat, expected, "penalized chat diverged at temp={temp}");

            mtp.reset()?;
            let (direct, stats) = mtp.generate_stream(&prompt, n, sample, &mut |_| true)?;
            assert_eq!(stats.drafted, 0, "penalized generation used MTP at temp={temp}");
            assert_eq!(direct, expected, "penalized generation diverged at temp={temp}");

            // Both engine entry points can bypass the public runner entirely.
            mtp.reset()?;
            let CudaEngine::Qwen35Tp1 { runner, n_draft } = &mut mtp else {
                panic!("expected the inline TP=1 runner");
            };
            let mut output = Vec::new();
            let stats = runner.generate_stream_mtp_sampled(&prompt, n, *n_draft, sample, &mut |tok| {
                output.push(tok);
                true
            })?;
            assert_eq!(stats.drafted, 0, "penalized runner used MTP at temp={temp}");
            assert_eq!(output, expected, "penalized runner diverged at temp={temp}");
        }

        // A MoE MTP prompt longer than one chunk (48 > chunk 32) must still leave a restorable
        // interior-chunk prefix anchor so the next turn hits the prefix cache (`save_prefix_ckpt`
        // after the MTP priming loop + `save_generation_prefix` allowed on >= 3 slots).
        mtp.reset()?;
        let mut long_prompt: Vec<u32> = prompt.clone();
        while long_prompt.len() < 48 {
            long_prompt.extend_from_slice(&prompt);
        }
        long_prompt.truncate(48);
        let (_, st_first) = mtp.chat_stream(&long_prompt, 4, None, &mut |_| true)?;
        assert_eq!(st_first.cached_tokens, 0, "cold long MoE prompt must miss the prefix cache");
        let mut turn2 = long_prompt.clone();
        turn2.extend_from_slice(&[13, 27, 55, 61]);
        let (restored_out, st_hit) = mtp.chat_stream(&turn2, 4, None, &mut |_| true)?;
        assert!(
            st_hit.cached_tokens >= 32,
            "MoE MTP multi-chunk prompt must restore the interior anchor (got {})",
            st_hit.cached_tokens
        );
        assert_eq!(mtp.last_prefix_hit(), st_hit.cached_tokens);
        let mut fresh = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 1, 1, Some("0"))?;
        let (cold_out, _) = fresh.chat_stream(&turn2, 4, None, &mut |_| true)?;
        assert_eq!(restored_out, cold_out, "MoE MTP restored-prefix output must match cold");
        let (_, st_sampled_hit) = mtp.chat_stream(&turn2, 4, Some((&cfg, seed)), &mut |_| true)?;
        assert!(
            st_sampled_hit.cached_tokens >= 32,
            "MoE MTP sampled multi-chunk prompt must restore the interior anchor (got {})",
            st_sampled_hit.cached_tokens
        );
    }

    // 2. Trunk-only `qwen35` + sibling external `mtp-test.gguf` (both `blk.0` and `blk.2` naming).
    for (block_idx, label) in [(0usize, "blk0"), (2usize, "blk2")] {
        let dir = tmp.path().join(format!("ext-{label}"));
        std::fs::create_dir_all(&dir)?;
        let trunk_path = dir.join("trunk.gguf");
        build_dense_qwen35_toy(&trunk_path, 512, 0)?;
        let decoy = dir.join("mtp-wrong-dim.gguf");
        build_external_mtp_toy(&decoy, block_idx, 128)?;
        assert!(
            discover_qwen35_external_mtp(&trunk_path, T3_H as u32).is_none(),
            "{label}: mismatched-dim external mtp decoy must be skipped"
        );
        let mtp_path = dir.join("mtp-test.gguf");
        build_external_mtp_toy(&mtp_path, block_idx, T3_H)?;
        let found = discover_qwen35_external_mtp(&trunk_path, T3_H as u32)
            .with_context(|| format!("{label}: external MTP not discovered"))?;
        assert_eq!(found.file_name().and_then(|s| s.to_str()), Some("mtp-test.gguf"));

        let g = gguf::Gguf::open(&trunk_path)?;
        let sc_path = trunk_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let mut plain = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 0, 1, Some("0"))?;
        let mut mtp = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 1, 1, Some("0"))?;
        assert!(mtp.has_mtp(), "{label}: external MTP must load");
        assert!(dir.join("mtp-test.qsc").is_file(), "{label}: external MTP sidecar was not built");
        let prompt2: Vec<u32> = vec![3, 77, 145, 202, 33, 91, 12, 44];
        plain.reset()?;
        let (plain_g, _) = plain.generate_stream(&prompt2, n, None, &mut |_| true)?;
        mtp.reset()?;
        let (mtp_g, st_g) = mtp.generate_stream(&prompt2, n, None, &mut |_| true)?;
        assert!(st_g.drafted > 0, "{label}: external MTP greedy did not draft");
        assert_eq!(plain_g, mtp_g, "{label}: external MTP greedy parity mismatch");
        plain.reset()?;
        let (plain_s, _) = plain.generate_stream(&prompt2, n, Some((&cfg, seed)), &mut |_| true)?;
        mtp.reset()?;
        let (mtp_s, st_s) = mtp.generate_stream(&prompt2, n, Some((&cfg, seed)), &mut |_| true)?;
        assert!(st_s.drafted > 0, "{label}: external MTP sampled did not draft");
        assert_eq!(plain_s, mtp_s, "{label}: external MTP sampled parity mismatch");
    }
    Ok(())
}
