#![cfg(feature = "cuda")]
//! Task 2: multi-slot batched arena — `num_slots()` and `prefill_ragged_slots()` into per-slot KV/GDN
//! state must reproduce the c=1 (`LUNATIC_SLOTS` unset) first token of each prompt.

use anyhow::Result;
use cuda::qwen35::Qwen35Cuda;
use cuda::runtime::{init, Device};
use cuda::CudaSampleCfg;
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
    ty: u32, // 0 = F32, 30 = BF16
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
        other => panic!("unsupported toy matrix ty {other}"),
    }
}

fn push_vec(ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, ne: usize, scale: f32, bias: f32) {
    *sd += 1;
    ts.push(TensorDef { name, dims: vec![ne as u64], ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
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

fn build_dense_qwen35_toy(path: &Path, vocab: usize) -> Result<()> {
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
    push_mat(&mut ts, &mut sd, "output.weight".into(), vocab, T3_H, 0, 20.0);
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

fn gpu_ready(req: bool) -> bool {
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
fn prefill_ragged_two_slots_matches_c1_first_token() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt_a: Vec<u32> = (0..17).map(|i| (3 + i * 7) % 512).collect();
    let prompt_b: Vec<u32> = (0..40).map(|i| (11 + i * 5) % 512).collect();
    // 3 tokens takes the `m <= 4` decode-attention path, which reads the slot from `frame[1]` too.
    let prompt_c: Vec<u32> = vec![7, 100, 33];
    let prompt_d: Vec<u32> = (0..12).map(|i| (23 + i * 3) % 512).collect();
    let sample = CudaSampleCfg { temp: 0.8, top_k: 40, top_p: 0.9, min_p: 0.0 };
    let seed = 12_345u64;

    // c=1 reference first token for each prompt (chunk 32 splits prompt_b into 32 + 8).
    let c1_first = |p: &[u32], samp: Option<(&CudaSampleCfg, u64)>| -> Result<u32> {
        let _one = EnvGuard::unset("LUNATIC_SLOTS");
        let mut e = Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, false, Some(&path))?;
        assert_eq!(e.num_slots(), 1);
        let mut out = Vec::new();
        e.generate_stream(p, 1, samp, &mut |t| {
            out.push(t);
            true
        })?;
        Ok(out[0])
    };
    let ref_a = c1_first(&prompt_a, None)?;
    let ref_b = c1_first(&prompt_b, None)?;
    let ref_c = c1_first(&prompt_c, None)?;
    let ref_d = c1_first(&prompt_d, Some((&sample, seed)))?;

    let _two = EnvGuard::set("LUNATIC_SLOTS", "2");
    let mut eng = Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, false, Some(&path))?;
    assert_eq!(eng.num_slots(), 2);
    assert_eq!(eng.slot_ctx_cap(), 512);
    let got = eng.prefill_ragged_slots(&[(0, prompt_a.as_slice(), None), (1, prompt_b.as_slice(), None)])?;
    assert_eq!(got, vec![ref_a, ref_b], "slot 0 and slot 1 first tokens must equal the c=1 first tokens");

    // Reusing a slot after `reset_seq_slot`: short prompt (m <= 4) and a sampled row.
    eng.reset_seq_slot(0)?;
    let got_c = eng.prefill_ragged_slots(&[(0, prompt_c.as_slice(), None)])?;
    assert_eq!(got_c, vec![ref_c], "short prompt in a reused slot must equal the c=1 first token");
    eng.reset_seq_slot(1)?;
    let got_d = eng.prefill_ragged_slots(&[(1, prompt_d.as_slice(), Some((sample, seed)))])?;
    assert_eq!(got_d, vec![ref_d], "sampled row in a reused slot must equal the c=1 sampled first token");
    Ok(())
}
