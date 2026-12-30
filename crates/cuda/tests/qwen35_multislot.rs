#![cfg(feature = "cuda")]
//! Multi-slot batched arena: `num_slots()` / `prefill_ragged_slots()` into per-slot KV/GDN state and
//! batched decode waves (`step_batched_slots`, per-row GDN m1, chunked screened heads) must reproduce
//! the c=1 (`LUNATIC_SLOTS` unset) tokens of each prompt.

use anyhow::Result;
mod common;
use cuda::qwen35::Qwen35Cuda;
use cuda::runtime::{init, Device};
use cuda::CudaSampleCfg;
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
    push_mat(&mut ts, &mut sd, "output.weight".into(), vocab, T3_H, out_ty, 20.0);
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

/// `LUNATIC_SLOTS` is process-wide and the tests in this binary run in parallel; every test that opens
/// an engine takes this lock for its whole body.
static SLOTS_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt_a: Vec<u32> = (0..17).map(|i| (3 + i * 7) % 512).collect();
    let prompt_b: Vec<u32> = (0..40).map(|i| (11 + i * 5) % 512).collect();
    // 3 tokens takes the `m <= 4` decode-attention path, which reads the slot from `frame[1]` too.
    let prompt_c: Vec<u32> = vec![7, 100, 33];
    let prompt_d: Vec<u32> = (0..12).map(|i| (23 + i * 3) % 512).collect();
    let sample = CudaSampleCfg { temp: 0.8, top_k: 40, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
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

fn build_sidecar(path: &Path) -> Result<()> {
    let g = gguf::Gguf::open(path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    Ok(())
}

fn build_dflash_toy(path: &Path, h: usize, n_ff: usize, target_layers: &[u32], block_size: usize) -> Result<()> {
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

/// Three prompts of lengths `[7, 33, 120]` so a prefill crosses `chunk = 32` twice; each prompt's
/// token stream is distinct.
fn t3_prompts() -> Vec<Vec<u32>> {
    [7usize, 33, 120]
        .iter()
        .map(|&n| (0..n).map(|i| ((3 + i * 7 + n * 11) % 512) as u32).collect())
        .collect()
}

fn open_c1(path: &Path, with_mtp: bool) -> Result<Qwen35Cuda> {
    let _one = EnvGuard::unset("LUNATIC_SLOTS");
    let g = gguf::Gguf::open(path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, with_mtp, Some(path))
}

fn open_batch(path: &Path, slots: &str) -> Result<Qwen35Cuda> {
    let _n = EnvGuard::set("LUNATIC_SLOTS", slots);
    let g = gguf::Gguf::open(path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, false, Some(path))
}

/// Run `t3_prompts()` through one batched wave: prefill the three slots in `prefill_order`, then run
/// `n_steps` greedy batched decode steps in `step_order`. Returns the per-slot token sequences
/// (`1 + n_steps` tokens each, indexed by slot).
fn batched_three_slot_sequences(
    path: &Path,
    prefill_order: [usize; 3],
    step_order: [usize; 3],
    n_steps: usize,
) -> Result<Vec<Vec<u32>>> {
    let prompts = t3_prompts();
    let mut eng = open_batch(path, "4")?;
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
        prefill_order.iter().map(|&s| (s, prompts[s].as_slice(), None)).collect();
    let first = eng.prefill_ragged_slots(&reqs)?;
    let mut seqs: Vec<Vec<u32>> = vec![Vec::new(); 3];
    let mut toks = vec![0u32; 3];
    let mut pos = vec![0usize; 3];
    for (i, &s) in prefill_order.iter().enumerate() {
        seqs[s].push(first[i]);
    }
    for s in 0..3 {
        toks[s] = seqs[s][0];
        pos[s] = prompts[s].len();
    }
    for _ in 0..n_steps {
        let slots = step_order.to_vec();
        let row_toks: Vec<u32> = step_order.iter().map(|&s| toks[s]).collect();
        let row_pos: Vec<usize> = step_order.iter().map(|&s| pos[s]).collect();
        let next = eng.step_batched_slots(&slots, &row_toks, &row_pos, &[None; 3])?;
        for (i, &s) in step_order.iter().enumerate() {
            seqs[s].push(next[i]);
            toks[s] = next[i];
            pos[s] += 1;
        }
    }
    assert_eq!(eng.batch_graph_count(), 0, "b=3 is not a graph bucket, so no batched graph is captured");
    Ok(seqs)
}

/// Three prompt slots of lengths `[7, 33, 120]` through 16 batched decode steps must emit the exact
/// c=1 `generate_stream(prompt, 17, None, …)` sequence for every slot.
#[test]
fn batched_decode_matches_c1_greedy() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let prompts = t3_prompts();
    let mut refs: Vec<Vec<u32>> = Vec::new();
    {
        let mut eng = open_c1(&path, false)?;
        assert_eq!(eng.num_slots(), 1);
        for p in &prompts {
            eng.reset()?;
            let mut out = Vec::new();
            eng.generate_stream(p, 17, None, &mut |t| {
                out.push(t);
                true
            })?;
            assert_eq!(out.len(), 17);
            refs.push(out);
        }
    }
    let got = batched_three_slot_sequences(&path, [0, 1, 2], [0, 1, 2], 16)?;
    for (s, p) in prompts.iter().enumerate() {
        assert_eq!(
            got[s], refs[s],
            "slot {s} (prompt len {}) batched wave must match the c=1 greedy sequence",
            p.len()
        );
    }
    Ok(())
}

/// Prefilling in order `[2,0,1]` and stepping in order `[1,2,0]` must not change any slot's tokens.
#[test]
fn batched_decode_permutation_invariance() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let a = batched_three_slot_sequences(&path, [0, 1, 2], [0, 1, 2], 16)?;
    let b = batched_three_slot_sequences(&path, [2, 0, 1], [1, 2, 0], 16)?;
    assert_eq!(a, b, "slot order must not change any token");
    Ok(())
}

/// A slot re-admitted after `reset_seq_slot` must behave like a fresh c=1 run of its new prompt.
#[test]
fn slot_reset_and_reuse() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let prompts = t3_prompts();
    let new_prompt: Vec<u32> = (0..45).map(|i| ((17 + i * 13) % 512) as u32).collect();

    let batched_seq = {
        let mut eng = open_batch(&path, "4")?;
        let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
            (0..3).map(|s| (s, prompts[s].as_slice(), None)).collect();
        let mut toks = eng.prefill_ragged_slots(&reqs)?;
        let mut pos: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        for _ in 0..4 {
            toks = eng.step_batched_slots(&[0, 1, 2], &toks, &pos, &[None; 3])?;
            for p in pos.iter_mut() {
                *p += 1;
            }
        }
        eng.reset_seq_slot(1)?;
        let f = eng.prefill_ragged_slots(&[(1, new_prompt.as_slice(), None)])?;
        let mut seq = vec![f[0]];
        let mut tok = f[0];
        let mut p1 = new_prompt.len();
        for _ in 0..4 {
            let next = eng.step_batched_slots(&[1], &[tok], &[p1], &[None])?;
            seq.push(next[0]);
            tok = next[0];
            p1 += 1;
        }
        seq
    };

    let fresh = {
        let mut eng = open_c1(&path, false)?;
        eng.reset()?;
        let mut out = Vec::new();
        eng.generate_stream(&new_prompt, 5, None, &mut |t| {
            out.push(t);
            true
        })?;
        out
    };
    assert_eq!(batched_seq, fresh, "reused slot 1 must match a fresh c=1 run of the new prompt");
    Ok(())
}

/// `samples = [None, Some(cfg), None]` waves are deterministic from the same seeds, and the greedy
/// rows equal the same wave when the sampled row is given `temp: 0.0` (both take `Head::AllLogits`).
fn mixed_wave(path: &Path, sample_cfg: CudaSampleCfg) -> Result<Vec<Vec<u32>>> {
    let prompts = t3_prompts();
    let seed = 42u64;
    let samples = vec![None, Some((sample_cfg, seed)), None];
    let mut eng = open_batch(path, "4")?;
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = vec![
        (0, prompts[0].as_slice(), None),
        (1, prompts[1].as_slice(), Some((sample_cfg, seed))),
        (2, prompts[2].as_slice(), None),
    ];
    let first = eng.prefill_ragged_slots(&reqs)?;
    let mut seqs: Vec<Vec<u32>> = (0..3).map(|s| vec![first[s]]).collect();
    let mut toks = first;
    let mut pos: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    for _ in 0..8 {
        let next = eng.step_batched_slots(&[0, 1, 2], &toks, &pos, &samples)?;
        for s in 0..3 {
            seqs[s].push(next[s]);
        }
        toks = next;
        for p in pos.iter_mut() {
            *p += 1;
        }
    }
    Ok(seqs)
}

#[test]
fn mixed_greedy_and_sampled_rows() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let sampled = CudaSampleCfg { temp: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let a = mixed_wave(&path, sampled)?;
    let b = mixed_wave(&path, sampled)?;
    assert_eq!(a, b, "same seeds must reproduce the same mixed greedy/sampled wave");
    let greedy = CudaSampleCfg { temp: 0.0, ..sampled };
    let c = mixed_wave(&path, greedy)?;
    assert_eq!(a[0], c[0], "greedy row 0 must match the temp-0.0 AllLogits wave");
    assert_eq!(a[2], c[2], "greedy row 2 must match the temp-0.0 AllLogits wave");
    Ok(())
}

/// A batched wave must not clobber the c=1 arena: a lone greedy request keeps its prefix anchor and
/// its DFlash draft after batched waves ran beside it.
#[test]
fn c1_prefix_and_draft_survive_batched_wave() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    let draft_path = tmp.path().join("dflash.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_dflash_toy(&draft_path, T3_H, T3_FF, &[1], 8)?;
    build_sidecar(&path)?;

    let g = gguf::Gguf::open(&path)?;
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    let mut eng = {
        let _n = EnvGuard::set("LUNATIC_SLOTS", "4");
        Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, false, Some(&path))?
    };
    eng.attach_dflash(&draft_path, &g, &sc)?;

    let prompts = t3_prompts();
    let run_batched_wave = |eng: &mut Qwen35Cuda| -> Result<()> {
        let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
            vec![(0, prompts[0].as_slice(), None), (1, prompts[2].as_slice(), None)];
        let mut toks = eng.prefill_ragged_slots(&reqs)?;
        let mut pos = vec![prompts[0].len(), prompts[2].len()];
        for _ in 0..4 {
            toks = eng.step_batched_slots(&[0, 1], &toks, &pos, &[None, None])?;
            for p in pos.iter_mut() {
                *p += 1;
            }
        }
        Ok(())
    };

    run_batched_wave(&mut eng)?;

    let p1: Vec<u32> = (0..24).map(|i| ((5 + i * 11) % 512) as u32).collect();
    let hit0 = eng.restore_prefix_or_reset(&p1, false)?;
    assert_eq!(hit0, 0, "cold c=1 turn must miss the prefix cache after a batched wave");
    let mut out1 = Vec::new();
    eng.generate_stream(&p1, 4, None, &mut |t| {
        out1.push(t);
        true
    })?;
    assert_eq!(out1.len(), 4);

    run_batched_wave(&mut eng)?;

    let mut p2 = p1.clone();
    p2.extend_from_slice(&[77, 88, 91, 101, 123, 145]);
    let hit = eng.restore_prefix_or_reset(&p2, false)?;
    assert_eq!(eng.last_prefix_hit, hit);
    assert!(hit > 0, "c=1 prefix anchor must survive a batched wave (hit={hit})");
    let mut out2 = Vec::new();
    let st = eng.generate_stream(&p2[hit..], 4, None, &mut |t| {
        out2.push(t);
        true
    })?;
    assert_eq!(out2.len(), 4);
    assert!(st.drafted > 0, "the DFlash draft must stay attached to c=1 after a batched wave");
    Ok(())
}

/// A `Q8_0` (`Q8P`) and a `Q6_K` (`Q6KP`) lm head at 20 batched rows: the chunked screened greedy
/// head (16-row screen chunks) and the 4-row chunked `Head::AllLogits` head must match c=1 `step_m1`.
#[test]
fn screened_q8p_and_q6kp_batched_head_matches_m1() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let _no_q6kp = EnvGuard::unset("LUNATIC_NO_Q6KP");
    let _no_q8p = EnvGuard::unset("LUNATIC_NO_Q8P");
    let tmp = tempfile::tempdir()?;
    for (out_ty, label, expect_q8) in [(8u32, "q8p", true), (14u32, "q6kp", false)] {
        let dir = tmp.path().join(label);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("toy.gguf");
        build_dense_qwen35_toy(&path, 16384, out_ty)?;
        build_sidecar(&path)?;
        let prompts: Vec<Vec<u32>> = (0..20)
            .map(|s| (0..(6 + s % 5)).map(|i| ((3 + s * 97 + i * 131) % 16384) as u32).collect())
            .collect();

        // c=1 references: prefill each prompt cold, then one `step_m1`.
        let mut refs = Vec::with_capacity(prompts.len());
        {
            let mut eng = open_c1(&path, false)?;
            if expect_q8 {
                assert!(eng.lm_head_is_q8p(), "{label}: Q8P should be enabled");
            } else {
                assert!(eng.lm_head_is_q6kp(), "{label}: Q6KP should be enabled");
            }
            for p in &prompts {
                eng.reset()?;
                let t0 = eng.prefill(p, false)?;
                refs.push(eng.step_m1(t0, p.len())?);
            }
        }

        let mut eng = open_batch(&path, "20")?;
        assert_eq!(eng.num_slots(), 20);
        if expect_q8 {
            assert!(eng.lm_head_is_q8p(), "{label}: Q8P should be enabled");
        } else {
            assert!(eng.lm_head_is_q6kp(), "{label}: Q6KP should be enabled");
        }
        let slots: Vec<usize> = (0..20).collect();
        let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
            prompts.iter().enumerate().map(|(s, p)| (s, p.as_slice(), None)).collect();
        let first = eng.prefill_ragged_slots(&reqs)?;
        let pos: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let next = eng.step_batched_slots(&slots, &first, &pos, &vec![None; 20])?;
        for s in 0..20 {
            assert_eq!(
                next[s], refs[s],
                "{label}: slot {s} chunked screened argmax must equal the c=1 `step_m1` argmax"
            );
        }

        // All-sampled 8-row wave (`temp: 0.0` draws the argmax): exercises `Head::AllLogits` on the
        // repacked head, which chunks `w_output` GEMMs by 4 rows.
        let cfg = CudaSampleCfg { temp: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        for s in 0..8 {
            eng.reset_seq_slot(s)?;
        }
        let reqs8: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = prompts[..8]
            .iter()
            .enumerate()
            .map(|(s, p)| (s, p.as_slice(), Some((cfg, 7u64 + s as u64))))
            .collect();
        let first8 = eng.prefill_ragged_slots(&reqs8)?;
        let slots8: Vec<usize> = (0..8).collect();
        let pos8: Vec<usize> = prompts[..8].iter().map(|p| p.len()).collect();
        let samples8: Vec<Option<(CudaSampleCfg, u64)>> =
            (0..8).map(|s| Some((cfg, 7u64 + s as u64))).collect();
        let next8 = eng.step_batched_slots(&slots8, &first8, &pos8, &samples8)?;
        for s in 0..8 {
            assert_eq!(
                next8[s], refs[s],
                "{label}: temp-0.0 sampled row {s} (chunked `Head::AllLogits`) must equal c=1 `step_m1`"
            );
        }
    }
    Ok(())
}

/// Run one mixed `[None, Some((sample, seed))]` b=2 wave (head `Head::AllLogits`) on slots 2/3, with
/// `Q35_NO_GRAPH` set to `graphless`, and return the two token sequences plus `batch_graph_count()`
/// after each decode step.
fn mixed_pair_wave(
    path: &Path,
    pair: [&[u32]; 2],
    sample: Option<(CudaSampleCfg, u64)>,
    graphless: bool,
) -> Result<(Vec<Vec<u32>>, Vec<usize>)> {
    let _g = if graphless {
        EnvGuard::set("Q35_NO_GRAPH", "1")
    } else {
        EnvGuard::unset("Q35_NO_GRAPH")
    };
    let samples = vec![None, sample];
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
        vec![(2, pair[0], None), (3, pair[1], sample)];
    let mut eng = open_batch(path, "4")?;
    let first = eng.prefill_ragged_slots(&reqs)?;
    let mut seqs: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut toks = first;
    let mut pos: Vec<usize> = pair.iter().map(|p| p.len()).collect();
    let mut counts = Vec::new();
    for _ in 0..6 {
        let next = eng.step_batched_slots(&[2, 3], &toks, &pos, &samples)?;
        for s in 0..2 {
            seqs[s].push(next[s]);
        }
        toks = next;
        for p in pos.iter_mut() {
            *p += 1;
        }
        counts.push(eng.batch_graph_count());
    }
    Ok((seqs, counts))
}

/// Batched decode waves capture a per-bucket CUDA graph: the first step of a `(B, greedy)` bucket runs
/// graphless, the second captures it, and the replayed steps 3..6 read the fresh `d_row_slot` /
/// `d_row_pos` / `d_tokens` host writes so the tokens stay exact.
#[test]
fn batched_wave_uses_graph_bucket() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let prompts = t3_prompts();
    let pair = [prompts[0].as_slice(), prompts[1].as_slice()];
    let sample = CudaSampleCfg { temp: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let seed = 12_345u64;

    // c=1 greedy reference: 7 tokens (prefill token + 6 decode steps) per prompt.
    let mut refs: Vec<Vec<u32>> = Vec::new();
    {
        let mut eng = open_c1(&path, false)?;
        for p in pair {
            eng.reset()?;
            let mut out = Vec::new();
            eng.generate_stream(p, 7, None, &mut |t| {
                out.push(t);
                true
            })?;
            refs.push(out);
        }
    }

    let mut eng = open_batch(&path, "4")?;
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
        vec![(0, pair[0], None), (1, pair[1], None)];
    let first = eng.prefill_ragged_slots(&reqs)?;
    let mut seqs: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut toks = first;
    let mut pos: Vec<usize> = pair.iter().map(|p| p.len()).collect();
    for step in 0..6 {
        let next = eng.step_batched_slots(&[0, 1], &toks, &pos, &[None, None])?;
        for s in 0..2 {
            seqs[s].push(next[s]);
        }
        toks = next;
        for p in pos.iter_mut() {
            *p += 1;
        }
        assert_eq!(
            eng.batch_graph_count(),
            usize::from(step > 0),
            "greedy b=2 wave: step 1 warms up graphless, step 2 captures the `(2, true)` bucket"
        );
    }
    for s in 0..2 {
        assert_eq!(
            seqs[s], refs[s],
            "slot {s} graph-replayed greedy wave must match the c=1 sequence"
        );
    }

    // Mixed wave (`[None, Some(temp 0.8)]` -> `Head::AllLogits`) on slots 2/3: graphless reference
    // first, then the captured `(2, false)` bucket replaying steps 3..6.
    let (mixed_ref, ref_counts) = mixed_pair_wave(&path, pair, Some((sample, seed)), true)?;
    assert_eq!(ref_counts, vec![0; 6], "Q35_NO_GRAPH=1 must never capture a batched graph");
    let (mixed_graph, counts) = mixed_pair_wave(&path, pair, Some((sample, seed)), false)?;
    assert_eq!(
        counts,
        vec![0, 1, 1, 1, 1, 1],
        "mixed b=2 wave: step 1 warms up graphless, step 2 captures the `(2, false)` bucket"
    );
    assert_eq!(
        mixed_graph, mixed_ref,
        "mixed b=2 wave must reproduce the graphless wave of the same seeds"
    );
    Ok(())
}

/// Default settings (`LUNATIC_GDN_FP16_STATE` unset): c=1 FP32, batched arena FP16. A two-slot wave
/// must prefill and decode without error and return one valid token per row.
#[test]
fn batched_fp16_state_default_runs() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _no_fp16_env = EnvGuard::unset("LUNATIC_GDN_FP16_STATE");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let prompts = t3_prompts();
    let mut eng = open_batch(&path, "2")?;
    assert_eq!(eng.num_slots(), 2);
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> =
        vec![(0, prompts[0].as_slice(), None), (1, prompts[1].as_slice(), None)];
    let mut toks = eng.prefill_ragged_slots(&reqs)?;
    assert_eq!(toks.len(), 2);
    assert!(toks.iter().all(|&t| (t as usize) < 512), "prefill must emit valid tokens: {toks:?}");
    let mut pos = vec![prompts[0].len(), prompts[1].len()];
    for _ in 0..4 {
        toks = eng.step_batched_slots(&[0, 1], &toks, &pos, &[None, None])?;
        assert_eq!(toks.len(), 2, "a batched step must return one token per row");
        assert!(toks.iter().all(|&t| (t as usize) < 512), "batched step emitted invalid tokens: {toks:?}");
        for p in pos.iter_mut() {
            *p += 1;
        }
    }
    Ok(())
}

/// Prompts for the batched per-slot prefix-reuse tests: `A` is `24 >= Q35_BATCH_PREFIX_MIN` tokens,
/// `B = A ++ 8` tokens, and `C` differs from `A` at token 3.
fn prefix_prompts() -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let a: Vec<u32> = (0..24).map(|i| ((5 + i * 11) % 512) as u32).collect();
    let mut b = a.clone();
    b.extend((0..8).map(|i| ((29 + i * 7) % 512) as u32));
    let mut c = a.clone();
    c[3] = (c[3] + 1) % 512;
    (a, b, c)
}

/// A second turn on the same batched slot whose prompt extends the cached one must restore the
/// per-slot GDN snapshot, prefill only the new suffix, and match a full c=1 prefill + decode of `B`.
#[test]
fn batch_prefix_reuse_matches_full_prefill() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let _no_off = EnvGuard::unset("LUNATIC_NO_BATCH_PREFIX");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let (a, b, _c) = prefix_prompts();

    // c=1 reference: 5 tokens (prefill token + 4 decode steps) from the full prompt `B`.
    let mut want = Vec::new();
    {
        let mut eng = open_c1(&path, false)?;
        eng.reset()?;
        eng.generate_stream(&b, 5, None, &mut |t| {
            want.push(t);
            true
        })?;
    }

    let mut eng = open_batch(&path, "2")?;
    // Turn 1 on slot 0: prefill `A`, decode 3 tokens, then release the slot the way `serve` does
    // (`reset_seq_slot` before the next request is admitted).
    let first_a = eng.prefill_ragged_slots(&[(0, a.as_slice(), None)])?;
    let mut tok = first_a[0];
    for i in 0..3 {
        tok = eng.step_batched_slots(&[0], &[tok], &[a.len() + i], &[None])?[0];
    }
    eng.reset_seq_slot(0)?;
    // Turn 2 on the same slot: `B` extends the cached prompt `A`, so prefill starts at `a.len()`.
    let first_b = eng.prefill_ragged_slots(&[(0, b.as_slice(), None)])?;
    assert_eq!(
        eng.last_batch_prefix_hit(),
        a.len(),
        "B extends the cached prompt A, so the batched prefill must reuse all 24 tokens"
    );
    let mut got = vec![first_b[0]];
    let mut t = first_b[0];
    for i in 0..4 {
        t = eng.step_batched_slots(&[0], &[t], &[b.len() + i], &[None])?[0];
        got.push(t);
    }
    assert_eq!(got, want, "a prefix-reused batched prefill must match the full c=1 prefill of B");
    Ok(())
}

/// A prefix-hit suffix that spans more than one `chunk` (24-token prefix + 40-token suffix at
/// `chunk = 32`) must prefill from `pos0` across two chunk launches and match the full c=1 prefill.
#[test]
fn batch_prefix_reuse_multi_chunk_suffix() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let _no_off = EnvGuard::unset("LUNATIC_NO_BATCH_PREFIX");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let (a, _b, _c) = prefix_prompts();
    let mut long = a.clone();
    long.extend((0..40).map(|i| ((43 + i * 9) % 512) as u32));
    assert_eq!(a.len(), 24);
    assert_eq!(long.len(), 64);

    // c=1 reference: 5 tokens (prefill token + 4 decode steps) from the full prompt.
    let mut want = Vec::new();
    {
        let mut eng = open_c1(&path, false)?;
        eng.reset()?;
        eng.generate_stream(&long, 5, None, &mut |t| {
            want.push(t);
            true
        })?;
    }

    let mut eng = open_batch(&path, "2")?;
    eng.prefill_ragged_slots(&[(0, a.as_slice(), None)])?;
    eng.reset_seq_slot(0)?;
    let first = eng.prefill_ragged_slots(&[(0, long.as_slice(), None)])?;
    assert_eq!(
        eng.last_batch_prefix_hit(),
        a.len(),
        "the 40-token suffix after the 24-token prefix must reuse A and span two chunks"
    );
    let mut got = vec![first[0]];
    let mut t = first[0];
    for i in 0..4 {
        t = eng.step_batched_slots(&[0], &[t], &[long.len() + i], &[None])?[0];
        got.push(t);
    }
    assert_eq!(got, want, "a multi-chunk suffix prefill after a prefix hit must match c=1");
    Ok(())
}

/// A different prompt on a slot (differing at token 3) must miss the cache, zero the slot's arena
/// state and match a fresh c=1 run.
#[test]
fn batch_prefix_miss_on_different_prompt() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparisons exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let _no_off = EnvGuard::unset("LUNATIC_NO_BATCH_PREFIX");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let (a, _b, c) = prefix_prompts();

    let mut want = Vec::new();
    {
        let mut eng = open_c1(&path, false)?;
        eng.reset()?;
        eng.generate_stream(&c, 1, None, &mut |t| {
            want.push(t);
            true
        })?;
    }

    let mut eng = open_batch(&path, "2")?;
    eng.prefill_ragged_slots(&[(0, a.as_slice(), None)])?;
    eng.reset_seq_slot(0)?;
    let first_c = eng.prefill_ragged_slots(&[(0, c.as_slice(), None)])?;
    assert_eq!(eng.last_batch_prefix_hit(), 0, "C differs from A at token 3: no prefix reuse");
    assert_eq!(first_c, want, "a cache-miss prefill on a reused slot must equal a fresh c=1 run");
    Ok(())
}

/// With `LUNATIC_NO_BATCH_PREFIX=1` the batched slot keeps no snapshot: a second turn whose prompt
/// extends the first must prefill from `0`, offer no hint and still match the c=1 first token.
#[test]
fn batch_prefix_disabled_never_reuses() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Both arenas FP16 keeps the batched-vs-c=1 token comparison exact.
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let _off = EnvGuard::set("LUNATIC_NO_BATCH_PREFIX", "1");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let (a, b, _c) = prefix_prompts();

    let mut want = Vec::new();
    {
        let mut eng = open_c1(&path, false)?;
        eng.reset()?;
        eng.generate_stream(&b, 1, None, &mut |t| {
            want.push(t);
            true
        })?;
    }

    let mut eng = open_batch(&path, "2")?;
    eng.prefill_ragged_slots(&[(0, a.as_slice(), None)])?;
    eng.reset_seq_slot(0)?;
    let first_b = eng.prefill_ragged_slots(&[(0, b.as_slice(), None)])?;
    assert_eq!(eng.last_batch_prefix_hit(), 0, "LUNATIC_NO_BATCH_PREFIX=1 must prefill from 0");
    assert_eq!(eng.batched_slot_hint(&b, &[0, 1]), None, "no snapshot means no hint");
    assert_eq!(first_b, want, "prefix-disabled prefill of B must match the c=1 first token");
    Ok(())
}

/// `batched_slot_hint` offers only the free slots whose cached prompt is a proper, non-empty prefix of
/// the incoming prompt (`>= Q35_BATCH_PREFIX_MIN` tokens), longest such.
#[test]
fn batched_slot_hint_picks_prefix_slot() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !gpu_ready(req) {
        return Ok(());
    }
    let _lock = SLOTS_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _fp16 = EnvGuard::set("LUNATIC_GDN_FP16_STATE", "1");
    let _no_off = EnvGuard::unset("LUNATIC_NO_BATCH_PREFIX");
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?;
    build_sidecar(&path)?;
    let (a, b, c) = prefix_prompts();
    let d: Vec<u32> = (0..20).map(|i| ((41 + i * 5) % 512) as u32).collect();
    let mut d_ext = d.clone();
    d_ext.extend([7u32, 8, 9]);
    let short: Vec<u32> = (0..8).map(|i| ((60 + i * 3) % 512) as u32).collect();
    let mut short_ext = short.clone();
    short_ext.extend([11u32, 12, 13]);

    let mut eng = open_batch(&path, "2")?;
    eng.prefill_ragged_slots(&[(0, a.as_slice(), None), (1, d.as_slice(), None)])?;
    assert_eq!(eng.batched_slot_hint(&b, &[0, 1]), Some(0), "slot 0 holds A, a prefix of B");
    assert_eq!(eng.batched_slot_hint(&d_ext, &[0, 1]), Some(1), "slot 1 holds D, a prefix of D++extra");
    assert_eq!(eng.batched_slot_hint(&c, &[0, 1]), None, "C extends neither cached prompt");
    assert_eq!(eng.batched_slot_hint(&b, &[1]), None, "only candidate slots are considered");
    assert_eq!(eng.batched_slot_hint(&a, &[0, 1]), None, "an exact match is not a proper prefix");
    // A cached prompt shorter than `Q35_BATCH_PREFIX_MIN` is never offered.
    eng.reset_seq_slot(0)?;
    eng.prefill_ragged_slots(&[(0, short.as_slice(), None)])?;
    assert_eq!(
        eng.batched_slot_hint(&short_ext, &[0, 1]),
        None,
        "an 8-token cached prompt is below the 16-token minimum"
    );
    Ok(())
}
