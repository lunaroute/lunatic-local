//! A small random Qwen4 with a DFlash-2 drafter, with the real model's widths, which the M5 kernels need. The lanes'
//! tests share it: `qwen4_lanes.rs` here and `lanes_tests.rs` in `crates/serve`.

use anyhow::Result;
use gguf::test_writer::{
    self, put_kv_bool_arr, put_kv_f32, put_kv_str, put_kv_u32, put_kv_u32_arr, put_kv_u64_arr,
    TensorDef,
};
use gguf::Gguf;
use half::f16;
use model::qwen4::Qwen4Config;
use sidecar::Sidecar;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const E: usize = 2048;
pub const VOCAB: usize = 512;
/// The drafter's window: short, so that its rings wrap.
pub const WINDOW: usize = 64;

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 20) % n as u64) as usize
    }
    pub fn tokens(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| 3 + self.below(VOCAB - 3) as u32).collect()
    }
    pub fn f32s(&mut self, n: usize, mean: f32, spread: f32) -> Vec<f32> {
        (0..n).map(|_| mean + spread * ((self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0)).collect()
    }
}

/// `(name, dims, ggml type, bytes)`
type Tensor = (String, Vec<u64>, u32, Vec<u8>);

fn floats(name: &str, dims: &[u64], mean: f32, spread: f32, r: &mut Rng) -> Tensor {
    let v = r.f32s(dims.iter().product::<u64>() as usize, mean, spread);
    (name.into(), dims.to_vec(), 0, bytemuck::cast_slice(&v).to_vec())
}

/// `blocks` blocks, repeating a random pool whose length shares no factor with a tensor's rows or experts.
fn blocks(blocks: usize, mut block: impl FnMut(&mut Vec<u8>)) -> Vec<u8> {
    const POOL: usize = 8191;
    let mut pool = Vec::new();
    (0..blocks.min(POOL)).for_each(|_| block(&mut pool));
    let size = pool.len() / blocks.min(POOL);
    let mut out = Vec::with_capacity(blocks * size);
    while out.len() < blocks * size {
        out.extend_from_slice(&pool[..pool.len().min(blocks * size - out.len())]);
    }
    out
}

/// Q4_K with weights within about +-`spread`.
fn q4k(name: &str, dims: &[u64], spread: f32, r: &mut Rng) -> Tensor {
    let bytes = blocks(dims.iter().product::<u64>() as usize / 256, |out| {
        out.extend_from_slice(&f16::from_f32(spread / 8.0 / 32.0).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(spread * 7.5 / 8.0 / 32.0).to_le_bytes());
        out.extend((0..12).map(|_| 24 + (r.next() >> 30) as u8 % 16));
        out.extend((0..128).map(|_| (r.next() >> 30) as u8));
    });
    (name.into(), dims.to_vec(), 12, bytes)
}

fn q8(name: &str, dims: &[u64], spread: f32, r: &mut Rng) -> Tensor {
    let bytes = blocks(dims.iter().product::<u64>() as usize / 32, |out| {
        out.extend_from_slice(&f16::from_f32(spread / 127.0).to_le_bytes());
        out.extend((0..32).map(|_| ((r.next() >> 30) as i8).max(-127) as u8));
    });
    (name.into(), dims.to_vec(), 8, bytes)
}

fn bf16(name: &str, dims: &[u64], spread: f32, r: &mut Rng) -> Tensor {
    let v = r.f32s(dims.iter().product::<u64>() as usize, 0.0, spread);
    (name.into(), dims.to_vec(), 30, v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect())
}

enum Kv {
    Str(&'static str),
    U32(u32),
    F32(f32),
    Bools(Vec<bool>),
    U32s(Vec<u32>),
    U64s(Vec<u64>),
}

fn write_gguf(path: &Path, kvs: &[(&str, Kv)], tensors: &[Tensor]) -> Result<()> {
    let mut metadata = Vec::new();
    for (key, value) in kvs {
        match value {
            Kv::Str(value) => put_kv_str(&mut metadata, key, value),
            Kv::U32(value) => put_kv_u32(&mut metadata, key, *value),
            Kv::F32(value) => put_kv_f32(&mut metadata, key, *value),
            Kv::Bools(values) => put_kv_bool_arr(&mut metadata, key, values),
            Kv::U32s(values) => put_kv_u32_arr(&mut metadata, key, values),
            Kv::U64s(values) => put_kv_u64_arr(&mut metadata, key, values),
        }
    }
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(name, dims, ty, bytes)| TensorDef {
            name: name.clone(),
            dims: dims.clone(),
            ty: *ty,
            bytes: bytes.as_slice(),
        })
        .collect();
    test_writer::write_gguf(path, &metadata, kvs.len() as u64, &tensors)?;
    Ok(())
}

/// Two recurrent layers, the second with the PLE, and two of attention, which chooses 16 blocks of 4 tokens and so
/// reads the whole context up to 64 tokens only.
pub fn write_trunk_vocab(path: &Path, vocab_size: usize) -> Result<()> {
    let r = &mut Rng(0x5EED_1234_5678_9ABC);
    let (e, vocab, hc, lr) = (E as u64, vocab_size as u64, 4 * E as u64, 256u64);
    let (nk, nv, ds, nh, nkv, hd) = (16u64, 32u64, 128u64, 16u64, 2u64, 256u64);
    let (val, conv) = (nv * ds, 2 * nk * ds + nv * ds);
    let (n_exp, ff, ple_heads, ple_hd) = (256u64, 256u64, 8u64, 32u64);
    let ple_vocab = [29u64, 31, 37, 41, 43, 47, 53, 59];
    let ple_off: Vec<u64> = (0..8).map(|i| ple_vocab[..i].iter().sum()).collect();
    let kvs = [
        ("general.architecture", Kv::Str("qwen4exp")),
        ("qwen4exp.block_count", Kv::U32(4)),
        ("qwen4exp.embedding_length", Kv::U32(E as u32)),
        ("qwen4exp.expert_feed_forward_length", Kv::U32(ff as u32)),
        ("qwen4exp.expert_shared_feed_forward_length", Kv::U32(512)),
        ("qwen4exp.expert_count", Kv::U32(n_exp as u32)),
        ("qwen4exp.expert_used_count", Kv::U32(8)),
        ("qwen4exp.expert_weights_scale", Kv::F32(1.0)),
        ("qwen4exp.attention.head_count", Kv::U32(nh as u32)),
        ("qwen4exp.attention.head_count_kv", Kv::U32(nkv as u32)),
        ("qwen4exp.attention.key_length", Kv::U32(hd as u32)),
        ("qwen4exp.attention.value_length", Kv::U32(hd as u32)),
        ("qwen4exp.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("qwen4exp.rope.dimension_count", Kv::U32(64)),
        ("qwen4exp.rope.freq_base", Kv::F32(1e7)),
        ("qwen4exp.ssm.inner_size", Kv::U32(val as u32)),
        ("qwen4exp.ssm.state_size", Kv::U32(ds as u32)),
        ("qwen4exp.ssm.conv_kernel", Kv::U32(4)),
        ("qwen4exp.ssm.group_count", Kv::U32(nk as u32)),
        ("qwen4exp.ssm.time_step_rank", Kv::U32(nv as u32)),
        ("qwen4exp.hyper_connection.count", Kv::U32(4)),
        ("qwen4exp.hyper_connection.low_rank", Kv::U32(lr as u32)),
        ("qwen4exp.attention.indexer.head_count", Kv::U32(4)),
        ("qwen4exp.attention.indexer.key_length", Kv::U32(128)),
        ("qwen4exp.attention.indexer.top_k", Kv::U32(64)),
        ("qwen4exp.attention.recurrent_layers", Kv::Bools(vec![true, true, false, false])),
        ("qwen4exp.attention.compress_ratios", Kv::U32s(vec![0, 0, 4, 4])),
        ("qwen4exp.ple.layers", Kv::U32s(vec![1])),
        ("qwen4exp.ple.ngram_size", Kv::U32(3)),
        ("qwen4exp.ple.heads_per_ngram", Kv::U32(4)),
        ("qwen4exp.embedding_length_per_layer_input", Kv::U32(ple_hd as u32)),
        ("qwen4exp.ple.conv_kernel", Kv::U32(4)),
        ("qwen4exp.ple.eos_token_id", Kv::U32(1)),
        ("qwen4exp.ple.layer_multipliers", Kv::U64s(vec![17, 31, 53])),
        ("qwen4exp.ple.head_offsets", Kv::U64s(ple_off)),
        ("qwen4exp.ple.head_vocab_sizes", Kv::U64s(ple_vocab.to_vec())),
        ("qwen4exp.context_length", Kv::U32(65536)),
    ];
    let mut t = vec![
        q8("token_embd.weight", &[e, vocab], 0.35, r),
        floats("output_hc_norm.weight", &[hc], 1.0, 0.15, r),
        q8("output_hc_down.weight", &[hc, lr], 0.03, r),
        q8("output_hc_up.weight", &[lr, hc], 0.05, r),
        q8("output.weight", &[e, vocab], 0.1, r),
        q8("per_layer_token_embd.weight", &[ple_hd, ple_vocab.iter().sum()], 0.25, r),
    ];
    for il in 0..4 {
        let n = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            t.push(bf16(&n("ple_key.weight"), &[ple_heads * ple_hd, hc], 0.5, r));
            t.push(bf16(&n("ple_value.weight"), &[ple_heads * ple_hd, e], 0.5, r));
            t.push(floats(&n("ple_norm_key.weight"), &[hc], 1.0, 0.1, r));
            t.push(floats(&n("ple_norm_query.weight"), &[hc], 1.0, 0.1, r));
            t.push(floats(&n("ple_norm_conv.weight"), &[hc], 1.0, 0.1, r));
            t.push(bf16(&n("ple_conv1d.weight"), &[4, hc], 0.3, r));
        }
        for part in ["attn", "ffn"] {
            t.push(floats(&n(&format!("hc_{part}_norm.weight")), &[hc], 1.0, 0.1, r));
            t.push(q8(&n(&format!("hc_{part}_down_inject.weight")), &[hc, lr + 4], 0.03, r));
            t.push(q8(&n(&format!("hc_{part}_up.weight")), &[lr, hc], 0.05, r));
        }
        if il < 2 {
            t.push(q8(&n("attn_qkv_gate.weight"), &[e, conv + val], 0.05, r));
            t.push(q8(&n("ssm_beta_alpha.weight"), &[e, 2 * nv], 0.05, r));
            t.push(floats(&n("ssm_conv1d.weight"), &[4, conv], 0.0, 0.5, r));
            t.push(floats(&n("ssm_dt.bias"), &[nv], -0.5, 0.2, r));
            t.push(floats(&n("ssm_a"), &[nv], -0.4, 0.1, r));
            t.push(floats(&n("ssm_norm.weight"), &[ds], 1.0, 0.1, r));
            t.push(q8(&n("ssm_out.weight"), &[val, e], 0.05, r));
        } else {
            t.push(q8(&n("attn_q.weight"), &[e, nh * 2 * hd], 0.05, r));
            t.push(q8(&n("attn_k.weight"), &[e, nkv * hd], 0.05, r));
            t.push(q8(&n("attn_v.weight"), &[e, nkv * hd], 0.05, r));
            // Sharp enough that the result depends on which keys the attention finds.
            t.push(floats(&n("attn_q_norm.weight"), &[hd], 1.5, 0.2, r));
            t.push(floats(&n("attn_k_norm.weight"), &[hd], 1.5, 0.2, r));
            t.push(bf16(&n("indexer.q_proj.weight"), &[e, 512], 0.05, r));
            t.push(bf16(&n("indexer.k_proj.weight"), &[e, 128], 0.05, r));
            t.push(floats(&n("indexer.q_norm.weight"), &[128], 1.0, 0.1, r));
            t.push(floats(&n("indexer.k_norm.weight"), &[128], 1.0, 0.1, r));
            t.push(q8(&n("attn_output.weight"), &[nh * hd, e], 0.1, r));
        }
        t.push(floats(&n("ffn_gate_inp.weight"), &[e, n_exp], 0.0, 0.1, r));
        t.push(q4k(&n("ffn_gate_exps.weight"), &[e, ff, n_exp], 0.05, r));
        t.push(q4k(&n("ffn_up_exps.weight"), &[e, ff, n_exp], 0.05, r));
        // Quiet experts: at a near-tie a rounding decides which one a token gets, and then the texts part.
        t.push(q4k(&n("ffn_down_exps.weight"), &[ff, e, n_exp], 0.01, r));
        t.push(floats(&n("ffn_gate_inp_shexp.weight"), &[e], 0.0, 0.1, r));
        t.push(q8(&n("ffn_gate_shexp.weight"), &[e, 512], 0.05, r));
        t.push(q8(&n("ffn_up_shexp.weight"), &[e, 512], 0.05, r));
        t.push(q8(&n("ffn_down_shexp.weight"), &[512, e], 0.05, r));
    }
    write_gguf(path, &kvs, &t)
}

fn write_drafter(path: &Path) -> Result<()> {
    let r = &mut Rng(0xD2AF_7000_1234_5678);
    let (h, vocab, inter, nh, nkv, hd, rank) = (E as u64, VOCAB as u64, 512u64, 4u64, 2u64, 128u64, 64u64);
    let kvs = [
        ("general.architecture", Kv::Str("dflash")),
        ("dflash.block_count", Kv::U32(2)),
        ("dflash.embedding_length", Kv::U32(E as u32)),
        ("dflash.feed_forward_length", Kv::U32(inter as u32)),
        ("dflash.attention.head_count", Kv::U32(nh as u32)),
        ("dflash.attention.head_count_kv", Kv::U32(nkv as u32)),
        ("dflash.attention.key_length", Kv::U32(hd as u32)),
        ("dflash.attention.sliding_window", Kv::U32(WINDOW as u32)),
        ("dflash.selector_rank", Kv::U32(rank as u32)),
        ("dflash.rope.freq_base", Kv::F32(1e7)),
        ("dflash.mask_token_id", Kv::U32(2)),
        ("dflash.target_layers", Kv::U32s(vec![1, 3])),
    ];
    let mut t = vec![
        q4k("fc.weight", &[2 * h, h], 0.05, r),
        floats("enc.output_norm.weight", &[h], 1.0, 0.1, r),
        floats("output_norm.weight", &[h], 1.0, 0.1, r),
        q4k("selector_hidden.weight", &[h, rank], 0.05, r),
        q8("selector_predecessor.weight", &[rank, vocab], 0.6, r),
        q8("selector_successor.weight", &[rank, vocab], 0.6, r),
    ];
    for il in 0..2 {
        let n = |s: &str| format!("blk.{il}.{s}");
        for part in ["attn", "ffn"] {
            t.push(floats(&n(&format!("{part}_norm.weight")), &[h], 1.0, 0.1, r));
            t.push(floats(&n(&format!("{part}_conv_base")), &[h, 2, 2], 0.4, 0.4, r));
            t.push(q4k(&n(&format!("{part}_conv_proj.weight")), &[h, h / 4], 0.01, r));
        }
        t.push(q4k(&n("attn_q.weight"), &[h, nh * hd], 0.05, r));
        t.push(q4k(&n("attn_k.weight"), &[h, nkv * hd], 0.05, r));
        t.push(q4k(&n("attn_v.weight"), &[h, nkv * hd], 0.05, r));
        t.push(q4k(&n("attn_output.weight"), &[nh * hd, h], 0.1, r));
        t.push(floats(&n("attn_q_norm.weight"), &[hd], 2.0, 0.2, r));
        t.push(floats(&n("attn_k_norm.weight"), &[hd], 2.0, 0.2, r));
        t.push(q4k(&n("ffn_gate.weight"), &[h, inter], 0.05, r));
        t.push(q4k(&n("ffn_up.weight"), &[h, inter], 0.05, r));
        t.push(q4k(&n("ffn_down.weight"), &[inter, h], 0.1, r));
    }
    write_gguf(path, &kvs, &t)
}

fn toy_dir() -> PathBuf {
    std::env::temp_dir().join(format!("lunatic_lanes_toy_{}", std::process::id()))
}

extern "C" fn remove_toy() {
    let _ = std::fs::remove_dir_all(toy_dir());
}

/// The toy model, written once for all tests here: 2 GB in the system's temporary directory until the process ends.
pub struct Toy {
    pub target: Gguf,
    pub sc: Sidecar,
    pub drafter: PathBuf,
    pub cfg: Qwen4Config,
}

pub fn toy() -> &'static Toy {
    static TOY: OnceLock<Toy> = OnceLock::new();
    TOY.get_or_init(|| {
        let build = || -> Result<Toy> {
            // An engine times its steps at load to choose how many drafts pay, and saves that for real models only. Under
            // load two toy engines would draft, and so round, differently.
            // SAFETY: the caller holds the lock without which no test here runs an engine.
            unsafe { std::env::set_var("LUNATIC_SPEC_COSTS", "15,3,18,20,23") };
            let dir = toy_dir();
            std::fs::create_dir_all(&dir)?;
            // SAFETY: the function takes and returns nothing and stays.
            unsafe { libc::atexit(remove_toy) };
            let trunk = dir.join("trunk.gguf");
            write_trunk_vocab(&trunk, VOCAB)?;
            let target = Gguf::open(&trunk)?;
            let qsc = dir.join("trunk.qsc");
            sidecar::build(&target, &qsc, 16384)?;
            let sc = Sidecar::open(&qsc)?;
            let cfg = Qwen4Config::from_gguf(&target)?;
            let drafter = dir.join("draft.gguf");
            write_drafter(&drafter)?;
            Ok(Toy { target, sc, drafter, cfg })
        };
        build().expect("the toy model")
    })
}
