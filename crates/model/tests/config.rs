//! Block inventory: every tensor in a qwen35 GGUF must map to exactly one
//! expected slot before any forward math trusts the file.
use gguf::Gguf;
use model::{BlockKind, Config};
use std::path::Path;

/// Hand-write a GGUF v3 with qwen35 metadata and F32 tensors.
/// dims: (ne0, ne1); 1-D tensors pass ne1 = 0.
fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn put_f32(buf: &mut Vec<u8>, f: f32) {
    // type 6 per gguf meta
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&f.to_le_bytes());
}
fn put_u32v(buf: &mut Vec<u8>, ty: u32, v: u32) {
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn make_qwen35_gguf(path: &Path, kvs: &[(&str, MetaVal)], tensors: &[(&str, u64, u64)]) {
    const ALIGN: u64 = 32;
    let mut offs = Vec::new();
    let mut off = 0u64;
    for &(_, ne0, ne1) in tensors {
        let _ = ne0;
        let n = if ne1 == 0 { ne0 } else { ne0 * ne1 };
        offs.push(off);
        off = (off + n * 4).div_ceil(ALIGN) * ALIGN;
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        put_str(&mut buf, k);
        match v {
            MetaVal::U(x) => {
                buf.extend_from_slice(&4u32.to_le_bytes()); // u32
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetaVal::F(x) => put_f32(&mut buf, *x),
            MetaVal::ArrU32(xs) => {
                buf.extend_from_slice(&9u32.to_le_bytes()); // array
                buf.extend_from_slice(&4u32.to_le_bytes()); // of u32
                buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            MetaVal::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes()); // string
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
        }
    }
    for ((name, ne0, ne1), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&2u32.to_le_bytes()); // 2-D
        buf.extend_from_slice(&ne0.to_le_bytes());
        buf.extend_from_slice(&(*ne1).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, ne0, ne1), o) in tensors.iter().zip(&offs) {
        let n = if *ne1 == 0 { *ne0 } else { ne0 * ne1 };
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend(std::iter::repeat(0u8).take((n * 4) as usize));
    }
    std::fs::write(path, buf).unwrap();
}

enum MetaVal {
    U(u32),
    F(f32),
    Str(&'static str),
    ArrU32(Vec<u32>),
}

/// Tiny-but-complete qwen35: 4 trunk blocks (0,1,2 GDN; 3 attention) + 1 MTP.
/// n_embd=16, n_ff=32, heads 2/kv 1, head_dim 8, rope 4, inner 24, state 4,
/// groups 2, dt_rank 3, conv 4.
struct Tiny {
    pub n_embd: u64,
    pub n_ff: u64,
    pub heads: u64,
    pub kv: u64,
    pub head_dim: u64,
    pub inner: u64,
    pub state: u64,
    pub groups: u64,
    pub dt_rank: u64,
    pub conv: u64,
}

impl Tiny {
    fn new() -> Self {
        Tiny {
            n_embd: 16, n_ff: 32, heads: 2, kv: 1, head_dim: 8, inner: 24,
            state: 4, groups: 2, dt_rank: 6, conv: 4,
        }
    }
    fn key_dim(&self) -> u64 { self.state * self.groups }
    fn value_dim(&self) -> u64 { self.inner }
    fn conv_dim(&self) -> u64 { self.inner + 2 * self.groups * self.state }

    fn kvs(&self) -> Vec<(&'static str, MetaVal)> {
        vec![
            ("general.architecture", MetaVal::Str("qwen35")),
            ("qwen35.embedding_length", MetaVal::U(16)),
            ("qwen35.block_count", MetaVal::U(5)),
            ("qwen35.feed_forward_length", MetaVal::U(32)),
            ("qwen35.attention.head_count", MetaVal::U(2)),
            ("qwen35.attention.head_count_kv", MetaVal::U(1)),
            ("qwen35.attention.key_length", MetaVal::U(8)),
            ("qwen35.attention.value_length", MetaVal::U(8)),
            ("qwen35.attention.layer_norm_rms_epsilon", MetaVal::F(1e-6)),
            ("qwen35.rope.dimension_count", MetaVal::U(4)),
            ("qwen35.rope.freq_base", MetaVal::F(1e7)),
            ("qwen35.rope.dimension_sections", MetaVal::ArrU32(vec![1, 1, 0, 0])),
            ("qwen35.ssm.inner_size", MetaVal::U(24)),
            ("qwen35.ssm.state_size", MetaVal::U(4)),
            ("qwen35.ssm.conv_kernel", MetaVal::U(4)),
            ("qwen35.ssm.group_count", MetaVal::U(2)),
            ("qwen35.ssm.time_step_rank", MetaVal::U(6)),
            ("qwen35.full_attention_interval", MetaVal::U(4)),
            ("qwen35.nextn_embbeding_layers", MetaVal::U(0)),
            ("qwen35.nextn_predict_layers", MetaVal::U(1)),
            ("qwen35.context_length", MetaVal::U(512)),
        ]
    }

    fn tensors(&self) -> Vec<(&'static str, u64, u64)> {
        let e = self.n_embd;
        let mut t: Vec<(&'static str, u64, u64)> = vec![
            ("token_embd.weight", e, 100),
            ("output_norm.weight", e, 0),
            ("output.weight", e, 100),
        ];
        for i in 0..5u64 {
            let gdn = i < 4 && (i + 1) % 4 != 0;
            let attn = i == 3 || i == 4; // block 3 trunk attn, block 4 MTP
            let blk = format!("blk.{i}.");
            let bs: &'static str = Box::leak(blk.clone().into_boxed_str());
            let _ = bs;
            let common: Vec<(String, u64, u64)> = vec![
                (format!("blk.{i}.attn_norm.weight"), e, 0),
                (format!("blk.{i}.post_attention_norm.weight"), e, 0),
                (format!("blk.{i}.ffn_gate.weight"), e, self.n_ff),
                (format!("blk.{i}.ffn_down.weight"), self.n_ff, e),
                (format!("blk.{i}.ffn_up.weight"), e, self.n_ff),
            ];
            for (n, a, b) in common {
                t.push((Box::leak(n.into_boxed_str()), a, b));
            }
            if gdn {
                for (n, a, b) in [
                    (format!("blk.{i}.attn_qkv.weight"), e, self.key_dim() * 2 + self.value_dim()),
                    (format!("blk.{i}.attn_gate.weight"), e, self.value_dim()),
                    (format!("blk.{i}.ssm_conv1d.weight"), self.conv, self.conv_dim()),
                    (format!("blk.{i}.ssm_dt.bias"), self.dt_rank, 0),
                    (format!("blk.{i}.ssm_a"), self.dt_rank, 0),
                    (format!("blk.{i}.ssm_alpha.weight"), e, self.dt_rank),
                    (format!("blk.{i}.ssm_beta.weight"), e, self.dt_rank),
                    (format!("blk.{i}.ssm_norm.weight"), self.state, 0),
                    (format!("blk.{i}.ssm_out.weight"), self.value_dim(), e),
                ] {
                    t.push((Box::leak(n.into_boxed_str()), a, b));
                }
            }
            if attn {
                for (n, a, b) in [
                    (format!("blk.{i}.attn_q.weight"), e, self.head_dim * 2 * self.heads),
                    (format!("blk.{i}.attn_k.weight"), e, self.head_dim * self.kv),
                    (format!("blk.{i}.attn_v.weight"), e, self.head_dim * self.kv),
                    (format!("blk.{i}.attn_q_norm.weight"), self.head_dim, 0),
                    (format!("blk.{i}.attn_k_norm.weight"), self.head_dim, 0),
                    (format!("blk.{i}.attn_output.weight"), self.head_dim * self.heads, e),
                ] {
                    t.push((Box::leak(n.into_boxed_str()), a, b));
                }
            }
            if i == 4 {
                for (n, a, b) in [
                    (format!("blk.{i}.nextn.eh_proj.weight"), 2 * e, e),
                    (format!("blk.{i}.nextn.enorm.weight"), e, 0),
                    (format!("blk.{i}.nextn.hnorm.weight"), e, 0),
                    (format!("blk.{i}.nextn.shared_head_norm.weight"), e, 0),
                ] {
                    t.push((Box::leak(n.into_boxed_str()), a, b));
                }
            }
        }
        t
    }
}

#[test]
fn synthetic_model_maps_every_tensor() {
    let tmp = tempfile::tempdir().unwrap();
    let tiny = Tiny::new();
    let path = tmp.path().join("tiny.gguf");
    make_qwen35_gguf(&path, &tiny.kvs(), &tiny.tensors());
    let g = Gguf::open(&path).unwrap();

    let cfg = Config::from_gguf(&g).expect("config");
    assert_eq!(cfg.block_count, 5);
    let kinds: Vec<BlockKind> = (0..5).map(|i| cfg.block_kind(i)).collect();
    assert_eq!(
        kinds,
        vec![BlockKind::Gdn, BlockKind::Gdn, BlockKind::Gdn, BlockKind::Attn, BlockKind::Mtp]
    );

    let inv = model::validate(&g, &cfg).unwrap();
    assert_eq!(inv.tensors, tiny.tensors().len() as u64);
    assert_eq!(inv.missing, 0);
    assert_eq!(inv.unexpected, 0);
    assert_eq!(inv.dim_mismatches, 0);
}

#[test]
fn missing_and_foreign_tensors_are_named() {
    let tmp = tempfile::tempdir().unwrap();
    let tiny = Tiny::new();
    // drop one real tensor, add one foreign tensor
    let mut tensors = tiny.tensors();
    tensors.retain(|(n, _, _)| *n != "blk.1.ssm_out.weight");
    tensors.push(("blk.1.turbo_encabulator.weight", 16, 16));
    let path = tmp.path().join("broken.gguf");
    make_qwen35_gguf(&path, &tiny.kvs(), &tensors);
    let g = Gguf::open(&path).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();

    let err = model::validate(&g, &cfg).unwrap_err().to_string();
    assert!(err.contains("blk.1.ssm_out.weight"), "missing not named: {err}");
    assert!(err.contains("turbo_encabulator"), "foreign not named: {err}");
}

#[test]
fn wrong_arch_is_rejected_by_name() {
    let tmp = tempfile::tempdir().unwrap();
    let tiny = Tiny::new();
    let mut kvs = tiny.kvs();
    kvs[0] = ("general.architecture", MetaVal::Str("llama"));
    let path = tmp.path().join("arch.gguf");
    make_qwen35_gguf(&path, &kvs, &tiny.tensors());
    let g = Gguf::open(&path).unwrap();
    let err = Config::from_gguf(&g).unwrap_err().to_string();
    assert!(err.contains("llama"), "arch not named: {err}");
}

#[test]
fn wrong_dims_are_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let tiny = Tiny::new();
    let mut tensors = tiny.tensors();
    for t in tensors.iter_mut() {
        if t.0 == "blk.2.ffn_down.weight" {
            *t = ("blk.2.ffn_down.weight", 16, 16); // should be [n_ff, n_embd] = [32, 16]
        }
    }
    let path = tmp.path().join("dims.gguf");
    make_qwen35_gguf(&path, &tiny.kvs(), &tensors);
    let g = Gguf::open(&path).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let err = model::validate(&g, &cfg).unwrap_err().to_string();
    assert!(err.contains("blk.2.ffn_down.weight"), "dim mismatch not named: {err}");
}

#[test]
#[ignore = "needs the 27B model"]
fn real_model_inventory_is_complete() {
    let g = Gguf::open(Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf")).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    assert_eq!(cfg.block_count, 65);
    let n_gdn = (0..65).filter(|i| cfg.block_kind(*i) == BlockKind::Gdn).count();
    let n_attn = (0..65).filter(|i| cfg.block_kind(*i) == BlockKind::Attn).count();
    let n_mtp = (0..65).filter(|i| cfg.block_kind(*i) == BlockKind::Mtp).count();
    assert_eq!((n_gdn, n_attn, n_mtp), (48, 16, 1));
    assert_eq!(cfg.n_embd, 5120);
    assert_eq!(cfg.head_count, 24);
    assert_eq!(cfg.head_count_kv, 4);
    assert_eq!(cfg.d_inner, 6144);
    assert_eq!(cfg.d_state, 128);
    assert_eq!(cfg.dt_rank, 48);
    assert_eq!(cfg.n_group, 16);
    assert_eq!(cfg.rope_dims, 64);
    let inv = model::validate(&g, &cfg).unwrap();
    assert_eq!(inv.tensors, 866);
    assert_eq!(inv.missing + inv.unexpected + inv.dim_mismatches, 0);
}
