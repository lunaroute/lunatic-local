//! Shared synthetic tiny qwen35 GGUF writer for model tests.
//! n_embd=16, n_ff=32, heads 2/kv 1, head_dim 8, rope 4, inner 24, state 4,
//! groups 2, dt_rank 6, conv 4 -> 4 trunk blocks (0,1,2 GDN; 3 attn) + 1 MTP.
#![allow(dead_code)]
use std::path::Path;

pub enum MetaVal {
    U(u32),
    F(f32),
    Str(&'static str),
    ArrU32(Vec<u32>),
}

pub struct Tiny {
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
    pub fn new() -> Self {
        Tiny {
            n_embd: 16, n_ff: 32, heads: 2, kv: 1, head_dim: 8, inner: 24,
            state: 4, groups: 2, dt_rank: 6, conv: 4,
        }
    }
    pub fn key_dim(&self) -> u64 { self.state * self.groups }
    pub fn value_dim(&self) -> u64 { self.inner }
    pub fn conv_dim(&self) -> u64 { self.inner + 2 * self.groups * self.state }

    pub fn kvs(&self) -> Vec<(&'static str, MetaVal)> {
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
            ("qwen35.nextn_predict_layers", MetaVal::U(1)),
            ("qwen35.context_length", MetaVal::U(512)),
        ]
    }

    /// (name, ne0, ne1); ne1 == 0 marks 1-D.
    pub fn tensors(&self) -> Vec<(String, u64, u64)> {
        let e = self.n_embd;
        let mut t: Vec<(String, u64, u64)> = vec![
            ("token_embd.weight".into(), e, 100),
            ("output_norm.weight".into(), e, 0),
            ("output.weight".into(), e, 100),
        ];
        for i in 0..5u64 {
            let gdn = i < 4 && (i + 1) % 4 != 0;
            let attn = i == 3 || i == 4;
            t.push((format!("blk.{i}.attn_norm.weight"), e, 0));
            t.push((format!("blk.{i}.post_attention_norm.weight"), e, 0));
            t.push((format!("blk.{i}.ffn_gate.weight"), e, self.n_ff));
            t.push((format!("blk.{i}.ffn_down.weight"), self.n_ff, e));
            t.push((format!("blk.{i}.ffn_up.weight"), e, self.n_ff));
            if gdn {
                let kd = self.key_dim();
                let vd = self.value_dim();
                let dt = self.dt_rank;
                let st = self.state;
                t.push((format!("blk.{i}.attn_qkv.weight"), e, kd * 2 + vd));
                t.push((format!("blk.{i}.attn_gate.weight"), e, vd));
                t.push((format!("blk.{i}.ssm_conv1d.weight"), self.conv, self.conv_dim()));
                t.push((format!("blk.{i}.ssm_dt.bias"), dt, 0));
                t.push((format!("blk.{i}.ssm_a"), dt, 0));
                t.push((format!("blk.{i}.ssm_alpha.weight"), e, dt));
                t.push((format!("blk.{i}.ssm_beta.weight"), e, dt));
                t.push((format!("blk.{i}.ssm_norm.weight"), st, 0));
                t.push((format!("blk.{i}.ssm_out.weight"), vd, e));
            }
            if attn {
                let hd = self.head_dim;
                let h = self.heads;
                let kv = self.kv;
                t.push((format!("blk.{i}.attn_q.weight"), e, hd * 2 * h));
                t.push((format!("blk.{i}.attn_k.weight"), e, hd * kv));
                t.push((format!("blk.{i}.attn_v.weight"), e, hd * kv));
                t.push((format!("blk.{i}.attn_q_norm.weight"), hd, 0));
                t.push((format!("blk.{i}.attn_k_norm.weight"), hd, 0));
                t.push((format!("blk.{i}.attn_output.weight"), hd * h, e));
            }
            if i == 4 {
                t.push((format!("blk.{i}.nextn.eh_proj.weight"), 2 * e, e));
                t.push((format!("blk.{i}.nextn.enorm.weight"), e, 0));
                t.push((format!("blk.{i}.nextn.hnorm.weight"), e, 0));
                t.push((format!("blk.{i}.nextn.shared_head_norm.weight"), e, 0));
            }
        }
        t
    }

    /// Fully general writer: custom kvs, custom tensor list, custom data.
    pub fn write_raw(
        &self,
        path: &Path,
        kvs: &[(&'static str, MetaVal)],
        tensors: &[(String, u64, u64)],
        data: &dyn Fn(&str, u64, u64) -> Vec<u8>,
    ) {
        const ALIGN: u64 = 32;
        let mut offs = Vec::new();
        let mut off = 0u64;
        for (_, ne0, ne1) in tensors {
            offs.push(off);
            let n = if *ne1 == 0 { *ne0 } else { ne0 * ne1 };
            off = (off + n * 4).div_ceil(ALIGN) * ALIGN;
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        let put_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        for (k, v) in kvs {
            put_str(&mut buf, k);
            match v {
                MetaVal::U(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                MetaVal::F(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                MetaVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    buf.extend_from_slice(s.as_bytes());
                }
                MetaVal::ArrU32(xs) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        for ((name, ne0, ne1), o) in tensors.iter().zip(&offs) {
            put_str(&mut buf, name);
            if *ne1 == 0 {
                buf.extend_from_slice(&1u32.to_le_bytes());
                buf.extend_from_slice(&ne0.to_le_bytes());
            } else {
                buf.extend_from_slice(&2u32.to_le_bytes());
                buf.extend_from_slice(&ne0.to_le_bytes());
                buf.extend_from_slice(&ne1.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&o.to_le_bytes());
        }
        while buf.len() as u64 % ALIGN != 0 {
            buf.push(0);
        }
        let data_start = buf.len() as u64;
        for ((name, ne0, ne1), o) in tensors.iter().zip(&offs) {
            let n = if *ne1 == 0 { *ne0 } else { ne0 * ne1 };
            while buf.len() as u64 - data_start < *o {
                buf.push(0);
            }
            let d = data(name, *ne0, *ne1);
            assert_eq!(d.len(), (n * 4) as usize, "tensor {name} data length");
            buf.extend_from_slice(&d);
        }
        std::fs::write(path, buf).unwrap();
    }

    /// Standard kvs + tensors, all-zero F32 data.
    pub fn write_zero(&self, path: &Path) {
        let tensors = self.tensors();
        let kvs = self.kvs();
        self.write_raw(path, &kvs, &tensors, &|_, ne0, ne1| {
            let n = if ne1 == 0 { ne0 } else { ne0 * ne1 };
            vec![0u8; (n * 4) as usize]
        });
    }
}
