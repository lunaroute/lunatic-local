//! Dory2Config from GGUF metadata: real values, schedule arithmetic, and the
//! load-time rejections. The GGUF files are metadata-only.

use gguf::Gguf;
use model::dory2::{
    dory2_memory_bytes_quant, is_dory2_gguf, Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Opts, Dory2Quant,
    DORY2_DEFAULT_CHUNK,
};
use std::path::Path;

const PATTERN: &str = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";

enum Kv {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    StrArr(Vec<String>),
    /// Remove the key from the file.
    Absent,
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

fn write_meta_gguf(path: &Path, kvs: &[(String, Kv)]) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    put_u32(&mut b, 3);
    put_u64(&mut b, 0);
    put_u64(&mut b, kvs.len() as u64);
    for (k, v) in kvs {
        put_str(&mut b, k);
        match v {
            Kv::Str(s) => {
                put_u32(&mut b, 8);
                put_str(&mut b, s);
            }
            Kv::U32(x) => {
                put_u32(&mut b, 4);
                put_u32(&mut b, *x);
            }
            Kv::F32(x) => {
                put_u32(&mut b, 6);
                b.extend_from_slice(&x.to_le_bytes());
            }
            Kv::Bool(x) => {
                put_u32(&mut b, 7);
                b.push(u8::from(*x));
            }
            Kv::Absent => unreachable!("filtered before writing"),
            Kv::StrArr(a) => {
                put_u32(&mut b, 9);
                put_u32(&mut b, 8);
                put_u64(&mut b, a.len() as u64);
                for s in a {
                    put_str(&mut b, s);
                }
            }
        }
    }
    let pad = (32 - (b.len() % 32)) % 32;
    b.resize(b.len() + pad, 0);
    std::fs::write(path, b).unwrap();
}

fn real_kvs() -> Vec<(String, Kv)> {
    let u = |k: &str, v: u32| (format!("dory2.{k}"), Kv::U32(v));
    let mut tokens: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
    tokens[2] = "</s>".into();
    tokens[11] = "<|im_end|>".into();
    vec![
        ("general.architecture".into(), Kv::Str("dory2".into())),
        u("block_count", 52),
        u("context_length", 262144),
        u("embedding_length", 3072),
        u("feed_forward_length", 12288),
        u("attention.head_count", 24),
        u("attention.head_count_kv", 8),
        u("attention.key_length", 128),
        ("dory2.attention.layer_norm_rms_epsilon".into(), Kv::F32(1e-5)),
        u("input_layer_count", 14),
        u("recurrent_layer_count", 24),
        u("output_layer_count", 14),
        u("num_loops", 4),
        ("dory2.layer_pattern".into(), Kv::Str(PATTERN.into())),
        u("loop_conditioning.hidden_size", 256),
        u("loop_conditioning.max_loops", 4),
        u("loop_adapter_rank", 256),
        ("dory2.loop_input_mixing".into(), Kv::Bool(true)),
        u("ssm.conv_kernel", 4),
        u("ssm.state_size", 64),
        u("ssm.time_step_rank", 96),
        u("ssm.group_count", 8),
        u("ssm.inner_size", 3072),
        u("ssm.householder_count", 3),
        ("tokenizer.ggml.tokens".into(), Kv::StrArr(tokens)),
        ("tokenizer.ggml.eos_token_id".into(), Kv::U32(11)),
    ]
}

fn load(dir: &Path, name: &str, overrides: Vec<(&str, Kv)>) -> anyhow::Result<Dory2Config> {
    let mut kvs = real_kvs();
    for (k, v) in overrides {
        let slot = kvs.iter_mut().find(|(kk, _)| kk == k).unwrap_or_else(|| panic!("no key {k}"));
        slot.1 = v;
    }
    kvs.retain(|(_, v)| !matches!(v, Kv::Absent));
    let path = dir.join(name);
    write_meta_gguf(&path, &kvs);
    let g = Gguf::open(&path)?;
    assert!(is_dory2_gguf(&g));
    Dory2Config::from_gguf(&g)
}

fn rejects(overrides: Vec<(&str, Kv)>, key: &str) {
    let dir = tempfile::tempdir().unwrap();
    let err = load(dir.path(), "bad.gguf", overrides).expect_err("config must be rejected");
    let msg = format!("{err:#}");
    assert!(msg.contains(key), "error {msg:?} does not name {key}");
}

#[test]
fn real_values_and_schedule() {
    let dir = tempfile::tempdir().unwrap();
    let c = load(dir.path(), "ok.gguf", vec![]).unwrap();
    assert_eq!(c.n_embd, 3072);
    assert_eq!(c.n_vocab, 300);
    assert_eq!(c.n_ctx_train, 262144);
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim), (24, 8, 128));
    assert_eq!((c.n_input, c.n_recurrent, c.n_output), (14, 24, 14));
    assert_eq!((c.max_loops, c.cond_dim, c.cond_max_loops, c.adapter_rank), (4, 256, 4, 256));
    assert!(c.input_mixing);
    assert_eq!(
        (c.gdp_householder, c.gdp_key_heads, c.gdp_key_dim, c.gdp_val_heads, c.gdp_val_dim, c.gdp_conv_kernel),
        (3, 8, 64, 96, 32, 4)
    );
    assert_eq!(c.eos_ids, vec![2, 11]);
    let n = |k| c.layers.iter().filter(|&&l| l == k).count();
    assert_eq!(c.layers.len(), 52);
    assert_eq!(n(Dory2LayerKind::Gdp), 23);
    assert_eq!(n(Dory2LayerKind::Attn), 6);
    assert_eq!(n(Dory2LayerKind::Mlp), 23);
    assert_eq!(c.conv_dim(), 11264);
    for k in 1..=4usize {
        assert_eq!(c.gdp_instances(k), 12 + 11 * k);
        assert_eq!(c.attn_caches(k), 3 + 3 * k);
        let s = c.schedule(k);
        assert_eq!(s.len(), 28 + 24 * k);
        for kind in [Dory2LayerKind::Gdp, Dory2LayerKind::Attn, Dory2LayerKind::Mlp] {
            let slots: Vec<usize> =
                s.iter().filter(|v| c.layers[v.layer] == kind).map(|v| v.slot).collect();
            assert_eq!(slots, (0..slots.len()).collect::<Vec<_>>(), "slots of {kind:?} at {k} loops");
        }
        assert_eq!(s.iter().filter(|v| c.layers[v.layer] == Dory2LayerKind::Gdp).count(), c.gdp_instances(k));
        assert_eq!(s.iter().filter(|v| c.layers[v.layer] == Dory2LayerKind::Attn).count(), c.attn_caches(k));
    }
    let s = c.schedule(4);
    assert_eq!(s.len(), 124);
    assert!(s[..14].iter().enumerate().all(|(i, v)| v.layer == i && v.loop_idx.is_none()));
    assert_eq!((s[14].layer, s[14].loop_idx), (14, Some(0)));
    assert_eq!((s[37].layer, s[37].loop_idx), (37, Some(0)));
    assert_eq!((s[38].layer, s[38].loop_idx), (14, Some(1)));
    assert_eq!((s[109].layer, s[109].loop_idx), (37, Some(3)));
    assert!(s[110..].iter().enumerate().all(|(i, v)| v.layer == 38 + i && v.loop_idx.is_none()));
}

#[test]
fn rejects_pattern_length_mismatch() {
    rejects(vec![("dory2.layer_pattern", Kv::Str(PATTERN[..51].into()))], "dory2.layer_pattern");
}

#[test]
fn rejects_counts_not_summing_to_block_count() {
    rejects(vec![("dory2.recurrent_layer_count", Kv::U32(23))], "dory2.recurrent_layer_count");
}

#[test]
fn rejects_unknown_pattern_character() {
    let bad = PATTERN.replacen('*', "X", 1);
    rejects(vec![("dory2.layer_pattern", Kv::Str(bad))], "dory2.layer_pattern");
}

#[test]
fn rejects_householder_count_over_16() {
    rejects(vec![("dory2.ssm.householder_count", Kv::U32(17))], "dory2.ssm.householder_count");
}

#[test]
fn rejects_embedding_not_multiple_of_32() {
    rejects(vec![("dory2.embedding_length", Kv::U32(48))], "dory2.embedding_length");
}

#[test]
fn rejects_head_size_not_multiple_of_16() {
    rejects(vec![("dory2.attention.key_length", Kv::U32(8))], "dory2.attention.key_length");
}

#[test]
fn rejects_adapter_rank_not_multiple_of_32() {
    rejects(vec![("dory2.loop_adapter_rank", Kv::U32(8))], "dory2.loop_adapter_rank");
}

fn tokens_with(pairs: &[(usize, &str)]) -> Kv {
    let mut t: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
    for &(i, s) in pairs {
        t[i] = s.into();
    }
    Kv::StrArr(t)
}

#[test]
fn stop_tokens_come_from_the_token_list_without_eos_key() {
    let dir = tempfile::tempdir().unwrap();
    let c = load(
        dir.path(),
        "eos.gguf",
        vec![
            ("tokenizer.ggml.tokens", tokens_with(&[(2, "</s>"), (11, "<|im_end|>")])),
            ("tokenizer.ggml.eos_token_id", Kv::Absent),
        ],
    )
    .unwrap();
    assert_eq!(c.eos_ids, vec![2, 11]);
}

#[test]
fn quant_native_spelling_and_name() {
    let none = |_: &str| None;
    assert_eq!(Dory2Quant::from_lookup(&none).unwrap(), Dory2Quant::Bf16);
    let native = |k: &str| (k == "LUNATIC_DORY_QUANT").then(|| "native".to_string());
    assert_eq!(Dory2Quant::from_lookup(&native).unwrap(), Dory2Quant::Native);
    assert_eq!(Dory2Quant::Native.name(), "native");
    let bad = |k: &str| (k == "LUNATIC_DORY_QUANT").then(|| "q4_1".to_string());
    assert_eq!(Dory2Quant::from_lookup(&bad).unwrap(), Dory2Quant::Q4_1);
}

#[test]
fn quant_native_memory_matches_bf16() {
    let dir = tempfile::tempdir().unwrap();
    let c = load(dir.path(), "ok.gguf", vec![]).unwrap();
    assert_eq!(
        dory2_memory_bytes_quant(&c, 4096, 4, Dory2Quant::Native),
        dory2_memory_bytes_quant(&c, 4096, 4, Dory2Quant::Bf16)
    );
}

#[test]
fn opts_and_default_chunk_live_in_dory2() {
    let o = Dory2Opts::from_lookup(2048, 4, &|_| None).unwrap();
    assert_eq!((o.ctx, o.loops, o.max_loops, o.kv_mode), (2048, 2, 4, Dory2KvMode::PerLoop));
    assert_eq!(o.chunk, DORY2_DEFAULT_CHUNK.min(2048));
    assert_eq!(Dory2Opts::from_lookup(100, 4, &|_| None).unwrap().chunk, 100);
    assert!(Dory2Opts::from_lookup(0, 4, &|_| None).is_err());
}

#[test]
fn rejects_file_with_no_stop_tokens() {
    rejects(
        vec![
            ("tokenizer.ggml.tokens", tokens_with(&[])),
            ("tokenizer.ggml.eos_token_id", Kv::Absent),
        ],
        "tokenizer.ggml.tokens",
    );
}
