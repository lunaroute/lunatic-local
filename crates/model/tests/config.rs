//! Block inventory: every tensor in a qwen35 GGUF must map to exactly one
//! expected slot before any forward math trusts the file.
#[path = "tiny.rs"]
mod tiny;
use gguf::Gguf;
use model::{BlockKind, Config};
use std::path::Path;
use tiny::{MetaVal, Tiny};

#[test]
fn synthetic_model_maps_every_tensor() {
    let tmp = tempfile::tempdir().unwrap();
    let tiny = Tiny::new();
    let path = tmp.path().join("tiny.gguf");
    let tensors = tiny.tensors();
    let kvs = tiny.kvs();
    tiny.write_raw(&path, &kvs, &tensors, &|_, a, b| {
        let n = if b == 0 { a } else { a * b };
        vec![0u8; (n * 4) as usize]
    });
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
    tensors.push(("blk.1.turbo_encabulator.weight".to_string(), 16, 16));
    let path = tmp.path().join("broken.gguf");
    let kvs = tiny.kvs();
    tiny.write_raw(&path, &kvs, &tensors, &|_, a, b| {
        let n = if b == 0 { a } else { a * b };
        vec![0u8; (n * 4) as usize]
    });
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
    let tensors = tiny.tensors();
    tiny.write_raw(&path, &kvs, &tensors, &|_, a, b| {
        let n = if b == 0 { a } else { a * b };
        vec![0u8; (n * 4) as usize]
    });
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
            *t = ("blk.2.ffn_down.weight".to_string(), 16, 16); // should be [n_ff, n_embd] = [32, 16]
        }
    }
    let path = tmp.path().join("dims.gguf");
    let kvs = tiny.kvs();
    tiny.write_raw(&path, &kvs, &tensors, &|_, a, b| {
        let n = if b == 0 { a } else { a * b };
        vec![0u8; (n * 4) as usize]
    });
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
