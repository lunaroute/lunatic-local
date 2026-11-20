mod common;
use common::{bytes, make_gguf};
use std::path::Path;

fn iq4xs_bytes(rows: u64, k: u64, seed: u64) -> Vec<u8> {
    let n_blocks = rows * k / 256;
    bytes(seed, (n_blocks * 136) as usize)
}

fn fused_model(dir: &Path) -> std::path::PathBuf {
    let p = dir.join("m.gguf");
    make_gguf(
        &p,
        &[
            ("blk.3.attn_q.weight", &[5120, 5120], 23, iq4xs_bytes(5120, 5120, 1)),
            ("blk.3.attn_k.weight", &[5120, 1024], 23, iq4xs_bytes(5120, 1024, 2)),
            ("blk.3.attn_v.weight", &[5120, 1024], 23, iq4xs_bytes(5120, 1024, 3)),
            ("blk.3.attn_norm.weight", &[5120], 0, bytes(4, 5120 * 4)),
        ],
    );
    p
}

#[test]
fn writes_two_streams_with_import_safe_alignment() {
    let tmp = tempfile::tempdir().unwrap();
    let g = gguf::Gguf::open(&fused_model(tmp.path())).unwrap();
    let h = sidecar::build(&g, &tmp.path().join("s.qsc"), 4096).unwrap();

    assert_eq!(&h.magic, b"QWENSIDE");
    assert_eq!(h.align, 4096);

    // every region starts aligned
    for e in &h.tensors {
        if e.starts_group {
            assert_eq!(e.codes_off % 4096, 0, "{} codes not aligned", e.name);
            assert_eq!(e.params_off % 4096, 0, "{} params not aligned", e.name);
        }
    }
    // q|k|v stay adjacent so one dispatch can read them as one matrix
    let get = |n: &str| h.tensors.iter().find(|e| e.name == n).unwrap().clone();
    let (q, k, v) = (
        get("blk.3.attn_q.weight"),
        get("blk.3.attn_k.weight"),
        get("blk.3.attn_v.weight"),
    );
    assert_eq!(q.codes_off + q.codes_len, k.codes_off);
    assert_eq!(k.codes_off + k.codes_len, v.codes_off);
    // and the byte counts are unchanged by the relayout
    assert_eq!(q.codes_len + q.params_len, 5120 * 5120 / 256 * 136);
}

#[test]
fn unknown_tensor_type_names_the_tensor_and_type() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("bad.gguf");
    make_gguf(&p, &[("blk.0.ffn_up.weight", &[256, 256], 39, bytes(7, 256))]);
    let g = gguf::Gguf::open(&p).unwrap();
    let err = sidecar::build(&g, &tmp.path().join("s.qsc"), 4096)
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.0.ffn_up"), "must name the tensor: {err}");
    assert!(err.contains("39"), "must name the type: {err}");
}
