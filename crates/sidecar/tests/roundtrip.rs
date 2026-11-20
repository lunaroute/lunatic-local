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
fn regions_never_overlap_and_cover_every_source_byte() {
    let tmp = tempfile::tempdir().unwrap();
    let g = gguf::Gguf::open(&fused_model(tmp.path())).unwrap();
    let out = tmp.path().join("s.qsc");
    let h = sidecar::build(&g, &out, 4096).unwrap();

    // every region [off, off+len) is disjoint from every other
    let mut spans: Vec<(u64, u64, String)> = Vec::new();
    for e in &h.tensors {
        spans.push((e.codes_off, e.codes_off + e.codes_len, format!("{} codes", e.name)));
        if e.params_len > 0 {
            spans.push((e.params_off, e.params_off + e.params_len, format!("{} params", e.name)));
        }
    }
    spans.sort();
    for w in spans.windows(2) {
        assert!(
            w[0].1 <= w[1].0,
            "{} [{},{}) overlaps {} [{},{})",
            w[0].2, w[0].0, w[0].1, w[1].2, w[1].0, w[1].1
        );
    }

    // and the file holds every weight byte the source had, no more
    let payload: u64 = h.tensors.iter().map(|e| e.codes_len + e.params_len).sum();
    let src: u64 = g.tensors.iter().map(|t| t.nbytes).sum();
    assert_eq!(payload, src, "relayout must preserve every byte");
    let file_len = std::fs::metadata(&out).unwrap().len();
    assert!(file_len >= payload + h.data_start, "file is smaller than its payload");
    assert!(file_len <= payload + h.data_start + 64 * 4096, "file has unexplained slack");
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
