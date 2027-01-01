//! Layouts the fixed cases in `memory.rs` do not reach: shards, empty tensors, random shapes and
//! orders, and sources whose tensors `build` refuses.
mod common;
use common::{bytes, make_gguf};
use sidecar::Sidecar;

/// (ggml type id, block elements, block bytes), F8_E4M3 (43) included.
const FORMATS: &[(u32, u64, u64)] = &[
    (0, 1, 4), (1, 1, 2), (2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34),
    (10, 256, 84), (11, 256, 110), (12, 256, 144), (13, 256, 176), (14, 256, 210),
    (16, 256, 66), (17, 256, 74), (18, 256, 98), (19, 256, 50), (20, 32, 18), (21, 256, 110),
    (22, 256, 82), (23, 256, 136), (29, 256, 56), (30, 1, 2), (39, 32, 17), (40, 64, 36), (43, 1, 1),
];

type Tensor = (String, Vec<u64>, u32, Vec<u8>);

fn write(path: &std::path::Path, tensors: &[Tensor]) {
    let refs: Vec<_> = tensors.iter().map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.clone())).collect();
    make_gguf(path, &refs);
}

/// Build both images and compare every byte but the digest (60..92), and every tensor's streams.
fn assert_memory_matches_file(path: &std::path::Path, align: u64) {
    let g = gguf::Gguf::open(path).unwrap();
    let mem = sidecar::build_in_memory(&g, align).unwrap();
    let qsc = path.with_extension("qsc");
    sidecar::build(&g, &qsc, align).unwrap();
    let file = Sidecar::open(&qsc).unwrap();
    let (a, b) = (mem.raw_bytes(), file.raw_bytes());
    assert_eq!(a.len(), b.len());
    assert!(a[..60] == b[..60] && a[92..] == b[92..], "images differ at align {align}");
    for (m, f) in mem.tensors().iter().zip(file.tensors()) {
        assert_eq!(m.name, f.name);
        assert!(mem.codes(m) == file.codes(f) && mem.params(m) == file.params(f), "{}", m.name);
    }
}

#[test]
fn shards_empty_tensors_and_random_shapes_match_the_file() {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move |n: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 20) % n
    };
    // Neighbours that share one region (q/k/v, gate/up) and ones that do not.
    const NAMES: [&str; 6] = ["attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight", "x"];
    for round in 0..24u64 {
        let tmp = tempfile::tempdir().unwrap();
        let mut shard = |tag: u64| -> Vec<Tensor> {
            (0..1 + rnd(30))
                .map(|i| {
                    let (ty, elems, len) = FORMATS[rnd(FORMATS.len() as u64) as usize];
                    let cols = 256 * (1 + rnd(3));
                    // Empty tensors, tiny ones, and ones that need several 4 MiB reads.
                    let rows = match rnd(12) { 0 => 0, 1 => 9_000 + rnd(9_000), _ => 1 + rnd(40) };
                    let data = bytes(round * 1000 + tag * 100 + i, (cols * rows / elems * len) as usize);
                    (format!("blk.{tag}.{}.{}", i / 6, NAMES[i as usize % 6]), vec![cols, rows], ty, data)
                })
                .collect()
        };
        let (a, b, c) = (shard(1), shard(2), shard(3));
        write(&tmp.path().join("m-00001-of-00003.gguf"), &a);
        write(&tmp.path().join("m-00002-of-00003.gguf"), &b);
        write(&tmp.path().join("m-00003-of-00003.gguf"), &c);
        let align = [4096, 16_384, 65_536][rnd(3) as usize];
        assert_memory_matches_file(&tmp.path().join("m-00001-of-00003.gguf"), align);
    }
}

/// `build` refuses a tensor whose length is not a whole number of blocks; memory must not drop the tail.
#[test]
fn a_partial_last_block_is_refused_like_the_file() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("m.gguf");
    // 300 Q4_K elements: one whole block and a second that is only partly used.
    make_gguf(&path, &[("blk.0.ffn_up.weight", &[300], 12, bytes(1, 288))]);
    let g = gguf::Gguf::open(&path).unwrap();
    assert!(sidecar::build(&g, &path.with_extension("qsc"), 16_384).is_err());
    assert!(sidecar::build_in_memory(&g, 16_384).is_err(), "memory accepted a tensor the file build refuses");
}

/// Pre-dates the in-memory loader: freshness looks at shard 1 only.
#[test]
#[ignore = "red: a .qsc stays 'fresh' after shard 2 changes (Sidecar::needs_rebuild stats shard 1 only)"]
fn a_changed_second_shard_makes_the_file_stale() {
    let tmp = tempfile::tempdir().unwrap();
    let (p1, p2) = (tmp.path().join("m-00001-of-00002.gguf"), tmp.path().join("m-00002-of-00002.gguf"));
    make_gguf(&p1, &[("blk.0.ffn_up.weight", &[256, 4], 12, bytes(1, 4 * 144))]);
    make_gguf(&p2, &[("blk.1.ffn_up.weight", &[256, 4], 12, bytes(2, 4 * 144))]);
    sidecar::build(&gguf::Gguf::open(&p1).unwrap(), &p1.with_extension("qsc"), 16_384).unwrap();
    make_gguf(&p2, &[("blk.1.ffn_up.weight", &[256, 4], 12, bytes(3, 4 * 144))]);
    let g = gguf::Gguf::open(&p1).unwrap();
    assert!(Sidecar::open(&p1.with_extension("qsc")).unwrap().needs_rebuild(&g));
}

/// Every canonical block layout rebuilds the same F32 row from the sidecar's split streams as
/// the GGUF block decoder produces from the original contiguous blocks.
#[test]
fn row_reader_matches_gguf_for_every_format() {
    for &(ty, elems, len) in FORMATS {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("m.gguf");
        let cols = 256u64;
        let rows = 5u64;
        let nblocks = cols * rows / elems;
        let data = bytes(ty as u64 * 7 + 1, (nblocks * len) as usize);
        make_gguf(&path, &[("token_embd.weight", &[cols, rows], ty, data)]);
        let g = gguf::Gguf::open(&path).unwrap();
        let sc = sidecar::build_in_memory(&g, 16_384).unwrap();
        let reader = sc.row_reader("token_embd.weight").unwrap();
        // F8_E4M3 (43) is converted to canonical Q8 while building the image; the other
        // formats are faithful relayouts and must decode identically to their GGUF blocks.
        let Some(canon) = quant::Canonical::from_ggml(gguf::GgufType::from_u32(ty).unwrap()) else { continue };
        let src = g.tensor_bytes("token_embd.weight").unwrap();
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let mut want = vec![0f32; cols as usize];
        let mut got = vec![0f32; cols as usize];
        for row in 0..rows as usize {
            for (i, blk) in src[row * cols as usize / be * bb..(row + 1) * cols as usize / be * bb].chunks_exact(bb).enumerate() {
                quant::dequant_block(canon, blk, &mut want[i * be..(i + 1) * be]);
            }
            reader.dequant_row(row, &mut got).unwrap();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "type {ty} row {row}"
            );
        }
    }
}

/// `LUNATIC_TEST_GGUF=/path/model.gguf`; the file image goes to a temporary directory.
#[test]
#[ignore = "needs a real GGUF"]
fn a_real_gguf_matches_a_freshly_built_file() {
    let src = std::path::PathBuf::from(std::env::var("LUNATIC_TEST_GGUF").unwrap());
    let tmp = tempfile::tempdir().unwrap();
    let link = tmp.path().join("m.gguf");
    std::os::unix::fs::symlink(&src, &link).unwrap();
    assert_memory_matches_file(&link, 16_384);
}
