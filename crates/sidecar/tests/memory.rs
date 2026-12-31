//! The in-memory image must match the file `build` writes, byte for byte.
mod common;
use common::{bytes, make_gguf};
use sidecar::Sidecar;

/// `src_sha256` in the serialized header: the one field an in-memory image leaves zero.
const SHA: std::ops::Range<usize> = 60..92;

fn assert_same_image(mem: &Sidecar, file: &Sidecar) {
    let (a, b) = (mem.raw_bytes(), file.raw_bytes());
    assert_eq!(a.len(), b.len(), "image length");
    assert!(a[SHA].iter().all(|&x| x == 0));
    assert_eq!(b[SHA], file.header().src_sha256, "SHA covers the digest field");
    assert!(a[..SHA.start] == b[..SHA.start], "header before the digest differs");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let (a, b) = (&a[SHA.end..], &b[SHA.end..]);
    let step = a.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (i, (x, y)) in a.chunks(step).zip(b.chunks(step)).enumerate() {
            s.spawn(move || {
                if x != y {
                    let at = x.iter().zip(y).position(|(p, q)| p != q).unwrap();
                    panic!("images differ at byte {}", SHA.end + i * step + at);
                }
            });
        }
    });
}

/// (ggml type id, block elements, block bytes) for every weight format, F8_E4M3 (43) included.
const FORMATS: &[(u32, u64, u64)] = &[
    (0, 1, 4), (1, 1, 2), (2, 32, 18), (3, 32, 20), (6, 32, 22), (7, 32, 24), (8, 32, 34),
    (10, 256, 84), (11, 256, 110), (12, 256, 144), (13, 256, 176), (14, 256, 210),
    (16, 256, 66), (17, 256, 74), (18, 256, 98), (19, 256, 50), (20, 32, 18), (21, 256, 110),
    (22, 256, 82), (23, 256, 136), (29, 256, 56), (30, 1, 2), (39, 32, 17), (40, 64, 36), (43, 1, 1),
];

#[test]
fn memory_image_matches_file_in_every_format() {
    let tmp = tempfile::tempdir().unwrap();
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    for (i, &(ty, elems, len)) in FORMATS.iter().enumerate() {
        let dims = vec![512u64, 7];
        let data = bytes(i as u64 + 1, (512 * 7 / elems * len) as usize);
        tensors.push((format!("blk.{i}.ffn_down.weight"), dims, ty, data));
    }
    // F8_E4M3 folds a companion scale, and falls back to BF16 for odd row lengths.
    tensors.push(("blk.24.ffn_down.scale".into(), vec![1], 0, 0.37f32.to_le_bytes().to_vec()));
    tensors.push(("f8.odd.weight".into(), vec![33, 5], 43, bytes(77, 33 * 5)));
    // Adjacent tensors that share one region, one long enough to be read in several pieces.
    for (name, rows) in [("blk.0.attn_q.weight", 20_000u64), ("blk.0.attn_k.weight", 3), ("blk.0.attn_v.weight", 3)] {
        tensors.push((name.into(), vec![1024, rows], 12, bytes(rows, (rows * 4 * 144) as usize)));
    }
    let refs: Vec<_> = tensors.iter().map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.clone())).collect();
    let path = tmp.path().join("m.gguf");
    make_gguf(&path, &refs);

    let g = gguf::Gguf::open(&path).unwrap();
    let mem = sidecar::build_in_memory(&g, 16_384).unwrap();
    assert!(mem.in_memory() && !mem.needs_rebuild(&g));
    assert_eq!(tmp.path().read_dir().unwrap().count(), 1, "nothing may be written to disk");
    assert_eq!(mem.raw_bytes().len() as u64, sidecar::image_bytes(&g, 16_384).unwrap());

    let qsc = path.with_extension("qsc");
    sidecar::build(&g, &qsc, 16_384).unwrap();
    assert_same_image(&mem, &Sidecar::open(&qsc).unwrap());

    // Releasing pages after upload must never lose weights that exist only in memory.
    let before = mem.raw_bytes().to_vec();
    mem.advise_dontneed(&mem.tensors()[0]);
    mem.advise_dontneed_all();
    assert!(mem.raw_bytes() == before);
}

#[test]
fn truncated_source_is_an_error_not_zeros() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("m.gguf");
    make_gguf(&path, &[("blk.0.ffn_up.weight", &[256, 4096], 12, bytes(1, 4096 * 144))]);
    let len = std::fs::metadata(&path).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(len - 40_000).unwrap();
    let err = sidecar::build_in_memory(&gguf::Gguf::open(&path).unwrap(), 16_384).err().unwrap();
    assert!(format!("{err:#}").contains("blk.0.ffn_up"), "{err:#}");
}

/// The default mode. Elsewhere `open_or_build` always uses the file.
#[test]
#[cfg(target_os = "macos")]
fn auto_prefers_file_and_falls_back_to_memory() {
    use sidecar::{open_or_build, Room};
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("m.gguf");
    make_gguf(&path, &[("blk.0.ffn_up.weight", &[256, 64], 12, bytes(1, 64 * 144))]);
    let g = gguf::Gguf::open(&path).unwrap();
    let qsc = path.with_extension("qsc");
    let roomy = Room { working_set: 32 << 30, total_ram: 48 << 30, reserved: 0, drafter: 0 };

    // Roomy disk: build the reclaimable file image once, then reuse it.
    assert!(!open_or_build(&g, 16_384, roomy).unwrap().in_memory());
    assert!(qsc.is_file());
    assert!(!open_or_build(&g, 16_384, roomy).unwrap().in_memory(), "a valid file is reused");

    // A stale file is atomically rebuilt in Auto mode.
    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5)).unwrap();
    assert!(!open_or_build(&g, 16_384, roomy).unwrap().in_memory());
    assert!(!Sidecar::inspect(&qsc).unwrap().needs_rebuild(&g));

    // An unwritable sidecar target (directory at the .qsc path) falls back to memory.
    let path2 = tmp.path().join("n.gguf");
    make_gguf(&path2, &[("blk.0.ffn_up.weight", &[256, 64], 12, bytes(2, 64 * 144))]);
    let g2 = gguf::Gguf::open(&path2).unwrap();
    let qsc2 = path2.with_extension("qsc");
    std::fs::create_dir(&qsc2).unwrap();
    assert!(open_or_build(&g2, 16_384, roomy).unwrap().in_memory());
    assert!(qsc2.is_dir());
}

/// Concurrent launches build to unique temp paths and atomically publish one valid sidecar.
#[test]
fn concurrent_file_builds_leave_one_valid_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("m.gguf");
    make_gguf(&path, &[("blk.0.ffn_up.weight", &[256, 512], 12, bytes(5, 512 * 144))]);
    let qsc = path.with_extension("qsc");
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let g = gguf::Gguf::open(&path).unwrap();
                sidecar::build(&g, &qsc, 16_384).unwrap();
            });
        }
    });
    assert!(Sidecar::open(&qsc).is_ok());
    let names: Vec<_> = std::fs::read_dir(tmp.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names.len(), 2, "leftover temp files: {names:?}");
}

/// `LUNATIC_TEST_GGUF=/path/model.gguf`, with a fresh `model.qsc` beside it.
#[test]
#[ignore = "needs a real GGUF and its .qsc"]
fn memory_image_matches_an_existing_sidecar() {
    let path = std::path::PathBuf::from(std::env::var("LUNATIC_TEST_GGUF").unwrap());
    let g = gguf::Gguf::open(&path).unwrap();
    let file = Sidecar::inspect(&path.with_extension("qsc")).unwrap();
    assert!(!file.needs_rebuild(&g));
    let t = std::time::Instant::now();
    let mem = sidecar::build_in_memory(&g, file.header().align).unwrap();
    eprintln!("{} bytes laid out in {:.2}s", mem.raw_bytes().len(), t.elapsed().as_secs_f64());
    assert_same_image(&mem, &file);
}
