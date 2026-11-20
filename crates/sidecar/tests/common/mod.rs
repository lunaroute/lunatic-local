//! A minimal GGUF writer, so sidecar tests need no model and no C toolchain.
use std::path::Path;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Write a GGUF holding the given (name, dims, ggml type id, raw blocks) tensors.
pub fn make_gguf(path: &Path, tensors: &[(&str, &[u64], u32, Vec<u8>)]) {
    const ALIGN: u64 = 32;
    let mut offs = Vec::new();
    let mut off = 0u64;
    for (_, _, _, data) in tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // one KV pair: general.alignment
    put_str(&mut buf, "general.alignment");
    buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
    buf.extend_from_slice(&(ALIGN as u32).to_le_bytes());

    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims.iter() {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }

    let data_start = buf.len() as u64;
    for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf).unwrap();
}

/// Deterministic filler bytes.
pub fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push((s >> 24) as u8);
    }
    v
}
