//! Minimal GGUF v3 fixture writer with default 32-byte tensor alignment.

use std::io::{self, BufWriter, Write};
use std::path::Path;

pub fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn put_str(out: &mut Vec<u8>, value: &str) {
    put_u64(out, value.len() as u64);
    out.extend_from_slice(value.as_bytes());
}

fn put_key(out: &mut Vec<u8>, key: &str, ty: u32) {
    put_str(out, key);
    put_u32(out, ty);
}

pub fn put_kv_str(out: &mut Vec<u8>, key: &str, value: &str) {
    put_key(out, key, 8);
    put_str(out, value);
}

pub fn put_kv_u32(out: &mut Vec<u8>, key: &str, value: u32) {
    put_key(out, key, 4);
    put_u32(out, value);
}

pub fn put_kv_f32(out: &mut Vec<u8>, key: &str, value: f32) {
    put_key(out, key, 6);
    put_u32(out, value.to_bits());
}

pub fn put_kv_bool(out: &mut Vec<u8>, key: &str, value: bool) {
    put_key(out, key, 7);
    out.push(u8::from(value));
}

fn put_array_header(out: &mut Vec<u8>, key: &str, element_ty: u32, len: usize) {
    put_key(out, key, 9);
    put_u32(out, element_ty);
    put_u64(out, len as u64);
}

pub fn put_kv_bool_arr(out: &mut Vec<u8>, key: &str, values: &[bool]) {
    put_array_header(out, key, 7, values.len());
    out.extend(values.iter().copied().map(u8::from));
}

pub fn put_kv_i32_arr(out: &mut Vec<u8>, key: &str, values: &[i32]) {
    put_array_header(out, key, 5, values.len());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

pub fn put_kv_u32_arr(out: &mut Vec<u8>, key: &str, values: &[u32]) {
    put_array_header(out, key, 4, values.len());
    for &value in values {
        put_u32(out, value);
    }
}

pub fn put_kv_u64_arr(out: &mut Vec<u8>, key: &str, values: &[u64]) {
    put_array_header(out, key, 10, values.len());
    for &value in values {
        put_u64(out, value);
    }
}

pub fn put_kv_str_arr(out: &mut Vec<u8>, key: &str, values: &[&str]) {
    put_array_header(out, key, 8, values.len());
    for value in values {
        put_str(out, value);
    }
}

pub struct TensorDef<Bytes = Vec<u8>> {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub bytes: Bytes,
}

pub fn write_gguf(
    path: &Path,
    kvs: &[u8],
    n_kv: u64,
    tensors: &[TensorDef<impl AsRef<[u8]>>],
) -> io::Result<()> {
    const ALIGN: usize = 32;
    let mut header = b"GGUF".to_vec();
    put_u32(&mut header, 3);
    put_u64(&mut header, tensors.len() as u64);
    put_u64(&mut header, n_kv);
    header.extend_from_slice(kvs);

    let mut offset = 0;
    for tensor in tensors {
        put_str(&mut header, &tensor.name);
        put_u32(&mut header, tensor.dims.len() as u32);
        for &dim in &tensor.dims {
            put_u64(&mut header, dim);
        }
        put_u32(&mut header, tensor.ty);
        put_u64(&mut header, offset as u64);
        offset += tensor.bytes.as_ref().len().next_multiple_of(ALIGN);
    }
    header.resize(header.len().next_multiple_of(ALIGN), 0);

    let mut file = BufWriter::new(std::fs::File::create(path)?);
    file.write_all(&header)?;
    for tensor in tensors {
        let bytes = tensor.bytes.as_ref();
        file.write_all(bytes)?;
        let padding = bytes.len().next_multiple_of(ALIGN) - bytes.len();
        file.write_all(&[0; ALIGN][..padding])?;
    }
    file.flush()
}
