//! Builds the repacked cache. Pure relayout: every byte keeps its value.

use crate::header::{segments, Entry, SidecarHeader, MAGIC, VERSION, STREAM_CODES};
use anyhow::{anyhow, bail, Result};
use gguf::Gguf;
use quant::Canonical;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Tensors that a single dispatch can read as one matrix share a group.
fn group_key(name: &str) -> String {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    for (suffix, key) in [
        (".attn_q", "attn_qkv"), (".attn_k", "attn_qkv"), (".attn_v", "attn_qkv"),
        (".ffn_gate", "ffn_gu"), (".ffn_up", "ffn_gu"),
    ] {
        if let Some(stem) = base.strip_suffix(suffix) {
            return format!("{stem}::{key}");
        }
    }
    name.to_string()
}

fn sha256_file(path: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().into())
}

pub fn build(g: &Gguf, out: &Path, align: u64) -> Result<SidecarHeader> {
    // 1. entries, in model order, with group boundaries marked
    let mut entries: Vec<Entry> = Vec::with_capacity(g.tensors.len());
    let mut last_key: Option<String> = None;
    let is_qwen4 = g.meta.get_str("general.architecture") == Some("qwen4exp");
    for t in &g.tensors {
        if is_qwen4 && t.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        let ty = t.ty.ok_or_else(|| {
            anyhow!(
                "tensor {} uses ggml type id {}, which this build cannot decode",
                t.name, t.ty_raw
            )
        })?;
        let canonical = Canonical::from_ggml(ty).ok_or_else(|| {
            anyhow!(
                "tensor {} uses ggml type {} (id {}), which this build cannot decode",
                t.name, ty.name(), t.ty_raw
            )
        })?;
        let key = group_key(&t.name);
        let mut e = Entry::new(t.name.clone(), canonical, t.dims.clone());
        e.starts_group = last_key.as_deref() != Some(key.as_str());
        last_key = Some(key);
        entries.push(e);
    }

    // 2. the header's length does not depend on the offsets it carries, so
    //    serialise once to learn it, then place the data after it
    let mut hdr = SidecarHeader {
        magic: MAGIC,
        version: VERSION,
        align,
        data_start: 0,
        src_size: 0,
        src_mtime_ns: 0,
        src_inode: 0,
        src_sha256: [0; 32],
        hparams_fp: [0; 32],
        tensors: entries.clone(),
    };
    let data_start = align_up(hdr.to_bytes().len() as u64, align);

    // 3. place regions. Codes and params are separate streams with separate
    //    cursors: the params stream starts only after every codes region ends,
    //    otherwise the two would overlap and silently overwrite each other.
    let mut codes_at = data_start;
    let mut i = 0;
    while i < entries.len() {
        let mut j = i;
        while j < entries.len() && (j == i || !entries[j].starts_group) {
            j += 1;
        }
        entries[i].starts_group = true;
        codes_at = align_up(codes_at, align);
        for e in entries[i..j].iter_mut() {
            e.codes_off = codes_at;
            codes_at += e.codes_len;
        }
        i = j;
    }

    let mut params_at = align_up(codes_at, align);
    let mut i = 0;
    while i < entries.len() {
        let mut j = i;
        while j < entries.len() && (j == i || !entries[j].starts_group) {
            j += 1;
        }
        params_at = align_up(params_at, align);
        for e in entries[i..j].iter_mut() {
            e.params_off = params_at;
            params_at += e.params_len;
        }
        i = j;
    }

    let total = align_up(codes_at.max(params_at), align);

    let meta = std::fs::metadata(&g.path)?;
    hdr.data_start = data_start;
    hdr.src_size = meta.size();
    hdr.src_mtime_ns = (meta.mtime() as u128) * 1_000_000_000
        + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
    hdr.src_inode = meta.ino();
    hdr.hparams_fp = g.meta.hparams_fingerprint();
    hdr.tensors = entries.clone();

    // 4. write: reserve the whole file, header at 0, regions at their offsets
    let tmp = out.with_extension("qsc.tmp");
    {
        let f = File::create(&tmp)?;
        f.set_len(total)?;
        let hb = hdr.to_bytes();
        f.write_all_at(&hb, 0)?;
        for e in &hdr.tensors {
            let src = g.tensor_bytes(&e.name)?;
            let bb = e.canonical.block_bytes() as usize;
            let mut cbuf = Vec::with_capacity(e.codes_len as usize);
            let mut pbuf = Vec::with_capacity(e.params_len as usize);
            for blk in src.chunks_exact(bb) {
                for (stream, start, len) in segments(e.canonical) {
                    let seg = &blk[*start as usize..*start as usize + *len as usize];
                    if *stream == STREAM_CODES {
                        cbuf.extend_from_slice(seg);
                    } else {
                        pbuf.extend_from_slice(seg);
                    }
                }
            }
            if cbuf.len() as u64 != e.codes_len || pbuf.len() as u64 != e.params_len {
                bail!("{}: stream length mismatch", e.name);
            }
            f.write_all_at(&cbuf, e.codes_off)?;
            if !pbuf.is_empty() {
                f.write_all_at(&pbuf, e.params_off)?;
            }
        }
        f.sync_all()?;
    }
    std::fs::rename(&tmp, out)?;

    // 5. the source is no longer needed in cache; the sidecar is the hot file
    #[cfg(target_os = "linux")]
    if let Ok(c) = std::ffi::CString::new(g.path.to_string_lossy().as_bytes()) {
        unsafe {
            let fd = libc::open(c.as_ptr(), libc::O_RDONLY);
            if fd >= 0 {
                libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
                libc::close(fd);
            }
        }
    }

    hdr.src_sha256 = sha256_file(&g.path).unwrap_or([0; 32]);
    // header carries the digest, so rewrite it now that we have it
    {
        let f = std::fs::OpenOptions::new().write(true).open(out)?;
        f.write_all_at(&hdr.to_bytes(), 0)?;
        f.sync_all()?;
    }
    Ok(hdr)
}
