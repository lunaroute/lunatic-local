//! Builds the repacked cache (v1 two-stream `.qsc` and v2 MoE bundled `.moe.qsc`).
//! Pure relayout: every byte keeps its value.

use crate::header::{
    segments, stream_bytes, BundleProjKind, Entry, ExpertBundleGroup, SidecarHeader, BUNDLE_ALIGN,
    MAGIC, STREAM_CODES, STREAM_PARAMS, SUB_ALIGN, VERSION, VERSION_V2,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use gguf::{Gguf, GgufType};
use quant::{fp8_e4m3_to_f32, pack_f32_to_q8_0_row, Canonical};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct MoeBundleOpts {
    pub pin_params: Option<bool>,
    pub disk_orders: Option<HashMap<u32, Vec<u16>>>,
    /// When `true`, write ONLY the non-expert trunk tensors into `.moe.qsc` (~10% of GGUF size, ~3s build!)
    /// and record raw `.gguf` expert offsets for direct `F_NOCACHE` `pread` + on-the-fly stream splitting.
    pub direct_gguf: bool,
}

pub struct MoeLayout {
    pub header: SidecarHeader,
    pub file_bytes: u64,
    pub peak_scratch_bytes: u64,
    plans: Vec<LayerPlan>,
}

struct LayerPlan {
    group: ExpertBundleGroup,
    w13_name: String,
    up_name: Option<String>,
    dn_name: String,
}

fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 {
        v
    } else {
        v.div_ceil(a) * a
    }
}

#[cfg(target_os = "linux")]
fn disable_bundle_compression(file: &File) {
    use std::os::fd::AsRawFd;
    const FS_NOCOMP_FL: libc::c_int = 0x400;
    let fd = file.as_raw_fd();
    let mut flags: libc::c_int = 0;
    unsafe {
        let mut fs = std::mem::zeroed();
        if libc::fstatfs(fd, &mut fs) == 0 && fs.f_type == libc::BTRFS_SUPER_MAGIC
            && libc::ioctl(fd, libc::FS_IOC_GETFLAGS, &mut flags) == 0
        {
            flags |= FS_NOCOMP_FL;
            libc::ioctl(fd, libc::FS_IOC_SETFLAGS, &flags);
        }
    }
}

/// Tensors that a single dispatch can read as one matrix share a group.
fn group_key(name: &str) -> String {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    for (suffix, key) in [
        (".attn_q", "attn_qkv"),
        (".attn_k", "attn_qkv"),
        (".attn_v", "attn_qkv"),
        (".ffn_gate", "ffn_gu"),
        (".ffn_up", "ffn_gu"),
    ] {
        if let Some(stem) = base.strip_suffix(suffix) {
            return format!("{stem}::{key}");
        }
    }
    name.to_string()
}

fn sha256_file(f: &File) -> Result<[u8; 32]> {
    let mut offset = 0;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read_at(&mut buf, offset)?;
        offset += n as u64;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().into())
}

fn split_tensor_streams(src: &[u8], canonical: Canonical, codes_len: usize, params_len: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let bb = canonical.block_bytes() as usize;
    let mut cbuf = Vec::with_capacity(codes_len);
    let mut pbuf = Vec::with_capacity(params_len);
    for blk in src.chunks_exact(bb) {
        for (stream, start, len) in segments(canonical) {
            let seg = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == STREAM_CODES {
                cbuf.extend_from_slice(seg);
            } else {
                pbuf.extend_from_slice(seg);
            }
        }
    }
    if cbuf.len() != codes_len || pbuf.len() != params_len {
        bail!("stream length mismatch (got codes={} params={}, expected {codes_len}/{params_len})", cbuf.len(), pbuf.len());
    }
    Ok((cbuf, pbuf))
}

/// Optional F32 companion `<stem>.scale` (`<stem>.weight` -> `<stem>.scale`, else `<name>.scale`).
fn companion_f32_scale(g: &Gguf, weight_name: &str) -> Result<Option<f32>> {
    let mut cands = Vec::new();
    if let Some(stem) = weight_name.strip_suffix(".weight") {
        cands.push(format!("{stem}.scale"));
    }
    cands.push(format!("{weight_name}.scale"));
    for sname in cands {
        if g.tensors.iter().any(|t| t.name == sname) {
            let b = g.tensor_bytes(&sname)?;
            if b.len() >= 4 {
                return Ok(Some(f32::from_le_bytes(b[0..4].try_into().unwrap())));
            }
        }
    }
    Ok(None)
}

/// Convert an `F8_E4M3` GGUF tensor (`* scale`) into `Canonical::Q8` (or `Bf16` if `cols % 32 != 0`)
/// split `(codes, params)` streams.
fn convert_f8e4m3_streams(
    g: &Gguf,
    name: &str,
    canonical: Canonical,
    cols: usize,
    rows: usize,
    scale: f32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let raw = g.tensor_bytes(name)?;
    let n = cols * rows;
    ensure!(raw.len() >= n, "{name}: F8_E4M3 tensor truncated ({} < {n})", raw.len());
    match canonical {
        Canonical::Q8 => {
            let mut cbuf = Vec::with_capacity(n);
            let mut pbuf = Vec::with_capacity((n / 32) * 2);
            let mut row_f = vec![0.0f32; cols];
            let mut row_q = vec![0u8; (cols / 32) * 34];
            for r in 0..rows {
                let src = &raw[r * cols..(r + 1) * cols];
                for (o, &b) in row_f.iter_mut().zip(src) {
                    *o = fp8_e4m3_to_f32(b) * scale;
                }
                pack_f32_to_q8_0_row(&row_f, &mut row_q);
                for blk in row_q.chunks_exact(34) {
                    pbuf.extend_from_slice(&blk[0..2]);
                    cbuf.extend_from_slice(&blk[2..34]);
                }
            }
            Ok((cbuf, pbuf))
        }
        Canonical::Bf16 => {
            let mut cbuf = Vec::with_capacity(n * 2);
            for &b in &raw[..n] {
                let bits = fp8_e4m3_to_f32(b) * scale;
                let u = bits.to_bits();
                let bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16;
                cbuf.extend_from_slice(&bf.to_le_bytes());
            }
            Ok((cbuf, Vec::new()))
        }
        other => bail!("{name}: unexpected F8_E4M3 target canonical {}", other.name()),
    }
}

fn parse_moe_exp_tensor(name: &str) -> Option<(u32, &'static str)> {
    let rest = name.strip_prefix("blk.")?;
    let (il_str, tail) = rest.split_once('.')?;
    let il: u32 = il_str.parse().ok()?;
    match tail {
        "ffn_gate_exps.weight" => Some((il, "gate")),
        "ffn_up_exps.weight" => Some((il, "up")),
        "ffn_gate_up_exps.weight" => Some((il, "gate_up")),
        "ffn_down_exps.weight" => Some((il, "down")),
        _ => None,
    }
}

/// Where every byte of a v1 image goes, decided before any weight is read.
pub(crate) struct TwoStreamLayout {
    pub header: SidecarHeader,
    pub total: u64,
    /// `F8_E4M3` tensors are converted rather than copied; this holds their folded `.scale`.
    pub f8_scales: HashMap<String, f32>,
}

/// Bytes a v1 image of `g` takes, on disk or in memory.
pub fn image_bytes(g: &Gguf, align: u64) -> Result<u64> {
    Ok(two_stream_layout(g, align)?.total)
}

pub(crate) fn two_stream_layout(g: &Gguf, align: u64) -> Result<TwoStreamLayout> {
    // 1. entries, in model order, with group boundaries marked
    let mut entries: Vec<Entry> = Vec::with_capacity(g.tensors.len());
    let mut last_key: Option<String> = None;
    let is_qwen4 = g.meta.get_str("general.architecture") == Some("qwen4exp");
    let mut f8_scales: HashMap<String, f32> = HashMap::new();
    for t in &g.tensors {
        if is_qwen4 && t.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        let ty = t.ty.ok_or_else(|| {
            anyhow!(
                "tensor {} uses ggml type id {}, which this build cannot decode",
                t.name,
                t.ty_raw
            )
        })?;
        let canonical = if ty == GgufType::F8E4m3 {
            let scale = companion_f32_scale(g, &t.name)?.unwrap_or(1.0);
            f8_scales.insert(t.name.clone(), scale);
            if t.dims.first().copied().unwrap_or(0) % 32 == 0 {
                Canonical::Q8
            } else {
                Canonical::Bf16
            }
        } else {
            Canonical::from_ggml(ty).ok_or_else(|| {
                anyhow!(
                    "tensor {} uses ggml type {} (id {}), which this build cannot decode",
                    t.name,
                    ty.name(),
                    t.ty_raw
                )
            })?
        };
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
        bundles: Vec::new(),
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

    let meta = g.shard_files()[0].metadata()?;
    hdr.data_start = data_start;
    hdr.src_size = meta.size();
    hdr.src_mtime_ns = (meta.mtime() as u128) * 1_000_000_000
        + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
    hdr.src_inode = meta.ino();
    hdr.hparams_fp = g.meta.hparams_fingerprint();
    hdr.tensors = entries;
    Ok(TwoStreamLayout { header: hdr, total, f8_scales })
}

/// Convert one `F8_E4M3` entry into its `(codes, params)` streams.
pub(crate) fn f8e4m3_entry_streams(g: &Gguf, e: &Entry, scale: f32) -> Result<(Vec<u8>, Vec<u8>)> {
    let cols = e.dims.first().copied().unwrap_or(0) as usize;
    let rows = (e.dims.iter().product::<u64>() as usize) / cols.max(1);
    let (cbuf, pbuf) = convert_f8e4m3_streams(g, &e.name, e.canonical, cols, rows, scale)
        .map_err(|err| anyhow!("{}: {err}", e.name))?;
    if cbuf.len() != e.codes_len as usize || pbuf.len() != e.params_len as usize {
        bail!("{}: F8_E4M3 conversion size mismatch", e.name);
    }
    Ok((cbuf, pbuf))
}

fn unique_tmp_path(out: &Path) -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = out
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "sidecar".into());
    name.push(format!(".{}.{}.tmp", std::process::id(), n));
    out.with_file_name(name)
}

pub fn build(g: &Gguf, out: &Path, align: u64) -> Result<SidecarHeader> {
    let layout = two_stream_layout(g, align)?;
    let total = layout.total;
    let hdr = layout.header.clone();
    let tmp = unique_tmp_path(out);
    let result: Result<()> = (|| {
        let jobs = crate::memory::plan_jobs(g, &layout)?;
        let file = File::create(&tmp)?;
        file.set_len(total)?;
        file.write_all_at(&hdr.to_bytes(), 0)?;
        let workers = std::thread::available_parallelism()
            .map_or(8, |n| n.get())
            .min(16)
            .min(jobs.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let error: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
        let uncached = crate::memory::Uncached::new(g.shard_files());
        let shards = g.shard_files();
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    let mut src_buf = vec![0u8; (crate::memory::CHUNK + 2 * crate::memory::PAGE) as usize];
                    let mut codes_buf = Vec::new();
                    let mut params_buf = Vec::new();
                    while !failed.load(std::sync::atomic::Ordering::Relaxed) {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(job) = jobs.get(idx) else { break };
                        let result: Result<()> = (|| {
                            match job {
                                crate::memory::Job::Split { entry, shard, src_off, src_len, codes_at, params_at } => {
                                    let e = &layout.header.tensors[*entry];
                                    let src = crate::memory::read_range(&shards[*shard], &mut src_buf, *src_off, *src_len)
                                        .with_context(|| format!("reading {}", e.name))?;
                                    let blocks = (*src_len / e.canonical.block_bytes()) as usize;
                                    let codes_len = blocks * stream_bytes(e.canonical, STREAM_CODES) as usize;
                                    let params_len = blocks * stream_bytes(e.canonical, STREAM_PARAMS) as usize;
                                    codes_buf.resize(codes_len, 0);
                                    params_buf.resize(params_len, 0);
                                    crate::memory::split_blocks(src, e.canonical, &mut codes_buf, &mut params_buf);
                                    file.write_all_at(&codes_buf, *codes_at)?;
                                    if params_len > 0 {
                                        file.write_all_at(&params_buf, *params_at)?;
                                    }
                                }
                                crate::memory::Job::Convert { entry, scale } => {
                                    let e = &layout.header.tensors[*entry];
                                    let (codes, params) = f8e4m3_entry_streams(g, e, *scale)?;
                                    file.write_all_at(&codes, e.codes_off)?;
                                    if !params.is_empty() {
                                        file.write_all_at(&params, e.params_off)?;
                                    }
                                }
                            }
                            Ok(())
                        })();
                        if let Err(e) = result {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            error.lock().unwrap().get_or_insert(e);
                        }
                    }
                });
            }
        });
        drop(uncached);
        if let Some(e) = error.into_inner().unwrap() {
            return Err(e);
        }
        file.sync_all()?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, out) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    // The source is no longer needed in cache; the sidecar is the hot file.
    #[cfg(target_os = "linux")]
    unsafe {
        use std::os::fd::AsRawFd;
        libc::posix_fadvise(g.shard_files()[0].as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    // `src_sha256` is forensic only; freshness uses size, mtime and inode. Avoid a second
    // full serial pass over the source (the in-memory builder leaves it zero too).
    Ok(hdr)
}

#[derive(Default)]
struct RawLayerExps {
    gate: Option<Entry>,
    up: Option<Entry>,
    gate_up: Option<Entry>,
    down: Option<Entry>,
}

/// Build a `.qsc` v2 streaming MoE sidecar (`<model>.moe.qsc`):
/// - Trunk & router tensors stay in standard `Entry` two-stream format at the front of the file (permanently wired).
/// - Routed 3D MoE expert tensors (`blk.{l}.ffn_{gate,up,gate_up,down}_exps.weight`) are repacked layer-by-layer
///   into `16 KiB`-aligned per-expert slabs with `256 B`-aligned sub-streams so 1 expert miss = 1 contiguous NVMe read.
fn repack_q6k_codes_to_q6kp(src: &[u8], n_rows: usize, k: usize) -> Vec<u8> {
    let nb = k / 256;
    let mut dst_u32 = vec![0u32; n_rows * nb * 48];
    let hi_u32_len = n_rows * nb * 32;
    let (hi_all, lo_all) = dst_u32.split_at_mut(hi_u32_len);
    let src_row_b = nb * 192;
    let hi_row_w = nb * 32;
    let lo_row_w = nb * 16;

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let chunk_rows = n_rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut hi_rest = hi_all;
        let mut lo_rest = lo_all;
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= n_rows {
                break;
            }
            let cnt = chunk_rows.min(n_rows - r0);
            let (hi_c, hi_t) = hi_rest.split_at_mut(cnt * hi_row_w);
            let (lo_c, lo_t) = lo_rest.split_at_mut(cnt * lo_row_w);
            hi_rest = hi_t;
            lo_rest = lo_t;
            let src_c = &src[r0 * src_row_b..(r0 + cnt) * src_row_b];
            s.spawn(move || {
                let rd_u32 = |sl: &[u8], w_off: usize| -> u32 {
                    let b_off = w_off * 4;
                    u32::from_le_bytes([sl[b_off], sl[b_off + 1], sl[b_off + 2], sl[b_off + 3]])
                };
                for r in 0..cnt {
                    let sr = &src_c[r * src_row_b..(r + 1) * src_row_b];
                    let hr = &mut hi_c[r * hi_row_w..(r + 1) * hi_row_w];
                    let lr = &mut lo_c[r * lo_row_w..(r + 1) * lo_row_w];
                    for b in 0..nb {
                        let bc = b * 48;
                        for sub in 0..16usize {
                            let half128 = sub >> 3;
                            let q_grp = (sub >> 1) & 3;
                            let hi16 = sub & 1;
                            let ql_o = bc + half128 * 16 + (q_grp & 1) * 8 + hi16 * 4;
                            let qh_o = bc + 32 + half128 * 8 + hi16 * 4;
                            let nib_sh = (q_grp >> 1) * 4;
                            let qh_sh = q_grp * 2;
                            let u0 = ((rd_u32(sr, ql_o) >> nib_sh) & 0x0F0F_0F0F)
                                | (((rd_u32(sr, qh_o) >> qh_sh) & 0x0303_0303) << 4);
                            let u1 = ((rd_u32(sr, ql_o + 1) >> nib_sh) & 0x0F0F_0F0F)
                                | (((rd_u32(sr, qh_o + 1) >> qh_sh) & 0x0303_0303) << 4);
                            let u2 = ((rd_u32(sr, ql_o + 2) >> nib_sh) & 0x0F0F_0F0F)
                                | (((rd_u32(sr, qh_o + 2) >> qh_sh) & 0x0303_0303) << 4);
                            let u3 = ((rd_u32(sr, ql_o + 3) >> nib_sh) & 0x0F0F_0F0F)
                                | (((rd_u32(sr, qh_o + 3) >> qh_sh) & 0x0303_0303) << 4);
                            let h0 = (u0 >> 2) & 0x0F0F_0F0F;
                            let h1 = (u1 >> 2) & 0x0F0F_0F0F;
                            let h2 = (u2 >> 2) & 0x0F0F_0F0F;
                            let h3 = (u3 >> 2) & 0x0F0F_0F0F;
                            hr[b * 32 + sub * 2] = h0 | (h2 << 4);
                            hr[b * 32 + sub * 2 + 1] = h1 | (h3 << 4);
                            lr[b * 16 + sub] = (u0 & 0x0303_0303)
                                | ((u1 & 0x0303_0303) << 2)
                                | ((u2 & 0x0303_0303) << 4)
                                | ((u3 & 0x0303_0303) << 6);
                        }
                    }
                }
            });
        }
    });

    let mut out_bytes = Vec::with_capacity(dst_u32.len() * 4);
    for w in dst_u32 {
        out_bytes.extend_from_slice(&w.to_le_bytes());
    }
    out_bytes
}

pub fn plan_moe_streaming(g: &Gguf, align: u64, opts: &MoeBundleOpts) -> Result<MoeLayout> {
    let eff_align = align.max(BUNDLE_ALIGN);
    ensure!(eff_align.is_power_of_two() && eff_align <= u32::MAX as u64, "invalid sidecar alignment");
    let checked_align = |n: u64| n.checked_next_multiple_of(eff_align).ok_or_else(|| anyhow!("layout alignment overflow"));
    let arch = g.meta.get_str("general.architecture").unwrap_or("");
    let is_qwen4 = arch == "qwen4exp";
    let has_separate_output = g.tensors.iter().any(|t| t.name == "output.weight");
    let block_count = g.meta.get_u32(&format!("{arch}.block_count")).unwrap_or(0);
    let nextn = g.meta.get_u32(&format!("{arch}.nextn_predict_layers")).unwrap_or(0);
    let trunk_layers = block_count.saturating_sub(nextn);
    let prepack_q6kp_out = (arch == "qwen35moe"
        || (is_qwen4 && std::env::var("LUNATIC_Q6KP").ok().as_deref() == Some("1")))
        && std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() != Some("1");

    let mut entries: Vec<Entry> = Vec::with_capacity(g.tensors.len());
    let mut layer_exps: BTreeMap<u32, RawLayerExps> = BTreeMap::new();
    let mut last_key: Option<String> = None;

    for t in &g.tensors {
        if is_qwen4 && t.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        // Omit untied `token_embd.weight` (~400-540 MiB) from `.moe.qsc` v2: embeddings are looked up
        // on CPU directly from the demand-paged GGUF range, freeing +450 MiB of wired GPU cache!
        if has_separate_output && t.name == "token_embd.weight" {
            continue;
        }
        let ty = t.ty.ok_or_else(|| {
            anyhow!(
                "tensor {} uses ggml type id {}, which this build cannot decode",
                t.name,
                t.ty_raw
            )
        })?;
        let canonical = Canonical::from_ggml(ty).ok_or_else(|| {
            anyhow!(
                "tensor {} uses ggml type {} (id {}), which this build cannot decode",
                t.name,
                ty.name(),
                t.ty_raw
            )
        })?;
        if t.dims.len() == 3 || (t.dims.len() == 4 && t.dims[3] == 1) {
            if let Some((il, role)) = parse_moe_exp_tensor(&t.name) {
                // Keep the resident MTP/NEXTN layer's experts in the header: MTP drafting runs on
                // its own dense/expert graph outside the streamed trunk layer loop.
                if !(nextn > 0 && block_count > 0 && il >= trunk_layers) {
                    ensure!(t.dims.iter().all(|&n| n > 0 && n <= u32::MAX as u64), "invalid expert dimensions: {}", t.name);
                    let ent = Entry::new(t.name.clone(), canonical, t.dims[..3].to_vec());
                    let slot = layer_exps.entry(il).or_default();
                    match role {
                        "gate" => slot.gate = Some(ent),
                        "up" => slot.up = Some(ent),
                        "gate_up" => slot.gate_up = Some(ent),
                        "down" => slot.down = Some(ent),
                        _ => unreachable!(),
                    }
                    continue;
                }
            }
        }
        let want_q6kp = prepack_q6kp_out
            && t.name == "output.weight"
            && canonical == Canonical::Q6K
            && (t.dims.len() == 2 || (t.dims.len() == 4 && t.dims[2] == 1 && t.dims[3] == 1))
            && t.dims[1] >= 16_384
            && t.dims[0] % 256 == 0;
        let stored_name = if want_q6kp {
            "output.weight.q6kp".to_string()
        } else {
            t.name.clone()
        };
        let key = group_key(&stored_name);
        let mut e = Entry::new(stored_name, canonical, t.dims.clone());
        e.starts_group = last_key.as_deref() != Some(key.as_str());
        last_key = Some(key);
        entries.push(e);
    }

    ensure!(!layer_exps.is_empty(), "no 3D MoE expert tensors found in {}", g.path.display());

    // Compute total expert codes vs scale params across all layers for format-aware `params_pinned`.
    let mut total_exp_codes = 0u64;
    let mut total_exp_params = 0u64;
    let mut all_params_u32_aligned = true;
    for raw in layer_exps.values() {
        for ent in [&raw.gate, &raw.up, &raw.gate_up, &raw.down].into_iter().flatten() {
            total_exp_codes += ent.codes_len;
            total_exp_params += ent.params_len;
            let ne = ent.dims.get(2).copied().unwrap_or(1).max(1);
            if (ent.params_len / ne) % 4 != 0 {
                all_params_u32_aligned = false;
            }
        }
    }
    let pin_all_params = if opts.direct_gguf || !all_params_u32_aligned {
        false
    } else {
        opts.pin_params.unwrap_or_else(|| {
            total_exp_params as u128 * 100 <= (total_exp_codes as u128 + total_exp_params as u128) * 6
        })
    };

    // Construct placeholder bundle descriptors (so header byte length is exact before offset assignment).
    let mut plans: Vec<LayerPlan> = Vec::with_capacity(layer_exps.len());

    for (&il, raw) in &layer_exps {
        let dn = raw
            .down
            .as_ref()
            .ok_or_else(|| anyhow!("blk.{il} missing ffn_down_exps.weight"))?;
        let (kind, w13, up_opt, hidden, inter, n_exp) = if let Some(ref gu) = raw.gate_up {
            let h = gu.dims[0] as u32;
            let two_inter = gu.dims[1] as u32;
            let ne = gu.dims[2] as u32;
            ensure!(two_inter % 2 == 0, "blk.{il}.ffn_gate_up_exps rows {two_inter} not even");
            ensure!(dn.dims == vec![(two_inter / 2) as u64, h as u64, ne as u64], "blk.{il} down_exps shape mismatch");
            (BundleProjKind::FusedGateUpDown, gu, None, h, two_inter / 2, ne)
        } else if let (Some(gt), Some(up)) = (&raw.gate, &raw.up) {
            let h = gt.dims[0] as u32;
            let it = gt.dims[1] as u32;
            let ne = gt.dims[2] as u32;
            ensure!(up.dims == gt.dims, "blk.{il} gate/up dims mismatch");
            ensure!(dn.dims == vec![it as u64, h as u64, ne as u64], "blk.{il} down_exps shape mismatch");
            (BundleProjKind::SplitGateUpDown, gt, Some(up), h, it, ne)
        } else if let Some(ref up) = raw.up {
            let h = up.dims[0] as u32;
            let it = up.dims[1] as u32;
            let ne = up.dims[2] as u32;
            ensure!(dn.dims == vec![it as u64, h as u64, ne as u64], "blk.{il} 2-proj down_exps shape mismatch");
            (BundleProjKind::TwoProjUpDown, up, None, h, it, ne)
        } else {
            bail!("blk.{il} has incomplete MoE expert tensors");
        };

        ensure!(n_exp > 0 && n_exp <= u16::MAX as u32, "blk.{il} invalid n_experts {n_exp}");
        let ne_u64 = n_exp as u64;
        let per = |n: u64| -> Result<u32> {
            ensure!(n % ne_u64 == 0, "blk.{il} expert splits a quantization block");
            Ok(u32::try_from(n / ne_u64)?)
        };
        let w13_c_per = per(w13.codes_len)?;
        let w13_p_per = per(w13.params_len)?;
        let (up_canon, up_c_per, up_p_per) = if let Some(up) = up_opt {
            (up.canonical, per(up.codes_len)?, per(up.params_len)?)
        } else {
            (w13.canonical, 0, 0)
        };
        let dn_c_per = per(dn.codes_len)?;
        let dn_p_per = per(dn.params_len)?;

        let sub_lens = if pin_all_params {
            [w13_c_per, up_c_per, dn_c_per, 0, 0, 0]
        } else {
            [w13_c_per, up_c_per, dn_c_per, w13_p_per, up_p_per, dn_p_per]
        };
        let mut sub_offs = [0u32; 6];
        let mut cur = 0u32;
        for idx in 0..6 {
            cur = cur.checked_next_multiple_of(SUB_ALIGN).ok_or_else(|| anyhow!("bundle alignment overflow"))?;
            sub_offs[idx] = cur;
            cur = cur
                .checked_add(sub_lens[idx])
                .ok_or_else(|| anyhow!("blk.{il} expert bundle exceeds 4 GiB"))?;
        }
        let bundle_stride = align_up(cur.max(1) as u64, BUNDLE_ALIGN);

        let disk_order: Vec<u16> = if let Some(custom) = opts.disk_orders.as_ref().and_then(|m| m.get(&il)) {
            ensure!(custom.len() == n_exp as usize, "blk.{il} disk_order length {} != {n_exp}", custom.len());
            let mut seen = vec![false; n_exp as usize];
            for &slot in custom {
                ensure!((slot as u32) < n_exp && !seen[slot as usize], "blk.{il} disk_order is not a permutation");
                seen[slot as usize] = true;
            }
            custom.clone()
        } else {
            (0..n_exp as u16).collect()
        };

        let (pinned_params_offs, pinned_params_lens) = if opts.direct_gguf {
            let loc = |nm: &str| -> Result<(u64, u64)> {
                let (sh, off, nb) = g.tensor_file_location(nm)?;
                ensure!(sh < 256 && off < (1u64 << 56) && nb % ne_u64 == 0 && g.tensor_bytes(nm)?.len() as u64 == nb,
                    "invalid GGUF shard/offset on {nm}");
                Ok((((sh as u64) << 56) | off, nb / ne_u64))
            };
            let (o0, l0) = loc(&w13.name)?;
            let (o1, l1) = if let Some(u) = up_opt { loc(&u.name)? } else { (0, 0) };
            let (o2, l2) = loc(&dn.name)?;
            ([o0, o1, o2], [l0, l1, l2])
        } else if pin_all_params {
            (
                [0; 3],
                [
                    w13.params_len,
                    up_opt.map(|u| u.params_len).unwrap_or(0),
                    dn.params_len,
                ],
            )
        } else {
            ([0; 3], [0; 3])
        };

        plans.push(LayerPlan {
            group: ExpertBundleGroup {
                layer_idx: il,
                n_experts: n_exp,
                hidden,
                inter,
                kind,
                w13_canon: w13.canonical,
                up_canon,
                dn_canon: dn.canonical,
                params_pinned: pin_all_params,
                direct_gguf: opts.direct_gguf,
                file_off: 0,
                bundle_stride,
                sub_offs,
                sub_lens,
                pinned_params_offs,
                pinned_params_lens,
                disk_order,
            },
            w13_name: w13.name.clone(),
            up_name: up_opt.map(|u| u.name.clone()),
            dn_name: dn.name.clone(),
        });
    }

    let mut hdr = SidecarHeader {
        magic: MAGIC,
        version: VERSION_V2,
        align: eff_align,
        data_start: 0,
        src_size: 0,
        src_mtime_ns: 0,
        src_inode: 0,
        src_sha256: [0; 32],
        hparams_fp: [0; 32],
        tensors: entries.clone(),
        bundles: plans.iter().map(|p| p.group.clone()).collect(),
    };
    let data_start = checked_align(hdr.to_bytes().len() as u64)?;

    // Layout trunk codes, then trunk params, then optional pinned expert params, then 16 KiB-aligned expert bundles!
    let mut codes_at = data_start;
    let mut i = 0;
    while i < entries.len() {
        let mut j = i;
        while j < entries.len() && (j == i || !entries[j].starts_group) {
            j += 1;
        }
        entries[i].starts_group = true;
        codes_at = checked_align(codes_at)?;
        for e in entries[i..j].iter_mut() {
            e.codes_off = codes_at;
            codes_at = codes_at.checked_add(e.codes_len).ok_or_else(|| anyhow!("codes overflow"))?;
        }
        i = j;
    }

    let mut params_at = checked_align(codes_at)?;
    let mut i = 0;
    while i < entries.len() {
        let mut j = i;
        while j < entries.len() && (j == i || !entries[j].starts_group) {
            j += 1;
        }
        params_at = checked_align(params_at)?;
        for e in entries[i..j].iter_mut() {
            e.params_off = params_at;
            params_at = params_at.checked_add(e.params_len).ok_or_else(|| anyhow!("params overflow"))?;
        }
        i = j;
    }

    let mut cursor = checked_align(codes_at.max(params_at))?;
    if pin_all_params {
        for p in &mut plans {
            for k in 0..3 {
                let plen = p.group.pinned_params_lens[k];
                if plen > 0 {
                    cursor = checked_align(cursor)?;
                    p.group.pinned_params_offs[k] = cursor;
                    cursor = cursor.checked_add(plen).ok_or_else(|| anyhow!("pinned params overflow"))?;
                }
            }
        }
    }

    if !opts.direct_gguf {
        for p in &mut plans {
            cursor = checked_align(cursor)?;
            p.group.file_off = cursor;
            cursor = cursor.checked_add((p.group.n_experts as u64) * p.group.bundle_stride)
                .ok_or_else(|| anyhow!("bundles overflow"))?;
        }
    }
    let total = checked_align(cursor)?;

    let meta = g.shard_files()[0].metadata()?;
    hdr.data_start = data_start;
    hdr.src_size = meta.size();
    hdr.src_mtime_ns = (meta.mtime() as u128) * 1_000_000_000
        + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
    hdr.src_inode = meta.ino();
    hdr.hparams_fp = g.meta.hparams_fingerprint();
    hdr.tensors = entries;
    hdr.bundles = plans.iter().map(|p| p.group.clone()).collect();

    let mut peak = hdr.tensors.iter().map(|e| {
        // Q6KP holds the original codes, packed words and serialized bytes concurrently.
        e.codes_len * if e.name.ends_with(".q6kp") { 3 } else { 1 } + e.params_len
    }).max().unwrap_or(0);
    if !opts.direct_gguf {
        peak = peak.max(8 << 20); // fingerprint buffer
        for b in &hdr.bundles {
            let split = b.sub_lens.iter().map(|&v| v as u64).sum::<u64>();
            peak = peak.max((split + b.bundle_stride) * b.n_experts as u64 + b.pinned_params_lens.iter().sum::<u64>());
        }
    }
    Ok(MoeLayout { header: hdr, file_bytes: total, peak_scratch_bytes: peak, plans })
}

pub fn build_moe_streaming(g: &Gguf, out: &Path, align: u64, opts: MoeBundleOpts) -> Result<SidecarHeader> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let MoeLayout { header: mut hdr, file_bytes: total, plans, .. } = plan_moe_streaming(g, align, &opts)?;
    let tmp = out.with_extension(format!("qsc.{}.{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let f = File::create_new(&tmp)?;
    struct Pending<'a>(&'a Path);
    impl Drop for Pending<'_> {
        fn drop(&mut self) { let _ = std::fs::remove_file(self.0); }
    }
    let pending = Pending(&tmp);
    #[cfg(target_os = "linux")]
    if !opts.direct_gguf { disable_bundle_compression(&f); }
    {
        f.set_len(total)?;
        f.write_all_at(&hdr.to_bytes(), 0)?;

        for e in &hdr.tensors {
            let gguf_name = e.name.strip_suffix(".q6kp").unwrap_or(&e.name);
            let src = g.tensor_bytes(gguf_name)?;
            let (mut cbuf, pbuf) =
                split_tensor_streams(src, e.canonical, e.codes_len as usize, e.params_len as usize)
                    .map_err(|err| anyhow!("{}: {err}", e.name))?;
            if e.name.ends_with(".q6kp") {
                cbuf = repack_q6k_codes_to_q6kp(&cbuf, e.dims[1] as usize, e.dims[0] as usize);
            }
            f.write_all_at(&cbuf, e.codes_off)?;
            if !pbuf.is_empty() {
                f.write_all_at(&pbuf, e.params_off)?;
            }
        }

        if !opts.direct_gguf {
            for p in &plans {
            let grp = &p.group;
            let ne = grp.n_experts as usize;
            let w13_raw = g.tensor_bytes(&p.w13_name)?;
            let w13_blocks = (w13_raw.len() as u64) / grp.w13_canon.block_bytes();
            let w13_c_tot = (w13_blocks * stream_bytes(grp.w13_canon, STREAM_CODES)) as usize;
            let w13_p_tot = (w13_blocks * stream_bytes(grp.w13_canon, STREAM_PARAMS)) as usize;
            let (w13_c, w13_p) = split_tensor_streams(w13_raw, grp.w13_canon, w13_c_tot, w13_p_tot)?;

            let (up_c, up_p) = if let Some(ref uname) = p.up_name {
                let up_raw = g.tensor_bytes(uname)?;
                let ub = (up_raw.len() as u64) / grp.up_canon.block_bytes();
                let uc_t = (ub * stream_bytes(grp.up_canon, STREAM_CODES)) as usize;
                let up_t = (ub * stream_bytes(grp.up_canon, STREAM_PARAMS)) as usize;
                split_tensor_streams(up_raw, grp.up_canon, uc_t, up_t)?
            } else {
                (Vec::new(), Vec::new())
            };

            let dn_raw = g.tensor_bytes(&p.dn_name)?;
            let db = (dn_raw.len() as u64) / grp.dn_canon.block_bytes();
            let dc_t = (db * stream_bytes(grp.dn_canon, STREAM_CODES)) as usize;
            let dp_t = (db * stream_bytes(grp.dn_canon, STREAM_PARAMS)) as usize;
            let (dn_c, dn_p) = split_tensor_streams(dn_raw, grp.dn_canon, dc_t, dp_t)?;

            if grp.params_pinned {
                if !w13_p.is_empty() {
                    f.write_all_at(&w13_p, grp.pinned_params_offs[0])?;
                }
                if !up_p.is_empty() {
                    f.write_all_at(&up_p, grp.pinned_params_offs[1])?;
                }
                if !dn_p.is_empty() {
                    f.write_all_at(&dn_p, grp.pinned_params_offs[2])?;
                }
            }

            let stride = grp.bundle_stride as usize;
            let mut layer_slab = vec![0u8; ne * stride];
            let w13_c_per = w13_c.len() / ne;
            let up_c_per = up_c.len() / ne;
            let dn_c_per = dn_c.len() / ne;
            let w13_p_per = w13_p.len() / ne;
            let up_p_per = up_p.len() / ne;
            let dn_p_per = dn_p.len() / ne;

            for eid in 0..ne {
                let disk_slot = grp.disk_order[eid] as usize;
                let dst = &mut layer_slab[disk_slot * stride..(disk_slot + 1) * stride];
                let copy_sub = |dst: &mut [u8], idx: usize, src: &[u8]| {
                    let len = grp.sub_lens[idx] as usize;
                    if len > 0 {
                        let off = grp.sub_offs[idx] as usize;
                        dst[off..off + len].copy_from_slice(src);
                    }
                };
                copy_sub(dst, 0, &w13_c[eid * w13_c_per..(eid + 1) * w13_c_per]);
                if up_c_per > 0 {
                    copy_sub(dst, 1, &up_c[eid * up_c_per..(eid + 1) * up_c_per]);
                }
                copy_sub(dst, 2, &dn_c[eid * dn_c_per..(eid + 1) * dn_c_per]);
                if !grp.params_pinned {
                    if w13_p_per > 0 {
                        copy_sub(dst, 3, &w13_p[eid * w13_p_per..(eid + 1) * w13_p_per]);
                    }
                    if up_p_per > 0 {
                        copy_sub(dst, 4, &up_p[eid * up_p_per..(eid + 1) * up_p_per]);
                    }
                    if dn_p_per > 0 {
                        copy_sub(dst, 5, &dn_p[eid * dn_p_per..(eid + 1) * dn_p_per]);
                    }
                }
            }
            f.write_all_at(&layer_slab, grp.file_off)?;
        }
        }
    }
    if !opts.direct_gguf {
        hdr.src_sha256 = sha256_file(&g.shard_files()[0])?;
        f.write_all_at(&hdr.to_bytes(), 0)?;
    }
    f.sync_all()?;
    #[cfg(target_os = "linux")]
    if !opts.direct_gguf {
        use std::os::fd::AsRawFd;
        if let Some(first_bundle) = hdr.bundles.first() {
            unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    first_bundle.file_off as libc::off_t,
                    0,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        for shard in g.shard_files() {
            unsafe {
                libc::posix_fadvise(shard.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }
    std::fs::rename(&tmp, out)?;
    std::mem::forget(pending);
    Ok(hdr)
}
