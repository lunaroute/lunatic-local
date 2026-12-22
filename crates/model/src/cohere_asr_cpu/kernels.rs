//! Packed weight formats and CPU GEMM/GEMV kernels.

use crate::cohere_asr::WeightFmt;
use crate::cohere_asr_cpu::pool::Pool;
use half::{bf16, f16};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EncoderDot {
    #[default]
    Float,
    Avx2,
    Vnni,
    Vnni512,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Vnni {
    encoder: EncoderDot,
    decoder: bool,
    decoder512: bool,
}

impl Vnni {
    fn unsigned() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::is_x86_feature_detected!("avxvnni");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    fn signed() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::is_x86_feature_detected!("avxvnniint8");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    fn avx512_vnni() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    pub(crate) fn resolve(
        mode: Option<&str>,
        path: SimdPath,
        act_q8: bool,
        full: bool,
        enc: WeightFmt,
        dec: WeightFmt,
    ) -> anyhow::Result<Self> {
        let mode = mode.unwrap_or("auto").trim();
        anyhow::ensure!(
            matches!(mode, "auto" | "0" | "1" | "decoder" | "avx2"),
            "invalid LUNATIC_ASR_VNNI (expected auto, 0, 1, decoder or avx2)"
        );
        if mode == "0" || !act_q8 || path == SimdPath::Scalar {
            return Ok(Self::default());
        }
        if path == SimdPath::Avx512 {
            // `avx2` is an AVX2-only option.
            if mode == "avx2" {
                return Ok(Self::default());
            }
            let has512 = Self::avx512_vnni();
            let encoder = if matches!(enc, WeightFmt::Q4_1 | WeightFmt::Q8_0)
                && has512
                && (mode == "1" || (mode == "auto" && full && dec == WeightFmt::Q4_1))
            {
                EncoderDot::Vnni512
            } else {
                EncoderDot::Float
            };
            let decoder512 = has512
                && matches!(
                    dec,
                    WeightFmt::Q4_0 | WeightFmt::Q4_1 | WeightFmt::Q5_0 | WeightFmt::Q8_0
                );
            return Ok(Self {
                encoder,
                decoder: false,
                decoder512,
            });
        }
        // Only Full Q4_1 reproduced the complete multilingual baseline with int8 GEMM.
        if mode == "avx2" {
            anyhow::ensure!(
                enc == WeightFmt::Q4_1,
                "LUNATIC_ASR_VNNI=avx2 requires a Q4_1 encoder"
            );
            return Ok(Self {
                encoder: EncoderDot::Avx2,
                decoder: false,
                decoder512: false,
            });
        }
        let encoder = if enc == WeightFmt::Q4_1
            && Self::unsigned()
            && (mode == "1" || (mode == "auto" && full && dec == WeightFmt::Q4_1))
        {
            EncoderDot::Vnni
        } else {
            EncoderDot::Float
        };
        let decoder = match dec {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => Self::unsigned(),
            WeightFmt::Q8_0 => Self::signed(),
            // Q5 regressed on P-cores alone.
            WeightFmt::Q5_0 => mode == "1" && Self::unsigned(),
            _ => false,
        };
        Ok(Self {
            encoder,
            decoder,
            decoder512: false,
        })
    }

    pub(crate) fn has_vnni512_gemm(self) -> bool {
        self.encoder == EncoderDot::Vnni512 || (self.decoder512 && Self::avx512_vnni())
    }

    pub(crate) fn label(self, dec: WeightFmt) -> &'static str {
        if self.decoder512 {
            return match self.encoder {
                EncoderDot::Vnni512 => ", AVX-512 VNNI GEMM + GEMV",
                _ => ", AVX-512 VNNI GEMV",
            };
        }
        match (self.encoder, self.decoder, dec) {
            (EncoderDot::Avx2, _, _) => ", AVX2 int8 GEMM",
            (EncoderDot::Vnni, true, WeightFmt::Q8_0) => ", AVX-VNNI GEMM + AVX-VNNI-INT8 GEMV",
            (EncoderDot::Vnni, true, _) => ", AVX-VNNI GEMM + GEMV",
            (EncoderDot::Vnni, false, _) => ", AVX-VNNI GEMM",
            (EncoderDot::Vnni512, true, WeightFmt::Q8_0) => {
                ", AVX-512 VNNI GEMM + AVX-VNNI-INT8 GEMV"
            }
            (EncoderDot::Vnni512, true, _) => ", AVX-512 VNNI GEMM + GEMV",
            (EncoderDot::Vnni512, false, _) => ", AVX-512 VNNI GEMM",
            (EncoderDot::Float, true, WeightFmt::Q8_0) => ", AVX-VNNI-INT8 GEMV",
            (EncoderDot::Float, true, _) => ", AVX-VNNI GEMV",
            _ => "",
        }
    }
}

pub fn vnni_capabilities() -> (bool, bool) {
    (Vnni::unsigned(), Vnni::signed())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdPath {
    Scalar,
    Avx2,
    Avx512,
}

impl SimdPath {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

impl SimdPath {
    pub fn detect_best() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx512;
            }
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx2;
            }
        }
        Self::Scalar
    }

    pub fn resolve(requested: Option<&str>) -> anyhow::Result<Self> {
        let Some(requested) = requested else {
            return Ok(Self::detect_best());
        };
        let low = requested.trim().to_ascii_lowercase();
        if low.is_empty() || low == "auto" {
            return Ok(Self::detect_best());
        }
        let path = match low.as_str() {
            "scalar" => Self::Scalar,
            "avx2" => Self::Avx2,
            "avx512" => Self::Avx512,
            other => anyhow::bail!(
                "unknown LUNATIC_ASR_SIMD value '{other}' (expected auto, scalar, avx2, avx512)"
            ),
        };
        #[cfg(target_arch = "x86_64")]
        {
            let available = match path {
                Self::Scalar => true,
                Self::Avx2 => {
                    std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                        && std::is_x86_feature_detected!("f16c")
                }
                Self::Avx512 => {
                    std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512dq")
                        && std::is_x86_feature_detected!("avx512vl")
                        && std::is_x86_feature_detected!("f16c")
                }
            };
            anyhow::ensure!(
                available,
                "LUNATIC_ASR_SIMD={} requested but this CPU lacks the required SIMD features",
                path.as_str()
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            anyhow::ensure!(
                path == Self::Scalar,
                "LUNATIC_ASR_SIMD={} requested but only scalar is available on {}",
                path.as_str(),
                std::env::consts::ARCH
            );
        }
        Ok(path)
    }
}

#[cfg(target_os = "linux")]
fn l3_budget(list: &str, has_l3: impl Fn(usize) -> Option<bool>) -> Option<usize> {
    let mut cached = 0;
    let mut uncached = 0;
    for part in list.split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        for cpu in first.parse::<usize>().ok()?..=last.parse().ok()? {
            if has_l3(cpu)? {
                cached += 1;
            } else {
                uncached += 1;
            }
        }
    }
    (cached > 0 && uncached > 0).then_some(cached)
}

// On Linux hybrid CPUs, workers outside L3 can stall every decoder barrier.
// Limit the count, not affinity. Leave other topologies and explicit overrides alone.
#[cfg(target_os = "linux")]
fn hybrid_budget() -> Option<usize> {
    use std::{fs, path::Path};
    if !Path::new("/sys/devices/cpu_atom/cpus").exists() {
        return None;
    }
    let status = fs::read_to_string("/proc/thread-self/status").ok()?;
    let allowed = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    l3_budget(allowed.trim(), |cpu| {
        let cache = format!("/sys/devices/system/cpu/cpu{cpu}/cache");
        let mut seen = false;
        for entry in fs::read_dir(cache).ok()? {
            let entry = entry.ok()?;
            if entry.file_name().as_encoded_bytes().starts_with(b"index") {
                seen = true;
                if fs::read_to_string(entry.path().join("level")).ok()?.trim() == "3" {
                    return Some(true);
                }
            }
        }
        seen.then_some(false)
    })
}

pub fn default_thread_count() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    #[cfg(target_os = "linux")]
    {
        let logical = logical.min(hybrid_budget().unwrap_or(logical));
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::HashSet::new();
            let mut phys = 0u64;
            let mut have_phys = false;
            for line in text.lines() {
                if line.starts_with("physical id") {
                    if let Some((_, v)) = line.split_once(':') {
                        phys = v.trim().parse().unwrap_or(0);
                        have_phys = true;
                    }
                } else if line.starts_with("core id") {
                    if let Some((_, v)) = line.split_once(':') {
                        let core = v.trim().parse().unwrap_or(0);
                        cores.insert((phys, core));
                    }
                }
            }
            if have_phys && !cores.is_empty() {
                return (cores.len() as usize).max(1).min(logical);
            }
        }
    }
    logical
}

pub(crate) fn resolve_threads(requested: Option<&str>) -> anyhow::Result<usize> {
    let default_threads = default_thread_count;
    let Some(requested) = requested else {
        return Ok(default_threads());
    };
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return Ok(default_threads());
    }
    let n: usize = trimmed
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid LUNATIC_ASR_THREADS value '{requested}'"))?;
    anyhow::ensure!(n > 0, "LUNATIC_ASR_THREADS must be >= 1");
    Ok(n)
}

#[derive(Clone, Debug)]
pub(crate) struct PackedMat {
    pub codes: Vec<u8>,
    pub params: Vec<u8>,
    pub rows: usize,
    pub k: usize,
    pub fmt: WeightFmt,
}

pub(crate) fn packed_sizes(fmt: WeightFmt, rows: usize, k: usize) -> (usize, usize) {
    assert!(k % 32 == 0, "k must be a multiple of 32, got {k}");
    match fmt {
        WeightFmt::Q4_0 => (rows * (k / 2), rows * (k / 16)),
        WeightFmt::Q4_1 => (rows * (k / 2), rows * (k / 8)),
        WeightFmt::Q5_0 => (rows * (k / 2), rows * (k * 3 / 16)),
        WeightFmt::Q8_0 => (rows * k, rows * (k / 16)),
        WeightFmt::F16 | WeightFmt::Bf16 => (rows * k * 2, 0),
    }
}

fn read_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

pub(crate) fn dequant_block_scalar(
    fmt: WeightFmt,
    codes: &[u8],
    params: &[u8],
    block: usize,
    out: &mut [f32; 32],
) {
    match fmt {
        WeightFmt::Q4_0 => {
            let c = &codes[block * 16..block * 16 + 16];
            let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
            for j in 0..16 {
                let lo = (c[j] & 0x0F) as f32;
                let hi = (c[j] >> 4) as f32;
                out[j] = (lo - 8.0) * d;
                out[j + 16] = (hi - 8.0) * d;
            }
        }
        WeightFmt::Q4_1 => {
            let c = &codes[block * 16..block * 16 + 16];
            let d = f16::from_bits(read_u16(params, block * 4)).to_f32();
            let m = f16::from_bits(read_u16(params, block * 4 + 2)).to_f32();
            for j in 0..16 {
                let lo = (c[j] & 0x0F) as f32;
                let hi = (c[j] >> 4) as f32;
                out[j] = lo * d + m;
                out[j + 16] = hi * d + m;
            }
        }
        WeightFmt::Q5_0 => {
            let c = &codes[block * 16..block * 16 + 16];
            let d = f16::from_bits(read_u16(params, block * 6)).to_f32();
            let qh = read_u16(params, block * 6 + 2) as u32
                | ((read_u16(params, block * 6 + 4) as u32) << 16);
            for j in 0..16 {
                let lo = (c[j] & 0x0F) as u32;
                let hi = (c[j] >> 4) as u32;
                let lo = (lo | (((qh >> j) & 1) << 4)) as f32 - 16.0;
                let hi = (hi | (((qh >> (j + 16)) & 1) << 4)) as f32 - 16.0;
                out[j] = lo * d;
                out[j + 16] = hi * d;
            }
        }
        WeightFmt::Q8_0 => {
            let c = &codes[block * 32..block * 32 + 32];
            let d = f16::from_bits(read_u16(params, block * 2)).to_f32();
            for j in 0..32 {
                out[j] = c[j] as i8 as f32 * d;
            }
        }
        WeightFmt::F16 => {
            let c = &codes[block * 64..block * 64 + 64];
            for j in 0..32 {
                out[j] = f16::from_bits(read_u16(c, j * 2)).to_f32();
            }
        }
        WeightFmt::Bf16 => {
            let c = &codes[block * 64..block * 64 + 64];
            for j in 0..32 {
                out[j] = bf16::from_bits(read_u16(c, j * 2)).to_f32();
            }
        }
    }
}

pub(crate) fn gemm_scalar(mat: &PackedMat, x: &[f32], m: usize, y: &mut [f32]) {
    let (rows, k) = (mat.rows, mat.k);
    assert_eq!(x.len(), m * k);
    assert_eq!(y.len(), m * rows);
    let nb = k / 32;
    let mut block = [0.0f32; 32];
    for t in 0..m {
        let xt = &x[t * k..(t + 1) * k];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for b in 0..nb {
                dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, r * nb + b, &mut block);
                for j in 0..32 {
                    acc += block[j] * xt[b * 32 + j];
                }
            }
            y[t * rows + r] = acc;
        }
    }
}

pub(crate) fn gemv_scalar(mat: &PackedMat, x: &[f32], y: &mut [f32]) {
    let (rows, k) = (mat.rows, mat.k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), rows);
    let nb = k / 32;
    let mut block = [0.0f32; 32];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for b in 0..nb {
            dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, r * nb + b, &mut block);
            for j in 0..32 {
                acc += block[j] * x[b * 32 + j];
            }
        }
        y[r] = acc;
    }
}

#[allow(dead_code)]
pub(crate) fn dequant_block(
    fmt: WeightFmt,
    codes: &[u8],
    params: &[u8],
    block: usize,
    out: &mut [f32; 32],
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    match path {
        SimdPath::Scalar => dequant_block_scalar(fmt, codes, params, block, out),
        SimdPath::Avx2 => unsafe { x86::dequant_block_avx2(fmt, codes, params, block, out) },
        SimdPath::Avx512 => unsafe { x86::dequant_block_avx512(fmt, codes, params, block, out) },
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = path;
        dequant_block_scalar(fmt, codes, params, block, out);
    }
}

/// Run `Q8_0` GEMMs sharing the same input `x` (`[m, k]`) with a single upfront int8
/// `Frames512` activation pack across all matrices (e.g. 32 decoder cross-KV projections
/// sharing `enc_out`). Falls back to `gemm()` on non-AVX-512-VNNI hosts or non-`Q8_0` matrices.
pub(crate) fn gemm_shared_x(
    mats: &[&PackedMat],
    x: &[f32],
    m: usize,
    path: SimdPath,
    vnni_on: bool,
    pool: &Pool,
    mut on_out: impl FnMut(usize, &PackedMat, &mut dyn FnMut(&mut [f32])),
) {
    #[cfg(target_arch = "x86_64")]
    if m > 1
        && vnni_on
        && matches!(path, SimdPath::Avx512)
        && Vnni::avx512_vnni()
        && !mats.is_empty()
        && mats.iter().all(|w| w.fmt == WeightFmt::Q8_0 && w.k == mats[0].k)
    {
        let k = mats[0].k;
        let frames = unsafe { x86::pack_frames_avx512(x, m, k, pool) };
        for (idx, &mat) in mats.iter().enumerate() {
            on_out(idx, mat, &mut |y: &mut [f32]| unsafe {
                x86::gemm_q8_prepacked_avx512(mat, &frames, m, y, pool);
            });
        }
        return;
    }
    let _ = vnni_on;
    for (idx, &mat) in mats.iter().enumerate() {
        on_out(idx, mat, &mut |y: &mut [f32]| {
            gemm(mat, x, m, y, path, pool);
        });
    }
}

pub(crate) fn gemm(
    mat: &PackedMat,
    x: &[f32],
    m: usize,
    y: &mut [f32],
    path: SimdPath,
    pool: &Pool,
) {
    if m == 0 {
        return;
    }
    if m == 1 {
        gemv(mat, &x[..mat.k], y, path, pool);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match path {
        SimdPath::Scalar => gemm_scalar(mat, x, m, y),
        SimdPath::Avx2 if mat.fmt == WeightFmt::Q4_1 && pool.vnni.encoder != EncoderDot::Float => unsafe {
            x86::gemm_int(mat, x, m, y, pool, pool.vnni.encoder == EncoderDot::Vnni)
        },
        SimdPath::Avx2 => unsafe { x86::gemm_avx2(mat, x, m, y, pool) },
        SimdPath::Avx512
            if mat.fmt == WeightFmt::Q4_1 && pool.vnni.encoder == EncoderDot::Vnni512 =>
        {
            unsafe { x86::gemm_int_avx512(mat, x, m, y, pool) }
        }
        SimdPath::Avx512
            if mat.fmt == WeightFmt::Q8_0 && pool.vnni.encoder == EncoderDot::Vnni512 =>
        {
            unsafe {
                let frames = x86::pack_frames_avx512(x, m, mat.k, pool);
                x86::gemm_q8_prepacked_avx512(mat, &frames, m, y, pool);
            }
        }
        SimdPath::Avx512 => unsafe { x86::gemm_avx512(mat, x, m, y, pool) },
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (path, pool);
        gemm_scalar(mat, x, m, y);
    }
}

// Fast int8-activation decoder GEMV is on by default on AVX2/AVX-512; opt out
// with LUNATIC_ASR_ACT_Q8=0 (or `auto` to follow the SIMD path).
pub(crate) fn resolve_act_q8(requested: Option<&str>, path: SimdPath) -> anyhow::Result<bool> {
    let default = !matches!(path, SimdPath::Scalar);
    let Some(requested) = requested else {
        return Ok(default);
    };
    let low = requested.trim().to_ascii_lowercase();
    if low.is_empty() || low == "auto" {
        return Ok(default);
    }
    let on = match low.as_str() {
        "1" | "true" | "on" | "yes" => true,
        "0" | "false" | "off" | "no" => false,
        other => anyhow::bail!(
            "unknown LUNATIC_ASR_ACT_Q8 value '{other}' (expected auto, 0, 1)"
        ),
    };
    if on {
        anyhow::ensure!(
            !matches!(path, SimdPath::Scalar),
            "LUNATIC_ASR_ACT_Q8=1 requested but the int8-activation GEMV path needs AVX2 (scalar path selected)"
        );
    }
    Ok(on)
}

pub(crate) fn gemv(
    mat: &PackedMat,
    x: &[f32],
    y: &mut [f32],
    path: SimdPath,
    pool: &Pool,
) {
    #[cfg(target_arch = "x86_64")]
    match path {
        SimdPath::Scalar => gemv_scalar(mat, x, y),
        SimdPath::Avx2 => unsafe { x86::gemv_avx2(mat, x, y, pool) },
        SimdPath::Avx512 => unsafe { x86::gemv_avx512(mat, x, y, pool) },
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (path, pool);
        gemv_scalar(mat, x, y);
    }
}

// Exact batched decoder GEMV over `m` tokens `[m][k] -> [m][rows]`: reads each
// weight block once across all `m` tokens and produces bit-identical results to
// calling `gemv_act_q8` (or `gemv`) `m` times sequentially.
pub(crate) fn gemv_batch(
    mat: &PackedMat,
    x: &[f32],
    m: usize,
    y: &mut [f32],
    act_q8: bool,
    path: SimdPath,
    pool: &Pool,
) {
    assert_eq!(x.len(), m * mat.k);
    assert_eq!(y.len(), m * mat.rows);
    if m == 0 {
        return;
    }
    if m == 1 {
        if act_q8 {
            gemv_act_q8(mat, x, y, path, pool);
        } else {
            gemv(mat, x, y, path, pool);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if act_q8
            && !matches!(path, SimdPath::Scalar)
            && matches!(
                mat.fmt,
                WeightFmt::Q4_0 | WeightFmt::Q4_1 | WeightFmt::Q5_0 | WeightFmt::Q8_0
            )
        {
            if pool.vnni.decoder512 {
                unsafe { x86::gemv_batch_q8_fn(mat, x, m, y, pool, x86::block_vnni512) };
            } else if pool.vnni.decoder && x86::has_dot(mat.fmt) {
                unsafe { x86::gemv_batch_q8::<true>(mat, x, m, y, pool) };
            } else {
                unsafe { x86::gemv_batch_q8::<false>(mat, x, m, y, pool) };
            }
            return;
        }
        match path {
            SimdPath::Avx512 => {
                unsafe { x86::gemv_batch_avx512(mat, x, m, y, pool) };
                return;
            }
            SimdPath::Avx2 => {
                unsafe { x86::gemv_batch_avx2(mat, x, m, y, pool) };
                return;
            }
            SimdPath::Scalar => {}
        }
    }
    for mi in 0..m {
        let xr = &x[mi * mat.k..(mi + 1) * mat.k];
        let yr = &mut y[mi * mat.rows..(mi + 1) * mat.rows];
        if act_q8 {
            gemv_act_q8(mat, xr, yr, path, pool);
        } else {
            gemv(mat, xr, yr, path, pool);
        }
    }
}

// Decoder GEMV entry: integer-dot path for 4/5/8-bit weights on AVX2+, else GEMV.
pub(crate) fn gemv_act_q8(
    mat: &PackedMat,
    x: &[f32],
    y: &mut [f32],
    path: SimdPath,
    pool: &Pool,
) {
    #[cfg(target_arch = "x86_64")]
    if !matches!(path, SimdPath::Scalar)
        && matches!(
            mat.fmt,
            WeightFmt::Q4_0 | WeightFmt::Q4_1 | WeightFmt::Q5_0 | WeightFmt::Q8_0
        )
    {
        if pool.vnni.decoder512 {
            unsafe { x86::gemv_vnni512(mat, x, y, pool) };
        } else if pool.vnni.decoder && x86::has_dot(mat.fmt) {
            unsafe { x86::gemv_vnni(mat, x, y, pool) };
        } else {
            unsafe { x86::gemv_act_q8_avx2(mat, x, y, pool) };
        }
        return;
    }
    gemv(mat, x, y, path, pool);
}

// Attention for one head over query rows [qs, qe): q/k/v/v out use raw pointers
// (head-local contiguous rows of `dh` floats; out rows are `out_stride` apart).
pub(crate) fn attention_range(
    q_head: *const f32,
    k_head: *const f32,
    v_head: *const f32,
    out_base: *mut f32,
    out_stride: usize,
    t: usize,
    dh: usize,
    qs: usize,
    qe: usize,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if dh % 16 == 0 && dh >= 16 && matches!(path, SimdPath::Avx512) {
            unsafe {
                x86::attention_range_avx512(
                    q_head, k_head, v_head, out_base, out_stride, t, dh, qs, qe,
                )
            };
            return;
        }
        if dh % 8 == 0 && matches!(path, SimdPath::Avx2 | SimdPath::Avx512) {
            unsafe {
                x86::attention_range_avx2(
                    q_head, k_head, v_head, out_base, out_stride, t, dh, qs, qe,
                )
            };
            return;
        }
    }
    let _ = path;
    attention_range_scalar(
        q_head, k_head, v_head, out_base, out_stride, t, dh, qs, qe,
    );
}

fn attention_range_scalar(
    q_head: *const f32,
    k_head: *const f32,
    v_head: *const f32,
    out_base: *mut f32,
    out_stride: usize,
    t: usize,
    dh: usize,
    qs: usize,
    qe: usize,
) {
    let mut scores = vec![0.0f32; t];
    let mut acc = vec![0.0f32; dh];
    for tq in qs..qe {
        let qrow = unsafe { std::slice::from_raw_parts(q_head.add(tq * dh), dh) };
        let mut m = f32::NEG_INFINITY;
        for tk in 0..t {
            let krow = unsafe { std::slice::from_raw_parts(k_head.add(tk * dh), dh) };
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut j = 0usize;
            while j + 4 <= dh {
                s0 += qrow[j] * krow[j];
                s1 += qrow[j + 1] * krow[j + 1];
                s2 += qrow[j + 2] * krow[j + 2];
                s3 += qrow[j + 3] * krow[j + 3];
                j += 4;
            }
            let mut dot = (s0 + s1) + (s2 + s3);
            while j < dh {
                dot += qrow[j] * krow[j];
                j += 1;
            }
            scores[tk] = dot;
            if dot > m {
                m = dot;
            }
        }
        for x in acc.iter_mut() {
            *x = 0.0;
        }
        let mut z = 0.0f32;
        for tk in 0..t {
            let w = (scores[tk] - m).exp();
            z += w;
            let vrow = unsafe { std::slice::from_raw_parts(v_head.add(tk * dh), dh) };
            let mut j = 0usize;
            while j + 4 <= dh {
                acc[j] += w * vrow[j];
                acc[j + 1] += w * vrow[j + 1];
                acc[j + 2] += w * vrow[j + 2];
                acc[j + 3] += w * vrow[j + 3];
                j += 4;
            }
            while j < dh {
                acc[j] += w * vrow[j];
                j += 1;
            }
        }
        let inv = 1.0 / z;
        let out_row = unsafe { std::slice::from_raw_parts_mut(out_base.add(tq * out_stride), dh) };
        for j in 0..dh {
            out_row[j] = acc[j] * inv;
        }
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn rms_norm_row(
    src: *const f32,
    dst: *mut f32,
    dim: usize,
    w: *const f32,
    eps: f32,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && dim % 8 == 0 {
            unsafe { x86::rms_norm_row_avx512(src, dst, dim, w, eps) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && dim % 8 == 0 {
            unsafe { x86::rms_norm_row_avx2(src, dst, dim, w, eps) };
            return;
        }
    }
    let _ = path;
    let mut ss = 0.0f32;
    for i in 0..dim {
        let v = unsafe { *src.add(i) };
        ss += v * v;
    }
    let scale = (ss / dim as f32 + eps).sqrt().recip();
    for i in 0..dim {
        let v = unsafe { *src.add(i) };
        unsafe { *dst.add(i) = v * scale * *w.add(i) };
    }
}

// h[i] += scale * (out[i] + bias[i]); dst = rms_norm(h, w, eps).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_scaled_bias_norm_row(
    h: *mut f32,
    out: *const f32,
    bias: *const f32,
    w: *const f32,
    dst: *mut f32,
    n: usize,
    scale: f32,
    eps: f32,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && n % 8 == 0 {
            unsafe { x86::add_scaled_bias_norm_row_avx512(h, out, bias, w, dst, n, scale, eps) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && n % 8 == 0 {
            unsafe { x86::add_scaled_bias_norm_row_avx2(h, out, bias, w, dst, n, scale, eps) };
            return;
        }
    }
    let _ = path;
    let mut ss = 0.0f32;
    for i in 0..n {
        let v = unsafe { *h.add(i) };
        let r = v + scale * (unsafe { *out.add(i) } + unsafe { *bias.add(i) });
        unsafe { *h.add(i) = r };
        ss += r * r;
    }
    let nscale = (ss / n as f32 + eps).sqrt().recip();
    for i in 0..n {
        let v = unsafe { *h.add(i) };
        unsafe { *dst.add(i) = v * nscale * *w.add(i) };
    }
}

pub(crate) fn swiglu_row(
    gu: *const f32,
    bias: *const f32,
    act: *mut f32,
    inter: usize,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && inter % 8 == 0 {
            unsafe { x86::swiglu_row_avx512(gu, bias, act, inter) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && inter % 8 == 0 {
            unsafe { x86::swiglu_row_avx2(gu, bias, act, inter) };
            return;
        }
    }
    let _ = path;
    for i in 0..inter {
        let g = unsafe { *gu.add(i) } + unsafe { *bias.add(i) };
        let u = unsafe { *gu.add(inter + i) } + unsafe { *bias.add(inter + i) };
        unsafe { *act.add(i) = silu_f32(g) * u };
    }
}

pub(crate) fn glu_row(
    gu: *const f32,
    bias: *const f32,
    out: *mut f32,
    d: usize,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && d % 8 == 0 {
            unsafe { x86::glu_row_avx512(gu, bias, out, d) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && d % 8 == 0 {
            unsafe { x86::glu_row_avx2(gu, bias, out, d) };
            return;
        }
    }
    let _ = path;
    for c in 0..d {
        let a = unsafe { *gu.add(c) } + unsafe { *bias.add(c) };
        let b = unsafe { *gu.add(d + c) } + unsafe { *bias.add(d + c) };
        unsafe { *out.add(c) = a * sigmoid_f32(b) };
    }
}

pub(crate) fn silu_bias_row(
    x: *mut f32,
    bias: *const f32,
    n: usize,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && n % 8 == 0 {
            unsafe { x86::silu_bias_row_avx512(x, bias, n) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && n % 8 == 0 {
            unsafe { x86::silu_bias_row_avx2(x, bias, n) };
            return;
        }
    }
    let _ = path;
    for i in 0..n {
        let v = unsafe { *x.add(i) } + unsafe { *bias.add(i) };
        unsafe { *x.add(i) = silu_f32(v) };
    }
}

// glu layout is [t][d] (row-major); w_t is [9][d].
pub(crate) fn depthwise_conv9_row(
    glu: *const f32,
    out: *mut f32,
    ti: usize,
    t: usize,
    d: usize,
    w_t: *const f32,
    bias: *const f32,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && d % 8 == 0 {
            unsafe { x86::depthwise_conv9_row_avx512(glu, out, ti, t, d, w_t, bias) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && d % 8 == 0 {
            unsafe { x86::depthwise_conv9_row_avx2(glu, out, ti, t, d, w_t, bias) };
            return;
        }
    }
    let _ = path;
    for c in 0..d {
        let mut s = unsafe { *bias.add(c) };
        for k in 0..9 {
            let it = ti as isize + k as isize - 4;
            if it >= 0 && it < t as isize {
                s += unsafe { *w_t.add(k * d + c) }
                    * unsafe { *glu.add(it as usize * d + c) };
            }
        }
        unsafe { *out.add(c) = silu_f32(s) };
    }
}

// patch: 3x3 mel window; w_t is [9][channels]; writes silu(acc) for channels.
pub(crate) fn conv0_pos(
    patch: &[f32; 9],
    w_t: *const f32,
    bias: *const f32,
    out: *mut f32,
    channels: usize,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && channels % 16 == 0 {
            unsafe { x86::conv0_pos_avx512(patch, w_t, bias, out, channels) };
            return;
        }
        if matches!(path, SimdPath::Avx2) && channels % 16 == 0 {
            unsafe { x86::conv0_pos_avx2(patch, w_t, bias, out, channels) };
            return;
        }
    }
    let _ = path;
    for c in 0..channels {
        let mut acc = unsafe { *bias.add(c) };
        for k in 0..9 {
            acc += unsafe { *w_t.add(k * channels + c) } * patch[k];
        }
        unsafe { *out.add(c) = silu_f32(acc) };
    }
}

// Depthwise 3x3 stride-2 conv over channel-last [t_in][f_in][channels].
#[allow(clippy::too_many_arguments)]
pub(crate) fn dw_conv_pos(
    inp: *const f32,
    out: *mut f32,
    to: usize,
    fo: usize,
    t_in: usize,
    f_in: usize,
    channels: usize,
    w_t: *const f32,
    bias: *const f32,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && channels % 16 == 0 {
            unsafe {
                x86::dw_conv_pos_avx512(inp, out, to, fo, t_in, f_in, channels, w_t, bias)
            };
            return;
        }
        if matches!(path, SimdPath::Avx2) && channels % 16 == 0 {
            unsafe { x86::dw_conv_pos_avx2(inp, out, to, fo, t_in, f_in, channels, w_t, bias) };
            return;
        }
    }
    let _ = path;
    for c in 0..channels {
        let mut acc = unsafe { *bias.add(c) };
        for kt in 0..3 {
            let it = to as isize * 2 + kt as isize - 1;
            if it < 0 || it >= t_in as isize {
                continue;
            }
            let it = it as usize;
            for kf in 0..3 {
                let jf = fo as isize * 2 + kf as isize - 1;
                if jf < 0 || jf >= f_in as isize {
                    continue;
                }
                let jf = jf as usize;
                acc += unsafe { *w_t.add((kt * 3 + kf) * channels + c) }
                    * unsafe { *inp.add((it * f_in + jf) * channels + c) };
            }
        }
        unsafe { *out.add(c) = acc };
    }
}

// Single-query attention over t contiguous [t][dh] keys/values.
// `weights` receives the normalized attention weights when `store_weights`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_head(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    t: usize,
    dh: usize,
    out: *mut f32,
    weights: *mut f32,
    store_weights: bool,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(path, SimdPath::Avx512) && dh % 16 == 0 && dh >= 16 {
            unsafe { x86::attn_head_avx512(q, k, v, t, dh, out, weights, store_weights) };
            return;
        }
        if matches!(path, SimdPath::Avx2 | SimdPath::Avx512) && dh % 8 == 0 && dh >= 8 {
            unsafe { x86::attn_head_avx2(q, k, v, t, dh, out, weights, store_weights) };
            return;
        }
    }
    let _ = path;
    let mut scores = vec![0.0f32; t];
    let qs = unsafe { std::slice::from_raw_parts(q, dh) };
    let mut max_s = f32::NEG_INFINITY;
    for p in 0..t {
        let kr = unsafe { std::slice::from_raw_parts(k.add(p * dh), dh) };
        let mut dot = 0.0f32;
        for j in 0..dh {
            dot += qs[j] * kr[j];
        }
        scores[p] = dot;
        if dot > max_s {
            max_s = dot;
        }
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max_s).exp();
        sum += *s;
    }
    let inv = 1.0 / sum;
    for j in 0..dh {
        unsafe { *out.add(j) = 0.0 };
    }
    for p in 0..t {
        let w = scores[p] * inv;
        if store_weights {
            unsafe { *weights.add(p) = w };
        }
        let vr = unsafe { std::slice::from_raw_parts(v.add(p * dh), dh) };
        let o = unsafe { std::slice::from_raw_parts_mut(out, dh) };
        for j in 0..dh {
            o[j] += w * vr[j];
        }
    }
}

// Fused Q/K RMSNorm + RoPE (+ query scale) + V copy for one (head, frame).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn qk_norm_rope_v(
    qsrc: *const f32,
    ksrc: *const f32,
    vsrc: *const f32,
    q_norm: *const f32,
    k_norm: *const f32,
    rope_row: *const f32,
    qdst: *mut f32,
    kdst: *mut f32,
    vdst: *mut f32,
    dh: usize,
    eps: f32,
    q_attn_scale: f32,
    path: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    if matches!(path, SimdPath::Avx512) && dh % 16 == 0 && dh >= 16 {
        unsafe {
            x86::qk_norm_rope_v_avx512(
                qsrc,
                ksrc,
                vsrc,
                q_norm,
                k_norm,
                rope_row,
                qdst,
                kdst,
                vdst,
                dh,
                eps,
                q_attn_scale,
            );
        }
        return;
    }
    let _ = path;
    let half = dh / 2;
    let mut qss = 0.0f32;
    let mut kss = 0.0f32;
    for j in 0..dh {
        let qv = unsafe { *qsrc.add(j) };
        let kv = unsafe { *ksrc.add(j) };
        unsafe { *vdst.add(j) = *vsrc.add(j) };
        qss += qv * qv;
        kss += kv * kv;
    }
    let qscale = (qss / dh as f32 + eps).sqrt().recip() * q_attn_scale;
    let kscale = (kss / dh as f32 + eps).sqrt().recip();
    for i in 0..half {
        let cos = unsafe { *rope_row.add(2 * i) };
        let sin = unsafe { *rope_row.add(2 * i + 1) };
        let qa = unsafe { *qsrc.add(i) * *q_norm.add(i) } * qscale;
        let qb = unsafe { *qsrc.add(half + i) * *q_norm.add(half + i) } * qscale;
        unsafe {
            *qdst.add(i) = qa * cos - qb * sin;
            *qdst.add(half + i) = qb * cos + qa * sin;
        }
        let ka = unsafe { *ksrc.add(i) * *k_norm.add(i) } * kscale;
        let kb = unsafe { *ksrc.add(half + i) * *k_norm.add(half + i) } * kscale;
        unsafe {
            *kdst.add(i) = ka * cos - kb * sin;
            *kdst.add(half + i) = kb * cos + ka * sin;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    struct SyncPtr<T>(*mut T);
    unsafe impl<T> Send for SyncPtr<T> {}
    unsafe impl<T> Sync for SyncPtr<T> {}
    impl<T> SyncPtr<T> {
        #[inline]
        unsafe fn write(self, idx: usize, value: T) {
            unsafe { *self.0.add(idx) = value };
        }
    }
    impl SyncPtr<f32> {
        unsafe fn at(self, idx: usize) -> *const f32 {
            unsafe { self.0.add(idx) as *const f32 }
        }
        unsafe fn offset(self, idx: usize) -> *mut f32 {
            unsafe { self.0.add(idx) }
        }
    }


    #[inline(always)]
    unsafe fn rd_u16_raw(p: *const u8, off: usize) -> u16 {
        unsafe { u16::from_le_bytes([*p.add(off), *p.add(off + 1)]) }
    }

    // F16C conversion: half::f16::to_f32 does a runtime feature check per call.
    #[target_feature(enable = "f16c")]
    #[inline]
    unsafe fn rd_f16(p: *const u8, off: usize) -> f32 {
        let bits = unsafe { rd_u16_raw(p, off) } as i32;
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
    }

    // Expand the 32 high bits of Q5_0 into 16-byte 0/16 masks for lo/hi nibbles.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn q5_hi_bits(qh: u32) -> (__m128i, __m128i) {
        let q32 = _mm_set1_epi32(qh as i32);
        let shuf_lo = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        let shuf_hi = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        let bitmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        let zero = _mm_setzero_si128();
        let sixteen = _mm_set1_epi8(16);
        let bl = _mm_and_si128(_mm_shuffle_epi8(q32, shuf_lo), bitmask);
        let bh = _mm_and_si128(_mm_shuffle_epi8(q32, shuf_hi), bitmask);
        let hlo = _mm_andnot_si128(_mm_cmpeq_epi8(bl, zero), sixteen);
        let hhi = _mm_andnot_si128(_mm_cmpeq_epi8(bh, zero), sixteen);
        (hlo, hhi)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[inline]
    unsafe fn nibbles16(
        bytes: __m128i,
        scale: __m256,
        offset: __m256,
        out: *mut f32,
    ) {
        let b0 = _mm256_cvtepu8_epi32(bytes);
        let b1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes));
        let f0 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(b0), scale), offset);
        let f1 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(b1), scale), offset);
        unsafe {
            _mm256_storeu_ps(out, f0);
            _mm256_storeu_ps(out.add(8), f1);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dequant_block_avx2(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        block: usize,
        out: &mut [f32; 32],
    ) {
        let dst = out.as_mut_ptr();
        match fmt {
            WeightFmt::Q4_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = unsafe { rd_f16(params.as_ptr(), block * 2) };
                let dv = _mm256_set1_ps(d);
                let off = _mm256_set1_ps(-8.0 * d);
                unsafe {
                    nibbles16(lo, dv, off, dst);
                    nibbles16(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q4_1 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = unsafe { rd_f16(params.as_ptr(), block * 4) };
                let m = unsafe { rd_f16(params.as_ptr(), block * 4 + 2) };
                let dv = _mm256_set1_ps(d);
                let mv = _mm256_set1_ps(m);
                unsafe {
                    nibbles16(lo, dv, mv, dst);
                    nibbles16(hi, dv, mv, dst.add(16));
                }
            }
            WeightFmt::Q5_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let d = unsafe { rd_f16(params.as_ptr(), block * 6) };
                let qh = unsafe { rd_u16_raw(params.as_ptr(), block * 6 + 2) } as u32
                    | ((unsafe { rd_u16_raw(params.as_ptr(), block * 6 + 4) } as u32) << 16);
                let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                let dv = _mm256_set1_ps(d);
                let off = _mm256_set1_ps(-16.0 * d);
                unsafe {
                    nibbles16(lo, dv, off, dst);
                    nibbles16(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q8_0 => {
                let d = unsafe { rd_f16(params.as_ptr(), block * 2) };
                let dv = _mm256_set1_ps(d);
                let src = unsafe { codes.as_ptr().add(block * 32) };
                for g in 0..4 {
                    let b = unsafe {
                        _mm_loadl_epi64(src.add(g * 8) as *const __m128i)
                    };
                    let v = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)),
                        dv,
                    );
                    unsafe { _mm256_storeu_ps(dst.add(g * 8), v) };
                }
            }
            WeightFmt::F16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..4 {
                    let bits = unsafe {
                        _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                    };
                    let v = _mm256_cvtph_ps(bits);
                    unsafe { _mm256_storeu_ps(dst.add(g * 8), v) };
                }
            }
            WeightFmt::Bf16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..4 {
                    let bits = unsafe {
                        _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                    };
                    let i32v = _mm256_cvtepu16_epi32(bits);
                    let v = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(i32v));
                    unsafe { _mm256_storeu_ps(dst.add(g * 8), v) };
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    #[inline]
    unsafe fn nibbles16_512(
        bytes: __m128i,
        scale: __m512,
        offset: __m512,
        out: *mut f32,
    ) {
        let i = _mm512_cvtepu8_epi32(bytes);
        let f = _mm512_add_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(i), scale), offset);
        unsafe { _mm512_storeu_ps(out, f) };
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    pub(super) unsafe fn dequant_block_avx512(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        block: usize,
        out: &mut [f32; 32],
    ) {
        let dst = out.as_mut_ptr();
        match fmt {
            WeightFmt::Q4_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = unsafe { rd_f16(params.as_ptr(), block * 2) };
                let dv = _mm512_set1_ps(d);
                let off = _mm512_set1_ps(-8.0 * d);
                unsafe {
                    nibbles16_512(lo, dv, off, dst);
                    nibbles16_512(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q4_1 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                let d = unsafe { rd_f16(params.as_ptr(), block * 4) };
                let m = unsafe { rd_f16(params.as_ptr(), block * 4 + 2) };
                let dv = _mm512_set1_ps(d);
                let mv = _mm512_set1_ps(m);
                unsafe {
                    nibbles16_512(lo, dv, mv, dst);
                    nibbles16_512(hi, dv, mv, dst.add(16));
                }
            }
            WeightFmt::Q5_0 => {
                let q = unsafe {
                    _mm_loadu_si128(codes.as_ptr().add(block * 16) as *const __m128i)
                };
                let mask = _mm_set1_epi8(0x0F);
                let d = unsafe { rd_f16(params.as_ptr(), block * 6) };
                let qh = unsafe { rd_u16_raw(params.as_ptr(), block * 6 + 2) } as u32
                    | ((unsafe { rd_u16_raw(params.as_ptr(), block * 6 + 4) } as u32) << 16);
                let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                let dv = _mm512_set1_ps(d);
                let off = _mm512_set1_ps(-16.0 * d);
                unsafe {
                    nibbles16_512(lo, dv, off, dst);
                    nibbles16_512(hi, dv, off, dst.add(16));
                }
            }
            WeightFmt::Q8_0 => {
                let d = unsafe { rd_f16(params.as_ptr(), block * 2) };
                let dv = _mm512_set1_ps(d);
                let src = unsafe { codes.as_ptr().add(block * 32) };
                for g in 0..2 {
                    let b = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                    let v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), dv);
                    unsafe { _mm512_storeu_ps(dst.add(g * 16), v) };
                }
            }
            WeightFmt::F16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..2 {
                    let bits = unsafe { _mm256_loadu_si256(src.add(g * 32) as *const __m256i) };
                    let v = _mm512_cvtph_ps(bits);
                    unsafe { _mm512_storeu_ps(dst.add(g * 16), v) };
                }
            }
            WeightFmt::Bf16 => {
                let src = unsafe { codes.as_ptr().add(block * 64) };
                for g in 0..2 {
                    let bits = unsafe { _mm256_loadu_si256(src.add(g * 32) as *const __m256i) };
                    let i32v = _mm512_cvtepu16_epi32(bits);
                    let v = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                    unsafe { _mm512_storeu_ps(dst.add(g * 16), v) };
                }
            }
        }
    }

    // Dequantize rows [r0, r0+rlen) into a dense row-major tile for GEMM.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dequant_tile_avx2(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        r0: usize,
        rlen: usize,
        nb: usize,
        dst: *mut f32,
    ) {
        let k = nb * 32;
        let cbase = codes.as_ptr();
        let pbase = params.as_ptr();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                for rr in 0..rlen {
                    let row_blocks = (r0 + rr) * nb;
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let block = row_blocks + b;
                        let q = unsafe {
                            _mm_loadu_si128(cbase.add(block * 16) as *const __m128i)
                        };
                        let lo = _mm_and_si128(q, mask);
                        let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                        let (dv, off) = if fmt == WeightFmt::Q4_0 {
                            let d = unsafe { rd_f16(pbase, block * 2) };
                            (_mm256_set1_ps(d), _mm256_set1_ps(-8.0 * d))
                        } else {
                            let d = unsafe { rd_f16(pbase, block * 4) };
                            let m = unsafe { rd_f16(pbase, block * 4 + 2) };
                            (_mm256_set1_ps(d), _mm256_set1_ps(m))
                        };
                        let out = unsafe { out_row.add(b * 32) };
                        unsafe {
                            nibbles16(lo, dv, off, out);
                            nibbles16(hi, dv, off, out.add(16));
                        }
                    }
                }
            }
            WeightFmt::Q5_0 => {
                let mask = _mm_set1_epi8(0x0F);
                for rr in 0..rlen {
                    let row_blocks = (r0 + rr) * nb;
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let block = row_blocks + b;
                        let q = unsafe {
                            _mm_loadu_si128(cbase.add(block * 16) as *const __m128i)
                        };
                        let d = unsafe { rd_f16(pbase, block * 6) };
                        let qh = unsafe { rd_u16_raw(pbase, block * 6 + 2) } as u32
                            | ((unsafe { rd_u16_raw(pbase, block * 6 + 4) } as u32) << 16);
                        let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                        let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                        let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                        let dv = _mm256_set1_ps(d);
                        let off = _mm256_set1_ps(-16.0 * d);
                        let out = unsafe { out_row.add(b * 32) };
                        unsafe {
                            nibbles16(lo, dv, off, out);
                            nibbles16(hi, dv, off, out.add(16));
                        }
                    }
                }
            }
            WeightFmt::Q8_0 => {
                for rr in 0..rlen {
                    let row_blocks = (r0 + rr) * nb;
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let block = row_blocks + b;
                        let dv = _mm256_set1_ps(unsafe { rd_f16(pbase, block * 2) });
                        let src = unsafe { cbase.add(block * 32) };
                        let out = unsafe { out_row.add(b * 32) };
                        for g in 0..4 {
                            let bb = unsafe { _mm_loadl_epi64(src.add(g * 8) as *const __m128i) };
                            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bb)), dv);
                            unsafe { _mm256_storeu_ps(out.add(g * 8), v) };
                        }
                    }
                }
            }
            WeightFmt::F16 => {
                for rr in 0..rlen {
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let src = unsafe { cbase.add(((r0 + rr) * nb + b) * 64) };
                        let out = unsafe { out_row.add(b * 32) };
                        for g in 0..4 {
                            let bits = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                            let v = _mm256_cvtph_ps(bits);
                            unsafe { _mm256_storeu_ps(out.add(g * 8), v) };
                        }
                    }
                }
            }
            WeightFmt::Bf16 => {
                for rr in 0..rlen {
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let src = unsafe { cbase.add(((r0 + rr) * nb + b) * 64) };
                        let out = unsafe { out_row.add(b * 32) };
                        for g in 0..4 {
                            let bits = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                            let i32v = _mm256_cvtepu16_epi32(bits);
                            let v = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(i32v));
                            unsafe { _mm256_storeu_ps(out.add(g * 8), v) };
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    unsafe fn dequant_tile_avx512(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        r0: usize,
        rlen: usize,
        nb: usize,
        dst: *mut f32,
    ) {
        let k = nb * 32;
        let cbase = codes.as_ptr();
        let pbase = params.as_ptr();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                for rr in 0..rlen {
                    let row_blocks = (r0 + rr) * nb;
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let block = row_blocks + b;
                        let q = unsafe {
                            _mm_loadu_si128(cbase.add(block * 16) as *const __m128i)
                        };
                        let lo = _mm_and_si128(q, mask);
                        let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                        let (dv, off) = if fmt == WeightFmt::Q4_0 {
                            let d = unsafe { rd_f16(pbase, block * 2) };
                            (_mm512_set1_ps(d), _mm512_set1_ps(-8.0 * d))
                        } else {
                            let d = unsafe { rd_f16(pbase, block * 4) };
                            let m = unsafe { rd_f16(pbase, block * 4 + 2) };
                            (_mm512_set1_ps(d), _mm512_set1_ps(m))
                        };
                        let out = unsafe { out_row.add(b * 32) };
                        unsafe {
                            nibbles16_512(lo, dv, off, out);
                            nibbles16_512(hi, dv, off, out.add(16));
                        }
                    }
                }
            }
            WeightFmt::Q5_0 => {
                let mask = _mm_set1_epi8(0x0F);
                for rr in 0..rlen {
                    let row_blocks = (r0 + rr) * nb;
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let block = row_blocks + b;
                        let q = unsafe {
                            _mm_loadu_si128(cbase.add(block * 16) as *const __m128i)
                        };
                        let d = unsafe { rd_f16(pbase, block * 6) };
                        let qh = unsafe { rd_u16_raw(pbase, block * 6 + 2) } as u32
                            | ((unsafe { rd_u16_raw(pbase, block * 6 + 4) } as u32) << 16);
                        let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                        let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                        let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                        let dv = _mm512_set1_ps(d);
                        let off = _mm512_set1_ps(-16.0 * d);
                        let out = unsafe { out_row.add(b * 32) };
                        unsafe {
                            nibbles16_512(lo, dv, off, out);
                            nibbles16_512(hi, dv, off, out.add(16));
                        }
                    }
                }
            }
            WeightFmt::Q8_0 => {
                for rr in 0..rlen {
                    let row_blocks = (r0 + rr) * nb;
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let block = row_blocks + b;
                        let dv = _mm512_set1_ps(unsafe { rd_f16(pbase, block * 2) });
                        let src = unsafe { cbase.add(block * 32) };
                        let out = unsafe { out_row.add(b * 32) };
                        for g in 0..2 {
                            let bb = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                            let v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bb)), dv);
                            unsafe { _mm512_storeu_ps(out.add(g * 16), v) };
                        }
                    }
                }
            }
            WeightFmt::F16 => {
                for rr in 0..rlen {
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let src = unsafe { cbase.add(((r0 + rr) * nb + b) * 64) };
                        let out = unsafe { out_row.add(b * 32) };
                        for g in 0..2 {
                            let bits = unsafe { _mm256_loadu_si256(src.add(g * 32) as *const __m256i) };
                            let v = _mm512_cvtph_ps(bits);
                            unsafe { _mm512_storeu_ps(out.add(g * 16), v) };
                        }
                    }
                }
            }
            WeightFmt::Bf16 => {
                for rr in 0..rlen {
                    let out_row = unsafe { dst.add(rr * k) };
                    for b in 0..nb {
                        let src = unsafe { cbase.add(((r0 + rr) * nb + b) * 64) };
                        let out = unsafe { out_row.add(b * 32) };
                        for g in 0..2 {
                            let bits = unsafe { _mm256_loadu_si256(src.add(g * 32) as *const __m256i) };
                            let i32v = _mm512_cvtepu16_epi32(bits);
                            let v = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                            unsafe { _mm512_storeu_ps(out.add(g * 16), v) };
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehl_ps(s, s);
        let s = _mm_add_ps(s, sh);
        let sh = _mm_shuffle_ps::<0x55>(s, s);
        _mm_cvtss_f32(_mm_add_ss(s, sh))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemm_avx2(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        // A full tile should divide evenly into the 4-frame × 3-output inner loop.
        const NR: usize = 24;
        let m_blocks = m.div_ceil(64);
        let row_tiles = rows.div_ceil(NR);
        let total_tiles = m_blocks * row_tiles;
        let next = AtomicUsize::new(0);
        let yptr = SyncPtr(y.as_mut_ptr());
        pool.run(&|_worker| {
            let mut wbuf = vec![0.0f32; NR * k];
            let wptr = SyncPtr(wbuf.as_mut_ptr());
            loop {
            let tile = next.fetch_add(1, Ordering::Relaxed);
            if tile >= total_tiles {
                break;
            }
            let mb = tile / row_tiles;
            let rt = tile % row_tiles;
            let m_start = mb * 64;
            let m_end = (m_start + 64).min(m);
            let r0 = rt * NR;
            let r1 = (r0 + NR).min(rows);
            unsafe {
                dequant_tile_avx2(mat.fmt, &mat.codes, &mat.params, r0, r1 - r0, nb, wptr.0)
            };
            let mut m0 = m_start;
            while m0 < m_end {
            let vm_end = (m0 + 4).min(m_end);
            if vm_end - m0 == 4 {
                let x0 = unsafe { x.as_ptr().add(m0 * k) };
                let x1 = unsafe { x.as_ptr().add((m0 + 1) * k) };
                let x2 = unsafe { x.as_ptr().add((m0 + 2) * k) };
                let x3 = unsafe { x.as_ptr().add((m0 + 3) * k) };
                let y0 = unsafe { yptr.offset(m0 * rows) };
                let y1 = unsafe { yptr.offset((m0 + 1) * rows) };
                let y2 = unsafe { yptr.offset((m0 + 2) * rows) };
                let y3 = unsafe { yptr.offset((m0 + 3) * rows) };
                let mut r = r0;
                while r + 3 <= r1 {
                    let w0 = unsafe { wptr.at((r - r0) * k) };
                    let w1 = unsafe { wptr.at((r + 1 - r0) * k) };
                    let w2 = unsafe { wptr.at((r + 2 - r0) * k) };
                    let mut a00 = _mm256_setzero_ps();
                    let mut a01 = _mm256_setzero_ps();
                    let mut a02 = _mm256_setzero_ps();
                    let mut a10 = _mm256_setzero_ps();
                    let mut a11 = _mm256_setzero_ps();
                    let mut a12 = _mm256_setzero_ps();
                    let mut a20 = _mm256_setzero_ps();
                    let mut a21 = _mm256_setzero_ps();
                    let mut a22 = _mm256_setzero_ps();
                    let mut a30 = _mm256_setzero_ps();
                    let mut a31 = _mm256_setzero_ps();
                    let mut a32 = _mm256_setzero_ps();
                    let mut kk = 0usize;
                    while kk < k {
                        let wv0 = unsafe { _mm256_loadu_ps(w0.add(kk)) };
                        let wv1 = unsafe { _mm256_loadu_ps(w1.add(kk)) };
                        let wv2 = unsafe { _mm256_loadu_ps(w2.add(kk)) };
                        let xv = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                        a00 = _mm256_fmadd_ps(wv0, xv, a00);
                        a01 = _mm256_fmadd_ps(wv1, xv, a01);
                        a02 = _mm256_fmadd_ps(wv2, xv, a02);
                        let xv = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                        a10 = _mm256_fmadd_ps(wv0, xv, a10);
                        a11 = _mm256_fmadd_ps(wv1, xv, a11);
                        a12 = _mm256_fmadd_ps(wv2, xv, a12);
                        let xv = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                        a20 = _mm256_fmadd_ps(wv0, xv, a20);
                        a21 = _mm256_fmadd_ps(wv1, xv, a21);
                        a22 = _mm256_fmadd_ps(wv2, xv, a22);
                        let xv = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                        a30 = _mm256_fmadd_ps(wv0, xv, a30);
                        a31 = _mm256_fmadd_ps(wv1, xv, a31);
                        a32 = _mm256_fmadd_ps(wv2, xv, a32);
                        kk += 8;
                    }
                    let vals = [
                        [unsafe { hsum256(a00) }, unsafe { hsum256(a01) }, unsafe { hsum256(a02) }],
                        [unsafe { hsum256(a10) }, unsafe { hsum256(a11) }, unsafe { hsum256(a12) }],
                        [unsafe { hsum256(a20) }, unsafe { hsum256(a21) }, unsafe { hsum256(a22) }],
                        [unsafe { hsum256(a30) }, unsafe { hsum256(a31) }, unsafe { hsum256(a32) }],
                    ];
                    let ys = [y0, y1, y2, y3];
                    for (ti, row) in vals.into_iter().enumerate() {
                        for (ri, v) in row.into_iter().enumerate() {
                            unsafe { *ys[ti].add(r + ri) = v };
                        }
                    }
                    r += 3;
                }
                while r < r1 {
                    let w0 = unsafe { wptr.at((r - r0) * k) };
                    let mut a0 = _mm256_setzero_ps();
                    let mut a1 = _mm256_setzero_ps();
                    let mut a2 = _mm256_setzero_ps();
                    let mut a3 = _mm256_setzero_ps();
                    let mut kk = 0usize;
                    while kk < k {
                        let wv = unsafe { _mm256_loadu_ps(w0.add(kk)) };
                        let xv = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                        a0 = _mm256_fmadd_ps(wv, xv, a0);
                        let xv = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                        a1 = _mm256_fmadd_ps(wv, xv, a1);
                        let xv = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                        a2 = _mm256_fmadd_ps(wv, xv, a2);
                        let xv = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                        a3 = _mm256_fmadd_ps(wv, xv, a3);
                        kk += 8;
                    }
                    for (ti, val) in [
                        unsafe { hsum256(a0) },
                        unsafe { hsum256(a1) },
                        unsafe { hsum256(a2) },
                        unsafe { hsum256(a3) },
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        unsafe { *([y0, y1, y2, y3][ti]).add(r) = val };
                    }
                    r += 1;
                }
            } else {
                let vm = vm_end - m0;
                for ti in 0..vm {
                    let xrow = unsafe { x.as_ptr().add((m0 + ti) * k) };
                    let yrow = unsafe { yptr.offset((m0 + ti) * rows) };
                    for r in r0..r1 {
                        let wrow = unsafe { wptr.at((r - r0) * k) };
                        let mut acc = _mm256_setzero_ps();
                        let mut kk = 0usize;
                        while kk < k {
                            let wv = unsafe { _mm256_loadu_ps(wrow.add(kk)) };
                            let xv = unsafe { _mm256_loadu_ps(xrow.add(kk)) };
                            acc = _mm256_fmadd_ps(wv, xv, acc);
                            kk += 8;
                        }
                        let val = unsafe { hsum256(acc) };
                        unsafe { *yrow.add(r) = val };
                    }
                }
            }
            m0 += 4;
            }
            }
        });
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    pub(super) unsafe fn gemm_avx512(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        const NR512: usize = 32;
        let row_tiles = rows.div_ceil(NR512);
        let mb_step = 64usize;
        let m_blocks = m.div_ceil(mb_step);
        let total_tiles = m_blocks * row_tiles;
        let next = AtomicUsize::new(0);
        let yptr = SyncPtr(y.as_mut_ptr());
        pool.run(&|_worker| {
            let mut wbuf = vec![0.0f32; NR512 * k];
            let wptr = SyncPtr(wbuf.as_mut_ptr());
            let mut cached_rt = usize::MAX;
            loop {
                let tile = next.fetch_add(1, Ordering::Relaxed);
                if tile >= total_tiles {
                    break;
                }
                // Row-outer order: consecutive tiles keep `wbuf` for `rt` across
                // multiple `mb` blocks without re-dequantizing the 32 weight rows.
                let rt = tile / m_blocks;
                let mb = tile % m_blocks;
                let m_start = mb * mb_step;
                let m_end = (m_start + mb_step).min(m);
                let r0 = rt * NR512;
                let r1 = (r0 + NR512).min(rows);
                if rt != cached_rt {
                    unsafe {
                        dequant_tile_avx512(
                            mat.fmt,
                            &mat.codes,
                            &mat.params,
                            r0,
                            r1 - r0,
                            nb,
                            wptr.0,
                        )
                    };
                    cached_rt = rt;
                }
                let mut m0 = m_start;
                while m0 + 6 <= m_end {
                    let xs: [*const f32; 6] =
                        std::array::from_fn(|ti| unsafe { x.as_ptr().add((m0 + ti) * k) });
                    let ys: [*mut f32; 6] =
                        std::array::from_fn(|ti| unsafe { yptr.offset((m0 + ti) * rows) });
                    let mut r = r0;
                    while r + 4 <= r1 {
                        let w0 = unsafe { wptr.at((r - r0) * k) };
                        let w1 = unsafe { wptr.at((r + 1 - r0) * k) };
                        let w2 = unsafe { wptr.at((r + 2 - r0) * k) };
                        let w3 = unsafe { wptr.at((r + 3 - r0) * k) };
                        let mut acc = [[_mm512_setzero_ps(); 4]; 6];
                        let mut kk = 0usize;
                        while kk < k {
                            let wv0 = unsafe { _mm512_loadu_ps(w0.add(kk)) };
                            let wv1 = unsafe { _mm512_loadu_ps(w1.add(kk)) };
                            let wv2 = unsafe { _mm512_loadu_ps(w2.add(kk)) };
                            let wv3 = unsafe { _mm512_loadu_ps(w3.add(kk)) };
                            for ti in 0..6 {
                                let xv = unsafe { _mm512_loadu_ps(xs[ti].add(kk)) };
                                acc[ti][0] = _mm512_fmadd_ps(wv0, xv, acc[ti][0]);
                                acc[ti][1] = _mm512_fmadd_ps(wv1, xv, acc[ti][1]);
                                acc[ti][2] = _mm512_fmadd_ps(wv2, xv, acc[ti][2]);
                                acc[ti][3] = _mm512_fmadd_ps(wv3, xv, acc[ti][3]);
                            }
                            kk += 16;
                        }
                        for ti in 0..6 {
                            let row4 = unsafe {
                                hsum4_512(acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3])
                            };
                            unsafe { _mm_storeu_ps(ys[ti].add(r), row4) };
                        }
                        r += 4;
                    }
                    while r < r1 {
                        let w0 = unsafe { wptr.at((r - r0) * k) };
                        let mut acc = [_mm512_setzero_ps(); 6];
                        let mut kk = 0usize;
                        while kk < k {
                            let wv = unsafe { _mm512_loadu_ps(w0.add(kk)) };
                            for ti in 0..6 {
                                let xv = unsafe { _mm512_loadu_ps(xs[ti].add(kk)) };
                                acc[ti] = _mm512_fmadd_ps(wv, xv, acc[ti]);
                            }
                            kk += 16;
                        }
                        for ti in 0..6 {
                            unsafe { *ys[ti].add(r) = _mm512_reduce_add_ps(acc[ti]) };
                        }
                        r += 1;
                    }
                    m0 += 6;
                }
                while m0 < m_end {
                    let vm = m_end - m0;
                    for ti in 0..vm {
                        let xrow = unsafe { x.as_ptr().add((m0 + ti) * k) };
                        let yrow = unsafe { yptr.offset((m0 + ti) * rows) };
                        let mut r = r0;
                        while r + 4 <= r1 {
                            let w0 = unsafe { wptr.at((r - r0) * k) };
                            let w1 = unsafe { wptr.at((r + 1 - r0) * k) };
                            let w2 = unsafe { wptr.at((r + 2 - r0) * k) };
                            let w3 = unsafe { wptr.at((r + 3 - r0) * k) };
                            let mut a0 = _mm512_setzero_ps();
                            let mut a1 = _mm512_setzero_ps();
                            let mut a2 = _mm512_setzero_ps();
                            let mut a3 = _mm512_setzero_ps();
                            let mut kk = 0usize;
                            while kk < k {
                                let xv = unsafe { _mm512_loadu_ps(xrow.add(kk)) };
                                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(w0.add(kk)) }, xv, a0);
                                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(w1.add(kk)) }, xv, a1);
                                a2 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(w2.add(kk)) }, xv, a2);
                                a3 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(w3.add(kk)) }, xv, a3);
                                kk += 16;
                            }
                            let row4 = unsafe { hsum4_512(a0, a1, a2, a3) };
                            unsafe { _mm_storeu_ps(yrow.add(r), row4) };
                            r += 4;
                        }
                        while r < r1 {
                            let wrow = unsafe { wptr.at((r - r0) * k) };
                            let mut acc = _mm512_setzero_ps();
                            let mut kk = 0usize;
                            while kk < k {
                                let wv = unsafe { _mm512_loadu_ps(wrow.add(kk)) };
                                let xv = unsafe { _mm512_loadu_ps(xrow.add(kk)) };
                                acc = _mm512_fmadd_ps(wv, xv, acc);
                                kk += 16;
                            }
                            let val = _mm512_reduce_add_ps(acc);
                            unsafe { *yrow.add(r) = val };
                            r += 1;
                        }
                    }
                    m0 = m_end;
                }
            }
        });
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn gemv_row_avx2(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        r: usize,
        nb: usize,
        x: *const f32,
    ) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                for kb in 0..nb {
                    let q = unsafe {
                        _mm_loadu_si128(
                            codes.as_ptr().add((r * nb + kb) * 16) as *const __m128i
                        )
                    };
                    let lo = _mm_and_si128(q, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)));
                    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                    let f3 =
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)));
                    let (w0, w1, w2, w3) = if fmt == WeightFmt::Q4_0 {
                        let d = unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 2) };
                        let dv = _mm256_set1_ps(d);
                        let off = _mm256_set1_ps(-8.0 * d);
                        (
                            _mm256_fmadd_ps(f0, dv, off),
                            _mm256_fmadd_ps(f1, dv, off),
                            _mm256_fmadd_ps(f2, dv, off),
                            _mm256_fmadd_ps(f3, dv, off),
                        )
                    } else {
                        let d = unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 4) };
                        let m =
                            unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 4 + 2) };
                        let dv = _mm256_set1_ps(d);
                        let mv = _mm256_set1_ps(m);
                        (
                            _mm256_fmadd_ps(f0, dv, mv),
                            _mm256_fmadd_ps(f1, dv, mv),
                            _mm256_fmadd_ps(f2, dv, mv),
                            _mm256_fmadd_ps(f3, dv, mv),
                        )
                    };
                    let xb = unsafe { x.add(kb * 32) };
                    let x0 = unsafe { _mm256_loadu_ps(xb) };
                    let x1 = unsafe { _mm256_loadu_ps(xb.add(8)) };
                    let x2 = unsafe { _mm256_loadu_ps(xb.add(16)) };
                    let x3 = unsafe { _mm256_loadu_ps(xb.add(24)) };
                    acc0 = _mm256_fmadd_ps(w0, x0, acc0);
                    acc1 = _mm256_fmadd_ps(w1, x1, acc1);
                    acc2 = _mm256_fmadd_ps(w2, x2, acc2);
                    acc3 = _mm256_fmadd_ps(w3, x3, acc3);
                }
            }
            WeightFmt::Q5_0 => {
                let mut w = [0.0f32; 32];
                for kb in 0..nb {
                    unsafe {
                        dequant_block_avx2(fmt, codes, params, r * nb + kb, &mut w)
                    };
                    let xb = unsafe { x.add(kb * 32) };
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr()) };
                    let xv = unsafe { _mm256_loadu_ps(xb) };
                    acc0 = _mm256_fmadd_ps(wv, xv, acc0);
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(8)) };
                    let xv = unsafe { _mm256_loadu_ps(xb.add(8)) };
                    acc1 = _mm256_fmadd_ps(wv, xv, acc1);
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(16)) };
                    let xv = unsafe { _mm256_loadu_ps(xb.add(16)) };
                    acc2 = _mm256_fmadd_ps(wv, xv, acc2);
                    let wv = unsafe { _mm256_loadu_ps(w.as_ptr().add(24)) };
                    let xv = unsafe { _mm256_loadu_ps(xb.add(24)) };
                    acc3 = _mm256_fmadd_ps(wv, xv, acc3);
                }
            }
            WeightFmt::Q8_0 => {
                for kb in 0..nb {
                    let d = unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 2) };
                    let dv = _mm256_set1_ps(d);
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 32) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..4 {
                        let b = unsafe { _mm_loadl_epi64(src.add(g * 8) as *const __m128i) };
                        let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), dv);
                        let xv = unsafe { _mm256_loadu_ps(xb.add(g * 8)) };
                        match g {
                            0 => acc0 = _mm256_fmadd_ps(f, xv, acc0),
                            1 => acc1 = _mm256_fmadd_ps(f, xv, acc1),
                            2 => acc2 = _mm256_fmadd_ps(f, xv, acc2),
                            _ => acc3 = _mm256_fmadd_ps(f, xv, acc3),
                        }
                    }
                }
            }
            WeightFmt::F16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..4 {
                        let bits = unsafe {
                            _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                        };
                        let f = _mm256_cvtph_ps(bits);
                        let xv = unsafe { _mm256_loadu_ps(xb.add(g * 8)) };
                        match g {
                            0 => acc0 = _mm256_fmadd_ps(f, xv, acc0),
                            1 => acc1 = _mm256_fmadd_ps(f, xv, acc1),
                            2 => acc2 = _mm256_fmadd_ps(f, xv, acc2),
                            _ => acc3 = _mm256_fmadd_ps(f, xv, acc3),
                        }
                    }
                }
            }
            WeightFmt::Bf16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..4 {
                        let bits = unsafe {
                            _mm_loadu_si128(src.add(g * 16) as *const __m128i)
                        };
                        let i32v = _mm256_cvtepu16_epi32(bits);
                        let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(i32v));
                        let xv = unsafe { _mm256_loadu_ps(xb.add(g * 8)) };
                        match g {
                            0 => acc0 = _mm256_fmadd_ps(f, xv, acc0),
                            1 => acc1 = _mm256_fmadd_ps(f, xv, acc1),
                            2 => acc2 = _mm256_fmadd_ps(f, xv, acc2),
                            _ => acc3 = _mm256_fmadd_ps(f, xv, acc3),
                        }
                    }
                }
            }
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        unsafe { hsum256(s) }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_block4_avx2(
        fmt: WeightFmt,
        codes: *const u8,
        params: *const u8,
        r: usize,
        nb: usize,
        x: *const f32,
    ) -> [f32; 4] {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                let is_q41 = fmt == WeightFmt::Q4_1;
                for kb in 0..nb {
                    let xb = unsafe { x.add(kb * 32) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident) => {{
                            let block = ($rr) * nb + kb;
                            let q = unsafe {
                                _mm_loadu_si128(codes.add(block * 16) as *const __m128i)
                            };
                            let lo = _mm_and_si128(q, mask);
                            let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                            let (dv, off) = if is_q41 {
                                let bits = unsafe { rd_u16_raw(params, block * 4) } as i32
                                    | ((unsafe { rd_u16_raw(params, block * 4 + 2) } as i32) << 16);
                                let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
                                let dv = _mm256_broadcastss_ps(dm);
                                let mv = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(dm, dm));
                                (dv, mv)
                            } else {
                                let d = unsafe { rd_f16(params, block * 2) };
                                (_mm256_set1_ps(d), _mm256_set1_ps(-8.0 * d))
                            };
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb) }, $acc);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                    _mm_srli_si128::<8>(lo),
                                )),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb.add(8)) }, $acc);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb.add(16)) }, $acc);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                    _mm_srli_si128::<8>(hi),
                                )),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb.add(24)) }, $acc);
                        }};
                    }
                    row!(r, a0);
                    row!(r + 1, a1);
                    row!(r + 2, a2);
                    row!(r + 3, a3);
                }
            }
            WeightFmt::Q5_0 => {
                let mask = _mm_set1_epi8(0x0F);
                for kb in 0..nb {
                    let xb = unsafe { x.add(kb * 32) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident) => {{
                            let block = ($rr) * nb + kb;
                            let q = unsafe {
                                _mm_loadu_si128(codes.add(block * 16) as *const __m128i)
                            };
                            let d = unsafe { rd_f16(params, block * 6) };
                            let qh = unsafe { rd_u16_raw(params, block * 6 + 2) } as u32
                                | ((unsafe { rd_u16_raw(params, block * 6 + 4) } as u32) << 16);
                            let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                            let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                            let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                            let dv = _mm256_set1_ps(d);
                            let off = _mm256_set1_ps(-16.0 * d);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb) }, $acc);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                    _mm_srli_si128::<8>(lo),
                                )),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb.add(8)) }, $acc);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb.add(16)) }, $acc);
                            let w = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                    _mm_srli_si128::<8>(hi),
                                )),
                                dv,
                                off,
                            );
                            $acc = _mm256_fmadd_ps(w, unsafe { _mm256_loadu_ps(xb.add(24)) }, $acc);
                        }};
                    }
                    row!(r, a0);
                    row!(r + 1, a1);
                    row!(r + 2, a2);
                    row!(r + 3, a3);
                }
            }
            WeightFmt::Q8_0 => {
                for kb in 0..nb {
                    let xb = unsafe { x.add(kb * 32) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident) => {{
                            let block = ($rr) * nb + kb;
                            let dv = _mm256_set1_ps(unsafe { rd_f16(params, block * 2) });
                            let src = unsafe { codes.add(block * 32) };
                            let f = _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                                    _mm_loadl_epi64(src as *const __m128i)
                                })),
                                dv,
                            );
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb) }, $acc);
                            let f = _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                                    _mm_loadl_epi64(src.add(8) as *const __m128i)
                                })),
                                dv,
                            );
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(8)) }, $acc);
                            let f = _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                                    _mm_loadl_epi64(src.add(16) as *const __m128i)
                                })),
                                dv,
                            );
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(16)) }, $acc);
                            let f = _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(unsafe {
                                    _mm_loadl_epi64(src.add(24) as *const __m128i)
                                })),
                                dv,
                            );
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(24)) }, $acc);
                        }};
                    }
                    row!(r, a0);
                    row!(r + 1, a1);
                    row!(r + 2, a2);
                    row!(r + 3, a3);
                }
            }
            WeightFmt::F16 => {
                for kb in 0..nb {
                    let xb = unsafe { x.add(kb * 32) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident) => {{
                            let src = unsafe { codes.add(($rr * nb + kb) * 64) };
                            let f = _mm256_cvtph_ps(unsafe {
                                _mm_loadu_si128(src as *const __m128i)
                            });
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb) }, $acc);
                            let f = _mm256_cvtph_ps(unsafe {
                                _mm_loadu_si128(src.add(16) as *const __m128i)
                            });
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(8)) }, $acc);
                            let f = _mm256_cvtph_ps(unsafe {
                                _mm_loadu_si128(src.add(32) as *const __m128i)
                            });
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(16)) }, $acc);
                            let f = _mm256_cvtph_ps(unsafe {
                                _mm_loadu_si128(src.add(48) as *const __m128i)
                            });
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(24)) }, $acc);
                        }};
                    }
                    row!(r, a0);
                    row!(r + 1, a1);
                    row!(r + 2, a2);
                    row!(r + 3, a3);
                }
            }
            WeightFmt::Bf16 => {
                for kb in 0..nb {
                    let xb = unsafe { x.add(kb * 32) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident) => {{
                            let src = unsafe { codes.add(($rr * nb + kb) * 64) };
                            let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                                _mm256_cvtepu16_epi32(unsafe {
                                    _mm_loadu_si128(src as *const __m128i)
                                }),
                            ));
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb) }, $acc);
                            let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                                _mm256_cvtepu16_epi32(unsafe {
                                    _mm_loadu_si128(src.add(16) as *const __m128i)
                                }),
                            ));
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(8)) }, $acc);
                            let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                                _mm256_cvtepu16_epi32(unsafe {
                                    _mm_loadu_si128(src.add(32) as *const __m128i)
                                }),
                            ));
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(16)) }, $acc);
                            let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                                _mm256_cvtepu16_epi32(unsafe {
                                    _mm_loadu_si128(src.add(48) as *const __m128i)
                                }),
                            ));
                            $acc = _mm256_fmadd_ps(f, unsafe { _mm256_loadu_ps(xb.add(24)) }, $acc);
                        }};
                    }
                    row!(r, a0);
                    row!(r + 1, a1);
                    row!(r + 2, a2);
                    row!(r + 3, a3);
                }
            }
        }
        unsafe { [hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3)] }
    }

    include!("vnni.rs");

    pub(super) fn has_dot(fmt: WeightFmt) -> bool {
        match fmt {
            WeightFmt::Q8_0 => Vnni::signed(),
            WeightFmt::Q4_0 | WeightFmt::Q4_1 | WeightFmt::Q5_0 => Vnni::unsigned(),
            _ => false,
        }
    }

    // Emit separate target-feature functions so the dot stays inlined in the hot loop.
    macro_rules! dot {
        (vnni, $w:expr, $x:expr) => { _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), $w, $x) };
        (signed, $w:expr, $x:expr) => { _mm256_dpbssd_epi32(_mm256_setzero_si256(), $w, $x) };
        (avx2, $w:expr, $x:expr) => {
            _mm256_madd_epi16(_mm256_maddubs_epi16($w, $x), _mm256_set1_epi16(1))
        };
        (abs, $w:expr, $x:expr) => { dot!(avx2, _mm256_abs_epi8($w), _mm256_sign_epi8($x, $w)) };
    }
    macro_rules! block4 {
        ($name:ident, $features:literal, $unsigned:ident, $signed:ident) => {
    #[target_feature(enable = $features)]
    unsafe fn $name(
        fmt: WeightFmt,
        codes: *const u8,
        params: *const u8,
        r: usize,
        nb: usize,
        xq: *const i8,
        dx: *const f32,
        xsum: *const f32,
    ) -> [f32; 4] {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut off0 = 0.0f32;
        let mut off1 = 0.0f32;
        let mut off2 = 0.0f32;
        let mut off3 = 0.0f32;
        let mask = _mm_set1_epi8(0x0F);
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let is_q41 = fmt == WeightFmt::Q4_1;
                for kb in 0..nb {
                    let xv = unsafe { _mm256_loadu_si256(xq.add(kb * 32) as *const __m256i) };
                    let dxb = unsafe { *dx.add(kb) };
                    let xsb = unsafe { *xsum.add(kb) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident, $off:ident) => {{
                            let block = ($rr) * nb + kb;
                            let q = unsafe {
                                _mm_loadu_si128(codes.add(block * 16) as *const __m128i)
                            };
                            let lo = _mm_and_si128(q, mask);
                            let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                            let wv = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(lo),
                                hi,
                            );
                            let p32 = dot!($unsigned, wv, xv);
                            let (d, m) = if is_q41 {
                                (
                                    unsafe { rd_f16(params, block * 4) },
                                    unsafe { rd_f16(params, block * 4 + 2) },
                                )
                            } else {
                                let d = unsafe { rd_f16(params, block * 2) };
                                (d, -8.0 * d)
                            };
                            $acc = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(p32),
                                _mm256_set1_ps(d * dxb),
                                $acc,
                            );
                            $off += m * xsb;
                        }};
                    }
                    row!(r, acc0, off0);
                    row!(r + 1, acc1, off1);
                    row!(r + 2, acc2, off2);
                    row!(r + 3, acc3, off3);
                }
            }
            WeightFmt::Q5_0 => {
                for kb in 0..nb {
                    let xv = unsafe { _mm256_loadu_si256(xq.add(kb * 32) as *const __m256i) };
                    let dxb = unsafe { *dx.add(kb) };
                    let xsb = unsafe { *xsum.add(kb) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident, $off:ident) => {{
                            let block = ($rr) * nb + kb;
                            let q = unsafe {
                                _mm_loadu_si128(codes.add(block * 16) as *const __m128i)
                            };
                            let d = unsafe { rd_f16(params, block * 6) };
                            let qh = unsafe { rd_u16_raw(params, block * 6 + 2) } as u32
                                | ((unsafe { rd_u16_raw(params, block * 6 + 4) } as u32) << 16);
                            let (hlo, hhi) = unsafe { q5_hi_bits(qh) };
                            let lo = _mm_add_epi8(_mm_and_si128(q, mask), hlo);
                            let hi = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), hhi);
                            let wv = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(lo),
                                hi,
                            );
                            let p32 = dot!($unsigned, wv, xv);
                            $acc = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(p32),
                                _mm256_set1_ps(d * dxb),
                                $acc,
                            );
                            $off += -16.0 * d * xsb;
                        }};
                    }
                    row!(r, acc0, off0);
                    row!(r + 1, acc1, off1);
                    row!(r + 2, acc2, off2);
                    row!(r + 3, acc3, off3);
                }
            }
            WeightFmt::Q8_0 => {
                for kb in 0..nb {
                    let xv = unsafe { _mm256_loadu_si256(xq.add(kb * 32) as *const __m256i) };
                    let dxb = unsafe { *dx.add(kb) };
                    macro_rules! row {
                        ($rr:expr, $acc:ident) => {{
                            let block = ($rr) * nb + kb;
                            let w = unsafe {
                                _mm256_loadu_si256(codes.add(block * 32) as *const __m256i)
                            };
                            let p32 = dot!($signed, w, xv);
                            let d = unsafe { rd_f16(params, block * 2) };
                            $acc = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(p32),
                                _mm256_set1_ps(d * dxb),
                                $acc,
                            );
                        }};
                    }
                    row!(r, acc0);
                    row!(r + 1, acc1);
                    row!(r + 2, acc2);
                    row!(r + 3, acc3);
                }
            }
            WeightFmt::F16 | WeightFmt::Bf16 => {}
        }
        unsafe {
            [
                hsum256(acc0) + off0,
                hsum256(acc1) + off1,
                hsum256(acc2) + off2,
                hsum256(acc3) + off3,
            ]
        }
    }

        };
    }
    block4!(block_avx2, "avx2,fma,f16c", avx2, abs);
    block4!(block_vnni, "avx2,fma,f16c,avxvnni", vnni, abs);
    block4!(block_signed, "avx2,fma,f16c,avxvnniint8", avx2, signed);

    pub(super) unsafe fn gemv_vnni(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
        unsafe { gemv_impl::<true>(mat, x, y, pool) }
    }
    pub(super) unsafe fn gemv_act_q8_avx2(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
        unsafe { gemv_impl::<false>(mat, x, y, pool) }
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quant_decoder(x: &[f32], out: &mut [i8], scales: &mut [f32], sums: &mut [f32]) {
        for (b, (xb, yb)) in x.chunks_exact(32).zip(out.chunks_exact_mut(32)).enumerate() {
            let (q, scale, sum) = unsafe { quant_block::<true>(xb) };
            scales[b] = scale;
            sums[b] = sum;
            unsafe { _mm256_storeu_si256(yb.as_mut_ptr().cast(), q) };
        }
    }

    type Block4Fn =
        unsafe fn(WeightFmt, *const u8, *const u8, usize, usize, *const i8, *const f32, *const f32) -> [f32; 4];

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn gemv_impl<const FAST: bool>(
        mat: &PackedMat,
        x: &[f32],
        y: &mut [f32],
        pool: &Pool,
    ) {
        let kernel: Block4Fn = if !FAST {
            block_avx2
        } else if mat.fmt == WeightFmt::Q8_0 {
            block_signed
        } else {
            block_vnni
        };
        unsafe { gemv_impl_fn(mat, x, y, pool, kernel) };
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_impl_fn(
        mat: &PackedMat,
        x: &[f32],
        y: &mut [f32],
        pool: &Pool,
        kernel: Block4Fn,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        let mut xq_stack = [0i8; 4096];
        let mut dx_stack = [0.0f32; 128];
        let mut xsum_stack = [0.0f32; 128];
        let (mut xq_heap, mut dx_heap, mut xsum_heap);
        let (xq, dx, xsum): (&mut [i8], &mut [f32], &mut [f32]) = if k <= 4096 {
            (&mut xq_stack[..k], &mut dx_stack[..nb], &mut xsum_stack[..nb])
        } else {
            xq_heap = vec![0i8; k];
            dx_heap = vec![0.0f32; nb];
            xsum_heap = vec![0.0f32; nb];
            (&mut xq_heap[..], &mut dx_heap[..], &mut xsum_heap[..])
        };
        unsafe { quant_decoder(x, xq, dx, xsum) };
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        // Dynamic 64-row work-stealing on asymmetric multi-core CPUs (e.g. Strix Point
        // Zen 5 + Zen 5c or Intel P+E) so faster cores drain extra rows instead of
        // waiting at the barrier for the slowest core's static slice.
        if threads > 1 && rows >= 512 {
            const STEP: usize = 64;
            let next = AtomicUsize::new(0);
            pool.run(&|_| loop {
                let lo = next.fetch_add(STEP, Ordering::Relaxed);
                if lo >= rows {
                    break;
                }
                let hi = (lo + STEP).min(rows);
                let mut r = lo;
                while r + 4 <= hi {
                    let vals = unsafe {
                        kernel(
                            mat.fmt,
                            mat.codes.as_ptr(),
                            mat.params.as_ptr(),
                            r,
                            nb,
                            xq.as_ptr(),
                            dx.as_ptr(),
                            xsum.as_ptr(),
                        )
                    };
                    for (i, val) in vals.into_iter().enumerate() {
                        unsafe { yptr.write(r + i, val) };
                    }
                    r += 4;
                }
                while r < hi {
                    let val = unsafe {
                        gemv_row_avx2(mat.fmt, &mat.codes, &mat.params, r, nb, x.as_ptr())
                    };
                    unsafe { yptr.write(r, val) };
                    r += 1;
                }
            });
            return;
        }
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            let mut r = lo;
            while r + 4 <= hi {
                let vals = unsafe {
                    kernel(
                        mat.fmt,
                        mat.codes.as_ptr(),
                        mat.params.as_ptr(),
                        r,
                        nb,
                        xq.as_ptr(),
                        dx.as_ptr(),
                        xsum.as_ptr(),
                    )
                };
                for (i, val) in vals.into_iter().enumerate() {
                    unsafe { yptr.write(r + i, val) };
                }
                r += 4;
            }
            while r < hi {
                let val = unsafe {
                    gemv_row_avx2(mat.fmt, &mat.codes, &mat.params, r, nb, x.as_ptr())
                };
                unsafe { yptr.write(r, val) };
                r += 1;
            }
        });
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_batch_q8<const FAST: bool>(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let kernel: Block4Fn = if !FAST {
            block_avx2
        } else if mat.fmt == WeightFmt::Q8_0 {
            block_signed
        } else {
            block_vnni
        };
        unsafe { gemv_batch_q8_fn(mat, x, m, y, pool, kernel) };
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_batch_q8_fn(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
        kernel: Block4Fn,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        let mut xq = vec![0i8; m * k];
        let mut dx = vec![0.0f32; m * nb];
        let mut xsum = vec![0.0f32; m * nb];
        for mi in 0..m {
            unsafe {
                quant_decoder(
                    &x[mi * k..(mi + 1) * k],
                    &mut xq[mi * k..(mi + 1) * k],
                    &mut dx[mi * nb..(mi + 1) * nb],
                    &mut xsum[mi * nb..(mi + 1) * nb],
                );
            }
        }
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            let mut r = lo;
            while r + 4 <= hi {
                for mi in 0..m {
                    let vals = unsafe {
                        kernel(
                            mat.fmt,
                            mat.codes.as_ptr(),
                            mat.params.as_ptr(),
                            r,
                            nb,
                            xq.as_ptr().add(mi * k),
                            dx.as_ptr().add(mi * nb),
                            xsum.as_ptr().add(mi * nb),
                        )
                    };
                    let base = mi * rows + r;
                    for (i, val) in vals.into_iter().enumerate() {
                        unsafe { yptr.write(base + i, val) };
                    }
                }
                r += 4;
            }
            while r < hi {
                for mi in 0..m {
                    let val = unsafe {
                        gemv_row_avx2(
                            mat.fmt,
                            &mat.codes,
                            &mat.params,
                            r,
                            nb,
                            x.as_ptr().add(mi * k),
                        )
                    };
                    unsafe { yptr.write(mi * rows + r, val) };
                }
                r += 1;
            }
        });
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_batch_avx2(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            let mut r = lo;
            while r + 4 <= hi {
                for mi in 0..m {
                    let vals = unsafe {
                        gemv_block4_avx2(
                            mat.fmt,
                            mat.codes.as_ptr(),
                            mat.params.as_ptr(),
                            r,
                            nb,
                            x.as_ptr().add(mi * k),
                        )
                    };
                    let base = mi * rows + r;
                    for (i, val) in vals.into_iter().enumerate() {
                        unsafe { yptr.write(base + i, val) };
                    }
                }
                r += 4;
            }
            while r < hi {
                for mi in 0..m {
                    let val = unsafe {
                        gemv_row_avx2(
                            mat.fmt,
                            &mat.codes,
                            &mat.params,
                            r,
                            nb,
                            x.as_ptr().add(mi * k),
                        )
                    };
                    unsafe { yptr.write(mi * rows + r, val) };
                }
                r += 1;
            }
        });
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    pub(super) unsafe fn gemv_batch_avx512(
        mat: &PackedMat,
        x: &[f32],
        m: usize,
        y: &mut [f32],
        pool: &Pool,
    ) {
        let rows = mat.rows;
        let k = mat.k;
        let nb = k / 32;
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            let mut r = lo;
            while r + 4 <= hi {
                for mi in 0..m {
                    let row4 = unsafe {
                        gemv_block4_avx512(
                            mat.fmt,
                            mat.codes.as_ptr(),
                            mat.params.as_ptr(),
                            r,
                            nb,
                            x.as_ptr().add(mi * k),
                        )
                    };
                    unsafe { _mm_storeu_ps(yptr.offset(mi * rows + r), row4) };
                }
                r += 4;
            }
            while r < hi {
                for mi in 0..m {
                    let val = unsafe {
                        gemv_row_avx512(
                            mat.fmt,
                            &mat.codes,
                            &mat.params,
                            r,
                            nb,
                            x.as_ptr().add(mi * k),
                        )
                    };
                    unsafe { yptr.write(mi * rows + r, val) };
                }
                r += 1;
            }
        });
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn gemv_avx2(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
        let rows = mat.rows;
        let nb = mat.k / 32;
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            let mut r = lo;
            while r + 4 <= hi {
                let vals = unsafe {
                    gemv_block4_avx2(
                        mat.fmt,
                        mat.codes.as_ptr(),
                        mat.params.as_ptr(),
                        r,
                        nb,
                        x.as_ptr(),
                    )
                };
                for (i, val) in vals.into_iter().enumerate() {
                    unsafe { yptr.write(r + i, val) };
                }
                r += 4;
            }
            while r < hi {
                let val = unsafe {
                    gemv_row_avx2(mat.fmt, &mat.codes, &mat.params, r, nb, x.as_ptr())
                };
                unsafe { yptr.write(r, val) };
                r += 1;
            }
        });
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    unsafe fn gemv_row_avx512(
        fmt: WeightFmt,
        codes: &[u8],
        params: &[u8],
        r: usize,
        nb: usize,
        x: *const f32,
    ) -> f32 {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        match fmt {
            WeightFmt::Q4_0 | WeightFmt::Q4_1 => {
                let mask = _mm_set1_epi8(0x0F);
                for kb in 0..nb {
                    let q = unsafe {
                        _mm_loadu_si128(
                            codes.as_ptr().add((r * nb + kb) * 16) as *const __m128i
                        )
                    };
                    let lo = _mm_and_si128(q, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                    let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo));
                    let f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi));
                    let (w0, w1) = if fmt == WeightFmt::Q4_0 {
                        let d = unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 2) };
                        let dv = _mm512_set1_ps(d);
                        let off = _mm512_set1_ps(-8.0 * d);
                        (
                            _mm512_fmadd_ps(f0, dv, off),
                            _mm512_fmadd_ps(f1, dv, off),
                        )
                    } else {
                        let d = unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 4) };
                        let m =
                            unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 4 + 2) };
                        let dv = _mm512_set1_ps(d);
                        let mv = _mm512_set1_ps(m);
                        (
                            _mm512_fmadd_ps(f0, dv, mv),
                            _mm512_fmadd_ps(f1, dv, mv),
                        )
                    };
                    let xb = unsafe { x.add(kb * 32) };
                    let x0 = unsafe { _mm512_loadu_ps(xb) };
                    let x1 = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc0 = _mm512_fmadd_ps(w0, x0, acc0);
                    acc1 = _mm512_fmadd_ps(w1, x1, acc1);
                }
            }
            WeightFmt::Q5_0 => {
                let mut w = [0.0f32; 32];
                for kb in 0..nb {
                    unsafe { dequant_block_avx512(fmt, codes, params, r * nb + kb, &mut w) };
                    let xb = unsafe { x.add(kb * 32) };
                    let wv = unsafe { _mm512_loadu_ps(w.as_ptr()) };
                    let xv = unsafe { _mm512_loadu_ps(xb) };
                    acc0 = _mm512_fmadd_ps(wv, xv, acc0);
                    let wv = unsafe { _mm512_loadu_ps(w.as_ptr().add(16)) };
                    let xv = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc1 = _mm512_fmadd_ps(wv, xv, acc1);
                }
            }
            WeightFmt::Q8_0 => {
                for kb in 0..nb {
                    let d = unsafe { rd_f16(params.as_ptr(), (r * nb + kb) * 2) };
                    let dv = _mm512_set1_ps(d);
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 32) };
                    let xb = unsafe { x.add(kb * 32) };
                    for g in 0..2 {
                        let b = unsafe { _mm_loadu_si128(src.add(g * 16) as *const __m128i) };
                        let f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), dv);
                        let xv = unsafe { _mm512_loadu_ps(xb.add(g * 16)) };
                        if g == 0 {
                            acc0 = _mm512_fmadd_ps(f, xv, acc0);
                        } else {
                            acc1 = _mm512_fmadd_ps(f, xv, acc1);
                        }
                    }
                }
            }
            WeightFmt::F16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    let bits = unsafe { _mm256_loadu_si256(src as *const __m256i) };
                    let f = _mm512_cvtph_ps(bits);
                    let xv = unsafe { _mm512_loadu_ps(xb) };
                    acc0 = _mm512_fmadd_ps(f, xv, acc0);
                    let bits = unsafe { _mm256_loadu_si256(src.add(32) as *const __m256i) };
                    let f = _mm512_cvtph_ps(bits);
                    let xv = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc1 = _mm512_fmadd_ps(f, xv, acc1);
                }
            }
            WeightFmt::Bf16 => {
                for kb in 0..nb {
                    let src = unsafe { codes.as_ptr().add((r * nb + kb) * 64) };
                    let xb = unsafe { x.add(kb * 32) };
                    let bits = unsafe { _mm256_loadu_si256(src as *const __m256i) };
                    let i32v = _mm512_cvtepu16_epi32(bits);
                    let f = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                    let xv = unsafe { _mm512_loadu_ps(xb) };
                    acc0 = _mm512_fmadd_ps(f, xv, acc0);
                    let bits = unsafe { _mm256_loadu_si256(src.add(32) as *const __m256i) };
                    let i32v = _mm512_cvtepu16_epi32(bits);
                    let f = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(i32v));
                    let xv = unsafe { _mm512_loadu_ps(xb.add(16)) };
                    acc1 = _mm512_fmadd_ps(f, xv, acc1);
                }
            }
        }
        _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    pub(super) unsafe fn gemv_avx512(mat: &PackedMat, x: &[f32], y: &mut [f32], pool: &Pool) {
        let rows = mat.rows;
        let nb = mat.k / 32;
        let yptr = SyncPtr(y.as_mut_ptr());
        let threads = pool.threads();
        let chunk = rows.div_ceil(threads);
        pool.run(&|worker| {
            let lo = worker * chunk;
            let hi = (lo + chunk).min(rows);
            let mut r = lo;
            while r + 4 <= hi {
                let row4 = unsafe {
                    gemv_block4_avx512(
                        mat.fmt,
                        mat.codes.as_ptr(),
                        mat.params.as_ptr(),
                        r,
                        nb,
                        x.as_ptr(),
                    )
                };
                unsafe { _mm_storeu_ps(yptr.offset(r), row4) };
                r += 4;
            }
            while r < hi {
                let val = unsafe {
                    gemv_row_avx512(mat.fmt, &mat.codes, &mat.params, r, nb, x.as_ptr())
                };
                unsafe { yptr.write(r, val) };
                r += 1;
            }
        });
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp256_ps(x: __m256) -> __m256 {
        let x = _mm256_min_ps(
            _mm256_max_ps(x, _mm256_set1_ps(-88.0)),
            _mm256_set1_ps(88.0),
        );
        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm256_set1_ps(0.693359375);
        let ln2_lo = _mm256_set1_ps(-2.12194440e-4);
        let n = _mm256_round_ps::<8>(_mm256_mul_ps(x, log2e));
        let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
        let mut p = _mm256_set1_ps(1.0 / 720.0);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        let ni = _mm256_cvtps_epi32(n);
        let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
            23,
        ));
        _mm256_mul_ps(p, pow2n)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn silu256_ps(x: __m256) -> __m256 {
        let denom = _mm256_add_ps(
            _mm256_set1_ps(1.0),
            unsafe { exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), x)) },
        );
        _mm256_div_ps(x, denom)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn sigmoid256_ps(x: __m256) -> __m256 {
        let denom = _mm256_add_ps(
            _mm256_set1_ps(1.0),
            unsafe { exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), x)) },
        );
        _mm256_div_ps(_mm256_set1_ps(1.0), denom)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn rms_norm_row_avx2(
        src: *const f32,
        dst: *mut f32,
        dim: usize,
        w: *const f32,
        eps: f32,
    ) {
        let mut ss = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= dim {
            let v = unsafe { _mm256_loadu_ps(src.add(i)) };
            ss = _mm256_fmadd_ps(v, v, ss);
            i += 8;
        }
        let mut sum = unsafe { hsum256(ss) };
        while i < dim {
            let v = unsafe { *src.add(i) };
            sum += v * v;
            i += 1;
        }
        let scale = (sum / dim as f32 + eps).sqrt().recip();
        let sv = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= dim {
            let v = unsafe { _mm256_loadu_ps(src.add(i)) };
            let wv = unsafe { _mm256_loadu_ps(w.add(i)) };
            let r = _mm256_mul_ps(_mm256_mul_ps(v, sv), wv);
            unsafe { _mm256_storeu_ps(dst.add(i), r) };
            i += 8;
        }
        while i < dim {
            let v = unsafe { *src.add(i) };
            unsafe { *dst.add(i) = v * scale * *w.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn add_scaled_bias_norm_row_avx2(
        h: *mut f32,
        out: *const f32,
        bias: *const f32,
        w: *const f32,
        dst: *mut f32,
        n: usize,
        scale: f32,
        eps: f32,
    ) {
        let sv = _mm256_set1_ps(scale);
        let mut ss = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let hv = unsafe { _mm256_loadu_ps(h.add(i)) };
            let ov = unsafe { _mm256_loadu_ps(out.add(i)) };
            let bv = unsafe { _mm256_loadu_ps(bias.add(i)) };
            let r = _mm256_fmadd_ps(sv, _mm256_add_ps(ov, bv), hv);
            unsafe { _mm256_storeu_ps(h.add(i), r) };
            ss = _mm256_fmadd_ps(r, r, ss);
            i += 8;
        }
        let mut sum = unsafe { hsum256(ss) };
        while i < n {
            let v = unsafe { *h.add(i) };
            let r = v + scale * (unsafe { *out.add(i) } + unsafe { *bias.add(i) });
            unsafe { *h.add(i) = r };
            sum += r * r;
            i += 1;
        }
        let nscale = (sum / n as f32 + eps).sqrt().recip();
        let nsv = _mm256_set1_ps(nscale);
        let mut i = 0usize;
        while i + 8 <= n {
            let hv = unsafe { _mm256_loadu_ps(h.add(i)) };
            let wv = unsafe { _mm256_loadu_ps(w.add(i)) };
            let r = _mm256_mul_ps(_mm256_mul_ps(hv, nsv), wv);
            unsafe { _mm256_storeu_ps(dst.add(i), r) };
            i += 8;
        }
        while i < n {
            let v = unsafe { *h.add(i) };
            unsafe { *dst.add(i) = v * nscale * *w.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn swiglu_row_avx2(
        gu: *const f32,
        bias: *const f32,
        act: *mut f32,
        inter: usize,
    ) {
        let mut i = 0usize;
        while i + 8 <= inter {
            let g = _mm256_add_ps(
                unsafe { _mm256_loadu_ps(gu.add(i)) },
                unsafe { _mm256_loadu_ps(bias.add(i)) },
            );
            let u = _mm256_add_ps(
                unsafe { _mm256_loadu_ps(gu.add(inter + i)) },
                unsafe { _mm256_loadu_ps(bias.add(inter + i)) },
            );
            let r = _mm256_mul_ps(unsafe { silu256_ps(g) }, u);
            unsafe { _mm256_storeu_ps(act.add(i), r) };
            i += 8;
        }
        while i < inter {
            let g = unsafe { *gu.add(i) } + unsafe { *bias.add(i) };
            let u = unsafe { *gu.add(inter + i) } + unsafe { *bias.add(inter + i) };
            unsafe { *act.add(i) = silu_f32(g) * u };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn glu_row_avx2(
        gu: *const f32,
        bias: *const f32,
        out: *mut f32,
        d: usize,
    ) {
        let mut i = 0usize;
        while i + 8 <= d {
            let a = _mm256_add_ps(
                unsafe { _mm256_loadu_ps(gu.add(i)) },
                unsafe { _mm256_loadu_ps(bias.add(i)) },
            );
            let b = _mm256_add_ps(
                unsafe { _mm256_loadu_ps(gu.add(d + i)) },
                unsafe { _mm256_loadu_ps(bias.add(d + i)) },
            );
            let r = _mm256_mul_ps(a, unsafe { sigmoid256_ps(b) });
            unsafe { _mm256_storeu_ps(out.add(i), r) };
            i += 8;
        }
        while i < d {
            let a = unsafe { *gu.add(i) } + unsafe { *bias.add(i) };
            let b = unsafe { *gu.add(d + i) } + unsafe { *bias.add(d + i) };
            unsafe { *out.add(i) = a * sigmoid_f32(b) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_bias_row_avx2(
        x: *mut f32,
        bias: *const f32,
        n: usize,
    ) {
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_add_ps(
                unsafe { _mm256_loadu_ps(x.add(i)) },
                unsafe { _mm256_loadu_ps(bias.add(i)) },
            );
            unsafe { _mm256_storeu_ps(x.add(i), silu256_ps(v)) };
            i += 8;
        }
        while i < n {
            let v = unsafe { *x.add(i) } + unsafe { *bias.add(i) };
            unsafe { *x.add(i) = silu_f32(v) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn depthwise_conv9_row_avx2(
        glu: *const f32,
        out: *mut f32,
        ti: usize,
        t: usize,
        d: usize,
        w_t: *const f32,
        bias: *const f32,
    ) {
        let mut c = 0usize;
        while c + 8 <= d {
            let mut acc = unsafe { _mm256_loadu_ps(bias.add(c)) };
            for k in 0..9 {
                let it = ti as isize + k as isize - 4;
                if it >= 0 && it < t as isize {
                    let g = unsafe { _mm256_loadu_ps(glu.add(it as usize * d + c)) };
                    let wv = unsafe { _mm256_loadu_ps(w_t.add(k * d + c)) };
                    acc = _mm256_fmadd_ps(wv, g, acc);
                }
            }
            unsafe { _mm256_storeu_ps(out.add(c), silu256_ps(acc)) };
            c += 8;
        }
        while c < d {
            let mut s = unsafe { *bias.add(c) };
            for k in 0..9 {
                let it = ti as isize + k as isize - 4;
                if it >= 0 && it < t as isize {
                    s += unsafe { *w_t.add(k * d + c) }
                        * unsafe { *glu.add(it as usize * d + c) };
                }
            }
            unsafe { *out.add(c) = silu_f32(s) };
            c += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn conv0_pos_avx2(
        patch: &[f32; 9],
        w_t: *const f32,
        bias: *const f32,
        out: *mut f32,
        channels: usize,
    ) {
        let p0 = _mm256_set1_ps(patch[0]);
        let p1 = _mm256_set1_ps(patch[1]);
        let p2 = _mm256_set1_ps(patch[2]);
        let p3 = _mm256_set1_ps(patch[3]);
        let p4 = _mm256_set1_ps(patch[4]);
        let p5 = _mm256_set1_ps(patch[5]);
        let p6 = _mm256_set1_ps(patch[6]);
        let p7 = _mm256_set1_ps(patch[7]);
        let p8 = _mm256_set1_ps(patch[8]);
        let mut c = 0usize;
        while c + 16 <= channels {
            let mut a0 = unsafe { _mm256_loadu_ps(bias.add(c)) };
            let mut a1 = unsafe { _mm256_loadu_ps(bias.add(c + 8)) };
            macro_rules! tap {
                ($k:expr, $pv:expr) => {{
                    let w0 = unsafe { _mm256_loadu_ps(w_t.add($k * channels + c)) };
                    let w1 = unsafe { _mm256_loadu_ps(w_t.add($k * channels + c + 8)) };
                    a0 = _mm256_fmadd_ps(w0, $pv, a0);
                    a1 = _mm256_fmadd_ps(w1, $pv, a1);
                }};
            }
            tap!(0, p0);
            tap!(1, p1);
            tap!(2, p2);
            tap!(3, p3);
            tap!(4, p4);
            tap!(5, p5);
            tap!(6, p6);
            tap!(7, p7);
            tap!(8, p8);
            unsafe {
                _mm256_storeu_ps(out.add(c), silu256_ps(a0));
                _mm256_storeu_ps(out.add(c + 8), silu256_ps(a1));
            }
            c += 16;
        }
        while c < channels {
            let mut acc = unsafe { *bias.add(c) };
            for k in 0..9 {
                acc += unsafe { *w_t.add(k * channels + c) } * patch[k];
            }
            unsafe { *out.add(c) = silu_f32(acc) };
            c += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dw_conv_pos_avx2(
        inp: *const f32,
        out: *mut f32,
        to: usize,
        fo: usize,
        t_in: usize,
        f_in: usize,
        channels: usize,
        w_t: *const f32,
        bias: *const f32,
    ) {
        let mut c = 0usize;
        while c + 16 <= channels {
            let mut a0 = unsafe { _mm256_loadu_ps(bias.add(c)) };
            let mut a1 = unsafe { _mm256_loadu_ps(bias.add(c + 8)) };
            for kt in 0..3 {
                let it = to as isize * 2 + kt as isize - 1;
                if it < 0 || it >= t_in as isize {
                    continue;
                }
                let it = it as usize;
                for kf in 0..3 {
                    let jf = fo as isize * 2 + kf as isize - 1;
                    if jf < 0 || jf >= f_in as isize {
                        continue;
                    }
                    let jf = jf as usize;
                    let k = kt * 3 + kf;
                    let src = unsafe { inp.add((it * f_in + jf) * channels + c) };
                    let w0 = unsafe { _mm256_loadu_ps(w_t.add(k * channels + c)) };
                    let w1 = unsafe { _mm256_loadu_ps(w_t.add(k * channels + c + 8)) };
                    let x0 = unsafe { _mm256_loadu_ps(src) };
                    let x1 = unsafe { _mm256_loadu_ps(src.add(8)) };
                    a0 = _mm256_fmadd_ps(w0, x0, a0);
                    a1 = _mm256_fmadd_ps(w1, x1, a1);
                }
            }
            unsafe {
                _mm256_storeu_ps(out.add(c), a0);
                _mm256_storeu_ps(out.add(c + 8), a1);
            }
            c += 16;
        }
        while c < channels {
            let mut acc = unsafe { *bias.add(c) };
            for kt in 0..3 {
                let it = to as isize * 2 + kt as isize - 1;
                if it < 0 || it >= t_in as isize {
                    continue;
                }
                let it = it as usize;
                for kf in 0..3 {
                    let jf = fo as isize * 2 + kf as isize - 1;
                    if jf < 0 || jf >= f_in as isize {
                        continue;
                    }
                    let jf = jf as usize;
                    let k = kt * 3 + kf;
                    acc += unsafe { *w_t.add(k * channels + c) }
                        * unsafe { *inp.add((it * f_in + jf) * channels + c) };
                }
            }
            unsafe { *out.add(c) = acc };
            c += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn attn_head_avx2(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        t: usize,
        dh: usize,
        out: *mut f32,
        weights: *mut f32,
        store_weights: bool,
    ) {
        let mut scores = vec![0.0f32; t];
        let mut max_s = f32::NEG_INFINITY;
        let mut tk = 0usize;
        while tk + 4 <= t {
            let k0 = unsafe { k.add(tk * dh) };
            let k1 = unsafe { k0.add(dh) };
            let k2 = unsafe { k1.add(dh) };
            let k3 = unsafe { k2.add(dh) };
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= dh {
                let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                let q1 = unsafe { _mm256_loadu_ps(q.add(j + 8)) };
                a00 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a00);
                a01 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k0.add(j + 8)) }, a01);
                a10 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k1.add(j)) }, a10);
                a11 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k1.add(j + 8)) }, a11);
                a20 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k2.add(j)) }, a20);
                a21 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k2.add(j + 8)) }, a21);
                a30 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k3.add(j)) }, a30);
                a31 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k3.add(j + 8)) }, a31);
                j += 16;
            }
            while j + 8 <= dh {
                let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                a00 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a00);
                a10 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k1.add(j)) }, a10);
                a20 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k2.add(j)) }, a20);
                a30 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k3.add(j)) }, a30);
                j += 8;
            }
            for (i, val) in [
                unsafe { hsum256(_mm256_add_ps(a00, a01)) },
                unsafe { hsum256(_mm256_add_ps(a10, a11)) },
                unsafe { hsum256(_mm256_add_ps(a20, a21)) },
                unsafe { hsum256(_mm256_add_ps(a30, a31)) },
            ]
            .into_iter()
            .enumerate()
            {
                scores[tk + i] = val;
                if val > max_s {
                    max_s = val;
                }
            }
            tk += 4;
        }
        while tk < t {
            let k0 = unsafe { k.add(tk * dh) };
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= dh {
                let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                let q1 = unsafe { _mm256_loadu_ps(q.add(j + 8)) };
                a0 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a0);
                a1 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k0.add(j + 8)) }, a1);
                j += 16;
            }
            while j + 8 <= dh {
                let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                a0 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a0);
                j += 8;
            }
            let val = unsafe { hsum256(_mm256_add_ps(a0, a1)) };
            scores[tk] = val;
            if val > max_s {
                max_s = val;
            }
            tk += 1;
        }
        let maxv = _mm256_set1_ps(max_s);
        let mut z = 0.0f32;
        let mut si = 0usize;
        while si + 8 <= t {
            let v = unsafe { _mm256_loadu_ps(scores.as_ptr().add(si)) };
            let w = unsafe { exp256_ps(_mm256_sub_ps(v, maxv)) };
            unsafe { _mm256_storeu_ps(scores.as_mut_ptr().add(si), w) };
            z += unsafe { hsum256(w) };
            si += 8;
        }
        while si < t {
            let w = (scores[si] - max_s).exp();
            scores[si] = w;
            z += w;
            si += 1;
        }
        let inv = 1.0 / z;
        if store_weights {
            for p in 0..t {
                unsafe { *weights.add(p) = scores[p] * inv };
            }
        }
        let mut jb = 0usize;
        while jb + 64 <= dh {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            for (p, &ws) in scores.iter().enumerate() {
                let wv = _mm256_set1_ps(ws * inv);
                let vr = unsafe { v.add(p * dh + jb) };
                a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                a1 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(8)) }, a1);
                a2 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(16)) }, a2);
                a3 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(24)) }, a3);
                a4 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(32)) }, a4);
                a5 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(40)) }, a5);
                a6 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(48)) }, a6);
                a7 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(56)) }, a7);
            }
            for (k, a) in [a0, a1, a2, a3, a4, a5, a6, a7].into_iter().enumerate() {
                unsafe { _mm256_storeu_ps(out.add(jb + k * 8), a) };
            }
            jb += 64;
        }
        while jb + 32 <= dh {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for (p, &ws) in scores.iter().enumerate() {
                let wv = _mm256_set1_ps(ws * inv);
                let vr = unsafe { v.add(p * dh + jb) };
                a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                a1 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(8)) }, a1);
                a2 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(16)) }, a2);
                a3 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(24)) }, a3);
            }
            for (k, a) in [a0, a1, a2, a3].into_iter().enumerate() {
                unsafe { _mm256_storeu_ps(out.add(jb + k * 8), a) };
            }
            jb += 32;
        }
        while jb + 16 <= dh {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            for (p, &ws) in scores.iter().enumerate() {
                let wv = _mm256_set1_ps(ws * inv);
                let vr = unsafe { v.add(p * dh + jb) };
                a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                a1 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(8)) }, a1);
            }
            unsafe { _mm256_storeu_ps(out.add(jb), a0) };
            unsafe { _mm256_storeu_ps(out.add(jb + 8), a1) };
            jb += 16;
        }
        while jb + 8 <= dh {
            let mut a0 = _mm256_setzero_ps();
            for (p, &ws) in scores.iter().enumerate() {
                let wv = _mm256_set1_ps(ws * inv);
                let vr = unsafe { v.add(p * dh + jb) };
                a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
            }
            unsafe { _mm256_storeu_ps(out.add(jb), a0) };
            jb += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn attention_range_avx2(
        q_head: *const f32,
        k_head: *const f32,
        v_head: *const f32,
        out_base: *mut f32,
        out_stride: usize,
        t: usize,
        dh: usize,
        qs: usize,
        qe: usize,
    ) {
        let mut scores = vec![0.0f32; t];
        for tq in qs..qe {
            let q = unsafe { q_head.add(tq * dh) };
            // QK dots, 4 keys at a time (2 accumulators per key).
            let mut max_s = f32::NEG_INFINITY;
            let mut tk = 0usize;
            while tk + 4 <= t {
                let k0 = unsafe { k_head.add(tk * dh) };
                let k1 = unsafe { k0.add(dh) };
                let k2 = unsafe { k1.add(dh) };
                let k3 = unsafe { k2.add(dh) };
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a20 = _mm256_setzero_ps();
                let mut a21 = _mm256_setzero_ps();
                let mut a30 = _mm256_setzero_ps();
                let mut a31 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j + 16 <= dh {
                    let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                    let q1 = unsafe { _mm256_loadu_ps(q.add(j + 8)) };
                    a00 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a00);
                    a01 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k0.add(j + 8)) }, a01);
                    a10 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k1.add(j)) }, a10);
                    a11 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k1.add(j + 8)) }, a11);
                    a20 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k2.add(j)) }, a20);
                    a21 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k2.add(j + 8)) }, a21);
                    a30 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k3.add(j)) }, a30);
                    a31 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k3.add(j + 8)) }, a31);
                    j += 16;
                }
                while j + 8 <= dh {
                    let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                    a00 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a00);
                    a10 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k1.add(j)) }, a10);
                    a20 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k2.add(j)) }, a20);
                    a30 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k3.add(j)) }, a30);
                    j += 8;
                }
                for (i, v) in [
                    unsafe { hsum256(_mm256_add_ps(a00, a01)) },
                    unsafe { hsum256(_mm256_add_ps(a10, a11)) },
                    unsafe { hsum256(_mm256_add_ps(a20, a21)) },
                    unsafe { hsum256(_mm256_add_ps(a30, a31)) },
                ]
                .into_iter()
                .enumerate()
                {
                    scores[tk + i] = v;
                    if v > max_s {
                        max_s = v;
                    }
                }
                tk += 4;
            }
            while tk < t {
                let k0 = unsafe { k_head.add(tk * dh) };
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut j = 0usize;
                while j + 16 <= dh {
                    let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                    let q1 = unsafe { _mm256_loadu_ps(q.add(j + 8)) };
                    a0 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a0);
                    a1 = _mm256_fmadd_ps(q1, unsafe { _mm256_loadu_ps(k0.add(j + 8)) }, a1);
                    j += 16;
                }
                while j + 8 <= dh {
                    let q0 = unsafe { _mm256_loadu_ps(q.add(j)) };
                    a0 = _mm256_fmadd_ps(q0, unsafe { _mm256_loadu_ps(k0.add(j)) }, a0);
                    j += 8;
                }
                let v = unsafe { hsum256(_mm256_add_ps(a0, a1)) };
                scores[tk] = v;
                if v > max_s {
                    max_s = v;
                }
                tk += 1;
            }
            // Softmax weights (vectorized exp).
            let maxv = _mm256_set1_ps(max_s);
            let mut z = 0.0f32;
            let mut si = 0usize;
            while si + 8 <= t {
                let v = unsafe { _mm256_loadu_ps(scores.as_ptr().add(si)) };
                let w = unsafe { exp256_ps(_mm256_sub_ps(v, maxv)) };
                unsafe { _mm256_storeu_ps(scores.as_mut_ptr().add(si), w) };
                z += unsafe { hsum256(w) };
                si += 8;
            }
            while si < t {
                let w = (scores[si] - max_s).exp();
                scores[si] = w;
                z += w;
                si += 1;
            }
            let inv = 1.0 / z;
            let out_row = unsafe { out_base.add(tq * out_stride) };
            // Weighted V sum, 64/32/16/8 floats per sweep.
            let mut jb = 0usize;
            while jb + 64 <= dh {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a5 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();
                let mut a7 = _mm256_setzero_ps();
                for (tk, &w) in scores.iter().enumerate() {
                    let wv = _mm256_set1_ps(w);
                    let vr = unsafe { v_head.add(tk * dh + jb) };
                    a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                    a1 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(8)) }, a1);
                    a2 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(16)) }, a2);
                    a3 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(24)) }, a3);
                    a4 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(32)) }, a4);
                    a5 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(40)) }, a5);
                    a6 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(48)) }, a6);
                    a7 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(56)) }, a7);
                }
                let iv = _mm256_set1_ps(inv);
                for (k, a) in [a0, a1, a2, a3, a4, a5, a6, a7].into_iter().enumerate() {
                    unsafe { _mm256_storeu_ps(out_row.add(jb + k * 8), _mm256_mul_ps(a, iv)) };
                }
                jb += 64;
            }
            while jb + 32 <= dh {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                for (tk, &w) in scores.iter().enumerate() {
                    let wv = _mm256_set1_ps(w);
                    let vr = unsafe { v_head.add(tk * dh + jb) };
                    a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                    a1 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(8)) }, a1);
                    a2 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(16)) }, a2);
                    a3 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(24)) }, a3);
                }
                let iv = _mm256_set1_ps(inv);
                for (k, a) in [a0, a1, a2, a3].into_iter().enumerate() {
                    unsafe { _mm256_storeu_ps(out_row.add(jb + k * 8), _mm256_mul_ps(a, iv)) };
                }
                jb += 32;
            }
            while jb + 16 <= dh {
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                for (tk, &w) in scores.iter().enumerate() {
                    let wv = _mm256_set1_ps(w);
                    let vr = unsafe { v_head.add(tk * dh + jb) };
                    a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                    a1 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr.add(8)) }, a1);
                }
                let iv = _mm256_set1_ps(inv);
                unsafe { _mm256_storeu_ps(out_row.add(jb), _mm256_mul_ps(a0, iv)) };
                unsafe { _mm256_storeu_ps(out_row.add(jb + 8), _mm256_mul_ps(a1, iv)) };
                jb += 16;
            }
            while jb + 8 <= dh {
                let mut a0 = _mm256_setzero_ps();
                for (tk, &w) in scores.iter().enumerate() {
                    let wv = _mm256_set1_ps(w);
                    let vr = unsafe { v_head.add(tk * dh + jb) };
                    a0 = _mm256_fmadd_ps(wv, unsafe { _mm256_loadu_ps(vr) }, a0);
                }
                let iv = _mm256_set1_ps(inv);
                unsafe { _mm256_storeu_ps(out_row.add(jb), _mm256_mul_ps(a0, iv)) };
                jb += 8;
            }
        }
    }

    include!("avx512.rs");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cohere_asr::{
        quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows,
    };
    use half::{bf16, f16};

    fn dequant_naive(mat: &PackedMat, row: usize, k: usize) -> Vec<f32> {
        let nb = k / 32;
        let mut out = vec![0.0f32; k];
        for b in 0..nb {
            let mut block = [0.0f32; 32];
            dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, row * nb + b, &mut block);
            out[b * 32..(b + 1) * 32].copy_from_slice(&block);
        }
        out
    }

    fn bytes_from_f32_weights(data: &[f32], fmt: WeightFmt) -> Vec<u8> {
        match fmt {
            WeightFmt::F16 => data
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                .collect(),
            WeightFmt::Bf16 => data
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn packed_sizes_match_existing_quantizers() {
        let (rows, k) = (5usize, 64usize);
        let data: Vec<f32> = (0..rows * k)
            .map(|i| ((i as f32) * 0.37).sin() * 1.7)
            .collect();
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
        ] {
            let (codes, params) = match fmt {
                WeightFmt::Q4_0 => {
                    let (c, p) = quantize_q4_0_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q4_1 => {
                    let (c, p) = quantize_q4_1_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q5_0 => {
                    let (c, p) = quantize_q5_0_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q8_0 => {
                    let (c, p) = quantize_q8_0_rows(&data, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                _ => unreachable!(),
            };
            let (a, b) = packed_sizes(fmt, rows, k);
            assert_eq!(a, codes.len(), "{fmt:?} codes size");
            assert_eq!(b, params.len(), "{fmt:?} params size");
        }
        assert_eq!(packed_sizes(WeightFmt::F16, rows, k), (rows * k * 2, 0));
        assert_eq!(packed_sizes(WeightFmt::Bf16, rows, k), (rows * k * 2, 0));
    }

    #[test]
    fn scalar_dequant_matches_ggml_formula() {
        // Q4_0 and Q4_1 share nibble packing: low nibble = weight j, high nibble = weight j+16.
        let q0: Vec<u8> = (0..16).map(|j| j as u8).collect();
        let q1: Vec<u8> = (0..16).map(|j| ((j + 5) % 16) as u8).collect();
        let mut codes = vec![0u8; 16];
        for j in 0..16 {
            codes[j] = q0[j] | (q1[j] << 4);
        }

        let d = f16::from_f32(0.5);
        let params = d.to_bits().to_le_bytes().to_vec();
        let mut out = [0.0f32; 32];
        dequant_block_scalar(WeightFmt::Q4_0, &codes, &params, 0, &mut out);
        for j in 0..16 {
            assert!((out[j] - (q0[j] as f32 - 8.0) * 0.5).abs() < 1e-6, "q4_0 lo {j}");
            assert!((out[j + 16] - (q1[j] as f32 - 8.0) * 0.5).abs() < 1e-6, "q4_0 hi {j}");
        }

        let d41 = f16::from_f32(0.25);
        let m41 = f16::from_f32(-1.0);
        let mut params41 = Vec::new();
        params41.extend_from_slice(&d41.to_bits().to_le_bytes());
        params41.extend_from_slice(&m41.to_bits().to_le_bytes());
        dequant_block_scalar(WeightFmt::Q4_1, &codes, &params41, 0, &mut out);
        for j in 0..16 {
            assert!((out[j] - (q0[j] as f32 * 0.25 - 1.0)).abs() < 1e-6, "q4_1 lo {j}");
            assert!((out[j + 16] - (q1[j] as f32 * 0.25 - 1.0)).abs() < 1e-6, "q4_1 hi {j}");
        }

        // Q5_0: low nibbles plus one high bit per weight from qh, signed range -16..15.
        let lo0: Vec<u8> = (0..16).map(|j| (j % 16) as u8).collect();
        let lo1: Vec<u8> = (0..16).map(|j| ((j + 3) % 16) as u8).collect();
        let hi0: Vec<u8> = (0..16).map(|j| (j % 2) as u8).collect();
        let hi1: Vec<u8> = (0..16).map(|j| ((j + 1) % 2) as u8).collect();
        let mut codes50 = vec![0u8; 16];
        let mut qh = 0u32;
        for j in 0..16 {
            codes50[j] = lo0[j] | (lo1[j] << 4);
            qh |= (hi0[j] as u32) << j;
            qh |= (hi1[j] as u32) << (j + 16);
        }
        let d50 = f16::from_f32(0.125);
        let mut params50 = Vec::new();
        params50.extend_from_slice(&d50.to_bits().to_le_bytes());
        params50.extend_from_slice(&((qh & 0xFFFF) as u16).to_le_bytes());
        params50.extend_from_slice(&((qh >> 16) as u16).to_le_bytes());
        dequant_block_scalar(WeightFmt::Q5_0, &codes50, &params50, 0, &mut out);
        for j in 0..16 {
            let e0 = (lo0[j] as f32 + 16.0 * hi0[j] as f32 - 16.0) * 0.125;
            let e1 = (lo1[j] as f32 + 16.0 * hi1[j] as f32 - 16.0) * 0.125;
            assert!((out[j] - e0).abs() < 1e-6, "q5_0 lo {j}");
            assert!((out[j + 16] - e1).abs() < 1e-6, "q5_0 hi {j}");
        }

        let q8: Vec<i8> = (0..32).map(|i| i as i8 - 16).collect();
        let codes8: Vec<u8> = q8.iter().map(|&v| v as u8).collect();
        let d8 = f16::from_f32(0.5);
        let params8 = d8.to_bits().to_le_bytes().to_vec();
        dequant_block_scalar(WeightFmt::Q8_0, &codes8, &params8, 0, &mut out);
        for i in 0..32 {
            assert!((out[i] - q8[i] as f32 * 0.5).abs() < 1e-6, "q8_0 {i}");
        }

        let vals16: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.0).collect();
        let bits16 = bytes_from_f32_weights(&vals16, WeightFmt::F16);
        dequant_block_scalar(WeightFmt::F16, &bits16, &[], 0, &mut out);
        for i in 0..32 {
            assert!((out[i] - vals16[i]).abs() < 1e-3, "f16 {i}");
        }
        let bitsbf = bytes_from_f32_weights(&vals16, WeightFmt::Bf16);
        dequant_block_scalar(WeightFmt::Bf16, &bitsbf, &[], 0, &mut out);
        for i in 0..32 {
            assert!((out[i] - vals16[i]).abs() < 0.02, "bf16 {i}");
        }
    }

    #[test]
    fn scalar_gemm_and_gemv_match_naive_dot() {
        let (rows, k, m) = (9usize, 96usize, 3usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 64.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) / 48.0)
            .collect();
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let (codes, params) = match fmt {
                WeightFmt::Q4_0 => {
                    let (c, p) = quantize_q4_0_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q4_1 => {
                    let (c, p) = quantize_q4_1_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q5_0 => {
                    let (c, p) = quantize_q5_0_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::Q8_0 => {
                    let (c, p) = quantize_q8_0_rows(&w, rows, k);
                    (c, bytemuck::cast_slice::<u16, u8>(&p).to_vec())
                }
                WeightFmt::F16 | WeightFmt::Bf16 => (bytes_from_f32_weights(&w, fmt), Vec::new()),
            };
            let mat = PackedMat { codes, params, rows, k, fmt };
            let mut y = vec![0.0f32; m * rows];
            gemm_scalar(&mat, &x, m, &mut y);
            for t in 0..m {
                for r in 0..rows {
                    let row = dequant_naive(&mat, r, k);
                    let mut expect = 0.0f64;
                    for j in 0..k {
                        expect += row[j] as f64 * x[t * k + j] as f64;
                    }
                    let tol = 1e-3 * expect.abs().max(1.0);
                    assert!(
                        (y[t * rows + r] as f64 - expect).abs() <= tol,
                        "{fmt:?} gemm t={t} r={r}: got {} expect {expect}",
                        y[t * rows + r]
                    );
                }
            }
            let mut y1 = vec![0.0f32; rows];
            gemv_scalar(&mat, &x[..k], &mut y1);
            for r in 0..rows {
                assert!(
                    (y1[r] - y[r]).abs() < 1e-5,
                    "{fmt:?} gemv != gemm row 0 at r={r}: {} vs {}",
                    y1[r],
                    y[r]
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn hybrid_affinity() {
        let cache = |cpu: usize| Some(cpu < 12);
        assert_eq!(l3_budget("0-15", cache), Some(12));
        assert_eq!(l3_budget("0,4-6,12-15", cache), Some(4));
        assert_eq!(l3_budget("12-15", cache), None);
        assert_eq!(l3_budget("0-3", cache), None);
        assert_eq!(l3_budget("1,3-5", |_| None), None);
        assert_eq!(l3_budget("invalid", cache), None);
    }

    #[test]
    fn resolve_simd_and_threads_parse() {
        assert_eq!(SimdPath::resolve(Some("scalar")).unwrap(), SimdPath::Scalar);
        assert!(SimdPath::resolve(Some("bogus")).is_err());
        assert_eq!(SimdPath::resolve(None).unwrap(), SimdPath::detect_best());
        #[cfg(target_arch = "x86_64")]
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("f16c"))
        {
            assert!(SimdPath::resolve(Some("avx512")).is_err());
        }
        assert!(resolve_threads(Some("0")).is_err());
        assert_eq!(resolve_threads(Some("3")).unwrap(), 3);
        assert!(resolve_threads(None).unwrap() >= 1);
        assert_eq!(resolve_threads(None).unwrap(), default_thread_count());
    }

    fn make_mat_for_test(fmt: WeightFmt, rows: usize, k: usize, data: &[f32]) -> PackedMat {
        match fmt {
            WeightFmt::Q4_0 => {
                let (c, p) = quantize_q4_0_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::Q4_1 => {
                let (c, p) = quantize_q4_1_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::Q5_0 => {
                let (c, p) = quantize_q5_0_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::Q8_0 => {
                let (c, p) = quantize_q8_0_rows(data, rows, k);
                PackedMat { codes: c, params: bytemuck::cast_slice::<u16, u8>(&p).to_vec(), rows, k, fmt }
            }
            WeightFmt::F16 | WeightFmt::Bf16 => {
                PackedMat { codes: bytes_from_f32_weights(data, fmt), params: Vec::new(), rows, k, fmt }
            }
        }
    }

    #[test]
    fn dequant_block_simd_matches_scalar() {
        let rows = 1usize;
        let k = 64usize;
        let data: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 29 + 7) % 53) as f32 / 53.0 - 0.45) * 1.3)
            .collect();
        let paths: Vec<SimdPath> = {
            let mut v = vec![SimdPath::Scalar];
            if SimdPath::resolve(Some("avx2")).is_ok() {
                v.push(SimdPath::Avx2);
            }
            if SimdPath::resolve(Some("avx512")).is_ok() {
                v.push(SimdPath::Avx512);
            }
            v
        };
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let mat = make_mat_for_test(fmt, rows, k, &data);
            let mut expected = [0.0f32; 32];
            dequant_block_scalar(mat.fmt, &mat.codes, &mat.params, 0, &mut expected);
            for path in &paths {
                let mut got = [0.0f32; 32];
                dequant_block(fmt, &mat.codes, &mat.params, 0, &mut got, *path);
                for i in 0..32 {
                    assert!(
                        (got[i] - expected[i]).abs() < 1e-6,
                        "{fmt:?} {path:?} idx {i}: {} vs {}",
                        got[i],
                        expected[i]
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_gemv_simd_match_scalar() {
        use crate::cohere_asr_cpu::pool::Pool;
        let (rows, k) = (33usize, 96usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 41 + 17) % 113) as f32 - 56.0) / 80.0)
            .collect();
        let max_m = 17usize;
        let x: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 59 + 3) % 103) as f32 - 51.0) / 70.0)
            .collect();
        let pool = Pool::new(4).unwrap();
        let mut paths = vec![SimdPath::Scalar];
        if SimdPath::resolve(Some("avx2")).is_ok() {
            paths.push(SimdPath::Avx2);
        }
        if SimdPath::resolve(Some("avx512")).is_ok() {
            paths.push(SimdPath::Avx512);
        }
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let mat = make_mat_for_test(fmt, rows, k, &w);
            for m in [1usize, 3, 17] {
                let mut expected = vec![0.0f32; m * rows];
                gemm_scalar(&mat, &x[..m * k], m, &mut expected);
                let mut expected_v = vec![0.0f32; rows];
                gemv_scalar(&mat, &x[..k], &mut expected_v);
                for path in &paths {
                    let mut got = vec![0.0f32; m * rows];
                    gemm(&mat, &x[..m * k], m, &mut got, *path, &pool);
                    for i in 0..got.len() {
                        let tol = 1e-3 * expected[i].abs().max(1.0);
                        assert!(
                            (got[i] - expected[i]).abs() <= tol,
                            "{fmt:?} {path:?} m={m} idx={i}: {} vs {}",
                            got[i],
                            expected[i]
                        );
                    }
                    let mut got_v = vec![0.0f32; rows];
                    gemv(&mat, &x[..k], &mut got_v, *path, &pool);
                    for i in 0..rows {
                        let tol = 1e-3 * expected_v[i].abs().max(1.0);
                        assert!(
                            (got_v[i] - expected_v[i]).abs() <= tol,
                            "{fmt:?} {path:?} gemv idx={i}: {} vs {}",
                            got_v[i],
                            expected_v[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simd_dispatch_uses_pool_threads_safely() {
        use crate::cohere_asr_cpu::pool::Pool;
        let (rows, k, m) = (33usize, 96usize, 17usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) / 70.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 31 + 9) % 83) as f32 - 41.0) / 60.0)
            .collect();
        let mat = make_mat_for_test(WeightFmt::Q4_1, rows, k, &w);
        let mut expected = vec![0.0f32; m * rows];
        gemm_scalar(&mat, &x, m, &mut expected);
        let mut expected_v = vec![0.0f32; rows];
        gemv_scalar(&mat, &x[..k], &mut expected_v);
        let pool = Pool::new(4).unwrap();
        let path = if SimdPath::resolve(Some("avx2")).is_ok() {
            SimdPath::Avx2
        } else {
            SimdPath::Scalar
        };
        for _ in 0..5 {
            let mut y = vec![0.0f32; m * rows];
            gemm(&mat, &x, m, &mut y, path, &pool);
            for i in 0..y.len() {
                assert!((y[i] - expected[i]).abs() < 1e-3 * expected[i].abs().max(1.0));
            }
            let mut yv = vec![0.0f32; rows];
            gemv(&mat, &x[..k], &mut yv, path, &pool);
            for i in 0..rows {
                assert!((yv[i] - expected_v[i]).abs() < 1e-3 * expected_v[i].abs().max(1.0));
            }
        }
    }

    #[test]
    fn vnni_policy() {
        let q4 = WeightFmt::Q4_1;
        let q8 = WeightFmt::Q8_0;
        let choose =
            |mode, full, dec| Vnni::resolve(mode, SimdPath::Avx2, true, full, q4, dec).unwrap();
        assert_eq!(choose(None, false, q4).encoder, EncoderDot::Float);
        assert_eq!(choose(None, true, q8).encoder, EncoderDot::Float);
        assert_eq!(choose(Some("0"), true, q4), Vnni::default());
        assert_eq!(
            Vnni::resolve(None, SimdPath::Scalar, true, true, q4, q4).unwrap(),
            Vnni::default()
        );
        assert_eq!(
            Vnni::resolve(None, SimdPath::Avx2, false, true, q4, q4).unwrap(),
            Vnni::default()
        );
        assert!(Vnni::resolve(Some("bad"), SimdPath::Avx2, true, true, q4, q4).is_err());
        let avx2 = choose(Some("avx2"), false, q4);
        assert_eq!(avx2.encoder, EncoderDot::Avx2);
        assert!(!avx2.decoder);
        assert_eq!(
            choose(None, true, q4).encoder == EncoderDot::Vnni,
            Vnni::unsigned()
        );
        assert_eq!(
            choose(Some("1"), false, q4).encoder == EncoderDot::Vnni,
            Vnni::unsigned()
        );
        assert_eq!(choose(None, true, q8).decoder, Vnni::signed());
        // AVX-512 path: encoder-only VNNI512 when the CPU supports AVX512-VNNI.
        let choose512 = |mode, full, dec| {
            Vnni::resolve(mode, SimdPath::Avx512, true, full, q4, dec).unwrap()
        };
        #[cfg(target_arch = "x86_64")]
        let has512 = std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let has512 = false;
        assert_eq!(choose512(None, false, q4).encoder, EncoderDot::Float);
        assert_eq!(choose512(None, true, q8).encoder, EncoderDot::Float);
        assert_eq!(choose512(Some("0"), true, q4), Vnni::default());
        assert_eq!(choose512(Some("avx2"), true, q4), Vnni::default());
        assert_eq!(
            choose512(None, true, q4).encoder == EncoderDot::Vnni512,
            has512
        );
        assert_eq!(
            choose512(Some("1"), false, q4).encoder == EncoderDot::Vnni512,
            has512
        );
        assert!(!choose512(None, true, q4).decoder);
        assert!(!choose512(Some("1"), true, q4).decoder);
        assert_eq!(choose512(None, false, q4).decoder512, has512);
        assert_eq!(choose512(None, true, q8).decoder512, has512);
        assert_eq!(choose512(Some("decoder"), true, q4).encoder, EncoderDot::Float);
        assert_eq!(choose512(Some("decoder"), true, q4).decoder512, has512);
        assert!(!choose512(None, true, WeightFmt::F16).decoder512);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnni_encoder_avx512_partial_tile() {
        if SimdPath::resolve(Some("avx512")).is_err() || !Vnni::avx512_vnni() {
            return;
        }
        // Rows exercise a partial 16-row output tile; m exercises full and
        // partial 64-frame sub-batches.
        let (m, rows, k) = (130, 35, 96);
        let w: Vec<_> = (0..rows * k)
            .map(|i| ((i * 31 % 113) as f32 - 56.) / 80.)
            .collect();
        let mut x: Vec<_> = (0..m * k)
            .map(|i| ((i * 59 % 103) as f32 - 51.) / 70.)
            .collect();
        x[..32].fill(0.);
        let mat = make_mat_for_test(WeightFmt::Q4_1, rows, k, &w);
        let mut got = vec![0.; m * rows];
        let mut expected = got.clone();
        gemm_scalar(&mat, &x, m, &mut expected);
        let pool = crate::cohere_asr_cpu::pool::Pool::new(3).unwrap();
        unsafe { super::x86::gemm_int_avx512(&mat, &x, m, &mut got, &pool) };
        if SimdPath::resolve(Some("avx2")).is_ok() {
            let mut avx2 = vec![0.; m * rows];
            unsafe { super::x86::gemm_int(&mat, &x, m, &mut avx2, &pool, false) };
            assert_eq!(got, avx2);
        }
        for (a, b) in got.iter().zip(expected) {
            assert!((a - b).abs() < 0.05, "{a} != {b}");
        }
        let mut again = vec![0.; m * rows];
        unsafe { super::x86::gemm_int_avx512(&mat, &x, m, &mut again, &pool) };
        assert_eq!(got, again);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnni_encoder_partial_tile() {
        if SimdPath::resolve(Some("avx2")).is_err() {
            return;
        }
        let (m, rows, k) = (43, 19, 96);
        let w: Vec<_> = (0..rows * k)
            .map(|i| ((i * 31 % 113) as f32 - 56.) / 80.)
            .collect();
        let mut x: Vec<_> = (0..m * k)
            .map(|i| ((i * 59 % 103) as f32 - 51.) / 70.)
            .collect();
        x[..32].fill(0.);
        let mat = make_mat_for_test(WeightFmt::Q4_1, rows, k, &w);
        let mut actual = vec![0.; m * rows];
        let mut expected = actual.clone();
        gemm_scalar(&mat, &x, m, &mut expected);
        let pool = crate::cohere_asr_cpu::pool::Pool::new(2).unwrap();
        unsafe { super::x86::gemm_int(&mat, &x, m, &mut actual, &pool, false) };
        if super::x86::has_dot(mat.fmt) {
            let mut fast = vec![0.; m * rows];
            unsafe { super::x86::gemm_int(&mat, &x, m, &mut fast, &pool, true) };
            assert_eq!(fast, actual);
        }
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 0.03, "{a} != {b}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn decoder_rounding() {
        if SimdPath::resolve(Some("avx2")).is_err() {
            return;
        }
        for j in 0..100 {
            let mut x: [f32; 32] =
                std::array::from_fn(|i| ((i * 31 + j * 17) % 509) as f32 * 0.5 - 127.);
            x[0] = 127.;
            x[1] = f32::from_bits(0.5f32.to_bits() - 1);
            if j == 0 {
                x.fill(0.);
            }
            let mut y = [0i8; 32];
            unsafe { super::x86::quant_decoder(&x, &mut y, &mut [0.], &mut [0.]) };
            assert_eq!(y, x.map(|a| a.round() as i8));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "manual paired AVX-512 float/VNNI encoder benchmark"]
    fn bench_vnni_encoder_avx512() {
        if SimdPath::resolve(Some("avx512")).is_err() || !Vnni::avx512_vnni() {
            return;
        }
        let threads = default_thread_count();
        let pool = crate::cohere_asr_cpu::pool::Pool::new(threads).unwrap();
        for (rows, k, m) in [
            (2304, 768, 321),
            (768, 768, 321),
            (4608, 768, 321),
            (768, 2304, 321),
            (3840, 1280, 321),
            (1280, 1280, 321),
            (7680, 1280, 321),
            (1280, 3840, 321),
            (4608, 768, 126),
            (7680, 1280, 126),
            (256, 256, 20544),
            (256, 256, 5136),
            (768, 4096, 321),
        ] {
            let w: Vec<_> = (0..rows * k)
                .map(|i| ((i * 31 % 113) as f32 - 56.) / 80.)
                .collect();
            let x: Vec<_> = (0..m * k)
                .map(|i| ((i * 59 % 103) as f32 - 51.) / 70.)
                .collect();
            let mat = make_mat_for_test(WeightFmt::Q4_1, rows, k, &w);
            let mut y = vec![0.; m * rows];
            let mut z = vec![0.; m * rows];
            let mut timings = [vec![], vec![]];
            let reps = 2;
            for round in 0..12 {
                for pos in 0..2 {
                    let int8 = (round + pos) % 2;
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        unsafe {
                            if int8 == 1 {
                                super::x86::gemm_int_avx512(&mat, &x, m, &mut y, &pool);
                            } else {
                                super::x86::gemm_avx512(&mat, &x, m, &mut z, &pool);
                            }
                        }
                    }
                    timings[int8]
                        .push(start.elapsed().as_secs_f64() * 1e3 / reps as f64);
                }
            }
            let [a, b] = timings.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[6]
            });
            eprintln!(
                "{threads} rows={rows} k={k} m={m}: f32 {a:.2} ms -> avx512-vnni {b:.2} ms ({:.3}x)",
                a / b
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "manual paired AVX2/VNNI benchmark"]
    fn bench_vnni() {
        if SimdPath::resolve(Some("avx2")).is_err() {
            return;
        }
        let threads = default_thread_count();
        let pool = crate::cohere_asr_cpu::pool::Pool::new(threads).unwrap();
        for fmt in [
            WeightFmt::Q4_1,
            WeightFmt::Q4_0,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
        ] {
            if !super::x86::has_dot(fmt) {
                continue;
            }
            for rows in [1024, 16384] {
                let k = 1024;
                let w: Vec<_> = (0..rows * k)
                    .map(|i| ((i * 31 % 113) as f32 - 56.) / 80.)
                    .collect();
                let x: Vec<_> = (0..k)
                    .map(|i| ((i * 59 % 103) as f32 - 51.) / 70.)
                    .collect();
                let mat = make_mat_for_test(fmt, rows, k, &w);
                let mut y = vec![0.; rows];
                let mut slow = y.clone();
                let reps = 131072 / rows;
                let mut timings = [vec![], vec![]];
                for round in 0..20 {
                    for pos in 0..2 {
                        let fast = (round + pos) % 2;
                        let start = std::time::Instant::now();
                        for _ in 0..reps {
                            unsafe {
                                if fast == 1 {
                                    super::x86::gemv_vnni(&mat, &x, &mut y, &pool);
                                } else {
                                    super::x86::gemv_act_q8_avx2(&mat, &x, &mut slow, &pool);
                                }
                            }
                        }
                        timings[fast].push(start.elapsed().as_secs_f64() * 1e6 / reps as f64);
                    }
                    assert_eq!(y, slow);
                }
                let [a, b] = timings.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[10]
                });
                eprintln!(
                    "{threads} {fmt:?} {rows}: {a:.2} -> {b:.2} us {:.3}x",
                    a / b
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "manual paired AVX2/AVX-512-VNNI decoder GEMV benchmark"]
    fn bench_vnni512_decoder() {
        if SimdPath::resolve(Some("avx512")).is_err() || !Vnni::avx512_vnni() {
            return;
        }
        let threads = default_thread_count();
        let pool = crate::cohere_asr_cpu::pool::Pool::new(threads).unwrap();
        for fmt in [
            WeightFmt::Q4_1,
            WeightFmt::Q4_0,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
        ] {
            for (rows, k) in [(1024, 1024), (6144, 1024), (1024, 3072), (16384, 1024)] {
                let w: Vec<_> = (0..rows * k)
                    .map(|i| ((i * 31 % 113) as f32 - 56.) / 80.)
                    .collect();
                let x: Vec<_> = (0..k)
                    .map(|i| ((i * 59 % 103) as f32 - 51.) / 70.)
                    .collect();
                let mat = make_mat_for_test(fmt, rows, k, &w);
                let mut y = vec![0.; rows];
                let mut slow = y.clone();
                let reps = (131072 / rows).max(4);
                let mut timings = [vec![], vec![]];
                for round in 0..20 {
                    for pos in 0..2 {
                        let fast = (round + pos) % 2;
                        let start = std::time::Instant::now();
                        for _ in 0..reps {
                            unsafe {
                                if fast == 1 {
                                    super::x86::gemv_vnni512(&mat, &x, &mut y, &pool);
                                } else {
                                    super::x86::gemv_act_q8_avx2(&mat, &x, &mut slow, &pool);
                                }
                            }
                        }
                        timings[fast].push(start.elapsed().as_secs_f64() * 1e6 / reps as f64);
                    }
                    assert_eq!(y, slow, "{fmt:?} {rows}x{k}");
                }
                let [a, b] = timings.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[10]
                });
                eprintln!(
                    "{threads} {fmt:?} {rows}x{k}: avx2 {a:.2} -> vnni512 {b:.2} us ({:.3}x)",
                    a / b
                );
            }
        }
    }

    #[test]
    fn act_q8_gemv_is_close_to_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            use crate::cohere_asr_cpu::pool::Pool;
            if SimdPath::resolve(Some("avx2")).is_err() {
                return;
            }
            let (rows, k) = (33usize, 96usize);
            let w: Vec<f32> = (0..rows * k)
                .map(|i| (((i * 41 + 17) % 113) as f32 - 56.0) / 80.0)
                .collect();
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 59 + 3) % 103) as f32 - 51.0) / 70.0)
                .collect();
            let pool = Pool::new(2).unwrap();
            for fmt in [
                WeightFmt::Q4_0,
                WeightFmt::Q4_1,
                WeightFmt::Q5_0,
                WeightFmt::Q8_0,
            ] {
                let mat = make_mat_for_test(fmt, rows, k, &w);
                let mut expected = vec![0.0f32; rows];
                gemv_scalar(&mat, &x, &mut expected);
                let mut got = vec![0.0f32; rows];
                unsafe { super::x86::gemv_act_q8_avx2(&mat, &x, &mut got, &pool) };
                if super::x86::has_dot(fmt) {
                    let mut fast = vec![0.0; rows];
                    unsafe { super::x86::gemv_vnni(&mat, &x, &mut fast, &pool) };
                    assert_eq!(fast, got, "{fmt:?}");
                }
                if SimdPath::resolve(Some("avx512")).is_ok() && Vnni::avx512_vnni() {
                    let mut fast512 = vec![0.0; rows];
                    unsafe { super::x86::gemv_vnni512(&mat, &x, &mut fast512, &pool) };
                    assert_eq!(fast512, got, "vnni512 {fmt:?}");
                }
                for i in 0..rows {
                    let tol = 2e-2 * expected[i].abs().max(1.0);
                    assert!(
                        (got[i] - expected[i]).abs() <= tol,
                        "{fmt:?} idx {i}: q8act {} vs scalar {}",
                        got[i],
                        expected[i]
                    );
                }
            }
        }
    }

    #[test]
    fn gemv_batch_matches_sequential_bit_exact() {
        use crate::cohere_asr_cpu::pool::Pool;
        let (rows, k, m) = (35usize, 128usize, 6usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 41 + 17) % 113) as f32 - 56.0) / 80.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 59 + 3) % 103) as f32 - 51.0) / 70.0)
            .collect();
        let mut paths = vec![SimdPath::Scalar];
        if SimdPath::resolve(Some("avx2")).is_ok() {
            paths.push(SimdPath::Avx2);
        }
        if SimdPath::resolve(Some("avx512")).is_ok() {
            paths.push(SimdPath::Avx512);
        }
        for fmt in [
            WeightFmt::Q4_0,
            WeightFmt::Q4_1,
            WeightFmt::Q5_0,
            WeightFmt::Q8_0,
            WeightFmt::F16,
            WeightFmt::Bf16,
        ] {
            let mat = make_mat_for_test(fmt, rows, k, &w);
            for &path in &paths {
                for act_q8 in [false, true] {
                    if act_q8 && path == SimdPath::Scalar {
                        continue;
                    }
                    let mut pool = Pool::new(3).unwrap();
                    pool.vnni = Vnni::resolve(None, path, act_q8, true, fmt, fmt).unwrap();
                    let mut seq = vec![0.0f32; m * rows];
                    for mi in 0..m {
                        let xr = &x[mi * k..(mi + 1) * k];
                        let yr = &mut seq[mi * rows..(mi + 1) * rows];
                        if act_q8 {
                            gemv_act_q8(&mat, xr, yr, path, &pool);
                        } else {
                            gemv(&mat, xr, yr, path, &pool);
                        }
                    }
                    let mut batched = vec![0.0f32; m * rows];
                    gemv_batch(&mat, &x, m, &mut batched, act_q8, path, &pool);
                    assert_eq!(batched, seq, "{fmt:?} {path:?} act_q8={act_q8}");
                }
            }
        }
    }

    #[test]
    fn avx512_helper_kernels_match_scalar() {
        let Some(avx512) = SimdPath::resolve(Some("avx512")).ok() else {
            return;
        };
        let n = 40usize;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 - 17.0) * 0.13).collect();
        let out: Vec<f32> = (0..n).map(|i| (i as f32 - 9.0) * 0.07).collect();
        let bias: Vec<f32> = (0..2 * n).map(|i| (i as f32 - 20.0) * 0.05).collect();
        let w: Vec<f32> = (0..9 * n).map(|i| ((i * 19 % 53) as f32 - 26.0) * 0.04).collect();
        let gu: Vec<f32> = (0..2 * n).map(|i| (i as f32 - 35.0) * 0.11).collect();

        let (mut a, mut b) = (vec![0.0f32; n], vec![0.0f32; n]);
        rms_norm_row(src.as_ptr(), a.as_mut_ptr(), n, w.as_ptr(), 1e-5, SimdPath::Scalar);
        rms_norm_row(src.as_ptr(), b.as_mut_ptr(), n, w.as_ptr(), 1e-5, avx512);
        for i in 0..n {
            assert!((a[i] - b[i]).abs() < 1e-5, "rms {i}: {} vs {}", a[i], b[i]);
        }

        let (mut h0, mut h1) = (src.clone(), src.clone());
        add_scaled_bias_norm_row(
            h0.as_mut_ptr(), out.as_ptr(), bias.as_ptr(), w.as_ptr(), a.as_mut_ptr(), n, 0.5, 1e-5,
            SimdPath::Scalar,
        );
        add_scaled_bias_norm_row(
            h1.as_mut_ptr(), out.as_ptr(), bias.as_ptr(), w.as_ptr(), b.as_mut_ptr(), n, 0.5, 1e-5,
            avx512,
        );
        for i in 0..n {
            assert!((h0[i] - h1[i]).abs() < 1e-5 && (a[i] - b[i]).abs() < 1e-5);
        }

        swiglu_row(gu.as_ptr(), bias.as_ptr(), a.as_mut_ptr(), n, SimdPath::Scalar);
        swiglu_row(gu.as_ptr(), bias.as_ptr(), b.as_mut_ptr(), n, avx512);
        for i in 0..n {
            assert!((a[i] - b[i]).abs() < 1e-4, "swiglu {i}: {} vs {}", a[i], b[i]);
        }

        glu_row(gu.as_ptr(), bias.as_ptr(), a.as_mut_ptr(), n, SimdPath::Scalar);
        glu_row(gu.as_ptr(), bias.as_ptr(), b.as_mut_ptr(), n, avx512);
        for i in 0..n {
            assert!((a[i] - b[i]).abs() < 1e-4, "glu {i}: {} vs {}", a[i], b[i]);
        }

        let (mut s0, mut s1) = (src.clone(), src.clone());
        silu_bias_row(s0.as_mut_ptr(), bias.as_ptr(), n, SimdPath::Scalar);
        silu_bias_row(s1.as_mut_ptr(), bias.as_ptr(), n, avx512);
        for i in 0..n {
            assert!((s0[i] - s1[i]).abs() < 1e-4, "silu_bias {i}: {} vs {}", s0[i], s1[i]);
        }

        let t = 7usize;
        let glu_mat: Vec<f32> = (0..t * n).map(|i| ((i * 11 % 47) as f32 - 23.0) * 0.08).collect();
        for ti in 0..t {
            depthwise_conv9_row(
                glu_mat.as_ptr(), a.as_mut_ptr(), ti, t, n, w.as_ptr(), bias.as_ptr(),
                SimdPath::Scalar,
            );
            depthwise_conv9_row(
                glu_mat.as_ptr(), b.as_mut_ptr(), ti, t, n, w.as_ptr(), bias.as_ptr(), avx512,
            );
            for i in 0..n {
                assert!((a[i] - b[i]).abs() < 1e-4, "conv9 {ti},{i}: {} vs {}", a[i], b[i]);
            }
        }

        for dh in [32usize, 96, 128, 160] {
            let t_a = 11usize;
            let q: Vec<f32> = (0..t_a * dh).map(|i| ((i * 13 % 61) as f32 - 30.0) * 0.03).collect();
            let k: Vec<f32> = (0..t_a * dh).map(|i| ((i * 17 % 59) as f32 - 29.0) * 0.03).collect();
            let v: Vec<f32> = (0..t_a * dh).map(|i| ((i * 23 % 53) as f32 - 26.0) * 0.04).collect();
            let (mut o0, mut o1) = (vec![0.0f32; t_a * dh], vec![0.0f32; t_a * dh]);
            attention_range(
                q.as_ptr(), k.as_ptr(), v.as_ptr(), o0.as_mut_ptr(), dh, t_a, dh, 0, t_a,
                SimdPath::Scalar,
            );
            attention_range(
                q.as_ptr(), k.as_ptr(), v.as_ptr(), o1.as_mut_ptr(), dh, t_a, dh, 0, t_a, avx512,
            );
            for i in 0..o0.len() {
                assert!((o0[i] - o1[i]).abs() < 1e-4, "attn dh={dh} {i}: {} vs {}", o0[i], o1[i]);
            }
            let rope: Vec<f32> = (0..dh).map(|i| ((i * 7 % 31) as f32 - 15.0) * 0.06).collect();
            let qn: Vec<f32> = (0..dh).map(|i| 0.8 + (i % 9) as f32 * 0.05).collect();
            let kn: Vec<f32> = (0..dh).map(|i| 0.9 + (i % 7) as f32 * 0.04).collect();
            let (mut qd0, mut kd0, mut vd0) = (vec![0.0; dh], vec![0.0; dh], vec![0.0; dh]);
            let (mut qd1, mut kd1, mut vd1) = (vec![0.0; dh], vec![0.0; dh], vec![0.0; dh]);
            unsafe {
                qk_norm_rope_v(
                    q.as_ptr(), k.as_ptr(), v.as_ptr(), qn.as_ptr(), kn.as_ptr(), rope.as_ptr(),
                    qd0.as_mut_ptr(), kd0.as_mut_ptr(), vd0.as_mut_ptr(), dh, 1e-5, 0.1,
                    SimdPath::Scalar,
                );
                qk_norm_rope_v(
                    q.as_ptr(), k.as_ptr(), v.as_ptr(), qn.as_ptr(), kn.as_ptr(), rope.as_ptr(),
                    qd1.as_mut_ptr(), kd1.as_mut_ptr(), vd1.as_mut_ptr(), dh, 1e-5, 0.1, avx512,
                );
            }
            for i in 0..dh {
                assert!((qd0[i] - qd1[i]).abs() < 1e-5 && (kd0[i] - kd1[i]).abs() < 1e-5);
                assert_eq!(vd0[i], vd1[i]);
            }
        }
    }

    #[test]
    fn scalar_kernels_reject_non_block_multiple() {
        let r = std::panic::catch_unwind(|| packed_sizes(WeightFmt::Q4_1, 4, 33));
        assert!(r.is_err());
    }
}



