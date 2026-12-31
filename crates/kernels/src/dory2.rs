//! Dory 2.0 engine-private kernels (`crates/vk/shaders/dory2.comp`, the GLSL mirror of
//! `crates/model/src/dory2.metal`). The Metal engine compiles its MSL from source per
//! `#define`; on Vulkan each `#define` combination is a prebuilt SPIR-V blob.

use anyhow::{anyhow, bail, Result};
use vk::{Buf, CoopMatCaps, Gpu, Pipe};

macro_rules! spv {
    ($name:literal) => {
        &include_bytes!(concat!(env!("OUT_DIR"), "/dory2_", $name, ".spv"))[..]
    };
}

/// `(SPIR-V, workgroup size, required subgroup size)` for a header of `#define NAME value` lines as
/// the engine builds it for `dory2.metal` (`OP`, `WFMT`, `GEMV_NR`, `W_TRANS`, `SPEC_BN`;
/// `DISABLE_D2_MPP` is ignored).
fn variant(header: &str, engine: Op13Engine) -> Result<(&'static [u8], u32, u32)> {
    let get = |name: &str| -> Option<u32> {
        header.lines().find_map(|l| {
            let l = l.trim();
            let rest = l.strip_prefix("#define ")?.strip_prefix(name)?.trim_start();
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
    };
    let op = get("OP").ok_or_else(|| anyhow!("dory2 shader header names no OP"))?;
    let snap = get("SNAP_HIST").unwrap_or(0) != 0;
    Ok(match op {
        1 => (if snap { spv!("op1_snaphist") } else { spv!("op1") }, 256, 32),
        2 => (spv!("op2"), 128, 32),
        3 => (if snap { spv!("op3_snaphist") } else { spv!("op3") }, 64, 32),
        4 => (spv!("op4"), 256, 32),
        5 => (spv!("op5"), 256, 32),
        10 => (spv!("op10"), 256, 32),
        11 => (spv!("op11"), 256, 32),
        14 => (spv!("op14"), 256, 32),
        12 => {
            let nr = get("GEMV_NR").unwrap_or(2);
            let blob = match (get("WFMT").unwrap_or(0), nr) {
                (0, 1) => spv!("op12_w0_nr1"),
                (0, 2) => spv!("op12_w0_nr2"),
                (1, 1) => spv!("op12_w1_nr1"),
                (1, 2) => spv!("op12_w1_nr2"),
                (2, 1) => spv!("op12_w2_nr1"),
                (2, 2) => spv!("op12_w2_nr2"),
                (w, n) => bail!("dory2 OP 12 variant WFMT {w} GEMV_NR {n}"),
            };
            (blob, if nr == 1 { 128 } else { 256 }, 32)
        }
        13 => {
            let bn = get("SPEC_BN").unwrap_or(64);
            let wf = get("WFMT").unwrap_or(0);
            let wt = get("W_TRANS").unwrap_or(0);
            let s1 = get("SINGLE_MAT").unwrap_or(0) != 0;
            // Intel Xe2/Xe3 XMX (`8x16x16` SIMD16): `W_TRANS=0 && BN=8` reuses the 32-lane streaming
            // K-major batched GEMV (`WG=256, sg=32`); every other tile uses a SIMD16 `_xmx` blob (`sg=16`).
            if engine == Op13Engine::Xmx {
                if wt == 0 && bn == 8 {
                    let blob = match (wf, s1) {
                        (0, true) => spv!("op13_w0_t0_bn8_s1_wmma"),
                        (0, false) => spv!("op13_w0_t0_bn8_wmma"),
                        (1, true) => spv!("op13_w1_t0_bn8_s1_wmma"),
                        (1, false) => spv!("op13_w1_t0_bn8_wmma"),
                        (2, true) => spv!("op13_w2_t0_bn8_s1_wmma"),
                        (2, false) => spv!("op13_w2_t0_bn8_wmma"),
                        (w, _) => bail!("dory2 OP 13 XMX BN=8 variant WFMT {w}"),
                    };
                    return Ok((blob, 256, 32));
                }
                if bn == 128 {
                    let blob = match (wf, wt, s1) {
                        (0, 0, true) => spv!("op13_w0_t0_bn128_s1_xmx"),
                        (1, 0, true) => spv!("op13_w1_t0_bn128_s1_xmx"),
                        (2, 0, true) => spv!("op13_w2_t0_bn128_s1_xmx"),
                        (0, 0, false) => spv!("op13_w0_t0_bn128_xmx"),
                        (0, 1, _) => spv!("op13_w0_t1_bn128_xmx"),
                        (1, 0, _) => spv!("op13_w1_t0_bn128_xmx"),
                        (1, 1, _) => spv!("op13_w1_t1_bn128_xmx"),
                        (2, 0, _) => spv!("op13_w2_t0_bn128_xmx"),
                        (2, 1, _) => spv!("op13_w2_t1_bn128_xmx"),
                        (w, t, _) => bail!("dory2 OP 13 XMX 128 variant WFMT {w} W_TRANS {t}"),
                    };
                    return Ok((blob, 256, 16));
                }
                let blob = match (wf, wt, bn) {
                    (0, 0, 16) if s1 => spv!("op13_w0_t0_bn16_s1_xmx"),
                    (0, 0, 16) => spv!("op13_w0_t0_bn16_xmx"),
                    (0, 0, 32) if s1 => spv!("op13_w0_t0_bn32_s1_xmx"),
                    (0, 0, 32) => spv!("op13_w0_t0_bn32_xmx"),
                    (0, 0, 64) if s1 => spv!("op13_w0_t0_bn64_s1_xmx"),
                    (0, 0, 64) => spv!("op13_w0_t0_bn64_xmx"),
                    (0, 1, 8) => spv!("op13_w0_t1_bn8_xmx"),
                    (0, 1, 16) => spv!("op13_w0_t1_bn16_xmx"),
                    (0, 1, 32) => spv!("op13_w0_t1_bn32_xmx"),
                    (0, 1, 64) => spv!("op13_w0_t1_bn64_xmx"),
                    (1, 0, 16) if s1 => spv!("op13_w1_t0_bn16_s1_xmx"),
                    (1, 0, 16) => spv!("op13_w1_t0_bn16_xmx"),
                    (1, 0, 32) if s1 => spv!("op13_w1_t0_bn32_s1_xmx"),
                    (1, 0, 32) => spv!("op13_w1_t0_bn32_xmx"),
                    (1, 0, 64) if s1 => spv!("op13_w1_t0_bn64_s1_xmx"),
                    (1, 0, 64) => spv!("op13_w1_t0_bn64_xmx"),
                    (1, 1, 8) => spv!("op13_w1_t1_bn8_xmx"),
                    (1, 1, 16) => spv!("op13_w1_t1_bn16_xmx"),
                    (1, 1, 32) => spv!("op13_w1_t1_bn32_xmx"),
                    (1, 1, 64) => spv!("op13_w1_t1_bn64_xmx"),
                    (2, 0, 16) if s1 => spv!("op13_w2_t0_bn16_s1_xmx"),
                    (2, 0, 16) => spv!("op13_w2_t0_bn16_xmx"),
                    (2, 0, 32) if s1 => spv!("op13_w2_t0_bn32_s1_xmx"),
                    (2, 0, 32) => spv!("op13_w2_t0_bn32_xmx"),
                    (2, 0, 64) if s1 => spv!("op13_w2_t0_bn64_s1_xmx"),
                    (2, 0, 64) => spv!("op13_w2_t0_bn64_xmx"),
                    (2, 1, 8) => spv!("op13_w2_t1_bn8_xmx"),
                    (2, 1, 16) => spv!("op13_w2_t1_bn16_xmx"),
                    (2, 1, 32) => spv!("op13_w2_t1_bn32_xmx"),
                    (2, 1, 64) => spv!("op13_w2_t1_bn64_xmx"),
                    (w, t, b) => bail!("dory2 OP 13 XMX variant WFMT {w} W_TRANS {t} SPEC_BN {b}"),
                };
                return Ok((blob, 128, 16));
            }
            // The WMMA tiles (16-wide fragments) replace the scalar kernel wherever the GPU has a
            // 16x16x16 F16 cooperative-matrix tile (RDNA); `DORY2_NO_WMMA=1` forces the scalar kernel for A/B.
            if engine == Op13Engine::Wmma {
                if bn == 128 {
                    let blob = match (wf, wt, s1) {
                        (0, 0, true) => spv!("op13_w0_t0_bn128_s1_wmma"),
                        (1, 0, true) => spv!("op13_w1_t0_bn128_s1_wmma"),
                        (2, 0, true) => spv!("op13_w2_t0_bn128_s1_wmma"),
                        (0, 0, false) => spv!("op13_w0_t0_bn128_wmma"),
                        (0, 1, _) => spv!("op13_w0_t1_bn128_wmma"),
                        (1, 0, _) => spv!("op13_w1_t0_bn128_wmma"),
                        (1, 1, _) => spv!("op13_w1_t1_bn128_wmma"),
                        (2, 0, _) => spv!("op13_w2_t0_bn128_wmma"),
                        (2, 1, _) => spv!("op13_w2_t1_bn128_wmma"),
                        (w, t, _) => bail!("dory2 OP 13 WMMA 128 variant WFMT {w} W_TRANS {t}"),
                    };
                    return Ok((blob, 256, 32));
                }
                let blob = match (wf, wt, bn) {
                    (0, 0, 8) if s1 => spv!("op13_w0_t0_bn8_s1_wmma"),
                    (0, 0, 8) => spv!("op13_w0_t0_bn8_wmma"),
                    (0, 0, 16) if s1 => spv!("op13_w0_t0_bn16_s1_wmma"),
                    (0, 0, 16) => spv!("op13_w0_t0_bn16_wmma"),
                    (0, 0, 32) if s1 => spv!("op13_w0_t0_bn32_s1_wmma"),
                    (0, 0, 32) => spv!("op13_w0_t0_bn32_wmma"),
                    (0, 0, 64) if s1 => spv!("op13_w0_t0_bn64_s1_wmma"),
                    (0, 0, 64) => spv!("op13_w0_t0_bn64_wmma"),
                    (0, 1, 8) => spv!("op13_w0_t1_bn8_wmma"),
                    (0, 1, 16) => spv!("op13_w0_t1_bn16_wmma"),
                    (0, 1, 32) => spv!("op13_w0_t1_bn32_wmma"),
                    (0, 1, 64) => spv!("op13_w0_t1_bn64_wmma"),
                    (1, 0, 8) if s1 => spv!("op13_w1_t0_bn8_s1_wmma"),
                    (1, 0, 8) => spv!("op13_w1_t0_bn8_wmma"),
                    (1, 0, 16) if s1 => spv!("op13_w1_t0_bn16_s1_wmma"),
                    (1, 0, 16) => spv!("op13_w1_t0_bn16_wmma"),
                    (1, 0, 32) if s1 => spv!("op13_w1_t0_bn32_s1_wmma"),
                    (1, 0, 32) => spv!("op13_w1_t0_bn32_wmma"),
                    (1, 0, 64) if s1 => spv!("op13_w1_t0_bn64_s1_wmma"),
                    (1, 0, 64) => spv!("op13_w1_t0_bn64_wmma"),
                    (1, 1, 8) => spv!("op13_w1_t1_bn8_wmma"),
                    (1, 1, 16) => spv!("op13_w1_t1_bn16_wmma"),
                    (1, 1, 32) => spv!("op13_w1_t1_bn32_wmma"),
                    (1, 1, 64) => spv!("op13_w1_t1_bn64_wmma"),
                    (2, 0, 8) if s1 => spv!("op13_w2_t0_bn8_s1_wmma"),
                    (2, 0, 8) => spv!("op13_w2_t0_bn8_wmma"),
                    (2, 0, 16) if s1 => spv!("op13_w2_t0_bn16_s1_wmma"),
                    (2, 0, 16) => spv!("op13_w2_t0_bn16_wmma"),
                    (2, 0, 32) if s1 => spv!("op13_w2_t0_bn32_s1_wmma"),
                    (2, 0, 32) => spv!("op13_w2_t0_bn32_wmma"),
                    (2, 0, 64) if s1 => spv!("op13_w2_t0_bn64_s1_wmma"),
                    (2, 0, 64) => spv!("op13_w2_t0_bn64_wmma"),
                    (2, 1, 8) => spv!("op13_w2_t1_bn8_wmma"),
                    (2, 1, 16) => spv!("op13_w2_t1_bn16_wmma"),
                    (2, 1, 32) => spv!("op13_w2_t1_bn32_wmma"),
                    (2, 1, 64) => spv!("op13_w2_t1_bn64_wmma"),
                    (w, t, b) => bail!("dory2 OP 13 WMMA variant WFMT {w} W_TRANS {t} SPEC_BN {b}"),
                };
                return Ok((blob, if wt == 0 && bn == 8 { 256 } else { 128 }, 32));
            }
            let blob = match (wf, wt, bn) {
                (0, 0, 8) => spv!("op13_w0_t0_bn8"),
                (0, 0, 16) => spv!("op13_w0_t0_bn16"),
                (0, 0, 32) => spv!("op13_w0_t0_bn32"),
                (0, 0, 64) => spv!("op13_w0_t0_bn64"),
                (0, 1, 8) => spv!("op13_w0_t1_bn8"),
                (0, 1, 16) => spv!("op13_w0_t1_bn16"),
                (0, 1, 32) => spv!("op13_w0_t1_bn32"),
                (0, 1, 64) => spv!("op13_w0_t1_bn64"),
                (1, 0, 8) => spv!("op13_w1_t0_bn8"),
                (1, 0, 16) => spv!("op13_w1_t0_bn16"),
                (1, 0, 32) => spv!("op13_w1_t0_bn32"),
                (1, 0, 64) => spv!("op13_w1_t0_bn64"),
                (1, 1, 8) => spv!("op13_w1_t1_bn8"),
                (1, 1, 16) => spv!("op13_w1_t1_bn16"),
                (1, 1, 32) => spv!("op13_w1_t1_bn32"),
                (1, 1, 64) => spv!("op13_w1_t1_bn64"),
                (2, 0, 8) => spv!("op13_w2_t0_bn8"),
                (2, 0, 16) => spv!("op13_w2_t0_bn16"),
                (2, 0, 32) => spv!("op13_w2_t0_bn32"),
                (2, 0, 64) => spv!("op13_w2_t0_bn64"),
                (2, 1, 8) => spv!("op13_w2_t1_bn8"),
                (2, 1, 16) => spv!("op13_w2_t1_bn16"),
                (2, 1, 32) => spv!("op13_w2_t1_bn32"),
                (2, 1, 64) => spv!("op13_w2_t1_bn64"),
                (w, t, b) => bail!("dory2 OP 13 variant WFMT {w} W_TRANS {t} SPEC_BN {b}"),
            };
            (blob, 128, 32)
        }
        15 => {
            let blob = match get("WFMT").unwrap_or(0) {
                0 => spv!("op15_w0"),
                1 => spv!("op15_w1"),
                2 => spv!("op15_w2"),
                w => bail!("dory2 OP 15 variant WFMT {w}"),
            };
            (blob, 256, 32)
        }
        op => bail!("dory2 OP {op} has no Vulkan variant"),
    })
}

/// Which matrix engine a device's cooperative-matrix tile selects for OP 13.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op13Engine {
    /// RDNA 3/3.5: 16x16x16 F16 fragments over 32-lane subgroups.
    Wmma,
    /// Intel Xe2/Xe3 XMX: 8x16x16 F16 fragments over 16-lane subgroups.
    Xmx,
    /// Portable scalar f32 fallback over 32-lane subgroups.
    Scalar,
}

/// Pure tile-shape selection rule, unit-testable without a device.
pub fn op13_engine(cm: &CoopMatCaps) -> Op13Engine {
    if wmma_tile_is_rdna16(cm) {
        Op13Engine::Wmma
    } else if cm.supported && cm.f16_m == 8 {
        Op13Engine::Xmx
    } else {
        Op13Engine::Scalar
    }
}

/// Active runtime OP 13 engine after honoring `DORY2_NO_WMMA=1` / `DORY2_NO_XMX=1`.
pub fn active_op13_engine(gpu: &Gpu) -> Op13Engine {
    match op13_engine(&gpu.coopmat) {
        Op13Engine::Wmma if std::env::var("DORY2_NO_WMMA").ok().as_deref() != Some("1") => Op13Engine::Wmma,
        Op13Engine::Xmx if std::env::var("DORY2_NO_XMX").ok().as_deref() != Some("1")
            && std::env::var("DORY2_NO_WMMA").ok().as_deref() != Some("1") =>
        {
            Op13Engine::Xmx
        }
        _ => Op13Engine::Scalar,
    }
}

/// The `DORY2_WMMA` OP 13 GEMM is written for RDNA's 16x16x16 F16 fragments (`coopmat<.., 16, 16, ..>`).
/// Intel Xe2/Xe3 reports `coopmat.supported` with an 8x16x16 tile instead, where that shader computes
/// garbage rather than failing, so select it only on a 16-row F16 tile.
pub fn use_dory2_wmma(gpu: &Gpu) -> bool {
    active_op13_engine(gpu) == Op13Engine::Wmma
}

pub fn use_dory2_xmx(gpu: &Gpu) -> bool {
    active_op13_engine(gpu) == Op13Engine::Xmx
}

/// The selection rule on its own, so it can be unit-tested without a device.
pub fn wmma_tile_is_rdna16(cm: &CoopMatCaps) -> bool {
    cm.supported && cm.f16_m == 16
}

/// The pipeline for `header` (the engine's `#define` lines) over `bufs` with `push_size` push bytes.
/// OP 16 / 17 (M5 NAX W8A8) are Metal-only and rejected here; the engine never requests them off Metal.
///
/// Every non-XMX kernel mirrors `dory2.metal` and so assumes 32-lane simdgroups (`sg = 32`); the Intel
/// XMX OP 13 kernels use `8x16x16` SIMD16 cooperative matrices and return `sg = 16` directly from
/// `variant()` so the SPIR-V blob and required subgroup size can never diverge.
pub fn pipe(gpu: &Gpu, header: &str, bufs: &[&Buf], push_size: u32) -> Result<Pipe> {
    pipe_for_engine(gpu, header, bufs, push_size, active_op13_engine(gpu))
}

/// Compile `header` forcing a specific OP 13 engine (thread-safe A/B oracle for tests).
pub fn pipe_for_engine(gpu: &Gpu, header: &str, bufs: &[&Buf], push_size: u32, engine: Op13Engine) -> Result<Pipe> {
    let (blob, local, sg) = variant(header, engine)?;
    gpu.new_pipe_sg(blob, bufs, push_size, local, &[], sg)
}

#[cfg(test)]
mod tests {
    use super::{op13_engine, variant, wmma_tile_is_rdna16, Op13Engine};

    #[test]
    fn wmma_gemm_is_selected_only_for_rdna_16x16x16_tiles() {
        let caps = |supported: bool, f16_m: u32| vk::CoopMatCaps {
            supported,
            f16_m,
            f16_n: if supported { 16 } else { 0 },
            f16_k: if supported { 16 } else { 0 },
            i8_m: 0,
            i8_n: 0,
            i8_k: 0,
        };
        assert!(wmma_tile_is_rdna16(&caps(true, 16)), "RDNA 3/3.5 16x16x16 runs the WMMA GEMM");
        assert!(!wmma_tile_is_rdna16(&caps(true, 8)), "Intel Xe2/Xe3 8x16x16 must not (garbage, not an error)");
        assert!(!wmma_tile_is_rdna16(&caps(false, 0)), "no cooperative matrix: scalar GEMM");
        assert_eq!(op13_engine(&caps(true, 16)), Op13Engine::Wmma);
        assert_eq!(op13_engine(&caps(true, 8)), Op13Engine::Xmx);
        assert_eq!(op13_engine(&caps(false, 0)), Op13Engine::Scalar);
    }

    #[test]
    fn every_engine_header_maps_to_a_built_variant() {
        for (hdr, local) in [
            ("#define OP 1\n", 256),
            ("#define OP 12\n#define WFMT 2u\n#define GEMV_NR 1u\n", 128),
            ("#define OP 12\n#define WFMT 0u\n#define GEMV_NR 2u\n", 256),
            ("#define DISABLE_D2_MPP 1\n#define OP 13\n#define WFMT 1u\n#define W_TRANS 1u\n#define SPEC_BN 8u\n", 128),
            ("#define OP 13\n#define WFMT 0u\n#define W_TRANS 0u\n#define SPEC_BN 64u\n", 128),
            ("#define OP 15\n#define WFMT 0u\n", 256),
            ("#define OP 14\n", 256),
        ] {
            let (_, got, sg) = variant(hdr, Op13Engine::Scalar).unwrap_or_else(|e| panic!("{hdr:?}: {e}"));
            assert_eq!((got, sg), (local, 32), "{hdr:?}");
        }
        assert!(variant("#define OP 16\n", Op13Engine::Scalar).is_err());
        assert!(variant("#define OP 17\n#define WFMT 1u\n", Op13Engine::Wmma).is_err());
        assert!(variant("#define OP 13\n#define WFMT 0u\n#define W_TRANS 0u\n#define SPEC_BN 32u\n", Op13Engine::Wmma).unwrap().0.len() > 1000);
        assert_eq!(variant("#define OP 13\n#define WFMT 0u\n#define W_TRANS 0u\n#define SPEC_BN 128u\n", Op13Engine::Wmma).unwrap().1, 256);
    }

    #[test]
    fn xmx_variants_map_every_op13_tile_with_matching_subgroup_size() {
        for wf in 0..=2u32 {
            for wt in 0..=1u32 {
                for bn in [8u32, 16, 32, 64, 128] {
                    for s1 in [0u32, 1] {
                        if wt == 1 && s1 == 0 {
                            continue; // transposed Proj is always single-matrix
                        }
                        let hdr = format!("#define OP 13\n#define WFMT {wf}u\n#define W_TRANS {wt}u\n#define SPEC_BN {bn}u\n#define SINGLE_MAT {s1}u\n");
                        let (blob, local, sg) = variant(&hdr, Op13Engine::Xmx)
                            .unwrap_or_else(|e| panic!("{hdr:?}: {e}"));
                        assert!(blob.len() > 1000, "{hdr:?}: empty SPIR-V");
                        if wt == 0 && bn == 8 {
                            // Streaming K-major batched GEMV uses 32-lane subgroups (WG=256).
                            assert_eq!((local, sg), (256, 32), "{hdr:?}");
                        } else {
                            let want_local = if bn == 128 { 256 } else { 128 };
                            assert_eq!((local, sg), (want_local, 16), "{hdr:?}");
                        }
                    }
                }
            }
        }
    }
}
