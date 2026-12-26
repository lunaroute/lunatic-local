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

/// `(SPIR-V, workgroup size)` for a header of `#define NAME value` lines as the engine builds it
/// for `dory2.metal` (`OP`, `WFMT`, `GEMV_NR`, `W_TRANS`, `SPEC_BN`; `DISABLE_D2_MPP` is ignored).
fn variant(header: &str, wmma: bool) -> Result<(&'static [u8], u32)> {
    let mut get = |name: &str| -> Option<u32> {
        header.lines().find_map(|l| {
            let l = l.trim();
            let rest = l.strip_prefix("#define ")?.strip_prefix(name)?.trim_start();
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
    };
    let op = get("OP").ok_or_else(|| anyhow!("dory2 shader header names no OP"))?;
    Ok(match op {
        1 => (spv!("op1"), 256),
        2 => (spv!("op2"), 128),
        3 => (spv!("op3"), 64),
        4 => (spv!("op4"), 256),
        5 => (spv!("op5"), 256),
        10 => (spv!("op10"), 256),
        11 => (spv!("op11"), 256),
        14 => (spv!("op14"), 256),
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
            (blob, if nr == 1 { 128 } else { 256 })
        }
        13 => {
            let bn = get("SPEC_BN").unwrap_or(64);
            let wf = get("WFMT").unwrap_or(0);
            let wt = get("W_TRANS").unwrap_or(0);
            let s1 = get("SINGLE_MAT").unwrap_or(0) != 0;
            // The WMMA tiles (16-wide fragments) replace the scalar kernel wherever the GPU has a
            // 16x16x16 F16 cooperative-matrix tile (RDNA); `DORY2_NO_WMMA=1` forces the scalar kernel for A/B.
            if wmma && std::env::var("DORY2_NO_WMMA").ok().as_deref() != Some("1") {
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
                    return Ok((blob, 256));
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
                return Ok((blob, if wt == 0 && bn == 8 { 256 } else { 128 }));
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
            (blob, 128)
        }
        15 => {
            let blob = match get("WFMT").unwrap_or(0) {
                0 => spv!("op15_w0"),
                1 => spv!("op15_w1"),
                2 => spv!("op15_w2"),
                w => bail!("dory2 OP 15 variant WFMT {w}"),
            };
            (blob, 256)
        }
        op => bail!("dory2 OP {op} has no Vulkan variant"),
    })
}

/// The `DORY2_WMMA` OP 13 GEMM is written for RDNA's 16x16x16 F16 fragments (`coopmat<.., 16, 16, ..>`).
/// Intel Xe2/Xe3 reports `coopmat.supported` with an 8x16x16 tile instead, where that shader computes
/// garbage rather than failing, so select it only on a 16-row F16 tile.
pub fn use_dory2_wmma(gpu: &Gpu) -> bool {
    wmma_tile_is_rdna16(&gpu.coopmat)
}

/// The selection rule on its own, so it can be unit-tested without a device.
pub fn wmma_tile_is_rdna16(cm: &CoopMatCaps) -> bool {
    cm.supported && cm.f16_m == 16
}

/// The pipeline for `header` (the engine's `#define` lines) over `bufs` with `push_size` push bytes.
/// OP 16 / 17 (M5 NAX W8A8) are Metal-only and rejected here; the engine never requests them off Metal.
///
/// Every kernel mirrors `dory2.metal` and so assumes 32-lane simdgroups (`nsg = local / 32`, lane loops
/// with stride 32, 32-lane reductions): the pipeline requires a 32-lane subgroup instead of RDNA's
/// default Wave64.
pub fn pipe(gpu: &Gpu, header: &str, bufs: &[&Buf], push_size: u32) -> Result<Pipe> {
    let (blob, local) = variant(header, use_dory2_wmma(gpu))?;
    gpu.new_pipe_sg(blob, bufs, push_size, local, &[], 32)
}

#[cfg(test)]
mod tests {
    use super::{variant, wmma_tile_is_rdna16};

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
            let (_, got) = variant(hdr, false).unwrap_or_else(|e| panic!("{hdr:?}: {e}"));
            assert_eq!(got, local, "{hdr:?}");
        }
        assert!(variant("#define OP 16\n", false).is_err());
        assert!(variant("#define OP 17\n#define WFMT 1u\n", true).is_err());
        assert!(variant("#define OP 13\n#define WFMT 0u\n#define W_TRANS 0u\n#define SPEC_BN 32u\n", true).unwrap().0.len() > 1000);
        assert_eq!(variant("#define OP 13\n#define WFMT 0u\n#define W_TRANS 0u\n#define SPEC_BN 128u\n", true).unwrap().1, 256);
    }
}
