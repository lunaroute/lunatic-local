mod kernels;
mod pool;
#[cfg(test)]
mod test_support;
pub use kernels::SimdPath;
#[allow(unused_imports)]
pub(crate) use kernels::{
    dequant_block_scalar, gemm_scalar, gemv_scalar, packed_sizes, resolve_threads, PackedMat,
};

use half::{bf16, f16};

use crate::asr_cache::Cache;
use crate::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, CohereAsrConfig,
    WeightFmt,
};
use crate::safetensors::Safetensors;

pub(crate) fn validate_config(cfg: &CohereAsrConfig) -> anyhow::Result<()> {
    anyhow::ensure!(cfg.enc_layers > 0, "encoder layers must be > 0");
    anyhow::ensure!(cfg.dec_layers > 0, "decoder layers must be > 0");
    anyhow::ensure!(cfg.enc_heads > 0, "encoder heads must be > 0");
    anyhow::ensure!(cfg.enc_dim > 0, "encoder dim must be > 0");
    anyhow::ensure!(
        cfg.enc_heads
            .checked_mul(cfg.enc_head_dim)
            .is_some_and(|n| n == cfg.enc_dim),
        "invalid encoder dims: enc_heads({}) * enc_head_dim({}) != enc_dim({})",
        cfg.enc_heads,
        cfg.enc_head_dim,
        cfg.enc_dim
    );
    anyhow::ensure!(cfg.enc_head_dim % 2 == 0, "enc_head_dim must be even for RoPE");
    anyhow::ensure!(cfg.dec_heads > 0, "decoder heads must be > 0");
    anyhow::ensure!(cfg.dec_kv_heads > 0, "decoder KV heads must be > 0");
    anyhow::ensure!(
        cfg.dec_heads % cfg.dec_kv_heads == 0,
        "dec_heads({}) must be divisible by dec_kv_heads({})",
        cfg.dec_heads,
        cfg.dec_kv_heads
    );
    anyhow::ensure!(cfg.dec_head_dim % 2 == 0, "dec_head_dim must be even for RoPE");
    anyhow::ensure!(cfg.enc_conv_kernel == 9, "unsupported conv_kernel_size {}", cfg.enc_conv_kernel);
    anyhow::ensure!(cfg.enc_sub_factor == 8, "unsupported subsampling_factor {}", cfg.enc_sub_factor);
    anyhow::ensure!(cfg.num_mel_bins == 128, "unsupported num_mel_bins {}", cfg.num_mel_bins);
    anyhow::ensure!(cfg.enc_sub_channels == 256, "unsupported subsampling_conv_channels {}", cfg.enc_sub_channels);
    anyhow::ensure!(cfg.dec_inter > 0, "decoder intermediate size must be > 0");
    anyhow::ensure!(cfg.vocab_size > 0, "vocab_size must be > 0");
    Ok(())
}

pub(crate) fn is_nano_config(cfg: &CohereAsrConfig) -> bool {
    cfg.enc_layers == 24
        && cfg.enc_dim == 768
        && cfg.enc_heads == 8
        && cfg.enc_head_dim == 96
        && cfg.enc_inter == 2304
        && cfg.enc_conv_kernel == 9
        && cfg.enc_sub_channels == 256
        && cfg.enc_sub_factor == 8
        && cfg.num_mel_bins == 128
        && cfg.dec_layers == 4
        && cfg.dec_dim == 1024
        && cfg.dec_heads == 8
        && cfg.dec_kv_heads == 4
        && cfg.dec_head_dim == 128
        && cfg.dec_inter == 3072
        && cfg.vocab_size == 16384
}

pub(crate) fn load_packed_mat(
    cache: &mut Cache,
    st: &Safetensors,
    names: &[String],
    rows: usize,
    k: usize,
    fmt: WeightFmt,
    scratch: &mut Vec<f32>,
) -> anyhow::Result<PackedMat> {
    anyhow::ensure!(!names.is_empty(), "empty tensor name list for packed matrix");
    let (nc, np) = packed_sizes(fmt, rows, k);
    let key = format!("{}:{}:{}:{fmt:?}\0", names.join("+"), rows, k);
    if let Some((codes, params)) = cache.get(key.as_bytes(), nc, np) {
        return Ok(PackedMat {
            codes: codes.to_vec(),
            params: params.to_vec(),
            rows,
            k,
            fmt,
        });
    }
    scratch.clear();
    if names.len() == 1 {
        let w = st.f32_weights(&names[0])?;
        scratch.extend_from_slice(&w);
    } else {
        st.concat_f32_into(names, scratch)?;
    }
    anyhow::ensure!(
        scratch.len() == rows * k,
        "{}: expected {} weights (rows={rows}, k={k}), got {}",
        names.join("+"),
        rows * k,
        scratch.len()
    );
    let (codes, params): (Vec<u8>, Vec<u8>) = match fmt {
        WeightFmt::Q4_0 => {
            let (c, p) = quantize_q4_0_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q4_1 => {
            let (c, p) = quantize_q4_1_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q5_0 => {
            let (c, p) = quantize_q5_0_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q8_0 => {
            let (c, p) = quantize_q8_0_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::F16 => {
            let mut c = Vec::with_capacity(rows * k * 2);
            for &v in scratch.iter() {
                c.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            (c, Vec::new())
        }
        WeightFmt::Bf16 => {
            let mut c = Vec::with_capacity(rows * k * 2);
            for &v in scratch.iter() {
                c.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            (c, Vec::new())
        }
    };
    anyhow::ensure!(codes.len() == nc, "{}: packed codes size mismatch", names.join("+"));
    anyhow::ensure!(params.len() == np, "{}: packed params size mismatch", names.join("+"));
    cache.put(key.as_bytes(), &codes, &params);
    Ok(PackedMat { codes, params, rows, k, fmt })
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr_cache::Cache;
    use crate::cohere_asr::{quantize_q4_1_rows, CohereAsrConfig, WeightFmt};
    use crate::safetensors::Safetensors;

    #[test]
    fn validate_config_structural_invariants() {
        let cfg = test_support::tiny_config(1);
        validate_config(&cfg).unwrap();
        let mut bad = cfg.clone();
        bad.enc_head_dim = 8;
        assert!(validate_config(&bad).is_err());
        let mut bad = cfg.clone();
        bad.dec_heads = 3;
        bad.dec_kv_heads = 2;
        assert!(validate_config(&bad).is_err());
        let mut bad = cfg.clone();
        bad.enc_conv_kernel = 7;
        assert!(validate_config(&bad).is_err());
    }

    #[test]
    fn nano_auto_fallback_matches_only_nano_dims() {
        let nano = CohereAsrConfig {
            enc_layers: 24,
            enc_dim: 768,
            enc_heads: 8,
            enc_head_dim: 96,
            enc_inter: 2304,
            enc_conv_kernel: 9,
            enc_ff_scale: 0.5,
            enc_rms_eps: 2.44140625e-10,
            enc_rope_theta: 10_000.0,
            enc_sub_channels: 256,
            enc_sub_factor: 8,
            num_mel_bins: 128,
            dec_layers: 4,
            dec_dim: 1024,
            dec_heads: 8,
            dec_kv_heads: 4,
            dec_head_dim: 128,
            dec_inter: 3072,
            dec_rms_eps: 2.44140625e-10,
            dec_rope_theta: 10_000.0,
            dec_max_pos: 4096,
            vocab_size: 16384,
            eos_token_id: 3,
            bos_token_id: 4,
            decoder_start_token_id: 13764,
        };
        assert!(is_nano_config(&nano));
        let mut c = nano.clone();
        c.enc_layers = 12;
        assert!(!is_nano_config(&c));
        let mut c = nano.clone();
        c.dec_heads = 4;
        assert!(!is_nano_config(&c));
        let mut c = nano.clone();
        c.vocab_size = 8192;
        assert!(!is_nano_config(&c));
        let mut c = nano;
        c.enc_dim = 512;
        assert!(!is_nano_config(&c));
    }

    #[test]
    fn packed_matrix_loader_roundtrip_and_cache_hit() {
        let dir = tempfile::tempdir().unwrap();
        let data: Vec<f32> = (0..4 * 64).map(|i| ((i * 17) % 23) as f32 * 0.25 - 2.0).collect();
        test_support::write_safetensors(dir.path(), &[("w", &[4, 64], &data)]).unwrap();
        let st = Safetensors::open_dir(dir.path()).unwrap();
        let mut scratch = Vec::new();
        let names = vec!["w".to_string()];
        let mut cache = Cache::open(dir.path(), &st, "cohere-cpu-test");
        let mat = load_packed_mat(&mut cache, &st, &names, 4, 64, WeightFmt::Q4_1, &mut scratch).unwrap();
        cache.finish();
        let (codes, params) = quantize_q4_1_rows(&data, 4, 64);
        assert_eq!(mat.codes, codes);
        assert_eq!(mat.params, bytemuck::cast_slice::<u16, u8>(&params).to_vec());
        let cache_path = dir.path().join(".lunatic-cohere-cpu-test.asrc");
        assert!(cache_path.is_file(), "cache file missing at {}", cache_path.display());

        let mut cache2 = Cache::open(dir.path(), &st, "cohere-cpu-test");
        let mat2 = load_packed_mat(&mut cache2, &st, &names, 4, 64, WeightFmt::Q4_1, &mut scratch).unwrap();
        assert_eq!(mat.codes, mat2.codes);
        assert_eq!(mat.params, mat2.params);
        cache2.finish();

        let mut cache3 = Cache::open(dir.path(), &st, "cohere-cpu-test-f16");
        let f16_mat = load_packed_mat(&mut cache3, &st, &names, 4, 64, WeightFmt::F16, &mut scratch).unwrap();
        assert_eq!(f16_mat.params.len(), 0);
        assert_eq!(f16_mat.codes.len(), 4 * 64 * 2);
        cache3.finish();

        let mut cache4 = Cache::open(dir.path(), &st, "cohere-cpu-test");
        assert!(load_packed_mat(&mut cache4, &st, &names, 5, 64, WeightFmt::Q4_1, &mut scratch).is_err());
        assert!(load_packed_mat(&mut cache4, &st, &["missing".to_string()], 4, 64, WeightFmt::Q4_1, &mut scratch).is_err());
    }
}
