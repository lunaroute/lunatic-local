//! Pure-Rust CPU inference engine for OpenAI Whisper (`whisper`: Large v3, Large v3 Turbo and
//! other Hugging Face Whisper checkpoints).
//!
//! - Reuses the exact `WhisperMelFrontend` log-mel frontend, `WhisperTokenizer` and the packed
//!   GGML weight formats (`.asrc` cache) shared with the AVX2/AVX-512 CPU ASR engine.
//! - Encoder: `conv1` (k=3 s=1 p=1) + gelu, `conv2` (k=3 s=2 p=1) + gelu, positional embedding,
//!   pre-norm MHA + MLP blocks over `max_source_positions` frames, final LayerNorm.
//! - Decoder: batched 4-token prompt prefill (`gemv_batch`) + greedy autoregressive decode with
//!   a self-attention KV cache and per-layer precomputed cross-attention K/V.
//! - Encoder GEMMs run on the shared blocked AVX-512 VNNI / AVX-512 / AVX2 / scalar kernels;
//!   encoder self-attention uses multi-query chunked `attention_range` (4x K/V reuse on AVX-512
//!   for `dh=64`); GELU and LayerNorm use AVX-512 / AVX2 intrinsics; decoder GEMV uses the
//!   int8-activation VNNI path on capable (Zen 4/5, Sapphire Rapids+) hosts.
//! - Weights stay packed in RAM; activations and accumulators are f32.

use anyhow::{Result, bail};
use std::path::Path;
use std::time::Instant;

use crate::asr_cache::Cache;
use crate::cohere_asr::{
    CohereQuant, CohereTiming, WeightFmt, quantize_q4_0_rows, quantize_q4_1_rows,
    quantize_q5_0_rows, quantize_q8_0_rows,
};
use crate::cohere_asr_cpu::kernels::Vnni;
use crate::cohere_asr_cpu::pool::Pool;
use crate::cohere_asr_cpu::{
    PackedMat, SimdPath, attention_range, attn_head, dequant_block, gemm, gemm_shared_x, gemv,
    gemv_act_q8, gemv_batch, load_packed_mat, packed_sizes, resolve_act_q8, resolve_threads,
};
use crate::safetensors::Safetensors;
use crate::whisper::{
    WHISPER_CHUNK_FRAMES, WHISPER_CHUNK_SAMPLES, WHISPER_SAMPLE_RATE, WhisperChunkStats,
    WhisperConfig, WhisperFilterOptions, WhisperMelFrontend, WhisperTokenizer,
    finalize_whisper_chunk, has_token_repeat_loop,
};

const PROMPT_LEN_FIXED: usize = 4;
const LN_EPS: f32 = 1e-5;
/// Largest decoder position count shared with the GPU engine (`max_target_positions`).
const MAX_DEC_POS: usize = 448;

/// Structural validation for the CPU Whisper engine (any Hugging Face Whisper checkpoint).
pub fn supports_config(cfg: &WhisperConfig) -> bool {
    cfg.d_model > 0
        && cfg.d_model % 32 == 0
        && cfg.enc_heads > 0
        && cfg.dec_heads > 0
        && cfg.head_dim > 0
        && cfg.enc_heads * cfg.head_dim == cfg.d_model
        && cfg.dec_heads * cfg.head_dim == cfg.d_model
        && cfg.enc_ffn_dim > 0
        && cfg.enc_ffn_dim % 32 == 0
        && cfg.dec_ffn_dim > 0
        && cfg.dec_ffn_dim % 32 == 0
        && cfg.enc_layers > 0
        && cfg.dec_layers > 0
        && cfg.num_mel_bins > 0
        && cfg.max_source_positions == WHISPER_CHUNK_FRAMES / 2
        && cfg.max_target_positions >= PROMPT_LEN_FIXED
        && cfg.max_target_positions <= MAX_DEC_POS
        && cfg.vocab_size > 0
}

/// Configurations validated for automatic CPU fallback on hosts without an ASR-capable GPU
/// (Whisper Large v3 / Large v3 Turbo and the standard OpenAI Whisper geometries).
pub fn supports_auto_fallback(cfg: &WhisperConfig) -> bool {
    supports_config(cfg)
        && cfg.head_dim == 64
        && (51865..=51866).contains(&cfg.vocab_size)
        && cfg.max_source_positions == 1500
        && cfg.num_mel_bins <= 128
}

fn validate_config(cfg: &WhisperConfig) -> Result<()> {
    anyhow::ensure!(
        cfg.d_model > 0 && cfg.d_model % 32 == 0,
        "d_model ({}) must be a positive multiple of 32",
        cfg.d_model
    );
    anyhow::ensure!(
        cfg.enc_heads > 0 && cfg.dec_heads > 0,
        "attention heads must be > 0"
    );
    anyhow::ensure!(
        cfg.enc_heads * cfg.head_dim == cfg.d_model && cfg.dec_heads * cfg.head_dim == cfg.d_model,
        "unsupported Whisper head geometry: d_model={}, enc_heads={}, dec_heads={}, head_dim={}",
        cfg.d_model,
        cfg.enc_heads,
        cfg.dec_heads,
        cfg.head_dim
    );
    anyhow::ensure!(
        cfg.enc_ffn_dim > 0 && cfg.enc_ffn_dim % 32 == 0,
        "encoder_ffn_dim ({}) must be a positive multiple of 32",
        cfg.enc_ffn_dim
    );
    anyhow::ensure!(
        cfg.dec_ffn_dim > 0 && cfg.dec_ffn_dim % 32 == 0,
        "decoder_ffn_dim ({}) must be a positive multiple of 32",
        cfg.dec_ffn_dim
    );
    anyhow::ensure!(
        cfg.enc_layers > 0 && cfg.dec_layers > 0,
        "layer counts must be > 0"
    );
    anyhow::ensure!(cfg.num_mel_bins > 0, "num_mel_bins must be > 0");
    anyhow::ensure!(
        cfg.max_source_positions == WHISPER_CHUNK_FRAMES / 2,
        "unsupported max_source_positions {} (expected {})",
        cfg.max_source_positions,
        WHISPER_CHUNK_FRAMES / 2
    );
    anyhow::ensure!(
        cfg.max_target_positions >= PROMPT_LEN_FIXED,
        "max_target_positions ({}) must be >= {PROMPT_LEN_FIXED}",
        cfg.max_target_positions
    );
    anyhow::ensure!(cfg.vocab_size > 0, "vocab_size must be > 0");
    Ok(())
}

#[inline]
fn gelu_scalar(x: f32) -> f32 {
    let c = (0.7978845608f32 * x * (1.0 + 0.044715f32 * x * x)).clamp(-15.0, 15.0);
    0.5 * x * (1.0 + c.tanh())
}

#[inline]
fn ensure_len_u16(buf: &mut Vec<u16>, len: usize) {
    if buf.capacity() < len {
        buf.resize(len, 0);
    } else {
        // SAFETY: every caller writes the full `0..len` region before reading from `buf`.
        unsafe { buf.set_len(len) };
    }
}

#[inline]
fn ensure_len(buf: &mut Vec<f32>, len: usize) {
    if buf.capacity() < len {
        buf.resize(len, 0.0);
    } else {
        // SAFETY: every caller writes the full `0..len` region before reading from `buf`.
        unsafe { buf.set_len(len) };
    }
}

#[derive(Clone, Copy)]
struct SharedPtr<T>(*mut T);

// SAFETY: `SharedPtr` is only used to hand disjoint out-of-bounds offsets of one buffer
// to the scoped worker pool, which joins every worker before the borrow ends.
unsafe impl<T> Send for SharedPtr<T> {}
unsafe impl<T> Sync for SharedPtr<T> {}

impl<T> SharedPtr<T> {
    #[inline]
    unsafe fn at(self, idx: usize) -> *mut T {
        unsafe { self.0.add(idx) }
    }
    #[inline]
    fn base(self) -> *mut T {
        self.0
    }
}

fn par_for_each(pool: &Pool, n: usize, task: impl Fn(usize) + Sync) {
    if n == 0 {
        return;
    }
    let threads = pool.threads();
    if n < 4 || threads <= 1 {
        for i in 0..n {
            task(i);
        }
        return;
    }
    // Dynamic work-stealing avoids Zen 5 / Zen 5c straggler stalls at barriers.
    let step = (n / (threads * 8)).clamp(1, 32);
    let next = std::sync::atomic::AtomicUsize::new(0);
    pool.run(&|_| loop {
        let lo = next.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
        if lo >= n {
            break;
        }
        let hi = (lo + step).min(n);
        for i in lo..hi {
            task(i);
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod simd_ops {
    use super::LN_EPS;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn attn_head_f16kv_d64_avx512(
        q: *const f32,
        k_f16: *const u16,
        v_f16: *const u16,
        t: usize,
        out: *mut f32,
    ) {
        let q0 = unsafe { _mm512_loadu_ps(q) };
        let q1 = unsafe { _mm512_loadu_ps(q.add(16)) };
        let q2 = unsafe { _mm512_loadu_ps(q.add(32)) };
        let q3 = unsafe { _mm512_loadu_ps(q.add(48)) };
        let mut m_run = f32::NEG_INFINITY;
        let mut l_run = 0.0f32;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut blk = [0.0f32; 16];
        let mut tk = 0usize;
        while tk + 16 <= t {
            for g in 0..4 {
                let kr = unsafe { k_f16.add((tk + g * 4) * 64) };
                macro_rules! kdot {
                    ($off:expr) => {{
                        let kp = unsafe { kr.add($off) };
                        let kv0 =
                            _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(kp as *const __m256i) });
                        let kv1 = _mm512_cvtph_ps(unsafe {
                            _mm256_loadu_si256(kp.add(16) as *const __m256i)
                        });
                        let kv2 = _mm512_cvtph_ps(unsafe {
                            _mm256_loadu_si256(kp.add(32) as *const __m256i)
                        });
                        let kv3 = _mm512_cvtph_ps(unsafe {
                            _mm256_loadu_si256(kp.add(48) as *const __m256i)
                        });
                        _mm512_fmadd_ps(
                            q3,
                            kv3,
                            _mm512_fmadd_ps(
                                q2,
                                kv2,
                                _mm512_fmadd_ps(q1, kv1, _mm512_mul_ps(q0, kv0)),
                            ),
                        )
                    }};
                }
                let a0 = kdot!(0);
                let a1 = kdot!(64);
                let a2 = kdot!(128);
                let a3 = kdot!(192);
                let b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps::<1>(a0));
                let b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps::<1>(a1));
                let b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps::<1>(a2));
                let b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps::<1>(a3));
                let u = _mm256_hadd_ps(_mm256_hadd_ps(b0, b1), _mm256_hadd_ps(b2, b3));
                let s4 = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps::<1>(u));
                unsafe { _mm_storeu_ps(blk.as_mut_ptr().add(g * 4), s4) };
            }
            let sv = unsafe { _mm512_loadu_ps(blk.as_ptr()) };
            let m_blk = _mm512_reduce_max_ps(sv);
            let m_new = m_run.max(m_blk);
            if m_run > f32::NEG_INFINITY {
                let alpha = (m_run - m_new).exp();
                l_run *= alpha;
                let av = _mm512_set1_ps(alpha);
                acc0 = _mm512_mul_ps(acc0, av);
                acc1 = _mm512_mul_ps(acc1, av);
                acc2 = _mm512_mul_ps(acc2, av);
                acc3 = _mm512_mul_ps(acc3, av);
            }
            m_run = m_new;
            let wv = unsafe { exp512_ps(_mm512_sub_ps(sv, _mm512_set1_ps(m_new))) };
            l_run += _mm512_reduce_add_ps(wv);
            unsafe { _mm512_storeu_ps(blk.as_mut_ptr(), wv) };
            for j in 0..16 {
                let vr = unsafe { v_f16.add((tk + j) * 64) };
                let w = _mm512_set1_ps(blk[j]);
                acc0 = _mm512_fmadd_ps(
                    w,
                    _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr as *const __m256i) }),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    w,
                    _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr.add(16) as *const __m256i) }),
                    acc1,
                );
                acc2 = _mm512_fmadd_ps(
                    w,
                    _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr.add(32) as *const __m256i) }),
                    acc2,
                );
                acc3 = _mm512_fmadd_ps(
                    w,
                    _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr.add(48) as *const __m256i) }),
                    acc3,
                );
            }
            tk += 16;
        }
        while tk < t {
            let kp = unsafe { k_f16.add(tk * 64) };
            let s = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                q3,
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(kp.add(48) as *const __m256i) }),
                _mm512_fmadd_ps(
                    q2,
                    _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(kp.add(32) as *const __m256i) }),
                    _mm512_fmadd_ps(
                        q1,
                        _mm512_cvtph_ps(unsafe {
                            _mm256_loadu_si256(kp.add(16) as *const __m256i)
                        }),
                        _mm512_mul_ps(
                            q0,
                            _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(kp as *const __m256i) }),
                        ),
                    ),
                ),
            ));
            let m_new = m_run.max(s);
            if m_run > f32::NEG_INFINITY {
                let alpha = (m_run - m_new).exp();
                l_run *= alpha;
                let av = _mm512_set1_ps(alpha);
                acc0 = _mm512_mul_ps(acc0, av);
                acc1 = _mm512_mul_ps(acc1, av);
                acc2 = _mm512_mul_ps(acc2, av);
                acc3 = _mm512_mul_ps(acc3, av);
            }
            m_run = m_new;
            let w = (s - m_new).exp();
            l_run += w;
            let vr = unsafe { v_f16.add(tk * 64) };
            let wv = _mm512_set1_ps(w);
            acc0 = _mm512_fmadd_ps(
                wv,
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr as *const __m256i) }),
                acc0,
            );
            acc1 = _mm512_fmadd_ps(
                wv,
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr.add(16) as *const __m256i) }),
                acc1,
            );
            acc2 = _mm512_fmadd_ps(
                wv,
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr.add(32) as *const __m256i) }),
                acc2,
            );
            acc3 = _mm512_fmadd_ps(
                wv,
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(vr.add(48) as *const __m256i) }),
                acc3,
            );
            tk += 1;
        }
        let iv = _mm512_set1_ps(1.0 / l_run);
        unsafe {
            _mm512_storeu_ps(out, _mm512_mul_ps(acc0, iv));
            _mm512_storeu_ps(out.add(16), _mm512_mul_ps(acc1, iv));
            _mm512_storeu_ps(out.add(32), _mm512_mul_ps(acc2, iv));
            _mm512_storeu_ps(out.add(48), _mm512_mul_ps(acc3, iv));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    pub(super) unsafe fn pack_f16_d64_avx512(src: *const f32, dst: *mut u16) {
        for g in 0..4 {
            let v = unsafe { _mm512_loadu_ps(src.add(g * 16)) };
            let h = _mm512_cvtps_ph::<0>(v);
            unsafe { _mm256_storeu_si256(dst.add(g * 16) as *mut __m256i, h) };
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx2")]
    pub(super) unsafe fn pack_f16_add_bias_d64_avx512(
        src: *const f32,
        bias: *const f32,
        dst: *mut u16,
    ) {
        for g in 0..4 {
            let v = _mm512_add_ps(unsafe { _mm512_loadu_ps(src.add(g * 16)) }, unsafe {
                _mm512_loadu_ps(bias.add(g * 16))
            });
            let h = _mm512_cvtps_ph::<0>(v);
            unsafe { _mm256_storeu_si256(dst.add(g * 16) as *mut __m256i, h) };
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn exp512_ps(x: __m512) -> __m512 {
        let x = _mm512_min_ps(
            _mm512_max_ps(x, _mm512_set1_ps(-88.0)),
            _mm512_set1_ps(88.0),
        );
        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm512_set1_ps(0.693359375);
        let ln2_lo = _mm512_set1_ps(-2.12194440e-4);
        let n = _mm512_roundscale_ps::<8>(_mm512_mul_ps(x, log2e));
        let r = _mm512_fnmadd_ps(n, ln2_lo, _mm512_fnmadd_ps(n, ln2_hi, x));
        let mut p = _mm512_set1_ps(1.0 / 720.0);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 120.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 24.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 6.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        let ni = _mm512_cvtps_epi32(n);
        let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
            ni,
            _mm512_set1_epi32(127),
        )));
        _mm512_mul_ps(p, pow2n)
    }

    // Exact tanh-approximation GELU matching `gelu_scalar` / GPU shader:
    //   c = clamp(0.7978845608 * x * (1 + 0.044715 * x^2), -15, 15)
    //   0.5 * x * (1 + tanh(c)) == x / (1 + exp(-2*c))
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) unsafe fn gelu512_ps(x: __m512) -> __m512 {
        let k0 = _mm512_set1_ps(0.7978845608);
        let k1 = _mm512_set1_ps(0.044715);
        let one = _mm512_set1_ps(1.0);
        let x2 = _mm512_mul_ps(x, x);
        let inner = _mm512_mul_ps(k0, _mm512_mul_ps(x, _mm512_fmadd_ps(k1, x2, one)));
        let c = _mm512_min_ps(
            _mm512_max_ps(inner, _mm512_set1_ps(-15.0)),
            _mm512_set1_ps(15.0),
        );
        let e = unsafe { exp512_ps(_mm512_mul_ps(c, _mm512_set1_ps(-2.0))) };
        _mm512_div_ps(x, _mm512_add_ps(one, e))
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
    pub(super) unsafe fn gelu256_ps(x: __m256) -> __m256 {
        let k0 = _mm256_set1_ps(0.7978845608);
        let k1 = _mm256_set1_ps(0.044715);
        let one = _mm256_set1_ps(1.0);
        let x2 = _mm256_mul_ps(x, x);
        let inner = _mm256_mul_ps(k0, _mm256_mul_ps(x, _mm256_fmadd_ps(k1, x2, one)));
        let c = _mm256_min_ps(
            _mm256_max_ps(inner, _mm256_set1_ps(-15.0)),
            _mm256_set1_ps(15.0),
        );
        let e = unsafe { exp256_ps(_mm256_mul_ps(c, _mm256_set1_ps(-2.0))) };
        _mm256_div_ps(x, _mm256_add_ps(one, e))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehl_ps(s, s);
        let s = _mm_add_ps(s, sh);
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn gelu_bias_row_avx512(row: *mut f32, bias: *const f32, dim: usize) {
        let mut i = 0usize;
        while i + 16 <= dim {
            let v = _mm512_add_ps(unsafe { _mm512_loadu_ps(row.add(i)) }, unsafe {
                _mm512_loadu_ps(bias.add(i))
            });
            unsafe { _mm512_storeu_ps(row.add(i), gelu512_ps(v)) };
            i += 16;
        }
        while i < dim {
            unsafe { *row.add(i) = super::gelu_scalar(*row.add(i) + *bias.add(i)) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gelu_bias_row_avx2(row: *mut f32, bias: *const f32, dim: usize) {
        let mut i = 0usize;
        while i + 8 <= dim {
            let v = _mm256_add_ps(unsafe { _mm256_loadu_ps(row.add(i)) }, unsafe {
                _mm256_loadu_ps(bias.add(i))
            });
            unsafe { _mm256_storeu_ps(row.add(i), gelu256_ps(v)) };
            i += 8;
        }
        while i < dim {
            unsafe { *row.add(i) = super::gelu_scalar(*row.add(i) + *bias.add(i)) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn bias_gelu_pos_row_avx512(
        row: *mut f32,
        bias: *const f32,
        pos: *const f32,
        dim: usize,
    ) {
        let mut i = 0usize;
        while i + 16 <= dim {
            let v = _mm512_add_ps(unsafe { _mm512_loadu_ps(row.add(i)) }, unsafe {
                _mm512_loadu_ps(bias.add(i))
            });
            let g = unsafe { gelu512_ps(v) };
            let r = _mm512_add_ps(g, unsafe { _mm512_loadu_ps(pos.add(i)) });
            unsafe { _mm512_storeu_ps(row.add(i), r) };
            i += 16;
        }
        while i < dim {
            unsafe {
                *row.add(i) = super::gelu_scalar(*row.add(i) + *bias.add(i)) + *pos.add(i);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bias_gelu_pos_row_avx2(
        row: *mut f32,
        bias: *const f32,
        pos: *const f32,
        dim: usize,
    ) {
        let mut i = 0usize;
        while i + 8 <= dim {
            let v = _mm256_add_ps(unsafe { _mm256_loadu_ps(row.add(i)) }, unsafe {
                _mm256_loadu_ps(bias.add(i))
            });
            let g = unsafe { gelu256_ps(v) };
            let r = _mm256_add_ps(g, unsafe { _mm256_loadu_ps(pos.add(i)) });
            unsafe { _mm256_storeu_ps(row.add(i), r) };
            i += 8;
        }
        while i < dim {
            unsafe {
                *row.add(i) = super::gelu_scalar(*row.add(i) + *bias.add(i)) + *pos.add(i);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn layer_norm_row_avx512(
        src: *const f32,
        dst: *mut f32,
        n: usize,
        w: *const f32,
        b: *const f32,
    ) {
        let mut sv = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            sv = _mm512_add_ps(sv, unsafe { _mm512_loadu_ps(src.add(i)) });
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(sv);
        while i < n {
            sum += unsafe { *src.add(i) };
            i += 1;
        }
        let mean = sum / n as f32;
        let mv = _mm512_set1_ps(mean);
        let mut vv = _mm512_setzero_ps();
        i = 0;
        while i + 16 <= n {
            let d = _mm512_sub_ps(unsafe { _mm512_loadu_ps(src.add(i)) }, mv);
            vv = _mm512_fmadd_ps(d, d, vv);
            i += 16;
        }
        let mut var = _mm512_reduce_add_ps(vv);
        while i < n {
            let d = unsafe { *src.add(i) } - mean;
            var += d * d;
            i += 1;
        }
        let inv = (var / n as f32 + LN_EPS).sqrt().recip();
        let iv = _mm512_set1_ps(inv);
        i = 0;
        while i + 16 <= n {
            let d = _mm512_mul_ps(
                _mm512_sub_ps(unsafe { _mm512_loadu_ps(src.add(i)) }, mv),
                iv,
            );
            let r = _mm512_fmadd_ps(d, unsafe { _mm512_loadu_ps(w.add(i)) }, unsafe {
                _mm512_loadu_ps(b.add(i))
            });
            unsafe { _mm512_storeu_ps(dst.add(i), r) };
            i += 16;
        }
        while i < n {
            unsafe {
                *dst.add(i) = (*src.add(i) - mean) * inv * *w.add(i) + *b.add(i);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn layer_norm_row_avx2(
        src: *const f32,
        dst: *mut f32,
        n: usize,
        w: *const f32,
        b: *const f32,
    ) {
        let mut sv = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            sv = _mm256_add_ps(sv, unsafe { _mm256_loadu_ps(src.add(i)) });
            i += 8;
        }
        let mut sum = unsafe { hsum256(sv) };
        while i < n {
            sum += unsafe { *src.add(i) };
            i += 1;
        }
        let mean = sum / n as f32;
        let mv = _mm256_set1_ps(mean);
        let mut vv = _mm256_setzero_ps();
        i = 0;
        while i + 8 <= n {
            let d = _mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, mv);
            vv = _mm256_fmadd_ps(d, d, vv);
            i += 8;
        }
        let mut var = unsafe { hsum256(vv) };
        while i < n {
            let d = unsafe { *src.add(i) } - mean;
            var += d * d;
            i += 1;
        }
        let inv = (var / n as f32 + LN_EPS).sqrt().recip();
        let iv = _mm256_set1_ps(inv);
        i = 0;
        while i + 8 <= n {
            let d = _mm256_mul_ps(
                _mm256_sub_ps(unsafe { _mm256_loadu_ps(src.add(i)) }, mv),
                iv,
            );
            let r = _mm256_fmadd_ps(d, unsafe { _mm256_loadu_ps(w.add(i)) }, unsafe {
                _mm256_loadu_ps(b.add(i))
            });
            unsafe { _mm256_storeu_ps(dst.add(i), r) };
            i += 8;
        }
        while i < n {
            unsafe {
                *dst.add(i) = (*src.add(i) - mean) * inv * *w.add(i) + *b.add(i);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn residual_bias_layer_norm_row_avx512(
        h: *mut f32,
        proj: *const f32,
        bias: *const f32,
        dst: *mut f32,
        n: usize,
        w: *const f32,
        b: *const f32,
    ) {
        let mut sv = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let hv = _mm512_add_ps(
                unsafe { _mm512_loadu_ps(h.add(i)) },
                _mm512_add_ps(unsafe { _mm512_loadu_ps(proj.add(i)) }, unsafe {
                    _mm512_loadu_ps(bias.add(i))
                }),
            );
            unsafe { _mm512_storeu_ps(h.add(i), hv) };
            sv = _mm512_add_ps(sv, hv);
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(sv);
        while i < n {
            let v = unsafe { *h.add(i) + *proj.add(i) + *bias.add(i) };
            unsafe { *h.add(i) = v };
            sum += v;
            i += 1;
        }
        let mean = sum / n as f32;
        let mv = _mm512_set1_ps(mean);
        let mut vv = _mm512_setzero_ps();
        i = 0;
        while i + 16 <= n {
            let d = _mm512_sub_ps(unsafe { _mm512_loadu_ps(h.add(i)) }, mv);
            vv = _mm512_fmadd_ps(d, d, vv);
            i += 16;
        }
        let mut var = _mm512_reduce_add_ps(vv);
        while i < n {
            let d = unsafe { *h.add(i) } - mean;
            var += d * d;
            i += 1;
        }
        let inv = (var / n as f32 + LN_EPS).sqrt().recip();
        let iv = _mm512_set1_ps(inv);
        i = 0;
        while i + 16 <= n {
            let d = _mm512_mul_ps(_mm512_sub_ps(unsafe { _mm512_loadu_ps(h.add(i)) }, mv), iv);
            let r = _mm512_fmadd_ps(d, unsafe { _mm512_loadu_ps(w.add(i)) }, unsafe {
                _mm512_loadu_ps(b.add(i))
            });
            unsafe { _mm512_storeu_ps(dst.add(i), r) };
            i += 16;
        }
        while i < n {
            unsafe {
                *dst.add(i) = (*h.add(i) - mean) * inv * *w.add(i) + *b.add(i);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn residual_bias_layer_norm_row_avx2(
        h: *mut f32,
        proj: *const f32,
        bias: *const f32,
        dst: *mut f32,
        n: usize,
        w: *const f32,
        b: *const f32,
    ) {
        let mut sv = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let hv = _mm256_add_ps(
                unsafe { _mm256_loadu_ps(h.add(i)) },
                _mm256_add_ps(unsafe { _mm256_loadu_ps(proj.add(i)) }, unsafe {
                    _mm256_loadu_ps(bias.add(i))
                }),
            );
            unsafe { _mm256_storeu_ps(h.add(i), hv) };
            sv = _mm256_add_ps(sv, hv);
            i += 8;
        }
        let mut sum = unsafe { hsum256(sv) };
        while i < n {
            let v = unsafe { *h.add(i) + *proj.add(i) + *bias.add(i) };
            unsafe { *h.add(i) = v };
            sum += v;
            i += 1;
        }
        let mean = sum / n as f32;
        let mv = _mm256_set1_ps(mean);
        let mut vv = _mm256_setzero_ps();
        i = 0;
        while i + 8 <= n {
            let d = _mm256_sub_ps(unsafe { _mm256_loadu_ps(h.add(i)) }, mv);
            vv = _mm256_fmadd_ps(d, d, vv);
            i += 8;
        }
        let mut var = unsafe { hsum256(vv) };
        while i < n {
            let d = unsafe { *h.add(i) } - mean;
            var += d * d;
            i += 1;
        }
        let inv = (var / n as f32 + LN_EPS).sqrt().recip();
        let iv = _mm256_set1_ps(inv);
        i = 0;
        while i + 8 <= n {
            let d = _mm256_mul_ps(_mm256_sub_ps(unsafe { _mm256_loadu_ps(h.add(i)) }, mv), iv);
            let r = _mm256_fmadd_ps(d, unsafe { _mm256_loadu_ps(w.add(i)) }, unsafe {
                _mm256_loadu_ps(b.add(i))
            });
            unsafe { _mm256_storeu_ps(dst.add(i), r) };
            i += 8;
        }
        while i < n {
            unsafe {
                *dst.add(i) = (*h.add(i) - mean) * inv * *w.add(i) + *b.add(i);
            }
            i += 1;
        }
    }
}

#[inline]
fn layer_norm_row_scalar(src: *const f32, dst: *mut f32, n: usize, w: *const f32, b: *const f32) {
    unsafe {
        let s = std::slice::from_raw_parts(src, n);
        let mut mean = 0.0f32;
        for &v in s {
            mean += v;
        }
        mean /= n as f32;
        let mut var = 0.0f32;
        for &v in s {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / n as f32 + LN_EPS).sqrt();
        let out = std::slice::from_raw_parts_mut(dst, n);
        let ww = std::slice::from_raw_parts(w, n);
        let bb = std::slice::from_raw_parts(b, n);
        for i in 0..n {
            out[i] = (s[i] - mean) * inv * ww[i] + bb[i];
        }
    }
}

#[cfg(test)]
#[inline]
fn layer_norm_row(src: *const f32, dst: *mut f32, n: usize, w: *const f32, b: *const f32) {
    layer_norm_row_scalar(src, dst, n, w, b);
}

#[inline]
fn layer_norm_row_simd(
    src: *const f32,
    dst: *mut f32,
    n: usize,
    w: *const f32,
    b: *const f32,
    simd: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdPath::Avx512 => {
            unsafe { simd_ops::layer_norm_row_avx512(src, dst, n, w, b) };
            return;
        }
        SimdPath::Avx2 => {
            unsafe { simd_ops::layer_norm_row_avx2(src, dst, n, w, b) };
            return;
        }
        SimdPath::Scalar => {}
    }
    let _ = simd;
    layer_norm_row_scalar(src, dst, n, w, b);
}

#[allow(clippy::too_many_arguments)]
fn layer_norm_rows(
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    dim: usize,
    w: &[f32],
    b: &[f32],
    simd: SimdPath,
    pool: &Pool,
) {
    assert_eq!(src.len(), rows * dim);
    assert_eq!(dst.len(), rows * dim);
    let dp = SharedPtr(dst.as_mut_ptr());
    par_for_each(pool, rows, |r| unsafe {
        layer_norm_row_simd(
            src.as_ptr().add(r * dim),
            dp.at(r * dim),
            dim,
            w.as_ptr(),
            b.as_ptr(),
            simd,
        );
    });
}

/// `h += proj + bias`, then `dst = LayerNorm(h)` for one token row.
#[allow(clippy::too_many_arguments)]
#[inline]
fn residual_bias_layer_norm_row(
    h: *mut f32,
    proj: *const f32,
    bias: *const f32,
    dst: *mut f32,
    n: usize,
    w: *const f32,
    b: *const f32,
    simd: SimdPath,
) {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdPath::Avx512 => {
            unsafe { simd_ops::residual_bias_layer_norm_row_avx512(h, proj, bias, dst, n, w, b) };
            return;
        }
        SimdPath::Avx2 => {
            unsafe { simd_ops::residual_bias_layer_norm_row_avx2(h, proj, bias, dst, n, w, b) };
            return;
        }
        SimdPath::Scalar => {}
    }
    let _ = simd;
    unsafe {
        let hr = std::slice::from_raw_parts_mut(h, n);
        let pr = std::slice::from_raw_parts(proj, n);
        let br = std::slice::from_raw_parts(bias, n);
        for i in 0..n {
            hr[i] += pr[i] + br[i];
        }
    }
    layer_norm_row_scalar(h as *const f32, dst, n, w, b);
}

#[inline]
fn gelu_bias_row_simd(row: *mut f32, bias: *const f32, dim: usize, simd: SimdPath) {
    #[cfg(target_arch = "x86_64")]
    match simd {
        SimdPath::Avx512 => {
            unsafe { simd_ops::gelu_bias_row_avx512(row, bias, dim) };
            return;
        }
        SimdPath::Avx2 => {
            unsafe { simd_ops::gelu_bias_row_avx2(row, bias, dim) };
            return;
        }
        SimdPath::Scalar => {}
    }
    let _ = simd;
    unsafe {
        for i in 0..dim {
            *row.add(i) = gelu_scalar(*row.add(i) + *bias.add(i));
        }
    }
}

/// `dst = gelu(src + bias)` elementwise over `rows` rows of `dim`.
fn gelu_bias_rows_inplace(
    src_bias: &mut [f32],
    bias: &[f32],
    rows: usize,
    dim: usize,
    simd: SimdPath,
    pool: &Pool,
) {
    assert_eq!(src_bias.len(), rows * dim);
    assert_eq!(bias.len(), dim);
    if rows == 1 {
        gelu_bias_row_simd(src_bias.as_mut_ptr(), bias.as_ptr(), dim, simd);
        return;
    }
    let sp = SharedPtr(src_bias.as_mut_ptr());
    let bias_ro: &[f32] = bias;
    par_for_each(pool, rows, |r| unsafe {
        gelu_bias_row_simd(sp.at(r * dim), bias_ro.as_ptr(), dim, simd);
    });
}

/// `h = gelu(h + bias) + pos` elementwise over `rows` rows of `dim`.
fn bias_gelu_pos_rows(
    h: &mut [f32],
    bias: &[f32],
    pos: &[f32],
    rows: usize,
    dim: usize,
    simd: SimdPath,
    pool: &Pool,
) {
    assert_eq!(h.len(), rows * dim);
    assert_eq!(bias.len(), dim);
    assert_eq!(pos.len(), rows * dim);
    let hp = SharedPtr(h.as_mut_ptr());
    let bias_ro: &[f32] = bias;
    let pos_ro: &[f32] = pos;
    par_for_each(pool, rows, |r| unsafe {
        #[cfg(target_arch = "x86_64")]
        match simd {
            SimdPath::Avx512 => {
                simd_ops::bias_gelu_pos_row_avx512(
                    hp.at(r * dim),
                    bias_ro.as_ptr(),
                    pos_ro.as_ptr().add(r * dim),
                    dim,
                );
                return;
            }
            SimdPath::Avx2 => {
                simd_ops::bias_gelu_pos_row_avx2(
                    hp.at(r * dim),
                    bias_ro.as_ptr(),
                    pos_ro.as_ptr().add(r * dim),
                    dim,
                );
                return;
            }
            SimdPath::Scalar => {}
        }
        let _ = simd;
        let row = std::slice::from_raw_parts_mut(hp.at(r * dim), dim);
        let prow = &pos_ro[r * dim..(r + 1) * dim];
        for i in 0..dim {
            row[i] = gelu_scalar(row[i] + bias_ro[i]) + prow[i];
        }
    });
}

#[inline]
fn add_bias(h: &mut [f32], bias: &[f32]) {
    assert_eq!(h.len(), bias.len());
    for (v, b) in h.iter_mut().zip(bias) {
        *v += b;
    }
}

fn log_load(
    simd: SimdPath,
    threads: usize,
    act_q8: bool,
    vnni: Vnni,
    quant: CohereQuant,
    weight_bytes: usize,
    cfg: &WhisperConfig,
    ms: f64,
) {
    eprintln!(
        "WhisperCpu loaded: {}L enc + {}L dec (d={}, vocab={}) [{:?}] {:.1} MiB CPU [{}, {} threads{}{}] in {:.0} ms",
        cfg.enc_layers,
        cfg.dec_layers,
        cfg.d_model,
        cfg.vocab_size,
        quant,
        weight_bytes as f64 / (1024.0 * 1024.0),
        simd.as_str(),
        threads,
        if act_q8 && !matches!(quant.dec, WeightFmt::F16 | WeightFmt::Bf16) {
            ", int8-act GEMV"
        } else {
            ""
        },
        vnni.label(quant.dec),
        ms
    );
}

struct EncLayerW {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv: PackedMat,
    q_b: Vec<f32>,
    v_b: Vec<f32>,
    o: PackedMat,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: PackedMat,
    fc1_b: Vec<f32>,
    fc2: PackedMat,
    fc2_b: Vec<f32>,
}

struct DecLayerW {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    sqkv: PackedMat,
    sqkv_b: Vec<f32>,
    so: PackedMat,
    so_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    cq: PackedMat,
    cq_b: Vec<f32>,
    ckv: PackedMat,
    cv_b: Vec<f32>,
    co: PackedMat,
    co_b: Vec<f32>,
    ln3_w: Vec<f32>,
    ln3_b: Vec<f32>,
    fc1: PackedMat,
    fc1_b: Vec<f32>,
    fc2: PackedMat,
    fc2_b: Vec<f32>,
}

#[derive(Default)]
struct EncScratch {
    col: Vec<f32>,
    h1: Vec<f32>,
    n: Vec<f32>,
    qkv: Vec<f32>,
    aq: Vec<f32>,
    ak: Vec<f32>,
    av: Vec<f32>,
    ao: Vec<f32>,
    tmp: Vec<f32>,
    kv_tmp: Vec<f32>,
}

#[derive(Default)]
struct DecScratch {
    h: Vec<f32>,
    n: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    ao: Vec<f32>,
    tmp: Vec<f32>,
    ffn: Vec<f32>,
    logits: Vec<f32>,
    // Batched prompt prefill scratch (`m = PROMPT_LEN_FIXED`).
    h_b: Vec<f32>,
    n_b: Vec<f32>,
    qkv_b: Vec<f32>,
    ao_b: Vec<f32>,
    tmp_b: Vec<f32>,
    ffn_b: Vec<f32>,
}

#[derive(Default)]
struct DecCaches {
    self_k: Vec<Vec<f32>>,
    self_v: Vec<Vec<f32>>,
    cross_k: Vec<Vec<f32>>,
    cross_v: Vec<Vec<f32>>,
    cross_k_f16: Vec<Vec<u16>>,
    cross_v_f16: Vec<Vec<u16>>,
}

fn packed_bytes(mat: &PackedMat) -> usize {
    mat.codes.len() + mat.params.len()
}

fn read_tensor(st: &Safetensors, name: &str, expected: usize) -> Result<Vec<f32>> {
    let values = st.read_f32(name)?;
    anyhow::ensure!(
        values.len() == expected,
        "{name}: expected {expected} values, got {}",
        values.len()
    );
    Ok(values)
}

/// Pack a f32 row-major `[rows, k]` matrix into one of the GGML formats.
fn pack_f32_rows(data: &[f32], rows: usize, k: usize, fmt: WeightFmt) -> (Vec<u8>, Vec<u8>) {
    match fmt {
        WeightFmt::Q4_0 => {
            let (c, p) = quantize_q4_0_rows(data, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q4_1 => {
            let (c, p) = quantize_q4_1_rows(data, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q5_0 => {
            let (c, p) = quantize_q5_0_rows(data, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q8_0 => {
            let (c, p) = quantize_q8_0_rows(data, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::F16 => {
            let mut c = Vec::with_capacity(rows * k * 2);
            for &v in data {
                c.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
            (c, Vec::new())
        }
        WeightFmt::Bf16 => {
            let mut c = Vec::with_capacity(rows * k * 2);
            for &v in data {
                c.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
            (c, Vec::new())
        }
    }
}

/// Reorder a PyTorch Conv1d k=3 weight `[c_out, c_in, 3]` into `[c_out, 3 * c_in]` (kernel-tap
/// major: `[k=0: c_in, k=1: c_in, k=2: c_in]`) and zero-pad columns to a multiple of 32 so the
/// matrix can use the shared packed GEMM kernels.
fn load_conv1d(
    cache: &mut Cache,
    st: &Safetensors,
    name: &str,
    c_out: usize,
    c_in: usize,
    fmt: WeightFmt,
) -> Result<PackedMat> {
    let k = 3 * c_in;
    let k_pad = k.next_multiple_of(32);
    let (nc, np) = packed_sizes(fmt, c_out, k_pad);
    let key = format!("{name}:conv1d:{c_out}:{c_in}:{fmt:?}\0");
    if let Some((codes, params)) = cache.get(key.as_bytes(), nc, np) {
        return Ok(PackedMat {
            codes: codes.to_vec(),
            params: params.to_vec(),
            rows: c_out,
            k: k_pad,
            fmt,
        });
    }
    let raw = st.read_f32(name)?;
    anyhow::ensure!(
        raw.len() == c_out * c_in * 3,
        "{name}: expected {} weights, got {}",
        c_out * c_in * 3,
        raw.len()
    );
    let mut data = vec![0.0f32; c_out * k_pad];
    for o in 0..c_out {
        let out_row = &mut data[o * k_pad..(o + 1) * k_pad];
        for c in 0..c_in {
            for t in 0..3 {
                out_row[t * c_in + c] = raw[(o * c_in + c) * 3 + t];
            }
        }
    }
    let (codes, params) = pack_f32_rows(&data, c_out, k_pad, fmt);
    anyhow::ensure!(codes.len() == nc, "{name}: packed codes size mismatch");
    anyhow::ensure!(params.len() == np, "{name}: packed params size mismatch");
    cache.put(key.as_bytes(), &codes, &params);
    Ok(PackedMat {
        codes,
        params,
        rows: c_out,
        k: k_pad,
        fmt,
    })
}

/// im2col row `t` for a stride-`stride`, kernel-3, pad-1 Conv1d over `[t_in, c_in]` input,
/// written into `row[..k_pad]` (zero-padded beyond `3 * c_in`).
fn im2col_row(input: &[f32], t_in: usize, c_in: usize, t: usize, stride: usize, row: &mut [f32]) {
    let k = 3 * c_in;
    for j in 0..k {
        row[j] = 0.0;
    }
    for tap in 0..3usize {
        let src_t = (t * stride + tap) as isize - 1;
        if src_t < 0 || src_t >= t_in as isize {
            continue;
        }
        let src = (src_t as usize) * c_in;
        row[tap * c_in..(tap + 1) * c_in].copy_from_slice(&input[src..src + c_in]);
    }
}

#[allow(clippy::too_many_arguments)]
fn split_qkv_bias(
    qkv: &[f32],
    q_b: &[f32],
    v_b: &[f32],
    t: usize,
    heads: usize,
    dh: usize,
    qscale: f32,
    aq: &mut [f32],
    ak: &mut [f32],
    av: &mut [f32],
    pool: &Pool,
) {
    let d = heads * dh;
    assert_eq!(qkv.len(), t * 3 * d);
    let qp = SharedPtr(aq.as_mut_ptr());
    let kp = SharedPtr(ak.as_mut_ptr());
    let vp = SharedPtr(av.as_mut_ptr());
    // Head-outer parallelization: every worker writes contiguous `[t, dh]` slices
    // instead of strided `h * t * dh` scatters across 20 heads.
    par_for_each(pool, heads, |h| {
        let base_off = h * t * dh;
        let h_off = h * dh;
        let qb = &q_b[h_off..h_off + dh];
        let vb = &v_b[h_off..h_off + dh];
        for ti in 0..t {
            let row = &qkv[ti * 3 * d..ti * 3 * d + 3 * d];
            let off = base_off + ti * dh;
            unsafe {
                let qdst = std::slice::from_raw_parts_mut(qp.at(off), dh);
                let kdst = std::slice::from_raw_parts_mut(kp.at(off), dh);
                let vdst = std::slice::from_raw_parts_mut(vp.at(off), dh);
                for j in 0..dh {
                    qdst[j] = (row[h_off + j] + qb[j]) * qscale;
                    kdst[j] = row[d + h_off + j];
                    vdst[j] = row[2 * d + h_off + j] + vb[j];
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn encoder_attention(
    aq: &[f32],
    ak: &[f32],
    av: &[f32],
    t: usize,
    heads: usize,
    dh: usize,
    out: &mut [f32],
    simd: SimdPath,
    pool: &Pool,
) {
    let d = heads * dh;
    let qp = SharedPtr(aq.as_ptr() as *mut f32);
    let kp = SharedPtr(ak.as_ptr() as *mut f32);
    let vp = SharedPtr(av.as_ptr() as *mut f32);
    let op = SharedPtr(out.as_mut_ptr());
    let chunks = t.div_ceil(32).clamp(1, 16);
    let total = heads * chunks;
    if pool.threads() <= 1 || total < 4 {
        for task in 0..total {
            let h = task / chunks;
            let ci = task % chunks;
            let per = t.div_ceil(chunks);
            let qs = ci * per;
            let qe = (qs + per).min(t);
            if qs < qe {
                unsafe {
                    attention_range(
                        qp.base().add(h * t * dh),
                        kp.base().add(h * t * dh),
                        vp.base().add(h * t * dh),
                        op.at(h * dh),
                        d,
                        t,
                        dh,
                        qs,
                        qe,
                        simd,
                    );
                }
            }
        }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    pool.run(&|_| loop {
        let task = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if task >= total {
            break;
        }
        let h = task / chunks;
        let ci = task % chunks;
        let per = t.div_ceil(chunks);
        let qs = ci * per;
        let qe = (qs + per).min(t);
        if qs >= qe {
            continue;
        }
        unsafe {
            attention_range(
                qp.base().add(h * t * dh),
                kp.base().add(h * t * dh),
                vp.base().add(h * t * dh),
                op.at(h * dh),
                d,
                t,
                dh,
                qs,
                qe,
                simd,
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn encoder_layer_forward(
    l: &EncLayerW,
    cfg: &WhisperConfig,
    h: &mut [f32],
    t: usize,
    s: &mut EncScratch,
    simd: SimdPath,
    pool: &Pool,
) {
    let d = cfg.d_model;
    let heads = cfg.enc_heads;
    let dh = cfg.head_dim;
    let ffn = cfg.enc_ffn_dim;
    let qscale = (dh as f32).sqrt().recip();

    // Pre-norm 1
    let h = &mut h[..t * d];
    ensure_len(&mut s.n, t * d);
    layer_norm_rows(h, &mut s.n[..t * d], t, d, &l.ln1_w, &l.ln1_b, simd, pool);

    // Self-attention
    ensure_len(&mut s.qkv, t * 3 * d);
    gemm(
        &l.qkv,
        &s.n[..t * d],
        t,
        &mut s.qkv[..t * 3 * d],
        simd,
        pool,
    );
    ensure_len(&mut s.aq, heads * t * dh);
    ensure_len(&mut s.ak, heads * t * dh);
    ensure_len(&mut s.av, heads * t * dh);
    split_qkv_bias(
        &s.qkv[..t * 3 * d],
        &l.q_b,
        &l.v_b,
        t,
        heads,
        dh,
        qscale,
        &mut s.aq[..heads * t * dh],
        &mut s.ak[..heads * t * dh],
        &mut s.av[..heads * t * dh],
        pool,
    );
    ensure_len(&mut s.ao, t * d);
    encoder_attention(
        &s.aq[..heads * t * dh],
        &s.ak[..heads * t * dh],
        &s.av[..heads * t * dh],
        t,
        heads,
        dh,
        &mut s.ao[..t * d],
        simd,
        pool,
    );

    ensure_len(&mut s.tmp, t * d);
    gemm(&l.o, &s.ao[..t * d], t, &mut s.tmp[..t * d], simd, pool);

    // Residual + pre-norm 2
    let hp = SharedPtr(h.as_mut_ptr());
    let np = SharedPtr(s.n.as_mut_ptr());
    {
        let tmp: &[f32] = &s.tmp[..t * d];
        let o_b: &[f32] = &l.o_b;
        let ln2_w: &[f32] = &l.ln2_w;
        let ln2_b: &[f32] = &l.ln2_b;
        par_for_each(pool, t, |ti| unsafe {
            residual_bias_layer_norm_row(
                hp.at(ti * d),
                tmp.as_ptr().add(ti * d),
                o_b.as_ptr(),
                np.at(ti * d),
                d,
                ln2_w.as_ptr(),
                ln2_b.as_ptr(),
                simd,
            );
        });
    }

    // MLP
    ensure_len(&mut s.tmp, t * ffn);
    gemm(&l.fc1, &s.n[..t * d], t, &mut s.tmp[..t * ffn], simd, pool);
    gelu_bias_rows_inplace(&mut s.tmp[..t * ffn], &l.fc1_b, t, ffn, simd, pool);
    ensure_len(&mut s.ao, t * d);
    gemm(&l.fc2, &s.tmp[..t * ffn], t, &mut s.ao[..t * d], simd, pool);
    {
        let ao: &[f32] = &s.ao[..t * d];
        let fc2_b: &[f32] = &l.fc2_b;
        par_for_each(pool, t, |ti| unsafe {
            let row = std::slice::from_raw_parts_mut(hp.at(ti * d), d);
            let proj = &ao[ti * d..(ti + 1) * d];
            for i in 0..d {
                row[i] += proj[i] + fc2_b[i];
            }
        });
    }
}

/// Decoder self-attention: for short causal prefixes (`pos < 32`) run sequentially on the
/// caller thread to avoid a pool barrier for tiny dot products; parallelize across heads once
/// `pos` grows.
#[allow(clippy::too_many_arguments)]
fn dec_self_attention(
    qkv: &[f32],
    cache_k: &mut [f32],
    cache_v: &mut [f32],
    max_pos: usize,
    pos: usize,
    heads: usize,
    dh: usize,
    qscale: f32,
    out: &mut [f32],
    q_scaled: &mut [f32],
    simd: SimdPath,
    pool: &Pool,
) {
    let d = heads * dh;
    if pos < 32 || pool.threads() <= 1 {
        for h in 0..heads {
            let base = h * max_pos * dh;
            let qh = h * dh;
            cache_k[base + pos * dh..base + (pos + 1) * dh]
                .copy_from_slice(&qkv[d + qh..d + qh + dh]);
            cache_v[base + pos * dh..base + (pos + 1) * dh]
                .copy_from_slice(&qkv[2 * d + qh..2 * d + qh + dh]);
            for j in 0..dh {
                q_scaled[qh + j] = qkv[qh + j] * qscale;
            }
            unsafe {
                attn_head(
                    q_scaled.as_ptr().add(qh),
                    cache_k.as_ptr().add(base),
                    cache_v.as_ptr().add(base),
                    pos + 1,
                    dh,
                    out.as_mut_ptr().add(qh),
                    std::ptr::null_mut(),
                    false,
                    simd,
                );
            }
        }
        return;
    }
    let kp = SharedPtr(cache_k.as_mut_ptr());
    let vp = SharedPtr(cache_v.as_mut_ptr());
    let qp = SharedPtr(q_scaled.as_mut_ptr());
    let op = SharedPtr(out.as_mut_ptr());
    par_for_each(pool, heads, |h| {
        let base = h * max_pos * dh;
        let qh = h * dh;
        unsafe {
            let dst_k = kp.at(base + pos * dh);
            let dst_v = vp.at(base + pos * dh);
            let qs = qp.at(qh);
            for j in 0..dh {
                *dst_k.add(j) = qkv[d + qh + j];
                *dst_v.add(j) = qkv[2 * d + qh + j];
                *qs.add(j) = qkv[qh + j] * qscale;
            }
            attn_head(
                qs as *const f32,
                kp.base().add(base),
                vp.base().add(base),
                pos + 1,
                dh,
                op.at(qh),
                std::ptr::null_mut(),
                false,
                simd,
            );
        }
    });
}

/// Batched prompt cross-attention over `m` tokens (`q_b` `[m, d]`, `out_b` `[m, d]`):
/// transposes `m` queries per head into `[heads, m, dh]` and calls `attention_range` once
/// per head so `cache_k`/`cache_v` (`[heads, t_enc, dh]`) are swept once instead of `m` times.
#[allow(clippy::too_many_arguments)]
fn dec_cross_attention_batch(
    q_b: &[f32],
    cq_b: &[f32],
    cache_k: &[f32],
    cache_v: &[f32],
    m: usize,
    t_enc: usize,
    heads: usize,
    dh: usize,
    qscale: f32,
    out_b: &mut [f32],
    q_heads: &mut [f32],
    simd: SimdPath,
    pool: &Pool,
) {
    let d = heads * dh;
    assert_eq!(q_b.len(), m * d);
    assert_eq!(out_b.len(), m * d);
    assert!(q_heads.len() >= heads * m * dh);
    let kp = SharedPtr(cache_k.as_ptr() as *mut f32);
    let vp = SharedPtr(cache_v.as_ptr() as *mut f32);
    let qp = SharedPtr(q_heads.as_mut_ptr());
    let op = SharedPtr(out_b.as_mut_ptr());
    if pool.threads() <= 1 || heads < 4 {
        for h in 0..heads {
            let h_off = h * dh;
            let qh_base = h * m * dh;
            for mi in 0..m {
                for j in 0..dh {
                    q_heads[qh_base + mi * dh + j] =
                        (q_b[mi * d + h_off + j] + cq_b[h_off + j]) * qscale;
                }
            }
            unsafe {
                attention_range(
                    q_heads.as_ptr().add(qh_base),
                    cache_k.as_ptr().add(h * t_enc * dh),
                    cache_v.as_ptr().add(h * t_enc * dh),
                    out_b.as_mut_ptr().add(h_off),
                    d,
                    t_enc,
                    dh,
                    0,
                    m,
                    simd,
                );
            }
        }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    pool.run(&|_| loop {
        let h = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if h >= heads {
            break;
        }
        let h_off = h * dh;
        let qh_base = h * m * dh;
        unsafe {
            let qdst = qp.at(qh_base);
            for mi in 0..m {
                for j in 0..dh {
                    *qdst.add(mi * dh + j) = (q_b[mi * d + h_off + j] + cq_b[h_off + j]) * qscale;
                }
            }
            attention_range(
                qdst as *const f32,
                kp.base().add(h * t_enc * dh),
                vp.base().add(h * t_enc * dh),
                op.at(h_off),
                d,
                t_enc,
                dh,
                0,
                m,
                simd,
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn dec_cross_attention(
    q: &[f32],
    cq_b: &[f32],
    cache_k: &[f32],
    cache_v: &[f32],
    t_enc: usize,
    heads: usize,
    dh: usize,
    qscale: f32,
    out: &mut [f32],
    q_scaled: &mut [f32],
    simd: SimdPath,
    pool: &Pool,
) {
    let kp = SharedPtr(cache_k.as_ptr() as *mut f32);
    let vp = SharedPtr(cache_v.as_ptr() as *mut f32);
    let qp = SharedPtr(q_scaled.as_mut_ptr());
    let op = SharedPtr(out.as_mut_ptr());
    // Atomic work-stealing across `heads` (e.g. 20 heads on 12 workers): avoids
    // the `20.div_ceil(12) = 2` chunk imbalance where 10 workers did 2 heads and
    // 2 workers sat idle.
    if pool.threads() <= 1 || heads < 4 {
        for h in 0..heads {
            let hq = h * dh;
            for j in 0..dh {
                q_scaled[hq + j] = (q[hq + j] + cq_b[hq + j]) * qscale;
            }
            unsafe {
                attn_head(
                    q_scaled.as_ptr().add(hq),
                    cache_k.as_ptr().add(h * t_enc * dh),
                    cache_v.as_ptr().add(h * t_enc * dh),
                    t_enc,
                    dh,
                    out.as_mut_ptr().add(hq),
                    std::ptr::null_mut(),
                    false,
                    simd,
                );
            }
        }
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    pool.run(&|_| loop {
        let h = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if h >= heads {
            break;
        }
        let hq = h * dh;
        unsafe {
            let qs = qp.at(hq);
            for j in 0..dh {
                *qs.add(j) = (q[hq + j] + cq_b[hq + j]) * qscale;
            }
            attn_head(
                qs as *const f32,
                kp.base().add(h * t_enc * dh),
                vp.base().add(h * t_enc * dh),
                t_enc,
                dh,
                op.at(hq),
                std::ptr::null_mut(),
                false,
                simd,
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn dec_cross_attention_f16_batch(
    q_b: &[f32],
    cq_b: &[f32],
    cache_k_f16: &[u16],
    cache_v_f16: &[u16],
    m: usize,
    t_enc: usize,
    heads: usize,
    qscale: f32,
    out_b: &mut [f32],
    q_scaled: &mut [f32],
    pool: &Pool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let dh = 64usize;
        let d = heads * dh;
        let kp = SharedPtr(cache_k_f16.as_ptr() as *mut u16);
        let vp = SharedPtr(cache_v_f16.as_ptr() as *mut u16);
        let qp = SharedPtr(q_scaled.as_mut_ptr());
        let op = SharedPtr(out_b.as_mut_ptr());
        let total = heads * m;
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_| loop {
            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if idx >= total {
                break;
            }
            let h = idx / m;
            let mi = idx % m;
            let h_off = h * dh;
            let q_off = idx * dh;
            unsafe {
                let qs = qp.at(q_off);
                for j in 0..dh {
                    *qs.add(j) = (q_b[mi * d + h_off + j] + cq_b[h_off + j]) * qscale;
                }
                simd_ops::attn_head_f16kv_d64_avx512(
                    qs as *const f32,
                    kp.base().add(h * t_enc * dh),
                    vp.base().add(h * t_enc * dh),
                    t_enc,
                    op.at(mi * d + h_off),
                );
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        q_b,
        cq_b,
        cache_k_f16,
        cache_v_f16,
        m,
        t_enc,
        heads,
        qscale,
        out_b,
        q_scaled,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
fn dec_cross_attention_f16(
    q: &[f32],
    cq_b: &[f32],
    cache_k_f16: &[u16],
    cache_v_f16: &[u16],
    t_enc: usize,
    heads: usize,
    qscale: f32,
    out: &mut [f32],
    q_scaled: &mut [f32],
    pool: &Pool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let dh = 64usize;
        let kp = SharedPtr(cache_k_f16.as_ptr() as *mut u16);
        let vp = SharedPtr(cache_v_f16.as_ptr() as *mut u16);
        let qp = SharedPtr(q_scaled.as_mut_ptr());
        let op = SharedPtr(out.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_| loop {
            let h = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if h >= heads {
                break;
            }
            let hq = h * dh;
            unsafe {
                let qs = qp.at(hq);
                for j in 0..dh {
                    *qs.add(j) = (q[hq + j] + cq_b[hq + j]) * qscale;
                }
                simd_ops::attn_head_f16kv_d64_avx512(
                    qs as *const f32,
                    kp.base().add(h * t_enc * dh),
                    vp.base().add(h * t_enc * dh),
                    t_enc,
                    op.at(hq),
                );
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        q,
        cq_b,
        cache_k_f16,
        cache_v_f16,
        t_enc,
        heads,
        qscale,
        out,
        q_scaled,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
fn build_cross_cache_f16(
    kv_tmp: &[f32],
    cv_b: &[f32],
    t_enc: usize,
    heads: usize,
    cross_k_f16: &mut [u16],
    cross_v_f16: &mut [u16],
    pool: &Pool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let dh = 64usize;
        let d = heads * dh;
        assert_eq!(kv_tmp.len(), t_enc * 2 * d);
        let kp = SharedPtr(cross_k_f16.as_mut_ptr());
        let vp = SharedPtr(cross_v_f16.as_mut_ptr());
        par_for_each(pool, heads, |h| {
            let base_off = h * t_enc * dh;
            let h_off = h * dh;
            let vb = &cv_b[h_off..h_off + dh];
            for t in 0..t_enc {
                let row = &kv_tmp[t * 2 * d..t * 2 * d + 2 * d];
                let off = base_off + t * dh;
                unsafe {
                    simd_ops::pack_f16_d64_avx512(row.as_ptr().add(h_off), kp.at(off));
                    simd_ops::pack_f16_add_bias_d64_avx512(
                        row.as_ptr().add(d + h_off),
                        vb.as_ptr(),
                        vp.at(off),
                    );
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (kv_tmp, cv_b, t_enc, heads, cross_k_f16, cross_v_f16, pool);
}

#[allow(clippy::too_many_arguments)]
fn build_cross_cache(
    kv_tmp: &[f32],
    cv_b: &[f32],
    t_enc: usize,
    heads: usize,
    dh: usize,
    cross_k: &mut [f32],
    cross_v: &mut [f32],
    pool: &Pool,
) {
    let d = heads * dh;
    assert_eq!(kv_tmp.len(), t_enc * 2 * d);
    let kp = SharedPtr(cross_k.as_mut_ptr());
    let vp = SharedPtr(cross_v.as_mut_ptr());
    // Head-outer parallelization for contiguous `[t_enc, dh]` cache writes.
    par_for_each(pool, heads, |h| {
        let base_off = h * t_enc * dh;
        let h_off = h * dh;
        let vb = &cv_b[h_off..h_off + dh];
        for t in 0..t_enc {
            let row = &kv_tmp[t * 2 * d..t * 2 * d + 2 * d];
            let off = base_off + t * dh;
            unsafe {
                let kdst = std::slice::from_raw_parts_mut(kp.at(off), dh);
                let vdst = std::slice::from_raw_parts_mut(vp.at(off), dh);
                kdst.copy_from_slice(&row[h_off..h_off + dh]);
                for j in 0..dh {
                    vdst[j] = row[d + h_off + j] + vb[j];
                }
            }
        }
    });
}

pub struct WhisperCpu {
    cfg: WhisperConfig,
    simd: SimdPath,
    act_q8: bool,
    threads: usize,
    pool: Pool,
    tok: WhisperTokenizer,
    mel: WhisperMelFrontend,
    conv1_w: PackedMat,
    conv1_b: Vec<f32>,
    conv2_w: PackedMat,
    conv2_b: Vec<f32>,
    enc_pos: Vec<f32>,
    enc_layers: Vec<EncLayerW>,
    enc_ln_w: Vec<f32>,
    enc_ln_b: Vec<f32>,
    dec_layers: Vec<DecLayerW>,
    dec_ln_w: Vec<f32>,
    dec_ln_b: Vec<f32>,
    dec_pos: Vec<f32>,
    embed: PackedMat,
    lm_head: Option<PackedMat>,
    enc_h: Vec<f32>,
    enc_out: Vec<f32>,
    scratch: EncScratch,
    dec_scratch: DecScratch,
    caches: DecCaches,
}

impl WhisperCpu {
    pub fn load(dir: &Path, quant: CohereQuant) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = WhisperConfig::from_dir(dir)?;
        validate_config(&cfg)?;
        let simd = SimdPath::resolve(std::env::var("LUNATIC_ASR_SIMD").ok().as_deref())?;
        let act_q8 = resolve_act_q8(std::env::var("LUNATIC_ASR_ACT_Q8").ok().as_deref(), simd)?;
        // Standard OpenAI Whisper geometries (Large v3 / Large v3 Turbo: 32L encoder, d=1280,
        // head_dim=64) validated 27/28 / 26/28 on the 14-language FLEURS suite against GPU Q4_1,
        // so `LUNATIC_ASR_VNNI=auto` enables the 512-bit / AVX-VNNI Q4_1 int8 encoder GEMM for
        // any `Q4_1` encoder preset (`q4_1`, `q4_1:q8_0`, etc.; pass `LUNATIC_ASR_VNNI=decoder`
        // to keep f32 encoder GEMMs).
        let vnni_raw = std::env::var("LUNATIC_ASR_VNNI").ok();
        let vnni_eff = match vnni_raw.as_deref().map(str::trim) {
            None | Some("") | Some("auto")
                if supports_auto_fallback(&cfg)
                    && cfg.d_model >= 1024
                    && matches!(quant.enc, WeightFmt::Q4_1 | WeightFmt::Q8_0) =>
            {
                Some("1")
            }
            other => other,
        };
        let vnni = Vnni::resolve(vnni_eff, simd, act_q8, false, quant.enc, quant.dec)?;
        let threads = resolve_threads(std::env::var("LUNATIC_ASR_THREADS").ok().as_deref())?;
        let tok = WhisperTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;
        let mel = WhisperMelFrontend::new(cfg.num_mel_bins);
        let d = cfg.d_model;
        let ffn = cfg.enc_ffn_dim;
        let dffn = cfg.dec_ffn_dim;
        let mut cache = Cache::open(
            dir,
            &st,
            &format!("whisper-cpu-{:?}-{:?}", quant.enc, quant.dec),
        );
        let mut scratch: Vec<f32> = Vec::new();

        let conv1_w = load_conv1d(
            &mut cache,
            &st,
            "model.encoder.conv1.weight",
            d,
            cfg.num_mel_bins,
            WeightFmt::F16,
        )?;
        let conv1_b = read_tensor(&st, "model.encoder.conv1.bias", d)?;
        let conv2_w = load_conv1d(
            &mut cache,
            &st,
            "model.encoder.conv2.weight",
            d,
            d,
            WeightFmt::F16,
        )?;
        let conv2_b = read_tensor(&st, "model.encoder.conv2.bias", d)?;
        let enc_pos = read_tensor(
            &st,
            "model.encoder.embed_positions.weight",
            cfg.max_source_positions * d,
        )?;

        let mut enc_layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("model.encoder.layers.{l}");
            let names = |suffixes: &[&str]| -> Vec<String> {
                suffixes.iter().map(|s| format!("{p}.{s}")).collect()
            };
            let qkv = load_packed_mat(
                &mut cache,
                &st,
                &names(&[
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ]),
                3 * d,
                d,
                quant.enc,
                &mut scratch,
            )?;
            let o = load_packed_mat(
                &mut cache,
                &st,
                &names(&["self_attn.out_proj.weight"]),
                d,
                d,
                quant.enc,
                &mut scratch,
            )?;
            let fc1 = load_packed_mat(
                &mut cache,
                &st,
                &names(&["fc1.weight"]),
                ffn,
                d,
                quant.enc,
                &mut scratch,
            )?;
            let fc2 = load_packed_mat(
                &mut cache,
                &st,
                &names(&["fc2.weight"]),
                d,
                ffn,
                quant.enc,
                &mut scratch,
            )?;
            enc_layers.push(EncLayerW {
                ln1_w: read_tensor(&st, &format!("{p}.self_attn_layer_norm.weight"), d)?,
                ln1_b: read_tensor(&st, &format!("{p}.self_attn_layer_norm.bias"), d)?,
                qkv,
                q_b: read_tensor(&st, &format!("{p}.self_attn.q_proj.bias"), d)?,
                v_b: read_tensor(&st, &format!("{p}.self_attn.v_proj.bias"), d)?,
                o,
                o_b: read_tensor(&st, &format!("{p}.self_attn.out_proj.bias"), d)?,
                ln2_w: read_tensor(&st, &format!("{p}.final_layer_norm.weight"), d)?,
                ln2_b: read_tensor(&st, &format!("{p}.final_layer_norm.bias"), d)?,
                fc1,
                fc1_b: read_tensor(&st, &format!("{p}.fc1.bias"), ffn)?,
                fc2,
                fc2_b: read_tensor(&st, &format!("{p}.fc2.bias"), d)?,
            });
        }
        let enc_ln_w = read_tensor(&st, "model.encoder.layer_norm.weight", d)?;
        let enc_ln_b = read_tensor(&st, "model.encoder.layer_norm.bias", d)?;

        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        for l in 0..cfg.dec_layers {
            let p = format!("model.decoder.layers.{l}");
            let names = |suffixes: &[&str]| -> Vec<String> {
                suffixes.iter().map(|s| format!("{p}.{s}")).collect()
            };
            let sqkv = load_packed_mat(
                &mut cache,
                &st,
                &names(&[
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ]),
                3 * d,
                d,
                quant.dec,
                &mut scratch,
            )?;
            let mut sqkv_b = Vec::with_capacity(3 * d);
            sqkv_b.extend(read_tensor(&st, &format!("{p}.self_attn.q_proj.bias"), d)?);
            sqkv_b.resize(2 * d, 0.0f32); // k_proj has no bias
            sqkv_b.extend(read_tensor(&st, &format!("{p}.self_attn.v_proj.bias"), d)?);
            let so = load_packed_mat(
                &mut cache,
                &st,
                &names(&["self_attn.out_proj.weight"]),
                d,
                d,
                quant.dec,
                &mut scratch,
            )?;
            let cq = load_packed_mat(
                &mut cache,
                &st,
                &names(&["encoder_attn.q_proj.weight"]),
                d,
                d,
                quant.dec,
                &mut scratch,
            )?;
            // Cross K/V uses Q8_0 for quantized presets (half the weight bytes of F16 and
            // runs on 512-bit AVX-512 VNNI `vpdpbusd` with pre-packed `enc_out`), keeping
            // full F16/BF16 when the preset requests an unquantized encoder.
            let ckv_fmt = match quant.enc {
                WeightFmt::F16 | WeightFmt::Bf16
                    if matches!(quant.dec, WeightFmt::F16 | WeightFmt::Bf16) =>
                {
                    quant.enc
                }
                _ => WeightFmt::Q8_0,
            };
            let ckv = load_packed_mat(
                &mut cache,
                &st,
                &names(&["encoder_attn.k_proj.weight", "encoder_attn.v_proj.weight"]),
                2 * d,
                d,
                ckv_fmt,
                &mut scratch,
            )?;
            let co = load_packed_mat(
                &mut cache,
                &st,
                &names(&["encoder_attn.out_proj.weight"]),
                d,
                d,
                quant.dec,
                &mut scratch,
            )?;
            let fc1 = load_packed_mat(
                &mut cache,
                &st,
                &names(&["fc1.weight"]),
                dffn,
                d,
                quant.dec,
                &mut scratch,
            )?;
            let fc2 = load_packed_mat(
                &mut cache,
                &st,
                &names(&["fc2.weight"]),
                d,
                dffn,
                quant.dec,
                &mut scratch,
            )?;
            dec_layers.push(DecLayerW {
                ln1_w: read_tensor(&st, &format!("{p}.self_attn_layer_norm.weight"), d)?,
                ln1_b: read_tensor(&st, &format!("{p}.self_attn_layer_norm.bias"), d)?,
                sqkv,
                sqkv_b,
                so,
                so_b: read_tensor(&st, &format!("{p}.self_attn.out_proj.bias"), d)?,
                ln2_w: read_tensor(&st, &format!("{p}.encoder_attn_layer_norm.weight"), d)?,
                ln2_b: read_tensor(&st, &format!("{p}.encoder_attn_layer_norm.bias"), d)?,
                cq,
                cq_b: read_tensor(&st, &format!("{p}.encoder_attn.q_proj.bias"), d)?,
                ckv,
                cv_b: read_tensor(&st, &format!("{p}.encoder_attn.v_proj.bias"), d)?,
                co,
                co_b: read_tensor(&st, &format!("{p}.encoder_attn.out_proj.bias"), d)?,
                ln3_w: read_tensor(&st, &format!("{p}.final_layer_norm.weight"), d)?,
                ln3_b: read_tensor(&st, &format!("{p}.final_layer_norm.bias"), d)?,
                fc1,
                fc1_b: read_tensor(&st, &format!("{p}.fc1.bias"), dffn)?,
                fc2,
                fc2_b: read_tensor(&st, &format!("{p}.fc2.bias"), d)?,
            });
        }
        let dec_ln_w = read_tensor(&st, "model.decoder.layer_norm.weight", d)?;
        let dec_ln_b = read_tensor(&st, "model.decoder.layer_norm.bias", d)?;
        let dec_pos = read_tensor(
            &st,
            "model.decoder.embed_positions.weight",
            cfg.max_target_positions * d,
        )?;

        let embed = load_packed_mat(
            &mut cache,
            &st,
            &["model.decoder.embed_tokens.weight".to_string()],
            cfg.vocab_size,
            d,
            WeightFmt::F16,
            &mut scratch,
        )?;
        let lm_head = if quant.dec == WeightFmt::F16 {
            None
        } else {
            Some(load_packed_mat(
                &mut cache,
                &st,
                &["model.decoder.embed_tokens.weight".to_string()],
                cfg.vocab_size,
                d,
                quant.dec,
                &mut scratch,
            )?)
        };
        cache.finish();
        drop(scratch);

        let mut weight_bytes = packed_bytes(&conv1_w)
            + packed_bytes(&conv2_w)
            + packed_bytes(&embed)
            + enc_pos.len() * 4
            + dec_pos.len() * 4;
        if let Some(lm) = &lm_head {
            weight_bytes += packed_bytes(lm);
        }
        for l in &enc_layers {
            weight_bytes += packed_bytes(&l.qkv)
                + packed_bytes(&l.o)
                + packed_bytes(&l.fc1)
                + packed_bytes(&l.fc2)
                + 8 * d * 4;
        }
        for l in &dec_layers {
            weight_bytes += packed_bytes(&l.sqkv)
                + packed_bytes(&l.so)
                + packed_bytes(&l.cq)
                + packed_bytes(&l.ckv)
                + packed_bytes(&l.co)
                + packed_bytes(&l.fc1)
                + packed_bytes(&l.fc2)
                + (14 * d + 2 * dffn) * 4;
        }
        let mut pool = Pool::new(threads)?;
        pool.vnni = vnni;
        log_load(
            simd,
            threads,
            act_q8,
            vnni,
            quant,
            weight_bytes,
            &cfg,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(Self {
            cfg,
            simd,
            act_q8,
            threads,
            pool,
            tok,
            mel,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            enc_pos,
            enc_layers,
            enc_ln_w,
            enc_ln_b,
            dec_layers,
            dec_ln_w,
            dec_ln_b,
            dec_pos,
            embed,
            lm_head,
            enc_h: Vec::new(),
            enc_out: Vec::new(),
            scratch: EncScratch::default(),
            dec_scratch: DecScratch::default(),
            caches: DecCaches::default(),
        })
    }

    pub fn simd_path(&self) -> SimdPath {
        self.simd
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn act_q8(&self) -> bool {
        self.act_q8
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        self.transcribe_with_filter(pcm, lang, task, max_tokens, &WhisperFilterOptions::default())
    }

    pub fn transcribe_with_filter(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
        filter: &WhisperFilterOptions,
    ) -> Result<(String, CohereTiming)> {
        if pcm.len() <= WHISPER_CHUNK_SAMPLES {
            let (txt, _, tm) = self.transcribe_chunk(pcm, lang, task, max_tokens, filter)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::new();
        let mut total = CohereTiming {
            audio_s: pcm.len() as f64 / WHISPER_SAMPLE_RATE as f64,
            ..Default::default()
        };
        let mut stats = WhisperChunkStats::new();
        for ch in pcm.chunks(WHISPER_CHUNK_SAMPLES) {
            let (txt, _, tm) = self.transcribe_chunk(ch, lang, task, max_tokens, filter)?;
            let kept = !txt.is_empty();
            if kept {
                texts.push(txt);
            }
            stats.push(&tm, kept);
            total.mel_ms += tm.mel_ms;
            total.enc_ms += tm.enc_ms;
            total.dec_ms += tm.dec_ms;
            total.total_ms += tm.total_ms;
            total.enc_frames += tm.enc_frames;
            total.n_tokens += tm.n_tokens;
        }
        let joined = texts.join(" ");
        stats.finish(&joined, &mut total);
        Ok((joined, total))
    }

    fn transcribe_chunk(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
        filter: &WhisperFilterOptions,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / WHISPER_SAMPLE_RATE as f64;

        // Same framing policy as the GPU engine: classic 1500-frame window by default for
        // exact OpenAI/HF parity; WHISPER_DYNAMIC=1 trims trailing silence to a multiple of 64.
        let dynamic = std::env::var("WHISPER_DYNAMIC").ok().as_deref() == Some("1");
        let max_enc = self.cfg.max_source_positions.min(WHISPER_CHUNK_FRAMES / 2);
        let t_enc = if dynamic {
            let mel_need = (pcm.len() / 160 + 100).min(WHISPER_CHUNK_FRAMES);
            (mel_need.div_ceil(2))
                .next_multiple_of(64)
                .clamp(128, max_enc)
        } else {
            max_enc
        };
        let t_mel = t_enc * 2;

        let t_mel_start = Instant::now();
        let mel_data = self.mel.extract_frames(pcm, t_mel);
        let mel_ms = t_mel_start.elapsed().as_secs_f64() * 1e3;

        let t_enc_start = Instant::now();
        self.encode(&mel_data, t_mel, t_enc)?;
        self.build_cross_caches(t_enc);
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1e3;

        let t_dec_start = Instant::now();
        let prompt = self.tok.build_prompt(lang, task)?;
        if prompt.len() != PROMPT_LEN_FIXED {
            bail!(
                "expected {PROMPT_LEN_FIXED} Whisper prompt tokens, got {}",
                prompt.len()
            );
        }
        let max_pos = self.cfg.max_target_positions;
        let max_gen = max_tokens.min(max_pos.saturating_sub(prompt.len()));
        let mut out_ids: Vec<u32> = Vec::with_capacity(max_gen.min(128));
        let (mut tok, mut lp, no_speech_prob) = self.prefill_prompt(&prompt, t_enc)?;
        let mut pos = prompt.len();
        let mut sum_logprob = 0.0f64;
        let mut lp_count = 0usize;
        let mut loop_detected = false;
        if max_gen > 0 {
            loop {
                sum_logprob += lp as f64;
                lp_count += 1;
                if tok == self.cfg.eos_token_id || out_ids.len() >= max_gen {
                    break;
                }
                out_ids.push(tok);
                if filter.is_active() && has_token_repeat_loop(&out_ids) {
                    loop_detected = true;
                    break;
                }
                if out_ids.len() >= max_gen || pos >= max_pos {
                    break;
                }
                (tok, lp) = self.decoder_step(tok, pos, t_enc)?;
                pos += 1;
            }
        }
        let dec_ms = t_dec_start.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let raw_text = self.tok.decode(&out_ids);
        let (text, no_speech_prob, avg_logprob, compression_ratio) = finalize_whisper_chunk(
            raw_text,
            &mut out_ids,
            no_speech_prob,
            sum_logprob,
            lp_count,
            loop_detected,
            filter,
        );
        Ok((
            text,
            out_ids.clone(),
            CohereTiming {
                audio_s,
                mel_ms,
                enc_ms,
                dec_ms,
                total_ms,
                enc_frames: t_enc,
                n_tokens: out_ids.len(),
                no_speech_prob,
                avg_logprob,
                compression_ratio,
                ..Default::default()
            },
        ))
    }

    /// Encode the log-mel window `[t_mel, n_mels]` into `self.enc_out` (`[t_enc, d]`).
    fn encode(&mut self, mel: &[f32], t_mel: usize, t_enc: usize) -> Result<()> {
        let d = self.cfg.d_model;
        let n_mels = self.cfg.num_mel_bins;
        let simd = self.simd;
        anyhow::ensure!(
            mel.len() == t_mel * n_mels,
            "mel length {} != {t_mel}*{n_mels}",
            mel.len()
        );

        // Stem conv1 (k=3 s=1 p=1) + bias + gelu
        let k1_pad = self.conv1_w.k;
        ensure_len(&mut self.scratch.col, t_mel * k1_pad);
        {
            let colp = SharedPtr(self.scratch.col.as_mut_ptr());
            let pool = &self.pool;
            par_for_each(pool, t_mel, |t| {
                let row = unsafe { std::slice::from_raw_parts_mut(colp.at(t * k1_pad), k1_pad) };
                im2col_row(mel, t_mel, n_mels, t, 1, row);
            });
        }
        ensure_len(&mut self.scratch.h1, t_mel * d);
        gemm(
            &self.conv1_w,
            &self.scratch.col[..t_mel * k1_pad],
            t_mel,
            &mut self.scratch.h1[..t_mel * d],
            simd,
            &self.pool,
        );
        gelu_bias_rows_inplace(
            &mut self.scratch.h1[..t_mel * d],
            &self.conv1_b,
            t_mel,
            d,
            simd,
            &self.pool,
        );

        // Stem conv2 (k=3 s=2 p=1) + bias + gelu + encoder positions
        let k2_pad = self.conv2_w.k;
        ensure_len(&mut self.scratch.col, t_enc * k2_pad);
        {
            let h1: &[f32] = &self.scratch.h1[..t_mel * d];
            let colp = SharedPtr(self.scratch.col.as_mut_ptr());
            let pool = &self.pool;
            par_for_each(pool, t_enc, |t| {
                let row = unsafe { std::slice::from_raw_parts_mut(colp.at(t * k2_pad), k2_pad) };
                im2col_row(h1, t_mel, d, t, 2, row);
            });
        }
        ensure_len(&mut self.enc_h, t_enc * d);
        gemm(
            &self.conv2_w,
            &self.scratch.col[..t_enc * k2_pad],
            t_enc,
            &mut self.enc_h[..t_enc * d],
            simd,
            &self.pool,
        );
        bias_gelu_pos_rows(
            &mut self.enc_h[..t_enc * d],
            &self.conv2_b,
            &self.enc_pos[..t_enc * d],
            t_enc,
            d,
            simd,
            &self.pool,
        );

        // Encoder blocks
        for l in 0..self.enc_layers.len() {
            encoder_layer_forward(
                &self.enc_layers[l],
                &self.cfg,
                &mut self.enc_h[..t_enc * d],
                t_enc,
                &mut self.scratch,
                simd,
                &self.pool,
            );
        }

        ensure_len(&mut self.enc_out, t_enc * d);
        layer_norm_rows(
            &self.enc_h[..t_enc * d],
            &mut self.enc_out[..t_enc * d],
            t_enc,
            d,
            &self.enc_ln_w,
            &self.enc_ln_b,
            simd,
            &self.pool,
        );
        Ok(())
    }

    #[inline]
    fn use_f16_cross_kv(&self) -> bool {
        cfg!(target_arch = "x86_64")
            && matches!(self.simd, SimdPath::Avx512)
            && self.cfg.head_dim == 64
    }

    fn build_cross_caches(&mut self, t_enc: usize) {
        let d = self.cfg.d_model;
        let heads = self.cfg.dec_heads;
        let dh = self.cfg.head_dim;
        let layers = self.cfg.dec_layers;
        let n = heads * t_enc * dh;
        let f16_kv = self.use_f16_cross_kv();
        ensure_len(&mut self.scratch.kv_tmp, t_enc * 2 * d);
        if f16_kv {
            if self.caches.cross_k_f16.len() < layers {
                self.caches.cross_k_f16.resize_with(layers, Vec::new);
                self.caches.cross_v_f16.resize_with(layers, Vec::new);
            }
            for l in 0..layers {
                ensure_len_u16(&mut self.caches.cross_k_f16[l], n);
                ensure_len_u16(&mut self.caches.cross_v_f16[l], n);
            }
            let ckvs: Vec<&PackedMat> = self.dec_layers.iter().map(|dl| &dl.ckv).collect();
            let vnni_on = self.pool.vnni.has_vnni512_gemm();
            let enc_out = &self.enc_out[..t_enc * d];
            let kv_tmp = &mut self.scratch.kv_tmp[..t_enc * 2 * d];
            let cross_k = &mut self.caches.cross_k_f16;
            let cross_v = &mut self.caches.cross_v_f16;
            let dec_layers = &self.dec_layers;
            let pool = &self.pool;
            gemm_shared_x(
                &ckvs,
                enc_out,
                t_enc,
                self.simd,
                vnni_on,
                pool,
                |l, _mat, run_mm| {
                    run_mm(kv_tmp);
                    build_cross_cache_f16(
                        kv_tmp,
                        &dec_layers[l].cv_b,
                        t_enc,
                        heads,
                        &mut cross_k[l][..n],
                        &mut cross_v[l][..n],
                        pool,
                    );
                },
            );
            return;
        }
        if self.caches.cross_k.len() < layers {
            self.caches.cross_k.resize_with(layers, || Vec::new());
            self.caches.cross_v.resize_with(layers, || Vec::new());
        }
        for l in 0..layers {
            ensure_len(&mut self.caches.cross_k[l], n);
            ensure_len(&mut self.caches.cross_v[l], n);
        }
        let ckvs: Vec<&PackedMat> = self.dec_layers.iter().map(|dl| &dl.ckv).collect();
        let vnni_on = self.pool.vnni.has_vnni512_gemm();
        let enc_out = &self.enc_out[..t_enc * d];
        let kv_tmp = &mut self.scratch.kv_tmp[..t_enc * 2 * d];
        let cross_k = &mut self.caches.cross_k;
        let cross_v = &mut self.caches.cross_v;
        let dec_layers = &self.dec_layers;
        let pool = &self.pool;
        gemm_shared_x(
            &ckvs,
            enc_out,
            t_enc,
            self.simd,
            vnni_on,
            pool,
            |l, _mat, run_mm| {
                run_mm(kv_tmp);
                build_cross_cache(
                    kv_tmp,
                    &dec_layers[l].cv_b,
                    t_enc,
                    heads,
                    dh,
                    &mut cross_k[l][..n],
                    &mut cross_v[l][..n],
                    pool,
                );
            },
        );
    }

    fn embed_pos_into(&self, tok: u32, pos: usize, out: &mut [f32]) -> Result<()> {
        let d = self.cfg.d_model;
        let vocab = self.cfg.vocab_size;
        anyhow::ensure!(
            (tok as usize) < vocab,
            "token id {tok} out of range {vocab}"
        );
        let nb = d / 32;
        let mut block = [0.0f32; 32];
        for b in 0..nb {
            dequant_block(
                self.embed.fmt,
                &self.embed.codes,
                &self.embed.params,
                (tok as usize) * nb + b,
                &mut block,
                self.simd,
            );
            out[b * 32..(b + 1) * 32].copy_from_slice(&block);
        }
        let pos_row = &self.dec_pos[pos * d..(pos + 1) * d];
        for j in 0..d {
            out[j] += pos_row[j];
        }
        Ok(())
    }

    /// Batched prompt prefill over `prompt[0..m]`: reads every decoder layer weight matrix once
    /// across all `m` prompt tokens via `gemv_batch` (bit-identical to `m` sequential `gemv_call`
    /// invocations) and evaluates `dec_ln` + `lm_head` only on the final prompt token `m - 1`.
    fn prefill_prompt(&mut self, prompt: &[u32], t_enc: usize) -> Result<(u32, f32, Option<f32>)> {
        let m = prompt.len();
        anyhow::ensure!(m > 0, "empty decoder prompt");
        let d = self.cfg.d_model;
        let heads = self.cfg.dec_heads;
        let dh = self.cfg.head_dim;
        let ffn = self.cfg.dec_ffn_dim;
        let max_pos = self.cfg.max_target_positions;
        let vocab = self.cfg.vocab_size;
        anyhow::ensure!(m <= max_pos, "prompt length {m} exceeds {max_pos}");
        let qscale = (dh as f32).sqrt().recip();
        let simd = self.simd;
        let act_q8 = self.act_q8;
        let kv_len = heads * max_pos * dh;
        if self.caches.self_k.len() < self.dec_layers.len() {
            self.caches
                .self_k
                .resize_with(self.dec_layers.len(), || Vec::new());
            self.caches
                .self_v
                .resize_with(self.dec_layers.len(), || Vec::new());
        }
        {
            let ds = &mut self.dec_scratch;
            ensure_len(&mut ds.h_b, m * d);
            ensure_len(&mut ds.n_b, m * d);
            ensure_len(&mut ds.qkv_b, m * 3 * d);
            ensure_len(&mut ds.ao_b, m * d);
            ensure_len(&mut ds.tmp_b, m * d);
            ensure_len(&mut ds.ffn_b, m * ffn);
            ensure_len(&mut ds.q, d);
            ensure_len(&mut ds.n, d);
            ensure_len(&mut ds.logits, vocab);
        }
        for (mi, &tok) in prompt.iter().enumerate() {
            let mut row = vec![0.0f32; 0];
            let _ = &mut row;
            // Borrow disjoint slices safely via temporary index bounds.
            let mut tmp_h = std::mem::take(&mut self.dec_scratch.h_b);
            let res = self.embed_pos_into(tok, mi, &mut tmp_h[mi * d..(mi + 1) * d]);
            self.dec_scratch.h_b = tmp_h;
            res?;
        }

        let f16_kv = self.use_f16_cross_kv();
        let pool = &self.pool;
        for l in 0..self.dec_layers.len() {
            let layer = &self.dec_layers[l];
            ensure_len(&mut self.caches.self_k[l], kv_len);
            ensure_len(&mut self.caches.self_v[l], kv_len);
            let ds = &mut self.dec_scratch;

            for mi in 0..m {
                layer_norm_row_simd(
                    unsafe { ds.h_b.as_ptr().add(mi * d) },
                    unsafe { ds.n_b.as_mut_ptr().add(mi * d) },
                    d,
                    layer.ln1_w.as_ptr(),
                    layer.ln1_b.as_ptr(),
                    simd,
                );
            }
            gemv_batch(
                &layer.sqkv,
                &ds.n_b[..m * d],
                m,
                &mut ds.qkv_b[..m * 3 * d],
                act_q8,
                simd,
                pool,
            );
            for mi in 0..m {
                add_bias(&mut ds.qkv_b[mi * 3 * d..(mi + 1) * 3 * d], &layer.sqkv_b);
                dec_self_attention(
                    &ds.qkv_b[mi * 3 * d..(mi + 1) * 3 * d],
                    &mut self.caches.self_k[l][..kv_len],
                    &mut self.caches.self_v[l][..kv_len],
                    max_pos,
                    mi,
                    heads,
                    dh,
                    qscale,
                    &mut ds.ao_b[mi * d..(mi + 1) * d],
                    &mut ds.q[..d],
                    simd,
                    pool,
                );
            }
            gemv_batch(
                &layer.so,
                &ds.ao_b[..m * d],
                m,
                &mut ds.tmp_b[..m * d],
                act_q8,
                simd,
                pool,
            );
            for mi in 0..m {
                residual_bias_layer_norm_row(
                    unsafe { ds.h_b.as_mut_ptr().add(mi * d) },
                    unsafe { ds.tmp_b.as_ptr().add(mi * d) },
                    layer.so_b.as_ptr(),
                    unsafe { ds.n_b.as_mut_ptr().add(mi * d) },
                    d,
                    layer.ln2_w.as_ptr(),
                    layer.ln2_b.as_ptr(),
                    simd,
                );
            }

            // Cross-attention over all `m` prompt tokens (single K/V sweep per head)
            gemv_batch(
                &layer.cq,
                &ds.n_b[..m * d],
                m,
                &mut ds.qkv_b[..m * d],
                act_q8,
                simd,
                pool,
            );
            {
                let (q_part, qh_part) = ds.qkv_b.split_at_mut(m * d);
                if f16_kv {
                    dec_cross_attention_f16_batch(
                        q_part,
                        &layer.cq_b,
                        &self.caches.cross_k_f16[l][..heads * t_enc * dh],
                        &self.caches.cross_v_f16[l][..heads * t_enc * dh],
                        m,
                        t_enc,
                        heads,
                        qscale,
                        &mut ds.ao_b[..m * d],
                        &mut qh_part[..m * d],
                        pool,
                    );
                } else {
                    dec_cross_attention_batch(
                        q_part,
                        &layer.cq_b,
                        &self.caches.cross_k[l][..heads * t_enc * dh],
                        &self.caches.cross_v[l][..heads * t_enc * dh],
                        m,
                        t_enc,
                        heads,
                        dh,
                        qscale,
                        &mut ds.ao_b[..m * d],
                        &mut qh_part[..m * d],
                        simd,
                        pool,
                    );
                }
            }
            gemv_batch(
                &layer.co,
                &ds.ao_b[..m * d],
                m,
                &mut ds.tmp_b[..m * d],
                act_q8,
                simd,
                pool,
            );
            for mi in 0..m {
                residual_bias_layer_norm_row(
                    unsafe { ds.h_b.as_mut_ptr().add(mi * d) },
                    unsafe { ds.tmp_b.as_ptr().add(mi * d) },
                    layer.co_b.as_ptr(),
                    unsafe { ds.n_b.as_mut_ptr().add(mi * d) },
                    d,
                    layer.ln3_w.as_ptr(),
                    layer.ln3_b.as_ptr(),
                    simd,
                );
            }

            // Feed-forward
            gemv_batch(
                &layer.fc1,
                &ds.n_b[..m * d],
                m,
                &mut ds.ffn_b[..m * ffn],
                act_q8,
                simd,
                pool,
            );
            gelu_bias_rows_inplace(&mut ds.ffn_b[..m * ffn], &layer.fc1_b, m, ffn, simd, pool);
            gemv_batch(
                &layer.fc2,
                &ds.ffn_b[..m * ffn],
                m,
                &mut ds.tmp_b[..m * d],
                act_q8,
                simd,
                pool,
            );
            for mi in 0..m {
                let hr = &mut ds.h_b[mi * d..(mi + 1) * d];
                let pr = &ds.tmp_b[mi * d..(mi + 1) * d];
                for j in 0..d {
                    hr[j] += pr[j] + layer.fc2_b[j];
                }
            }
        }

        // Evaluate `no_speech_prob` at position 0 (`<|startoftranscript|>`) if the tokenizer has a
        // silence token (`<|nospeech|>` / `<|nocaptions|>`), matching OpenAI Whisper.
        let ds = &mut self.dec_scratch;
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let no_speech_prob = if let Some(ns_id) = self
            .tok
            .no_speech_token_id()
            .filter(|&id| (id as usize) < vocab)
        {
            layer_norm_row_simd(
                ds.h_b.as_ptr(),
                ds.n.as_mut_ptr(),
                d,
                self.dec_ln_w.as_ptr(),
                self.dec_ln_b.as_ptr(),
                simd,
            );
            gemv_call(
                head,
                &ds.n[..d],
                &mut ds.logits[..vocab],
                act_q8,
                simd,
                pool,
            );
            Some(softmax_prob(&ds.logits[..vocab], ns_id as usize))
        } else {
            None
        };

        // Evaluate `dec_ln` + `lm_head` on the final prompt token (`m - 1`).
        let last = (m - 1) * d;
        layer_norm_row_simd(
            unsafe { ds.h_b.as_ptr().add(last) },
            ds.n.as_mut_ptr(),
            d,
            self.dec_ln_w.as_ptr(),
            self.dec_ln_b.as_ptr(),
            simd,
        );
        gemv_call(
            head,
            &ds.n[..d],
            &mut ds.logits[..vocab],
            act_q8,
            simd,
            pool,
        );
        let (tok, lp) = argmax_with_logprob(&ds.logits[..vocab]);
        Ok((tok, lp, no_speech_prob))
    }

    /// Run one decoder step consuming `tok` at `pos` and return `(greedy_token, logprob)`.
    fn decoder_step(&mut self, tok: u32, pos: usize, t_enc: usize) -> Result<(u32, f32)> {
        let d = self.cfg.d_model;
        let heads = self.cfg.dec_heads;
        let dh = self.cfg.head_dim;
        let ffn = self.cfg.dec_ffn_dim;
        let max_pos = self.cfg.max_target_positions;
        let vocab = self.cfg.vocab_size;
        let qscale = (dh as f32).sqrt().recip();
        let simd = self.simd;
        let act_q8 = self.act_q8;
        anyhow::ensure!(pos < max_pos, "decoder position {pos} exceeds {max_pos}");
        let kv_len = heads * max_pos * dh;
        if self.caches.self_k.len() < self.dec_layers.len() {
            self.caches
                .self_k
                .resize_with(self.dec_layers.len(), || Vec::new());
            self.caches
                .self_v
                .resize_with(self.dec_layers.len(), || Vec::new());
        }
        {
            let ds = &mut self.dec_scratch;
            ensure_len(&mut ds.h, d);
            ensure_len(&mut ds.n, d);
            ensure_len(&mut ds.qkv, 3 * d);
            ensure_len(&mut ds.q, d);
            ensure_len(&mut ds.ao, d);
            ensure_len(&mut ds.tmp, d);
            ensure_len(&mut ds.ffn, ffn);
            ensure_len(&mut ds.logits, vocab);
        }
        {
            let mut tmp_h = std::mem::take(&mut self.dec_scratch.h);
            let res = self.embed_pos_into(tok, pos, &mut tmp_h[..d]);
            self.dec_scratch.h = tmp_h;
            res?;
        }

        let f16_kv = self.use_f16_cross_kv();
        let pool = &self.pool;
        for l in 0..self.dec_layers.len() {
            let layer = &self.dec_layers[l];
            ensure_len(&mut self.caches.self_k[l], kv_len);
            ensure_len(&mut self.caches.self_v[l], kv_len);
            let ds = &mut self.dec_scratch;

            // Pre-norm 1 + self-attention
            layer_norm_row_simd(
                ds.h.as_ptr(),
                ds.n.as_mut_ptr(),
                d,
                layer.ln1_w.as_ptr(),
                layer.ln1_b.as_ptr(),
                simd,
            );
            gemv_call(
                &layer.sqkv,
                &ds.n[..d],
                &mut ds.qkv[..3 * d],
                act_q8,
                simd,
                pool,
            );
            add_bias(&mut ds.qkv[..3 * d], &layer.sqkv_b);
            dec_self_attention(
                &ds.qkv[..3 * d],
                &mut self.caches.self_k[l][..kv_len],
                &mut self.caches.self_v[l][..kv_len],
                max_pos,
                pos,
                heads,
                dh,
                qscale,
                &mut ds.ao[..d],
                &mut ds.q[..d],
                simd,
                pool,
            );
            gemv_call(&layer.so, &ds.ao[..d], &mut ds.tmp[..d], act_q8, simd, pool);
            residual_bias_layer_norm_row(
                ds.h.as_mut_ptr(),
                ds.tmp.as_ptr(),
                layer.so_b.as_ptr(),
                ds.n.as_mut_ptr(),
                d,
                layer.ln2_w.as_ptr(),
                layer.ln2_b.as_ptr(),
                simd,
            );

            // Cross-attention
            gemv_call(&layer.cq, &ds.n[..d], &mut ds.qkv[..d], act_q8, simd, pool);
            if f16_kv {
                dec_cross_attention_f16(
                    &ds.qkv[..d],
                    &layer.cq_b,
                    &self.caches.cross_k_f16[l][..heads * t_enc * dh],
                    &self.caches.cross_v_f16[l][..heads * t_enc * dh],
                    t_enc,
                    heads,
                    qscale,
                    &mut ds.ao[..d],
                    &mut ds.q[..d],
                    pool,
                );
            } else {
                dec_cross_attention(
                    &ds.qkv[..d],
                    &layer.cq_b,
                    &self.caches.cross_k[l][..heads * t_enc * dh],
                    &self.caches.cross_v[l][..heads * t_enc * dh],
                    t_enc,
                    heads,
                    dh,
                    qscale,
                    &mut ds.ao[..d],
                    &mut ds.q[..d],
                    simd,
                    pool,
                );
            }
            gemv_call(&layer.co, &ds.ao[..d], &mut ds.tmp[..d], act_q8, simd, pool);
            residual_bias_layer_norm_row(
                ds.h.as_mut_ptr(),
                ds.tmp.as_ptr(),
                layer.co_b.as_ptr(),
                ds.n.as_mut_ptr(),
                d,
                layer.ln3_w.as_ptr(),
                layer.ln3_b.as_ptr(),
                simd,
            );

            // Feed-forward
            gemv_call(
                &layer.fc1,
                &ds.n[..d],
                &mut ds.ffn[..ffn],
                act_q8,
                simd,
                pool,
            );
            gelu_bias_rows_inplace(&mut ds.ffn[..ffn], &layer.fc1_b, 1, ffn, simd, pool);
            gemv_call(
                &layer.fc2,
                &ds.ffn[..ffn],
                &mut ds.tmp[..d],
                act_q8,
                simd,
                pool,
            );
            for j in 0..d {
                ds.h[j] += ds.tmp[j] + layer.fc2_b[j];
            }
        }

        // Final LayerNorm + tied LM head -> greedy argmax
        let ds = &mut self.dec_scratch;
        layer_norm_row_simd(
            ds.h.as_ptr(),
            ds.n.as_mut_ptr(),
            d,
            self.dec_ln_w.as_ptr(),
            self.dec_ln_b.as_ptr(),
            simd,
        );
        {
            let head = self.lm_head.as_ref().unwrap_or(&self.embed);
            gemv_call(
                head,
                &ds.n[..d],
                &mut ds.logits[..vocab],
                act_q8,
                simd,
                pool,
            );
        }
        Ok(argmax_with_logprob(&ds.logits[..vocab]))
    }
}

#[inline]
fn argmax_with_logprob(logits: &[f32]) -> (u32, f32) {
    let mut best_v = f32::NEG_INFINITY;
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - best_v) as f64).exp();
    }
    let lp = if sum_exp > 0.0 { -(sum_exp.ln()) as f32 } else { 0.0 };
    (best as u32, lp)
}

#[inline]
fn softmax_prob(logits: &[f32], target: usize) -> f32 {
    let mut best_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > best_v {
            best_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - best_v) as f64).exp();
    }
    if sum_exp > 0.0 {
        (((logits[target] - best_v) as f64).exp() / sum_exp) as f32
    } else {
        0.0
    }
}

#[inline]
fn gemv_call(mat: &PackedMat, x: &[f32], y: &mut [f32], act_q8: bool, simd: SimdPath, pool: &Pool) {
    if act_q8 {
        gemv_act_q8(mat, x, y, simd, pool);
    } else {
        gemv(mat, x, y, simd, pool);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whisper::WhisperConfig;
    use anyhow::Result;
    use serde_json::json;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    // Every test in this module serializes on `ENV_LOCK` because the engine reads
    // `LUNATIC_ASR_*` / `WHISPER_DYNAMIC` from the process environment at load/transcribe.
    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn write_safetensors(dir: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            for &v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                (*name).to_string(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), out)?;
        Ok(())
    }

    fn det(n: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 101 + 13) % 97) as f32 / 97.0 - 0.5) * scale)
            .collect()
    }

    fn tiny_whisper_config(enc_layers: usize, dec_layers: usize, vocab: usize) -> WhisperConfig {
        WhisperConfig {
            d_model: 64,
            enc_layers,
            enc_heads: 2,
            enc_ffn_dim: 128,
            dec_layers,
            dec_heads: 2,
            dec_ffn_dim: 128,
            head_dim: 32,
            num_mel_bins: 80,
            max_source_positions: WHISPER_CHUNK_FRAMES / 2,
            max_target_positions: 64,
            vocab_size: vocab,
            decoder_start_token_id: 50258,
            eos_token_id: 50257,
        }
    }

    fn write_tiny_tokenizer(dir: &Path, vocab: usize) -> Result<()> {
        let mut map = serde_json::Map::new();
        let mut added = Vec::new();
        for (i, piece) in [
            "<|startoftranscript|>",
            "<|en|>",
            "<|transcribe|>",
            "<|translate|>",
            "<|notimestamps|>",
            "<|endoftext|>",
        ]
        .iter()
        .enumerate()
        {
            map.insert((*piece).to_string(), json!(i));
            added.push(json!({"id": i, "content": piece, "special": true}));
        }
        let mut i = 6usize;
        while i < vocab {
            map.insert(format!("Ġw{i}"), json!(i));
            i += 1;
        }
        let tok = json!({
            "model": {"vocab": map},
            "added_tokens": added,
        });
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
        Ok(())
    }

    fn write_tiny_whisper(dir: &Path, cfg: &WhisperConfig) -> Result<()> {
        let d = cfg.d_model;
        let ffn = cfg.enc_ffn_dim;
        let dffn = cfg.dec_ffn_dim;
        let mut config = json!({
            "model_type": "whisper",
            "d_model": d,
            "encoder_layers": cfg.enc_layers,
            "encoder_attention_heads": cfg.enc_heads,
            "encoder_ffn_dim": ffn,
            "decoder_layers": cfg.dec_layers,
            "decoder_attention_heads": cfg.dec_heads,
            "decoder_ffn_dim": dffn,
            "num_mel_bins": cfg.num_mel_bins,
            "max_source_positions": cfg.max_source_positions,
            "max_target_positions": cfg.max_target_positions,
            "vocab_size": cfg.vocab_size,
            "eos_token_id": cfg.eos_token_id,
            "decoder_start_token_id": cfg.decoder_start_token_id,
        });
        config["activation_function"] = json!("gelu");
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;
        write_tiny_tokenizer(dir, cfg.vocab_size)?;

        let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
            t.push((name.to_string(), shape, values));
        };
        push(
            "model.encoder.conv1.weight",
            vec![d, cfg.num_mel_bins, 3],
            det(d * cfg.num_mel_bins * 3, 1, 0.1),
        );
        push("model.encoder.conv1.bias", vec![d], det(d, 2, 0.05));
        push(
            "model.encoder.conv2.weight",
            vec![d, d, 3],
            det(d * d * 3, 3, 0.05),
        );
        push("model.encoder.conv2.bias", vec![d], det(d, 4, 0.05));
        push(
            "model.encoder.embed_positions.weight",
            vec![cfg.max_source_positions, d],
            det(cfg.max_source_positions * d, 5, 0.02),
        );
        for l in 0..cfg.enc_layers {
            let p = format!("model.encoder.layers.{l}");
            let seed = 10 + l * 17;
            push(
                &format!("{p}.self_attn.q_proj.weight"),
                vec![d, d],
                det(d * d, seed, 0.08),
            );
            push(
                &format!("{p}.self_attn.q_proj.bias"),
                vec![d],
                det(d, seed + 1, 0.02),
            );
            push(
                &format!("{p}.self_attn.k_proj.weight"),
                vec![d, d],
                det(d * d, seed + 2, 0.08),
            );
            push(
                &format!("{p}.self_attn.v_proj.weight"),
                vec![d, d],
                det(d * d, seed + 3, 0.08),
            );
            push(
                &format!("{p}.self_attn.v_proj.bias"),
                vec![d],
                det(d, seed + 4, 0.02),
            );
            push(
                &format!("{p}.self_attn.out_proj.weight"),
                vec![d, d],
                det(d * d, seed + 5, 0.08),
            );
            push(
                &format!("{p}.self_attn.out_proj.bias"),
                vec![d],
                det(d, seed + 6, 0.02),
            );
            push(
                &format!("{p}.self_attn_layer_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            push(
                &format!("{p}.self_attn_layer_norm.bias"),
                vec![d],
                vec![0.0; d],
            );
            push(
                &format!("{p}.fc1.weight"),
                vec![ffn, d],
                det(ffn * d, seed + 7, 0.06),
            );
            push(
                &format!("{p}.fc1.bias"),
                vec![ffn],
                det(ffn, seed + 8, 0.02),
            );
            push(
                &format!("{p}.fc2.weight"),
                vec![d, ffn],
                det(d * ffn, seed + 9, 0.06),
            );
            push(&format!("{p}.fc2.bias"), vec![d], det(d, seed + 10, 0.02));
            push(
                &format!("{p}.final_layer_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            push(&format!("{p}.final_layer_norm.bias"), vec![d], vec![0.0; d]);
        }
        push("model.encoder.layer_norm.weight", vec![d], vec![1.0; d]);
        push("model.encoder.layer_norm.bias", vec![d], vec![0.0; d]);
        push(
            "model.decoder.embed_tokens.weight",
            vec![cfg.vocab_size, d],
            det(cfg.vocab_size * d, 900, 0.08),
        );
        push(
            "model.decoder.embed_positions.weight",
            vec![cfg.max_target_positions, d],
            det(cfg.max_target_positions * d, 901, 0.02),
        );
        for l in 0..cfg.dec_layers {
            let p = format!("model.decoder.layers.{l}");
            let seed = 300 + l * 23;
            push(
                &format!("{p}.self_attn.q_proj.weight"),
                vec![d, d],
                det(d * d, seed, 0.08),
            );
            push(
                &format!("{p}.self_attn.q_proj.bias"),
                vec![d],
                det(d, seed + 1, 0.02),
            );
            push(
                &format!("{p}.self_attn.k_proj.weight"),
                vec![d, d],
                det(d * d, seed + 2, 0.08),
            );
            push(
                &format!("{p}.self_attn.v_proj.weight"),
                vec![d, d],
                det(d * d, seed + 3, 0.08),
            );
            push(
                &format!("{p}.self_attn.v_proj.bias"),
                vec![d],
                det(d, seed + 4, 0.02),
            );
            push(
                &format!("{p}.self_attn.out_proj.weight"),
                vec![d, d],
                det(d * d, seed + 5, 0.08),
            );
            push(
                &format!("{p}.self_attn.out_proj.bias"),
                vec![d],
                det(d, seed + 6, 0.02),
            );
            push(
                &format!("{p}.self_attn_layer_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            push(
                &format!("{p}.self_attn_layer_norm.bias"),
                vec![d],
                vec![0.0; d],
            );
            push(
                &format!("{p}.encoder_attn.q_proj.weight"),
                vec![d, d],
                det(d * d, seed + 7, 0.08),
            );
            push(
                &format!("{p}.encoder_attn.q_proj.bias"),
                vec![d],
                det(d, seed + 8, 0.02),
            );
            push(
                &format!("{p}.encoder_attn.k_proj.weight"),
                vec![d, d],
                det(d * d, seed + 9, 0.08),
            );
            push(
                &format!("{p}.encoder_attn.v_proj.weight"),
                vec![d, d],
                det(d * d, seed + 10, 0.08),
            );
            push(
                &format!("{p}.encoder_attn.v_proj.bias"),
                vec![d],
                det(d, seed + 11, 0.02),
            );
            push(
                &format!("{p}.encoder_attn.out_proj.weight"),
                vec![d, d],
                det(d * d, seed + 12, 0.08),
            );
            push(
                &format!("{p}.encoder_attn.out_proj.bias"),
                vec![d],
                det(d, seed + 13, 0.02),
            );
            push(
                &format!("{p}.encoder_attn_layer_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            push(
                &format!("{p}.encoder_attn_layer_norm.bias"),
                vec![d],
                vec![0.0; d],
            );
            push(
                &format!("{p}.fc1.weight"),
                vec![dffn, d],
                det(dffn * d, seed + 14, 0.06),
            );
            push(
                &format!("{p}.fc1.bias"),
                vec![dffn],
                det(dffn, seed + 15, 0.02),
            );
            push(
                &format!("{p}.fc2.weight"),
                vec![d, dffn],
                det(d * dffn, seed + 16, 0.06),
            );
            push(&format!("{p}.fc2.bias"), vec![d], det(d, seed + 17, 0.02));
            push(
                &format!("{p}.final_layer_norm.weight"),
                vec![d],
                vec![1.0; d],
            );
            push(&format!("{p}.final_layer_norm.bias"), vec![d], vec![0.0; d]);
        }
        push("model.decoder.layer_norm.weight", vec![d], vec![1.0; d]);
        push("model.decoder.layer_norm.bias", vec![d], vec![0.0; d]);
        write_safetensors(dir, &t)
    }

    fn pcm(duration_s: f32) -> Vec<f32> {
        let n = (duration_s * 16_000.0) as usize;
        (0..n).map(|i| (i as f32 * 0.07).sin() * 0.2).collect()
    }

    #[test]
    fn config_validation_and_auto_fallback_scope() {
        let _g = env_lock();
        let tiny = tiny_whisper_config(1, 1, 32);
        assert!(supports_config(&tiny));
        assert!(
            !supports_auto_fallback(&tiny),
            "tiny is not an advertised fallback config"
        );

        let mut bad = tiny.clone();
        bad.d_model = 48;
        assert!(!supports_config(&bad));
        let mut bad = tiny.clone();
        bad.head_dim = 16;
        assert!(!supports_config(&bad));
        let mut bad = tiny.clone();
        bad.enc_ffn_dim = 100;
        assert!(!supports_config(&bad));

        let large = WhisperConfig {
            d_model: 1280,
            enc_layers: 32,
            enc_heads: 20,
            enc_ffn_dim: 5120,
            dec_layers: 32,
            dec_heads: 20,
            dec_ffn_dim: 5120,
            head_dim: 64,
            num_mel_bins: 128,
            max_source_positions: 1500,
            max_target_positions: 448,
            vocab_size: 51866,
            decoder_start_token_id: 50258,
            eos_token_id: 50257,
        };
        assert!(supports_config(&large));
        assert!(supports_auto_fallback(&large));
        let turbo = WhisperConfig {
            dec_layers: 4,
            ..large.clone()
        };
        assert!(supports_auto_fallback(&turbo));
    }

    fn loaded_tiny(dir: &Path, quant: &str) -> Result<WhisperCpu> {
        WhisperCpu::load(dir, CohereQuant::from_str(quant)?)
    }

    #[test]
    fn tiny_checkpoint_transcribes_deterministically() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(2, 2, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        let pcm_data = pcm(1.0);
        let mut engine = loaded_tiny(dir.path(), "q4_1")?;
        let (text, tm) = engine.transcribe(&pcm_data, Some("en"), "transcribe", 16)?;
        assert!(!tm.timestamps_exact, "Whisper timestamps are estimated");
        assert!(tm.enc_frames == cfg.max_source_positions);
        assert_eq!(tm.enc_frames, cfg.max_source_positions);
        assert!(tm.mel_ms >= 0.0 && tm.enc_ms >= 0.0 && tm.dec_ms >= 0.0 && tm.total_ms >= 0.0);
        assert!(tm.n_tokens <= 16);
        assert!(tm.audio_s > 0.99);
        let mut engine2 = loaded_tiny(dir.path(), "q4_1")?;
        let (text2, tm2) = engine2.transcribe(&pcm_data, Some("en"), "transcribe", 16)?;
        assert_eq!(text, text2);
        assert_eq!(tm.n_tokens, tm2.n_tokens);
        Ok(())
    }

    #[test]
    fn tiny_checkpoint_all_cpu_formats_transcribe() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(1, 1, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        let pcm_data = pcm(0.5);
        for quant in ["q4_0", "q4_1", "q5_0", "q8_0", "f16", "bf16", "hybrid"] {
            let mut engine = loaded_tiny(dir.path(), quant)?;
            let (text, tm) = engine.transcribe(&pcm_data, Some("en"), "transcribe", 8)?;
            assert!(tm.n_tokens <= 8, "quant {quant}: n_tokens {}", tm.n_tokens);
            let mut engine2 = loaded_tiny(dir.path(), quant)?;
            let (text2, _) = engine2.transcribe(&pcm_data, Some("en"), "transcribe", 8)?;
            assert_eq!(
                text, text2,
                "quant {quant} must be deterministic across loads"
            );
        }
        Ok(())
    }

    #[test]
    fn eos_and_max_tokens_cap_respected() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let mut cfg = tiny_whisper_config(1, 1, 32);
        cfg.max_target_positions = 8; // prompt(4) + 4 generated
        write_tiny_whisper(dir.path(), &cfg)?;
        let pcm_data = pcm(0.5);
        let mut engine = loaded_tiny(dir.path(), "q4_1")?;
        let (_, tm) = engine.transcribe(&pcm_data, Some("en"), "transcribe", 100)?;
        assert!(
            tm.n_tokens <= 4,
            "generation must stop at max_target_positions"
        );
        // Position cache must not be indexed past max_target_positions even when the prompt
        // fills the window.
        let mut cfg2 = tiny_whisper_config(1, 1, 32);
        cfg2.max_target_positions = 4;
        std::fs::remove_file(dir.path().join("model.safetensors"))?;
        write_tiny_whisper(dir.path(), &cfg2)?;
        let mut engine2 = loaded_tiny(dir.path(), "q4_1")?;
        let (_, tm2) = engine2.transcribe(&pcm_data, Some("en"), "transcribe", 100)?;
        assert_eq!(tm2.n_tokens, 0);
        Ok(())
    }

    #[test]
    fn long_audio_chunks_are_joined() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(1, 1, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        // >30 s to force two chunks.
        let pcm_data = pcm(31.0);
        let mut engine = loaded_tiny(dir.path(), "q4_1")?;
        let (_, tm) = engine.transcribe(&pcm_data, Some("en"), "transcribe", 2)?;
        assert!(tm.enc_frames == 2 * cfg.max_source_positions);
        Ok(())
    }

    #[test]
    fn load_rejects_missing_weights() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(1, 1, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        // Truncate config to a larger d_model so tensor shapes disagree.
        let mut bad = cfg.clone();
        bad.d_model = 128;
        bad.enc_heads = 4;
        bad.dec_heads = 4;
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "whisper",
                "d_model": bad.d_model,
                "encoder_layers": bad.enc_layers,
                "encoder_attention_heads": bad.enc_heads,
                "encoder_ffn_dim": bad.enc_ffn_dim,
                "decoder_layers": bad.dec_layers,
                "decoder_attention_heads": bad.dec_heads,
                "decoder_ffn_dim": bad.dec_ffn_dim,
                "num_mel_bins": bad.num_mel_bins,
                "max_source_positions": bad.max_source_positions,
                "max_target_positions": bad.max_target_positions,
                "vocab_size": bad.vocab_size,
            }))?,
        )?;
        assert!(loaded_tiny(dir.path(), "q4_1").is_err());
        Ok(())
    }

    #[test]
    fn scratch_and_cache_hit_are_transparent() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(1, 1, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        let pcm_data = pcm(0.5);
        let mut a = loaded_tiny(dir.path(), "q4_1")?;
        let (t1, tm1) = a.transcribe(&pcm_data, Some("en"), "transcribe", 6)?;
        // Second load reuses the `.asrc` cache written by the first.
        let mut b = loaded_tiny(dir.path(), "q4_1")?;
        let (t2, tm2) = b.transcribe(&pcm_data, Some("en"), "transcribe", 6)?;
        assert_eq!(t1, t2);
        assert_eq!(tm1.n_tokens, tm2.n_tokens);
        // Dynamic framing path runs too.
        let tm3 = {
            unsafe { std::env::set_var("WHISPER_DYNAMIC", "1") };
            let mut c = loaded_tiny(dir.path(), "q4_1")?;
            let (_t3, tm3) = c.transcribe(&pcm_data, Some("en"), "transcribe", 6)?;
            unsafe { std::env::remove_var("WHISPER_DYNAMIC") };
            tm3
        };
        assert!(tm3.enc_frames <= cfg.max_source_positions);
        assert!(tm3.enc_frames % 64 == 0);
        Ok(())
    }

    #[test]
    fn im2col_matches_direct_conv1d() -> Result<()> {
        let _g = env_lock();
        // Compare the im2col+GEMM stem against a tiny direct Conv1d reference.
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(1, 1, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        let engine = loaded_tiny(dir.path(), "f16")?;
        let n_mels = cfg.num_mel_bins;
        let d = cfg.d_model;
        let t_mel = 8usize;
        let input: Vec<f32> = (0..t_mel * n_mels)
            .map(|i| (i as f32 * 0.013).sin())
            .collect();
        let k1_pad = engine.conv1_w.k;
        let mut col = vec![0.0f32; t_mel * k1_pad];
        for t in 0..t_mel {
            im2col_row(
                &input,
                t_mel,
                n_mels,
                t,
                1,
                &mut col[t * k1_pad..(t + 1) * k1_pad],
            );
        }
        let mut out = vec![0.0f32; t_mel * d];
        gemm(
            &engine.conv1_w,
            &col,
            t_mel,
            &mut out,
            SimdPath::Scalar,
            &engine.pool,
        );
        // Direct conv from the raw checkpoint weights.
        let raw = std::fs::read_to_string(dir.path().join("config.json"))?;
        assert!(raw.contains("whisper"));
        let st = Safetensors::open_dir(dir.path())?;
        let w = st.read_f32("model.encoder.conv1.weight")?;
        let b = st.read_f32("model.encoder.conv1.bias")?;
        let mut max_diff = 0.0f32;
        for t in 0..t_mel {
            for o in 0..d {
                let mut acc = 0.0f32;
                for c in 0..n_mels {
                    for tap in 0..3usize {
                        let src = (t as isize + tap as isize - 1) as isize;
                        if src < 0 || src >= t_mel as isize {
                            continue;
                        }
                        acc += input[src as usize * n_mels + c] * w[(o * n_mels + c) * 3 + tap];
                    }
                }
                max_diff = max_diff.max((acc - out[t * d + o]).abs());
            }
        }
        assert!(max_diff < 2e-2, "conv1 im2col+gemm mismatch: {max_diff}");
        let _ = b;
        Ok(())
    }

    #[test]
    fn gelu_matches_tanh_approximation() {
        for i in 0..100 {
            let x = -6.0 + 0.12 * i as f32;
            let want = {
                let c = (0.7978845608f32 * x * (1.0 + 0.044715f32 * x * x)).clamp(-15.0, 15.0);
                0.5 * x * (1.0 + c.tanh())
            };
            assert!((gelu_scalar(x) - want).abs() < 1e-7);
        }
    }

    #[test]
    fn layer_norm_matches_formula() {
        let n = 8usize;
        let x = [0.5f32, -1.0, 2.0, 0.0, 1.5, -0.25, 0.75, -2.0];
        let w = [1.5f32, 0.5, 2.0, 1.0, 0.25, 1.25, 0.75, 1.0];
        let b = [0.1f32, -0.2, 0.3, 0.0, 0.4, -0.5, 0.6, -0.7];
        let mut out = [0.0f32; 8];
        layer_norm_row(x.as_ptr(), out.as_mut_ptr(), n, w.as_ptr(), b.as_ptr());
        let mean = x.iter().sum::<f32>() / n as f32;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32;
        for i in 0..n {
            let want = (x[i] - mean) / (var + LN_EPS).sqrt() * w[i] + b[i];
            assert!((out[i] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn simd_paths_agree_on_tiny_checkpoint() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let cfg = tiny_whisper_config(1, 1, 32);
        write_tiny_whisper(dir.path(), &cfg)?;
        let pcm_data = pcm(0.5);
        let run = |simd: Option<&str>| -> Result<(String, usize)> {
            match simd {
                Some(v) => unsafe { std::env::set_var("LUNATIC_ASR_SIMD", v) },
                None => unsafe { std::env::remove_var("LUNATIC_ASR_SIMD") },
            }
            unsafe { std::env::set_var("LUNATIC_ASR_THREADS", "1") };
            let res = (|| {
                let mut e = loaded_tiny(dir.path(), "q8_0")?;
                let (t, tm) = e.transcribe(&pcm_data, Some("en"), "transcribe", 8)?;
                Ok((t, tm.n_tokens))
            })();
            unsafe { std::env::remove_var("LUNATIC_ASR_SIMD") };
            unsafe { std::env::remove_var("LUNATIC_ASR_THREADS") };
            res
        };
        let scalar = run(Some("scalar"))?;
        #[cfg(target_arch = "x86_64")]
        let best = if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            Some("avx2")
        } else {
            None
        };
        #[cfg(not(target_arch = "x86_64"))]
        let best: Option<&str> = None;
        let simd = run(best)?;
        assert_eq!(scalar, simd, "scalar and SIMD transcripts diverge");
        Ok(())
    }

    #[test]
    fn no_speech_prob_and_logprob_match_between_cpu_and_metal_gpu() -> Result<()> {
        let _g = env_lock();
        let dir = tempfile::tempdir()?;
        let mut cfg = tiny_whisper_config(1, 1, 64);
        cfg.d_model = 64;
        cfg.enc_heads = 1;
        cfg.dec_heads = 1;
        cfg.head_dim = 64;
        cfg.enc_ffn_dim = 128;
        cfg.dec_ffn_dim = 128;
        cfg.num_mel_bins = 128;
        cfg.eos_token_id = 5;
        write_tiny_whisper(dir.path(), &cfg)?;
        // Add `<|nospeech|>` at id 6 so the SOT silence probe runs on both CPU and GPU.
        let mut map = serde_json::Map::new();
        let mut added = Vec::new();
        for (i, piece) in [
            "<|startoftranscript|>",
            "<|en|>",
            "<|transcribe|>",
            "<|translate|>",
            "<|notimestamps|>",
            "<|endoftext|>",
            "<|nospeech|>",
        ]
        .iter()
        .enumerate()
        {
            map.insert((*piece).to_string(), json!(i));
            added.push(json!({"id": i, "content": piece, "special": true}));
        }
        for i in 7..cfg.vocab_size {
            map.insert(format!("Ġw{i}"), json!(i));
        }
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_vec(&json!({"model": {"vocab": map}, "added_tokens": added}))?,
        )?;

        unsafe { std::env::set_var("LUNATIC_WHISPER_NO_FILTER", "1") };
        let res = (|| -> Result<()> {
            let pcm_data = pcm(0.5);
            let mut cpu = loaded_tiny(dir.path(), "f16")?;
            let (t_cpu, tm_cpu) = cpu.transcribe(&pcm_data, Some("en"), "transcribe", 4)?;
            let ns_cpu = tm_cpu.no_speech_prob.expect("CPU must compute no_speech_prob");
            let lp_cpu = tm_cpu.avg_logprob.expect("CPU must compute avg_logprob");
            assert!(ns_cpu > 0.0 && ns_cpu < 1.0, "bad CPU no_speech_prob {ns_cpu}");
            assert!(lp_cpu <= 0.0 && lp_cpu.is_finite(), "bad CPU avg_logprob {lp_cpu}");

            #[cfg(all(feature = "vulkan", target_os = "macos"))]
            if let Ok(gpu) = vk::Gpu::new() {
                let mut g_eng =
                    crate::whisper_gpu::WhisperGpu::load(&gpu, dir.path(), CohereQuant::from_str("f16")?)?;
                let (t_gpu, tm_gpu) = g_eng.transcribe(&gpu, &pcm_data, Some("en"), "transcribe", 4)?;
                let ns_gpu = tm_gpu.no_speech_prob.expect("GPU must compute no_speech_prob");
                let lp_gpu = tm_gpu.avg_logprob.expect("GPU must compute avg_logprob");
                assert_eq!(t_cpu, t_gpu, "CPU vs Metal GPU transcript mismatch");
                assert!(
                    (ns_cpu - ns_gpu).abs() < 2e-3,
                    "no_speech_prob CPU {ns_cpu} vs Metal GPU {ns_gpu}"
                );
                assert!(
                    (lp_cpu - lp_gpu).abs() < 2e-2,
                    "avg_logprob CPU {lp_cpu} vs Metal GPU {lp_gpu}"
                );
            }
            Ok(())
        })();
        unsafe { std::env::remove_var("LUNATIC_WHISPER_NO_FILTER") };
        res
    }
}
