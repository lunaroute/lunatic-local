//! Device weight loader for Inkling 2 (`inkling2` & `inkling2_loop`), skipping `model.visual.*` in Phase 1.

use crate::config::{ExpertPrecision, Inkling2Config, Inkling2QuantConfig};
use crate::cublas::Blas;
use crate::params::{Ink2Fp8QuantArgs, Ink2Fp8TcGemmArgs, Ink2MoeMxfp8Args, Ink2MoeRepackArgs, Ink2W8A16GemmArgs};
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::Result;

pub fn upload_bytes(ctx: &Context, bytes: &[u8]) -> Result<DeviceBuffer> {
    ctx.bind()?;
    let b = DeviceBuffer::alloc(ctx, bytes.len().max(16))?;
    if !bytes.is_empty() {
        b.write(0, bytes)?;
    }
    Ok(b)
}

pub fn upload_f32s(ctx: &Context, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(ctx, bytemuck::cast_slice(vals))
}

fn read_f32_vec(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let raw = st.get(name, Dtype::F32, shape)?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub struct DevController {
    pub down: DeviceBuffer,
    pub gain: DeviceBuffer,
    pub forget: DeviceBuffer,
}

pub enum DevExperts {
    Nvfp4 {
        w13: DeviceBuffer,
        w13_scale: DeviceBuffer,
        w13_amax: DeviceBuffer,
        w13_denom: DeviceBuffer,
        w2: DeviceBuffer,
        w2_scale: DeviceBuffer,
        w2_amax: DeviceBuffer,
        w2_denom: DeviceBuffer,
        repacked: bool,
    },
    Mxfp8 {
        w13: DeviceBuffer,
        w13_scale: DeviceBuffer,
        w2: DeviceBuffer,
        w2_scale: DeviceBuffer,
        repacked: bool,
    },
    Bf16 {
        w13: DeviceBuffer,
        w2: DeviceBuffer,
    },
}

#[allow(clippy::too_many_arguments)]
fn repack_moe_buf(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    staging: &DeviceBuffer,
    kname: &str,
    src_bytes: &[u8],
    n_experts: usize,
    rows: usize,
    row_bytes: usize,
    col_div: usize,
) -> Result<DeviceBuffer> {
    ctx.bind()?;
    staging.write_async(0, src_bytes, stream)?;
    let dst = DeviceBuffer::alloc(ctx, src_bytes.len().max(16))?;
    let mut rp = Ink2MoeRepackArgs {
        src: staging.ptr(),
        dst: dst.ptr(),
        n_experts: n_experts as i32,
        rows: rows as i32,
        row_bytes: row_bytes as i32,
        _pad: 0,
    };
    let grid = [((rows / 16) * (row_bytes / col_div)) as u32, n_experts as u32, 1];
    unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [32, 1, 1], stream), &mut rp)? };
    Ok(dst)
}

pub struct DevLayerWeights {
    pub is_local: bool,
    pub attn_norm: Option<DeviceBuffer>,
    pub q_input_norm: Option<DeviceBuffer>,
    pub k_input_norm: Option<DeviceBuffer>,
    pub v_input_norm: Option<DeviceBuffer>,
    pub mlp_norm: DeviceBuffer,
    pub q_all_pack: LinearWeight,
    pub q_only_pack_rows: usize,
    pub kv_pack_rows: usize,
    pub full_pack_rows: usize,
    pub wk_row_offset: usize,
    pub wv_row_offset: usize,
    pub wo: DeviceBuffer,
    pub q_clip_scale: DeviceBuffer,
    pub rel_clip_scale: DeviceBuffer,
    pub rel_proj: DeviceBuffer,
    pub rel_extent: usize,
    pub k_sconv_w: DeviceBuffer,
    pub v_sconv_w: DeviceBuffer,
    pub attn_sconv_w: DeviceBuffer,
    pub mlp_sconv_w: DeviceBuffer,
    pub controllers: Option<[DevController; 4]>,
    pub gate_w: DeviceBuffer,
    pub gate_b: Option<DeviceBuffer>,
    pub experts: DevExperts,
}

#[allow(clippy::too_many_arguments)]
pub fn launch_bf16_linear(
    blas: &Blas,
    kernels: &Kernels,
    stream: &Stream,
    x_ptr: u64,
    w_ptr: u64,
    out_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m > 16 {
        return blas.gemm_bf16_to_bf16(x_ptr, w_ptr, out_ptr, m, n, k);
    }
    let mut ga = Ink2W8A16GemmArgs {
        x_bf16: x_ptr,
        w_codes: w_ptr,
        w_scales: 0,
        out: out_ptr,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        mode: 0,
        softcap: 0.0,
        _pad: 0,
    };
    let (kname, grid) = if m == 1 {
        ("ink2_bf16_gemv_m1", [(n as u32).div_ceil(4), 1, 1])
    } else {
        ("ink2_bf16_gemm_m16", [(n as u32).div_ceil(16), 1, 1])
    };
    unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut ga) }
}

pub enum LinearWeight {
    Bf16(DeviceBuffer),
    Fp8 {
        codes: DeviceBuffer,
        scales: DeviceBuffer,
    },
}

#[derive(Clone, Copy)]
pub enum LinearWeightRef<'a> {
    Bf16 {
        ptr: u64,
        _lt: std::marker::PhantomData<&'a ()>,
    },
    Fp8 {
        codes_ptr: u64,
        scales_ptr: u64,
        _lt: std::marker::PhantomData<&'a ()>,
    },
}

impl<'a> LinearWeightRef<'a> {
    #[allow(clippy::too_many_arguments)]
    fn launch_w8a16(
        codes_ptr: u64,
        scales_ptr: u64,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        softcap: f32,
        unpadded_n: i32,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if m >= 64 && k.is_multiple_of(64) && (codes_ptr & 15) == 0 {
            if let Some((xq_ptr, xs_ptr)) = mxfp8_scratch.filter(|&(xq, xs)| (xq & 15) == 0 && (xs & 1) == 0) {
                let mut qx = Ink2MoeMxfp8Args {
                    x: x_ptr,
                    x_q: xq_ptr,
                    x_scale: xs_ptr,
                    tokens: m as i32,
                    hidden: k as i32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch("ink2_mxfp8_quant_x", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], stream), &mut qx)?;
                }
                let mut tc = Ink2Fp8TcGemmArgs {
                    x_q: xq_ptr,
                    x_scale: xs_ptr,
                    w_codes: codes_ptr,
                    w_scales: scales_ptr,
                    out: out_ptr,
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    mode,
                    softcap,
                    unpadded_n,
                };
                let grid = [(n as u32).div_ceil(128), (m as u32).div_ceil(128), 1];
                return unsafe { kernels.launch("ink2_fp8_tc_gemm_128x128", &LaunchConfig::new(grid, [256, 1, 1], stream), &mut tc) };
            }
        }
        let mut ga = Ink2W8A16GemmArgs {
            x_bf16: x_ptr,
            w_codes: codes_ptr,
            w_scales: scales_ptr,
            out: out_ptr,
            m: m as i32,
            n: n as i32,
            k: k as i32,
            mode,
            softcap,
            _pad: unpadded_n,
        };
        let (kname, grid) = if m == 1 {
            ("ink2_w8a16_gemv_m1", [(n as u32).div_ceil(4), 1, 1])
        } else if m <= 16 {
            ("ink2_w8a16_gemm_m16", [(n as u32).div_ceil(16), 1, 1])
        } else {
            ("ink2_w8a16_gemm_m64", [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1])
        };
        unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [128, 1, 1], stream), &mut ga) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(&self, blas: &Blas, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.gemm_bf16_ex(blas, kernels, stream, x_ptr, out_ptr, m, n, k, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_ex(
        &self,
        blas: &Blas,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        match *self {
            Self::Bf16 { ptr, .. } => launch_bf16_linear(blas, kernels, stream, x_ptr, ptr, out_ptr, m, n, k),
            Self::Fp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, kernels, stream, x_ptr, out_ptr, m, n, k, 0, 0.0, 0, mxfp8_scratch)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(&self, blas: &Blas, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        match *self {
            Self::Bf16 { ptr, .. } => blas.gemm_bf16_to_f32(x_ptr, ptr, out_ptr, m, n, k),
            Self::Fp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(codes_ptr, scales_ptr, kernels, stream, x_ptr, out_ptr, m, n, k, 1, 0.0, 0, None)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32(
        &self,
        blas: &Blas,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
    ) -> Result<bool> {
        self.gemm_softcap_f32_ex(blas, kernels, stream, x_ptr, out_ptr, m, n, k, softcap, unpadded_n, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32_ex(
        &self,
        blas: &Blas,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<bool> {
        match *self {
            Self::Bf16 { ptr, .. } => {
                blas.gemm_bf16_to_f32(x_ptr, ptr, out_ptr, m, n, k)?;
                Ok(false)
            }
            Self::Fp8 { codes_ptr, scales_ptr, .. } => {
                Self::launch_w8a16(
                    codes_ptr,
                    scales_ptr,
                    kernels,
                    stream,
                    x_ptr,
                    out_ptr,
                    m,
                    n,
                    k,
                    2,
                    softcap,
                    unpadded_n as i32,
                    mxfp8_scratch,
                )?;
                Ok(true)
            }
        }
    }
}

impl LinearWeight {
    pub fn as_ref(&self) -> LinearWeightRef<'_> {
        self.slice_rows(0, 0)
    }

    pub fn slice_rows(&self, row0: usize, cols: usize) -> LinearWeightRef<'_> {
        match self {
            Self::Bf16(w) => LinearWeightRef::Bf16 {
                ptr: w.ptr() + (row0 * cols * 2) as u64,
                _lt: std::marker::PhantomData,
            },
            Self::Fp8 { codes, scales } => LinearWeightRef::Fp8 {
                codes_ptr: codes.ptr() + (row0 * cols) as u64,
                scales_ptr: scales.ptr() + (row0 * 4) as u64,
                _lt: std::marker::PhantomData,
            },
        }
    }

    pub fn quantize_from_bf16(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: DeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        ctx.bind()?;
        let codes = DeviceBuffer::alloc(ctx, (rows * cols).max(16))?;
        let scales = DeviceBuffer::alloc(ctx, (rows * 4).max(16))?;
        let mut qa = Ink2Fp8QuantArgs {
            src_bf16: bf16.ptr(),
            dst_codes: codes.ptr(),
            dst_scales: scales.ptr(),
            rows: rows as i32,
            cols: cols as i32,
        };
        let lcfg = LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], stream);
        unsafe { kernels.launch("ink2_quant_bf16_to_e4m3_rowwise", &lcfg, &mut qa)? };
        stream.synchronize()?;
        drop(bf16);
        Ok(Self::Fp8 { codes, scales })
    }

    pub fn from_bf16_maybe_fp8(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        bf16: DeviceBuffer,
        rows: usize,
        cols: usize,
        enable_fp8: bool,
    ) -> Result<Self> {
        if enable_fp8 {
            Self::quantize_from_bf16(ctx, stream, kernels, bf16, rows, cols)
        } else {
            Ok(Self::Bf16(bf16))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(&self, blas: &Blas, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.as_ref().gemm_bf16(blas, kernels, stream, x_ptr, out_ptr, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(&self, blas: &Blas, kernels: &Kernels, stream: &Stream, x_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()> {
        self.as_ref().gemm_f32(blas, kernels, stream, x_ptr, out_ptr, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_softcap_f32(
        &self,
        blas: &Blas,
        kernels: &Kernels,
        stream: &Stream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        softcap: f32,
        unpadded_n: usize,
    ) -> Result<bool> {
        self.as_ref().gemm_softcap_f32(blas, kernels, stream, x_ptr, out_ptr, m, n, k, softcap, unpadded_n)
    }
}

pub struct InklingWeights {
    pub embed_w: DeviceBuffer,
    pub embed_norm_w: DeviceBuffer,
    pub norm_w: DeviceBuffer,
    pub unembed_w: LinearWeight,
    pub attn_queries_scaled: Vec<DeviceBuffer>,
    pub mlp_queries_scaled: Vec<DeviceBuffer>,
    pub output_query_scaled: DeviceBuffer,
    pub loop_attn_kv_queries: Vec<DeviceBuffer>,
    pub loop_mlp_queries: Vec<DeviceBuffer>,
    pub layers: Vec<DevLayerWeights>,
}

impl InklingWeights {
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        st: &Safetensors,
        cfg: &Inkling2Config,
        quant: Option<&Inkling2QuantConfig>,
        fp8_dense_in: bool,
    ) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let q_dim = t.num_attention_heads * t.head_dim;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let r_dim = t.num_attention_heads * t.d_rel;
        let sc = t.sconv_kernel_size;
        let inv_sqrt_h = (h as f32).sqrt().recip();

        let unembed_name = if st.has("model.llm.unembed.weight") { "model.llm.unembed.weight" } else { "lm_head.weight" };
        let embed_w = upload_bytes(ctx, st.get("model.llm.embed.weight", Dtype::Bf16, &[t.vocab_size, h])?)?;
        let embed_norm_w = upload_bytes(ctx, st.get("model.llm.embed_norm.weight", Dtype::Bf16, &[h])?)?;
        let norm_w = upload_bytes(ctx, st.get("model.llm.norm.weight", Dtype::Bf16, &[h])?)?;
        let unembed_w = LinearWeight::Bf16(upload_bytes(ctx, st.get(unembed_name, Dtype::Bf16, &[t.vocab_size, h])?)?);

        let mut attn_queries_scaled = Vec::with_capacity(t.num_hidden_layers - 1);
        for l in 1..t.num_hidden_layers {
            let shape: &[usize] = if t.is_local_layer(l) { &[h] } else { &[3, h] };
            let raw = read_f32_vec(st, &format!("model.llm.attn_res.attn_queries.{}", l - 1), shape)?;
            let scaled: Vec<f32> = raw.into_iter().map(|v| v * inv_sqrt_h).collect();
            attn_queries_scaled.push(upload_f32s(ctx, &scaled)?);
        }
        let mut mlp_queries_scaled = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let raw = read_f32_vec(st, &format!("model.llm.attn_res.mlp_queries.{l}"), &[h])?;
            let scaled: Vec<f32> = raw.into_iter().map(|v| v * inv_sqrt_h).collect();
            mlp_queries_scaled.push(upload_f32s(ctx, &scaled)?);
        }
        let out_q: Vec<f32> = read_f32_vec(st, "model.llm.attn_res.output_query", &[h])?
            .into_iter()
            .map(|v| v * inv_sqrt_h)
            .collect();
        let output_query_scaled = upload_f32s(ctx, &out_q)?;

        let mut loop_attn_kv_queries = Vec::new();
        let mut loop_mlp_queries = Vec::new();
        if let Some(lc) = &t.loop_config {
            let core = lc.core_end - lc.core_start;
            let q = read_f32_vec(st, "model.llm.middle_cycle_cross_pass_queries", &[2 * core, h])?;
            let kvq = read_f32_vec(st, "model.llm.middle_cycle_cross_pass_kv_queries", &[2 * core, h])?;
            for c in 0..core {
                let mut q3 = Vec::with_capacity(3 * h);
                q3.extend(q[(2 * c) * h..(2 * c + 1) * h].iter().map(|&v| v * inv_sqrt_h));
                q3.extend(kvq[(2 * c) * h..(2 * c + 1) * h].iter().map(|&v| v * inv_sqrt_h));
                q3.extend(kvq[(2 * c + 1) * h..(2 * c + 2) * h].iter().map(|&v| v * inv_sqrt_h));
                loop_attn_kv_queries.push(upload_f32s(ctx, &q3)?);

                let q1: Vec<f32> = q[(2 * c + 1) * h..(2 * c + 2) * h].iter().map(|&v| v * inv_sqrt_h).collect();
                loop_mlp_queries.push(upload_f32s(ctx, &q1)?);
            }
        }

        let repack_staging = DeviceBuffer::alloc(ctx, (t.n_routed_experts * 2 * t.intermediate_size * h).max(16))?;
        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let is_local = t.is_local_layer(l);
            let dyn_cols = t.num_key_value_heads * sc;
            let (attn_norm, q_input_norm, k_input_norm, v_input_norm, k_sconv_w, k_sconv_proj_b, v_sconv_w, v_sconv_proj_b) =
                if is_local {
                    (
                        Some(upload_bytes(ctx, st.get(&format!("{p}.attn_norm.weight"), Dtype::Bf16, &[h])?)?),
                        None,
                        None,
                        None,
                        upload_bytes(ctx, st.get(&format!("{p}.attn.k_sconv.weight"), Dtype::Bf16, &[kv_dim, 1, sc])?)?,
                        None,
                        upload_bytes(ctx, st.get(&format!("{p}.attn.v_sconv.weight"), Dtype::Bf16, &[kv_dim, 1, sc])?)?,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(upload_bytes(ctx, st.get(&format!("{p}.q_input_norm.weight"), Dtype::Bf16, &[h])?)?),
                        Some(upload_bytes(ctx, st.get(&format!("{p}.k_input_norm.weight"), Dtype::Bf16, &[h])?)?),
                        Some(upload_bytes(ctx, st.get(&format!("{p}.v_input_norm.weight"), Dtype::Bf16, &[h])?)?),
                        upload_bytes(ctx, st.get(&format!("{p}.attn.k_sconv.static_w"), Dtype::Bf16, &[sc, kv_dim])?)?,
                        Some(st.get(&format!("{p}.attn.k_sconv.weight_proj"), Dtype::Bf16, &[dyn_cols, h])?),
                        upload_bytes(ctx, st.get(&format!("{p}.attn.v_sconv.static_w"), Dtype::Bf16, &[sc, kv_dim])?)?,
                        Some(st.get(&format!("{p}.attn.v_sconv.weight_proj"), Dtype::Bf16, &[dyn_cols, h])?),
                    )
                };

            let wq_b = st.get(&format!("{p}.attn.wq_du.weight"), Dtype::Bf16, &[q_dim, h])?;
            let wk_b = st.get(&format!("{p}.attn.wk_dv.weight"), Dtype::Bf16, &[kv_dim, h])?;
            let wv_b = st.get(&format!("{p}.attn.wv_dv.weight"), Dtype::Bf16, &[kv_dim, h])?;
            let wr_b = st.get(&format!("{p}.attn.wr_du.weight"), Dtype::Bf16, &[r_dim, h])?;
            let gate_b = st.get(&format!("{p}.attn.gate_attn.weight"), Dtype::Bf16, &[q_dim, h])?;
            let sink_b = st.get(&format!("{p}.attn.attn_sink_proj.weight"), Dtype::Bf16, &[t.num_attention_heads, h])?;

            let q_only_pack_rows = q_dim + r_dim + q_dim + t.num_attention_heads;
            let kv_pack_rows = if is_local { kv_dim } else { kv_dim + dyn_cols };
            let full_pack_rows = q_only_pack_rows + 2 * kv_pack_rows;
            let mut pack_bytes = Vec::with_capacity(full_pack_rows * h * 2);
            pack_bytes.extend_from_slice(wq_b);
            pack_bytes.extend_from_slice(wr_b);
            pack_bytes.extend_from_slice(gate_b);
            pack_bytes.extend_from_slice(sink_b);
            pack_bytes.extend_from_slice(wk_b);
            if let Some(kp) = k_sconv_proj_b {
                pack_bytes.extend_from_slice(kp);
            }
            pack_bytes.extend_from_slice(wv_b);
            if let Some(vp) = v_sconv_proj_b {
                pack_bytes.extend_from_slice(vp);
            }

            let rel_extent = if is_local { t.sliding_window_size } else { t.rel_extent };
            let controllers = if let Some(lc) = &t.loop_config {
                if t.is_core_layer(l) {
                    let load_c = |m: &str| -> Result<DevController> {
                        Ok(DevController {
                            down: upload_bytes(ctx, st.get(&format!("{p}.controllers.{m}.down_weight"), Dtype::Bf16, &[lc.gate_rank, 2 * h])?)?,
                            gain: upload_bytes(ctx, st.get(&format!("{p}.controllers.{m}.gain_weight"), Dtype::Bf16, &[h, lc.gate_rank])?)?,
                            forget: upload_bytes(ctx, st.get(&format!("{p}.controllers.{m}.forget_weight"), Dtype::Bf16, &[h, lc.gate_rank])?)?,
                        })
                    };
                    Some([load_c("attn")?, load_c("k")?, load_c("v")?, load_c("mlp")?])
                } else {
                    None
                }
            } else {
                None
            };

            let e = t.n_routed_experts;
            let inter = t.intermediate_size;
            let prec = quant.map_or(ExpertPrecision::Bf16, |q| q.expert_precision(l));
            let experts = match prec {
                ExpertPrecision::Nvfp4 => {
                    let w13_b = st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::U8, &[e, 2 * inter, h / 2])?;
                    let s13_b = st.get(&format!("{p}.mlp.experts.w13_weight_scale"), Dtype::F8E4M3, &[e, 2 * inter, h / 16])?;
                    let w2_b = st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::U8, &[e, h, inter / 2])?;
                    let s2_b = st.get(&format!("{p}.mlp.experts.w2_weight_scale"), Dtype::F8E4M3, &[e, h, inter / 16])?;
                    let can_repack = (2 * inter).is_multiple_of(16)
                        && h.is_multiple_of(64)
                        && inter.is_multiple_of(64);
                    let (w13, w13_scale, w2, w2_scale) = if can_repack {
                        (
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", w13_b, e, 2 * inter, h / 2, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", s13_b, e, 2 * inter, h / 16, 4)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", w2_b, e, h, inter / 2, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", s2_b, e, h, inter / 16, 4)?,
                        )
                    } else {
                        (upload_bytes(ctx, w13_b)?, upload_bytes(ctx, s13_b)?, upload_bytes(ctx, w2_b)?, upload_bytes(ctx, s2_b)?)
                    };
                    DevExperts::Nvfp4 {
                        w13,
                        w13_scale,
                        w13_amax: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w13_weight_amax"), Dtype::F32, &[e])?)?,
                        w13_denom: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"), Dtype::F32, &[1])?)?,
                        w2,
                        w2_scale,
                        w2_amax: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w2_weight_amax"), Dtype::F32, &[e])?)?,
                        w2_denom: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"), Dtype::F32, &[1])?)?,
                        repacked: can_repack,
                    }
                }
                ExpertPrecision::Mxfp8 => {
                    let w13_b = st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::F8E4M3, &[e, 2 * inter, h])?;
                    let s13_b = st.get(&format!("{p}.mlp.experts.w13_weight_scale"), Dtype::U8, &[e, 2 * inter, h / 32])?;
                    let w2_b = st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::F8E4M3, &[e, h, inter])?;
                    let s2_b = st.get(&format!("{p}.mlp.experts.w2_weight_scale"), Dtype::U8, &[e, h, inter / 32])?;
                    let can_repack = (2 * inter).is_multiple_of(16)
                        && h.is_multiple_of(64)
                        && inter.is_multiple_of(64);
                    let (w13, w13_scale, w2, w2_scale) = if can_repack {
                        (
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", w13_b, e, 2 * inter, h, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_mxfp8_scales_mma", s13_b, e, 2 * inter, h / 32, 2)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", w2_b, e, h, inter, 32)?,
                            repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_mxfp8_scales_mma", s2_b, e, h, inter / 32, 2)?,
                        )
                    } else {
                        (upload_bytes(ctx, w13_b)?, upload_bytes(ctx, s13_b)?, upload_bytes(ctx, w2_b)?, upload_bytes(ctx, s2_b)?)
                    };
                    DevExperts::Mxfp8 {
                        w13,
                        w13_scale,
                        w2,
                        w2_scale,
                        repacked: can_repack,
                    }
                }
                ExpertPrecision::Bf16 => DevExperts::Bf16 {
                    w13: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w13_weight"), Dtype::Bf16, &[e, 2 * inter, h])?)?,
                    w2: upload_bytes(ctx, st.get(&format!("{p}.mlp.experts.w2_weight"), Dtype::Bf16, &[e, h, inter])?)?,
                },
            };

            let q_pack_bf16 = upload_bytes(ctx, &pack_bytes)?;
            let q_all_pack = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, q_pack_bf16, full_pack_rows, h, fp8_dense_in)?;
            layers.push(DevLayerWeights {
                is_local,
                attn_norm,
                q_input_norm,
                k_input_norm,
                v_input_norm,
                mlp_norm: upload_bytes(ctx, st.get(&format!("{p}.mlp_norm.weight"), Dtype::Bf16, &[h])?)?,
                q_all_pack,
                q_only_pack_rows,
                kv_pack_rows,
                full_pack_rows,
                wk_row_offset: q_only_pack_rows,
                wv_row_offset: q_only_pack_rows + kv_pack_rows,
                wo: upload_bytes(ctx, st.get(&format!("{p}.attn.wo_ud.weight"), Dtype::Bf16, &[h, q_dim])?)?,
                q_clip_scale: upload_bytes(ctx, st.get(&format!("{p}.attn.q_l2_clip.scale"), Dtype::Bf16, &[t.num_attention_heads, t.head_dim])?)?,
                rel_clip_scale: upload_bytes(ctx, st.get(&format!("{p}.attn.rel_l2_clip.scale"), Dtype::Bf16, &[t.num_attention_heads, t.d_rel])?)?,
                rel_proj: upload_bytes(ctx, st.get(&format!("{p}.attn.rel_logits_proj.proj"), Dtype::Bf16, &[t.d_rel, rel_extent])?)?,
                rel_extent,
                k_sconv_w,
                v_sconv_w,
                attn_sconv_w: upload_bytes(ctx, st.get(&format!("{p}.attn_sconv.weight"), Dtype::Bf16, &[h, 1, sc])?)?,
                mlp_sconv_w: upload_bytes(ctx, st.get(&format!("{p}.mlp_sconv.weight"), Dtype::Bf16, &[h, 1, sc])?)?,
                controllers,
                gate_w: upload_bytes(ctx, st.get(&format!("{p}.mlp.gate.weight"), Dtype::Bf16, &[e, h])?)?,
                gate_b: if t.use_gate_bias {
                    Some(upload_bytes(ctx, st.get(&format!("{p}.mlp.gate.bias"), Dtype::F32, &[e])?)?)
                } else {
                    None
                },
                experts,
            });
        }

        stream.synchronize()?;
        drop(repack_staging);
        Ok(Self {
            embed_w,
            embed_norm_w,
            norm_w,
            unembed_w,
            attn_queries_scaled,
            mlp_queries_scaled,
            output_query_scaled,
            loop_attn_kv_queries,
            loop_mlp_queries,
            layers,
        })
    }
}
