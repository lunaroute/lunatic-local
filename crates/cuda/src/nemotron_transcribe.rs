//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) single-GPU (`TP=1`) inference engine
//! for **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`**:
//! - **Parallel Expert Encoder (`pee`):** 32L RoPE+QK-Norm ASR Transformer (`d=1280, H=10, Dh=128`)
//!   + 31L RoPE Diarizer Transformer (`d=512, H=8, Dh=64`) + Subpixel Upsample Speaker Head
//!   + Thresholded Speaker-ASR Fusion + Modality Projector (`1280 -> 2688`).
//! - **52-Layer Hybrid `nemotron_h_moe` LLM:** 23 Mamba-2 SSM layers + 23 Un-gated `ReLU^2` MoE layers
//!   (`128E top-6`, `IQ4_NL`/`NVFP4`/all-23 `.qsc` formats + shared expert) + 6 NoPE GQA Attention
//!   layers (`32Q/2KV, Dh=128`, FP16 KV), with full `M=1` CUDA Graph capture (`GraphExec`).

use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use half::f16;
use model::cohere_asr::{CohereTiming, WeightFmt};
use model::nemotron_transcribe::{
    build_salm_prompt_parts, resolve_nemotron35_transcribe_paths, Nemotron35MelFrontend,
    NemotronHBlock, NemotronHMoeConfig, PeeBranchConfig, PeeConfig,
};
use quant::Canonical;
use sidecar::{canonical_id, Sidecar};
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;

use crate::cohere_asr::{
    alloc_buf, launch_asr_gemm, resolve_asr_device, upload_asr_mat, upload_bytes_buf,
    upload_f32_buf, AsrMat,
};
use crate::params::{AsrOpArgs, Q4ArgmaxArgs, QscMoeArgs};
use crate::qsc_cuda::QscLinear;
use crate::runtime::{
    copy_dtod_async, memset_zero_async, Context, DeviceBuffer, Graph, GraphExec, Kernels,
    LaunchConfig, Stream,
};
use crate::runner::CudaSpecStats;
use std::path::PathBuf;

const PREFILL_CHUNK: usize = 512;
const DEFAULT_MAX_CTX: usize = 16_384;
const PEE_MAX_WIN_FRAMES: usize = 640; // covers 500 core + 50 left + 50 right = 600 frames

fn read_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let raw = g.tensor_bytes(name)?;
    let info = g.tensors.iter().find(|t| t.name == name).context("missing tensor info")?;
    match info.ty {
        Some(gguf::GgufType::F32) => Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec()),
        Some(gguf::GgufType::F16) => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| f16::from_bits(b).to_f32())
            .collect()),
        Some(gguf::GgufType::Bf16) => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| half::bf16::from_bits(b).to_f32())
            .collect()),
        other => bail!("unsupported scalar tensor type {other:?} for {name}"),
    }
}

fn open_or_build_qsc(g: &Gguf, gguf_path: &Path) -> Result<Sidecar> {
    let sc_path = gguf_path.with_extension("qsc");
    let align = 256u64;
    let stale = match Sidecar::open(&sc_path) {
        Ok(s) => s.needs_rebuild(g) || s.header().align < align,
        Err(_) => true,
    };
    if stale {
        eprintln!("Nemotron35TranscribeCuda: building .qsc sidecar {} (one-time pass)...", sc_path.display());
        let h = sidecar::build(g, &sc_path, align)?;
        eprintln!("Nemotron35TranscribeCuda: built .qsc ({} tensors, align {})", h.tensors.len(), h.align);
    }
    Sidecar::open(&sc_path)
}

fn upload_gguf_asr_mat(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    i_dummy: usize,
    g: &Gguf,
    name: &str,
    rows: usize,
    k: usize,
    fmt: WeightFmt,
) -> Result<AsrMat> {
    let raw = g.tensor_bytes(name)?;
    let info = g.tensors.iter().find(|t| t.name == name).context("missing tensor info")?;
    if fmt == WeightFmt::F16 && info.ty == Some(gguf::GgufType::F16) {
        ensure!(
            raw.len() == rows * k * 2,
            "{name}: byte len {} != {}*{}*2",
            raw.len(),
            rows,
            k
        );
        let ci = upload_bytes_buf(keep, ctx, raw)?;
        return Ok(AsrMat { ci, pi: i_dummy, fmt: WeightFmt::F16, rows: rows as i32, k: k as i32 });
    }
    let data = read_gguf_f32(g, name)?;
    upload_asr_mat(keep, ctx, i_dummy, &data, rows, k, fmt)
}

// ============================================================================
// PEE Audio Encoder Device Buffers
// ============================================================================

struct PeeLayerBufs {
    norm1_w: usize,
    norm1_b: usize,
    w_qkv: AsrMat,
    qk_ln_4x: Option<usize>, // packed [q_w(Dh), q_b(Dh), k_w(Dh), k_b(Dh)] F32
    out_proj: AsrMat,
    out_b: usize,
    norm2_w: usize,
    norm2_b: usize,
    ff_in: AsrMat,
    ff_in_b: usize,
    ff_out: AsrMat,
    ff_out_b: usize,
}

struct PeeBranchBufs {
    cfg: PeeBranchConfig,
    pre_proj: AsrMat,
    embed_ln_w: usize,
    embed_ln_b: usize,
    layers: Vec<PeeLayerBufs>,
    final_ln_w: usize,
    final_ln_b: usize,
}

impl PeeBranchBufs {
    fn load(
        keep: &mut Vec<DeviceBuffer>,
        ctx: &Context,
        i_dummy: usize,
        g: &Gguf,
        prefix: &str,
        cfg: &PeeBranchConfig,
        fmt: WeightFmt,
    ) -> Result<Self> {
        let d = cfg.d_model;
        let pre_proj = upload_gguf_asr_mat(
            keep,
            ctx,
            i_dummy,
            g,
            &format!("{prefix}.pre_encode.proj.weight"),
            d,
            cfg.feat_in * cfg.subsampling_factor,
            WeightFmt::F16,
        )?;
        let embed_ln_w = upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{prefix}.embed_norm.weight"))?)?;
        let embed_ln_b = upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{prefix}.embed_norm.bias"))?)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("{prefix}.layers.{l}");
            let qk_ln_4x = if cfg.qk_norm {
                let mut pack = Vec::with_capacity(4 * cfg.head_dim);
                pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.q_norm.weight"))?);
                pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.q_norm.bias"))?);
                pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.k_norm.weight"))?);
                pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.k_norm.bias"))?);
                Some(upload_f32_buf(keep, ctx, &pack)?)
            } else {
                None
            };
            layers.push(PeeLayerBufs {
                norm1_w: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.norm1.weight"))?)?,
                norm1_b: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.norm1.bias"))?)?,
                w_qkv: upload_gguf_asr_mat(keep, ctx, i_dummy, g, &format!("{p}.attn.w_qkv.weight"), 3 * d, d, fmt)?,
                qk_ln_4x,
                out_proj: upload_gguf_asr_mat(keep, ctx, i_dummy, g, &format!("{p}.attn.out_proj.weight"), d, d, fmt)?,
                out_b: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.attn.out_proj.bias"))?)?,
                norm2_w: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.norm2.weight"))?)?,
                norm2_b: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.norm2.bias"))?)?,
                ff_in: upload_gguf_asr_mat(keep, ctx, i_dummy, g, &format!("{p}.ffn.net.0.weight"), cfg.ff_hidden, d, fmt)?,
                ff_in_b: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.ffn.net.0.bias"))?)?,
                ff_out: upload_gguf_asr_mat(keep, ctx, i_dummy, g, &format!("{p}.ffn.net.3.weight"), d, cfg.ff_hidden, fmt)?,
                ff_out_b: upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{p}.ffn.net.3.bias"))?)?,
            });
        }
        let final_ln_w = upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{prefix}.final_norm.weight"))?)?;
        let final_ln_b = upload_f32_buf(keep, ctx, &read_gguf_f32(g, &format!("{prefix}.final_norm.bias"))?)?;
        Ok(Self { cfg: cfg.clone(), pre_proj, embed_ln_w, embed_ln_b, layers, final_ln_w, final_ln_b })
    }
}

// ============================================================================
// 52-Layer Hybrid `nemotron_h_moe` LLM Layer Structures
// ============================================================================

struct MambaLayerBufs {
    attn_norm: usize,
    ssm_in: QscLinear,
    conv_w: usize,
    conv_b: usize,
    dt_bias: usize,
    ssm_a: usize,
    ssm_d: usize,
    ssm_norm: usize,
    ssm_out: QscLinear,
    conv_state: usize, // [3, 6144] F32
    ssm_state: usize,  // [64, 64, 128] F32
}

struct MoeLayerBufs {
    attn_norm: usize,
    router_w: usize,   // [128, 2688] F32
    router_b: usize,   // [128] F32 (`exp_probs_b.bias`)
    up_exps: QscLinear,   // 3D raw streams `[2688, 1856 * 128]`
    down_exps: QscLinear, // 3D raw streams `[1856, 2688 * 128]`
    up_shexp: QscLinear,
    down_shexp: QscLinear,
}

struct AttnLayerBufs {
    attn_norm: usize,
    wq: QscLinear,
    wk: QscLinear,
    wv: QscLinear,
    wo: QscLinear,
    k_cache: usize, // [2, max_ctx, 128] F16
    v_cache: usize, // [2, max_ctx, 128] F16
}

enum LlmLayerBufs {
    Mamba(MambaLayerBufs),
    Moe(MoeLayerBufs),
    Attn(AttnLayerBufs),
}

// ============================================================================
// Main Engine: `Nemotron35TranscribeCuda`
// ============================================================================

struct NtDFlashState {
    dflash: crate::dflash::DFlashCuda,
    max_b: usize,
    d_logits: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
    d_backup_conv: DeviceBuffer,
    d_backup_ssm: DeviceBuffer,
    d_replay_zxbcdt: DeviceBuffer,
    conv_bytes: usize,
    ssm_bytes: usize,
    zxbcdt_row_bytes: usize,
    verify_graphs: std::collections::HashMap<usize, GraphExec>,
}

pub struct Nemotron35TranscribeCuda {
    pub pee_cfg: PeeConfig,
    pub llm_cfg: NemotronHMoeConfig,
    pub tok: Tokenizer,
    pub mel: Nemotron35MelFrontend,
    pub enc_fmt: WeightFmt,
    pub max_ctx: usize,
    pub gpu_mem_bytes: u64,
    pub device_name: String,
    pub last_spec_stats: Option<CudaSpecStats>,
    llm_path: PathBuf,

    ctx: Context,
    stream: Stream,
    kernels: Kernels,
    keep: Vec<DeviceBuffer>,

    // PEE audio encoder weights
    asr_branch: PeeBranchBufs,
    diar_branch: PeeBranchBufs,
    diar_enc_proj: AsrMat,
    i_diar_enc_proj_b: usize,
    i_diar_upsample_w: usize,
    i_diar_upsample_b: usize,
    diar_h2h: AsrMat,
    i_diar_h2h_b: usize,
    diar_spks: AsrMat,
    i_fuse_p24: usize, // [spk_bias(8), diar_norm_w(8), diar_norm_b(8)]
    i_fuse_diar_kernel: usize,
    i_fuse_asr_ln_w: usize,
    i_fuse_asr_ln_b: usize,
    fuse_proj: AsrMat,
    i_fuse_proj_b: usize,

    // PEE scratch (allocated for PEE_MAX_WIN_FRAMES)
    i_pee_in: usize,
    i_pee_h: usize,
    i_pee_norm: usize,
    i_pee_big1: usize,
    i_pee_big2: usize,
    i_pee_q: usize,
    i_pee_k: usize,
    i_pee_v: usize,
    i_pee_attn_o: usize,
    i_pee_asr_save: usize,
    i_pee_diar_up: usize,
    i_pee_diar_h1: usize,
    i_pee_diar_spks: usize,

    // 52-layer LLM weights
    i_tok_embd: usize, // [V, D] BF16
    layers: Vec<LlmLayerBufs>,
    i_output_norm: usize,
    lm_head: QscLinear,

    // LLM scratch (sized for PREFILL_CHUNK)
    i_state: usize,        // [4] u32: [cur_tok, cur_pos, 0, 0]
    i_tok_ids: usize,      // [PREFILL_CHUNK] u32
    i_h: usize,            // [PREFILL_CHUNK, D] F32
    i_xn: usize,           // [PREFILL_CHUNK, D] BF16
    i_xq8: usize,          // [PREFILL_CHUNK, max_k] i8
    i_xds: usize,          // [PREFILL_CHUNK, max_k / 16] float2
    i_zxbcdt: usize,       // [PREFILL_CHUNK, 10304] BF16
    i_xbc_f32: usize,      // [PREFILL_CHUNK, 6144] F32
    i_mamba_y: usize,      // [PREFILL_CHUNK, 4096] F32
    i_mamba_yn: usize,     // [PREFILL_CHUNK, 4096] BF16
    i_sub_bf16: usize,     // [PREFILL_CHUNK, D] BF16
    i_router_lg: usize,    // [PREFILL_CHUNK, 128] F32
    i_top_ids: usize,      // [PREFILL_CHUNK * 6] i32
    i_top_w: usize,        // [PREFILL_CHUNK * 6] F32
    i_exp_off: usize,      // [128 + 1 + 6] i32
    i_dst2src: usize,      // [PREFILL_CHUNK * 6] i32
    i_mid_q8: usize,       // [PREFILL_CHUNK * 6, 1856] i8
    i_mid_ds: usize,       // [PREFILL_CHUNK * 6, 1856 / 16] float2
    i_partials: usize,     // [PREFILL_CHUNK * 6, D] F32
    i_shexp_mid: usize,    // [PREFILL_CHUNK, 3712] BF16
    i_shexp_out: usize,    // [PREFILL_CHUNK, D] BF16
    i_attn_q: usize,       // [PREFILL_CHUNK, 4096] BF16
    i_attn_k: usize,       // [PREFILL_CHUNK, 256] BF16
    i_attn_v: usize,       // [PREFILL_CHUNK, 256] BF16
    i_attn_o: usize,       // [PREFILL_CHUNK, 4096] BF16
    i_logits: usize,       // [vocab_size] F32
    i_out_tok: usize,      // [4] u32

    dec_graph: Option<GraphExec>,
    dflash: Option<NtDFlashState>,
}

impl Nemotron35TranscribeCuda {
    pub fn load(path: &Path, enc_fmt: WeightFmt, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let (llm_path, enc_path) = resolve_nemotron35_transcribe_paths(path)?
            .with_context(|| format!("not a Nemotron 3.5 Transcribe 30B-A4B model: {}", path.display()))?;

        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        // 1. Open Encoder GGUF + LLM GGUF + QSC sidecar
        let g_enc = Gguf::open(&enc_path)?;
        let pee_cfg = PeeConfig::from_gguf(&g_enc)?;
        ensure!(pee_cfg.asr.head_dim == 128 && pee_cfg.diar.head_dim == 64);
        let mel_fb = read_gguf_f32(&g_enc, "preprocessor.fb")?;
        let mel = Nemotron35MelFrontend::new(&pee_cfg, mel_fb)?;

        let g_llm = Gguf::open(&llm_path)?;
        let llm_cfg = NemotronHMoeConfig::from_gguf(&g_llm)?;
        ensure!(llm_cfg.hidden_size == 2688 && llm_cfg.ssm_d_inner == 4096 && llm_cfg.ssm_d_state == 128);
        let tok = Tokenizer::from_gguf(&g_llm)?;
        let sc = open_or_build_qsc(&g_llm, &llm_path)?;

        let max_ctx = std::env::var("NEMOTRON35_MAX_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_CTX);

        let mut keep = Vec::new();
        let i_dummy = alloc_buf(&mut keep, &ctx, 64)?;

        // 2. Upload PEE Audio Encoder weights
        let asr_branch = PeeBranchBufs::load(&mut keep, &ctx, i_dummy, &g_enc, "asr", &pee_cfg.asr, enc_fmt)?;
        let diar_branch = PeeBranchBufs::load(&mut keep, &ctx, i_dummy, &g_enc, "diar", &pee_cfg.diar, enc_fmt)?;
        let diar_enc_proj = upload_gguf_asr_mat(
            &mut keep, &ctx, i_dummy, &g_enc, "diar.head.encoder_proj.weight",
            pee_cfg.tf_d_model, pee_cfg.diar.d_model, WeightFmt::F16,
        )?;
        let i_diar_enc_proj_b = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "diar.head.encoder_proj.bias")?)?;
        let i_diar_upsample_w = upload_bytes_buf(&mut keep, &ctx, g_enc.tensor_bytes("diar.head.subpixel_upsample.weight")?)?;
        let i_diar_upsample_b = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "diar.head.subpixel_upsample.bias")?)?;
        let diar_h2h = upload_gguf_asr_mat(
            &mut keep, &ctx, i_dummy, &g_enc, "diar.head.first_hidden_to_hidden.weight",
            pee_cfg.tf_d_model, pee_cfg.tf_d_model, WeightFmt::F16,
        )?;
        let i_diar_h2h_b = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "diar.head.first_hidden_to_hidden.bias")?)?;
        let diar_spks = upload_gguf_asr_mat(
            &mut keep, &ctx, i_dummy, &g_enc, "diar.head.single_hidden_to_spks.weight",
            pee_cfg.num_speakers, pee_cfg.tf_d_model, WeightFmt::F16,
        )?;
        let mut p24 = Vec::with_capacity(24);
        p24.extend_from_slice(&read_gguf_f32(&g_enc, "diar.head.single_hidden_to_spks.bias")?);
        p24.extend_from_slice(&read_gguf_f32(&g_enc, "fusion.diar_norm.weight")?);
        p24.extend_from_slice(&read_gguf_f32(&g_enc, "fusion.diar_norm.bias")?);
        let i_fuse_p24 = upload_f32_buf(&mut keep, &ctx, &p24)?;
        let i_fuse_diar_kernel = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "fusion.diar_kernel")?)?;
        let i_fuse_asr_ln_w = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "fusion.asr_norm.weight")?)?;
        let i_fuse_asr_ln_b = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "fusion.asr_norm.bias")?)?;
        let fuse_proj = upload_gguf_asr_mat(
            &mut keep, &ctx, i_dummy, &g_enc, "fusion.proj.weight",
            pee_cfg.proj_dim, pee_cfg.asr.d_model, WeightFmt::F16,
        )?;
        let i_fuse_proj_b = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_enc, "fusion.proj.bias")?)?;
        g_enc.advise_dontneed();

        // 3. Upload 52-Layer Hybrid `nemotron_h_moe` LLM weights (from `.qsc` + F32 norms/biases from GGUF)
        let i_tok_embd = upload_bytes_buf(&mut keep, &ctx, g_llm.tensor_bytes("token_embd.weight")?)?;
        let mut layers = Vec::with_capacity(llm_cfg.num_layers);
        let mut qsc_mem_bytes = 0u64;
        let qsc_bytes = |w: &QscLinear| -> u64 {
            w.codes.len() as u64 + w.params.as_ref().map_or(0, |p| p.len() as u64)
        };
        for (l, &btype) in llm_cfg.block_types.iter().enumerate() {
            let p = format!("blk.{l}");
            let attn_norm = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.attn_norm.weight"))?)?;
            match btype {
                NemotronHBlock::Mamba => {
                    let ssm_in = QscLinear::upload_full(&ctx, &sc, &format!("{p}.ssm_in.weight"), None, true)?;
                    let ssm_out = QscLinear::upload_full(&ctx, &sc, &format!("{p}.ssm_out.weight"), None, true)?;
                    qsc_mem_bytes += qsc_bytes(&ssm_in) + qsc_bytes(&ssm_out);
                    let conv_c = llm_cfg.ssm_d_inner + 2 * llm_cfg.ssm_n_groups * llm_cfg.ssm_d_state;
                    layers.push(LlmLayerBufs::Mamba(MambaLayerBufs {
                        attn_norm,
                        ssm_in,
                        conv_w: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ssm_conv1d.weight"))?)?,
                        conv_b: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ssm_conv1d.bias"))?)?,
                        dt_bias: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ssm_dt.bias"))?)?,
                        ssm_a: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ssm_a"))?)?,
                        ssm_d: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ssm_d"))?)?,
                        ssm_norm: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ssm_norm.weight"))?)?,
                        ssm_out,
                        conv_state: alloc_buf(&mut keep, &ctx, (llm_cfg.ssm_d_conv - 1) * conv_c * 4)?,
                        ssm_state: alloc_buf(&mut keep, &ctx, llm_cfg.ssm_d_inner * llm_cfg.ssm_d_state * 4)?,
                    }));
                }
                NemotronHBlock::Moe | NemotronHBlock::Mlp => {
                    let up_exps = QscLinear::upload_full(&ctx, &sc, &format!("{p}.ffn_up_exps.weight"), None, true)?;
                    let down_exps = QscLinear::upload_full(&ctx, &sc, &format!("{p}.ffn_down_exps.weight"), None, true)?;
                    let up_shexp = QscLinear::upload_full(&ctx, &sc, &format!("{p}.ffn_up_shexp.weight"), None, true)?;
                    let down_shexp = QscLinear::upload_full(&ctx, &sc, &format!("{p}.ffn_down_shexp.weight"), None, true)?;
                    qsc_mem_bytes += qsc_bytes(&up_exps) + qsc_bytes(&down_exps) + qsc_bytes(&up_shexp) + qsc_bytes(&down_shexp);
                    layers.push(LlmLayerBufs::Moe(MoeLayerBufs {
                        attn_norm,
                        router_w: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.ffn_gate_inp.weight"))?)?,
                        router_b: upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, &format!("{p}.exp_probs_b.bias"))?)?,
                        up_exps,
                        down_exps,
                        up_shexp,
                        down_shexp,
                    }));
                }
                NemotronHBlock::Attention => {
                    let wq = QscLinear::upload_full(&ctx, &sc, &format!("{p}.attn_q.weight"), None, true)?;
                    let wk = QscLinear::upload_full(&ctx, &sc, &format!("{p}.attn_k.weight"), None, true)?;
                    let wv = QscLinear::upload_full(&ctx, &sc, &format!("{p}.attn_v.weight"), None, true)?;
                    let wo = QscLinear::upload_full(&ctx, &sc, &format!("{p}.attn_output.weight"), None, true)?;
                    qsc_mem_bytes += qsc_bytes(&wq) + qsc_bytes(&wk) + qsc_bytes(&wv) + qsc_bytes(&wo);
                    let kv_bytes = llm_cfg.num_key_value_heads * max_ctx * llm_cfg.head_dim * 2;
                    layers.push(LlmLayerBufs::Attn(AttnLayerBufs {
                        attn_norm,
                        wq,
                        wk,
                        wv,
                        wo,
                        k_cache: alloc_buf(&mut keep, &ctx, kv_bytes)?,
                        v_cache: alloc_buf(&mut keep, &ctx, kv_bytes)?,
                    }));
                }
            }
        }
        let i_output_norm = upload_f32_buf(&mut keep, &ctx, &read_gguf_f32(&g_llm, "output_norm.weight")?)?;
        let lm_head = QscLinear::upload_full(&ctx, &sc, "output.weight", None, true)?;
        qsc_mem_bytes += qsc_bytes(&lm_head);
        g_llm.advise_dontneed();

        // 4. Allocate PEE & LLM scratch buffers
        let d_asr = pee_cfg.asr.d_model;
        let i_pee_in = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * 1024 * 2)?;
        let i_pee_h = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 4)?;
        let i_pee_norm = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 2)?;
        let i_pee_big1 = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * pee_cfg.asr.ff_hidden * 2)?;
        let i_pee_big2 = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * pee_cfg.proj_dim.max(3 * d_asr) * 2)?;
        let i_pee_q = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 2)?;
        let i_pee_k = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 2)?;
        let i_pee_v = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 2)?;
        let i_pee_attn_o = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 2)?;
        let i_pee_asr_save = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * d_asr * 2)?;
        let i_pee_diar_up = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * 8 * pee_cfg.tf_d_model * 2)?;
        let i_pee_diar_h1 = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * 8 * pee_cfg.tf_d_model * 2)?;
        let i_pee_diar_spks = alloc_buf(&mut keep, &ctx, PEE_MAX_WIN_FRAMES * 8 * pee_cfg.num_speakers * 2)?;

        let d_llm = llm_cfg.hidden_size;
        let max_k = 4096usize.max(llm_cfg.moe_shared_intermediate_size).max(d_llm);
        let i_state = alloc_buf(&mut keep, &ctx, 16)?;
        let i_tok_ids = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * 4)?;
        let i_h = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * d_llm * 4)?;
        let i_xn = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * d_llm * 2)?;
        let i_xq8 = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * max_k)?;
        let i_xds = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * (max_k / 16) * 8)?;
        let i_zxbcdt = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * 10304 * 2)?;
        let i_xbc_f32 = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * 6144 * 4)?;
        let i_mamba_y = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * 4096 * 4)?;
        let i_mamba_yn = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * 4096 * 2)?;
        let i_sub_bf16 = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * d_llm * 2)?;
        let i_router_lg = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.n_routed_experts * 4)?;
        let i_top_ids = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.num_experts_per_tok * 4)?;
        let i_top_w = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.num_experts_per_tok * 4)?;
        let i_exp_off = alloc_buf(&mut keep, &ctx, (llm_cfg.n_routed_experts + 2 + 128) * 4)?;
        let i_dst2src = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.num_experts_per_tok * 4)?;
        let i_mid_q8 = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.num_experts_per_tok * llm_cfg.moe_intermediate_size)?;
        let i_mid_ds = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.num_experts_per_tok * (llm_cfg.moe_intermediate_size / 16) * 8)?;
        let i_partials = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.num_experts_per_tok * d_llm * 4)?;
        let i_shexp_mid = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * llm_cfg.moe_shared_intermediate_size * 2)?;
        let i_shexp_out = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * d_llm * 2)?;
        let i_attn_q = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * (llm_cfg.num_attention_heads * llm_cfg.head_dim) * 2)?;
        let i_attn_k = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * (llm_cfg.num_key_value_heads * llm_cfg.head_dim) * 2)?;
        let i_attn_v = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * (llm_cfg.num_key_value_heads * llm_cfg.head_dim) * 2)?;
        let i_attn_o = alloc_buf(&mut keep, &ctx, PREFILL_CHUNK * (llm_cfg.num_attention_heads * llm_cfg.head_dim) * 2)?;
        let i_logits = alloc_buf(&mut keep, &ctx, llm_cfg.vocab_size * 4)?;
        let i_out_tok = alloc_buf(&mut keep, &ctx, 1024)?; // [0..16): out_tok, [256..512): argmax_vals[64], [512..768): argmax_idxs[64]

        let keep_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        let gpu_mem_bytes = keep_bytes + qsc_mem_bytes;

        let mut engine = Self {
            pee_cfg, llm_cfg, tok, mel, enc_fmt, max_ctx, gpu_mem_bytes, device_name: device_name.clone(),
            last_spec_stats: None,
            llm_path: llm_path.clone(),
            ctx, stream, kernels, keep,
            asr_branch, diar_branch, diar_enc_proj, i_diar_enc_proj_b, i_diar_upsample_w, i_diar_upsample_b,
            diar_h2h, i_diar_h2h_b, diar_spks, i_fuse_p24, i_fuse_diar_kernel, i_fuse_asr_ln_w, i_fuse_asr_ln_b,
            fuse_proj, i_fuse_proj_b,
            i_pee_in, i_pee_h, i_pee_norm, i_pee_big1, i_pee_big2, i_pee_q, i_pee_k, i_pee_v,
            i_pee_attn_o, i_pee_asr_save, i_pee_diar_up, i_pee_diar_h1, i_pee_diar_spks,
            i_tok_embd, layers, i_output_norm, lm_head,
            i_state, i_tok_ids, i_h, i_xn, i_xq8, i_xds, i_zxbcdt, i_xbc_f32, i_mamba_y, i_mamba_yn,
            i_sub_bf16, i_router_lg, i_top_ids, i_top_w, i_exp_off, i_dst2src, i_mid_q8, i_mid_ds,
            i_partials, i_shexp_mid, i_shexp_out, i_attn_q, i_attn_k, i_attn_v, i_attn_o, i_logits, i_out_tok,
            dec_graph: None,
            dflash: None,
        };
        engine.capture_decode_graph()?;
        if std::env::var("LUNATIC_NO_DFLASH").ok().as_deref() != Some("1") {
            if let Some(dp) = crate::dflash::discover_dflash_gguf(&llm_path, None) {
                if let Err(e) = engine.attach_dflash(&dp) {
                    eprintln!("Nemotron35TranscribeCuda: warning: failed to auto-attach DFlash {}: {e:#}", dp.display());
                }
            }
        }
        eprintln!(
            "Nemotron35TranscribeCuda loaded ({device_name} {}, TP=1): PEE (32L ASR + 31L Diar [{enc_fmt:?}]) + 52L nemotron_h_moe{} ({:.2} GiB VRAM) in {:.0} ms",
            sm.arch_name(),
            engine.dflash_summary().map(|s| format!(" + {s}")).unwrap_or_default(),
            engine.gpu_mem_bytes as f64 / 1_073_741_824.0,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(engine)
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_summary(&self) -> Option<String> {
        self.dflash.as_ref().map(|d| {
            format!(
                "{} bs={}",
                if d.dflash.cfg.is_dflash2 { "dflash2" } else { "dflash" },
                d.dflash.cfg.block_size
            )
        })
    }

    pub fn attach_dflash(&mut self, draft_path: &Path) -> Result<()> {
        self.ctx.bind()?;
        let g_tgt = Gguf::open(&self.llm_path).with_context(|| format!("open target LLM {}", self.llm_path.display()))?;
        let sc_tgt = open_or_build_qsc(&g_tgt, &self.llm_path)?;
        let dflash = crate::dflash::DFlashCuda::open_from_path(
            &self.ctx,
            draft_path,
            &g_tgt,
            &sc_tgt,
            self.llm_cfg.vocab_size,
            self.max_ctx,
            PREFILL_CHUNK,
        )?;
        ensure!(
            dflash.cfg.n_embd == self.llm_cfg.hidden_size,
            "DFlash H={} != Nemotron35Transcribe H={}",
            dflash.cfg.n_embd,
            self.llm_cfg.hidden_size
        );
        let max_b = dflash.cfg.block_size.max(8);
        let n_mamba = self.layers.iter().filter(|l| matches!(l, LlmLayerBufs::Mamba(_))).count();
        let conv_bytes = 6144 * 3 * 4;
        let ssm_bytes = 64 * 64 * 128 * 4;
        let zxbcdt_row_bytes = 10304 * 2;
        let align = |n: usize| (n.max(1) + 255) & !255;
        let d_logits = DeviceBuffer::alloc(&self.ctx, align(max_b * self.llm_cfg.vocab_size * 4))?;
        let d_am_vals = DeviceBuffer::alloc(&self.ctx, align(max_b * 64 * 4))?;
        let d_am_idxs = DeviceBuffer::alloc(&self.ctx, align(max_b * 64 * 4))?;
        let d_argmax = DeviceBuffer::alloc(&self.ctx, align(max_b * 4))?;
        let d_backup_conv = DeviceBuffer::alloc(&self.ctx, align(n_mamba.max(1) * conv_bytes))?;
        let d_backup_ssm = DeviceBuffer::alloc(&self.ctx, align(n_mamba.max(1) * ssm_bytes))?;
        let d_replay_zxbcdt = DeviceBuffer::alloc(&self.ctx, align(n_mamba.max(1) * max_b * zxbcdt_row_bytes))?;
        let extra_bytes = dflash.vram_bytes()
            + (d_logits.len()
                + d_am_vals.len()
                + d_am_idxs.len()
                + d_argmax.len()
                + d_backup_conv.len()
                + d_backup_ssm.len()
                + d_replay_zxbcdt.len()) as u64;
        self.gpu_mem_bytes += extra_bytes;
        self.dflash = Some(NtDFlashState {
            dflash,
            max_b,
            d_logits,
            d_am_vals,
            d_am_idxs,
            d_argmax,
            d_backup_conv,
            d_backup_ssm,
            d_replay_zxbcdt,
            conv_bytes,
            ssm_bytes,
            zxbcdt_row_bytes,
            verify_graphs: std::collections::HashMap::new(),
        });
        Ok(())
    }

    // ------------------------------------------------------------------------
    // PEE Audio Encoder Execution
    // ------------------------------------------------------------------------

    fn run_pee_branch(&self, br: &PeeBranchBufs, t_enc: usize, out_f16_buf: usize) -> Result<()> {
        let d32 = br.cfg.d_model as u32;
        let t32 = t_enc as u32;
        let n_h = br.cfg.n_heads as u32;
        let dh = br.cfg.head_dim as u32;
        let ff32 = br.cfg.ff_hidden as u32;
        let scale = 1.0f32 / (dh as f32).sqrt();
        let ln_eps = 1e-5f32;

        // 1. pre_encode.proj: [T, 1024] -> [T, D] F16 -> copy/init F32 `i_pee_h` via LayerNorm `embed_norm`
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &br.pre_proj, self.i_pee_in, self.i_pee_big2, t_enc)?;
        // Initialize i_pee_h = 0 + big2 (no bias) and run embed_norm -> i_pee_norm, wait:
        // `asr_whisp_enc_layernorm_f16` does: h = h + res + bias, then out_f16 = LN(h)!
        // For embed_norm: we want h = LN(pre_proj)! So zero i_pee_h, or do a tiny copy:
        memset_zero_async(self.keep[self.i_pee_h].ptr(), t_enc * br.cfg.d_model * 4, &self.stream)?;
        // First pass: h = pre_proj (no bias via zero_bias? Let's pass a1=1 with b5=0? Wait: asr_whisp_enc_layernorm_f16 always reads b5 when a1!=0!).
        // Even cleaner: use `nt_pee_f16_bias_to_f32` or a zeroed 1280-float buffer? We can reuse i_h (zeroed) as zero bias!
        memset_zero_async(self.keep[self.i_h].ptr(), br.cfg.d_model * 4, &self.stream)?;
        let mut eln = AsrOpArgs {
            b0: self.keep[self.i_pee_h].ptr(),
            b1: self.keep[br.embed_ln_w].ptr(),
            b2: self.keep[br.embed_ln_b].ptr(),
            b3: self.keep[self.i_pee_norm].ptr(),
            b4: self.keep[self.i_pee_big2].ptr(),
            b5: self.keep[self.i_h].ptr(), // zero bias!
            a0: d32, a1: 1, f0: ln_eps,
            a2: t32, ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut eln)?; }
        // Now `i_pee_norm` holds `embed_norm(pre_proj)` in F16! Copy it into `i_pee_h` (F32) as layer 0 residual input!
        let mut init_h = AsrOpArgs {
            b0: self.keep[self.i_pee_norm].ptr(),
            b1: self.keep[self.i_h].ptr(), // zero bias!
            b2: self.keep[self.i_pee_h].ptr(),
            a0: d32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_pee_f16_bias_to_f32", &LaunchConfig::new([d32.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut init_h)?; }

        let attn_k = if br.cfg.head_dim == 128 { "nt_pee_enc_attn_d128" } else { "asr_whisp_enc_attn_d64" };

        // 2. Transformer layers (pre-LN, RoPE, optional QK-norm, exact GELU-erf)
        for l in 0..br.cfg.n_layers {
            let bl = &br.layers[l];
            let mut ln1 = AsrOpArgs {
                b0: self.keep[self.i_pee_h].ptr(),
                b1: self.keep[bl.norm1_w].ptr(),
                b2: self.keep[bl.norm1_b].ptr(),
                b3: self.keep[self.i_pee_norm].ptr(),
                b4: if l > 0 { self.keep[self.i_pee_big2].ptr() } else { 0 },
                b5: if l > 0 { self.keep[br.layers[l - 1].ff_out_b].ptr() } else { 0 },
                a0: d32, a1: u32::from(l > 0), f0: ln_eps,
                a2: t32, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln1)?; }

            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &bl.w_qkv, self.i_pee_norm, self.i_pee_big1, t_enc)?;
            let mut qkv_op = AsrOpArgs {
                b0: self.keep[self.i_pee_big1].ptr(),
                b1: bl.qk_ln_4x.map_or(0, |i| self.keep[i].ptr()),
                b2: self.keep[self.i_pee_q].ptr(),
                b3: self.keep[self.i_pee_k].ptr(),
                b4: self.keep[self.i_pee_v].ptr(),
                a0: t32, a1: n_h, a2: dh, a3: br.cfg.rotary_dims as u32,
                f0: ln_eps, f1: 10_000.0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("nt_pee_qkv_norm_rope", &LaunchConfig::new([t32, n_h, 1], [128, 1, 1], &self.stream), &mut qkv_op)?; }

            let mut att = AsrOpArgs {
                b0: self.keep[self.i_pee_q].ptr(),
                b1: self.keep[self.i_pee_k].ptr(),
                b2: self.keep[self.i_pee_v].ptr(),
                b3: self.keep[self.i_pee_attn_o].ptr(),
                a0: t32, a1: n_h, f0: scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch(attn_k, &LaunchConfig::new([t32.div_ceil(64), n_h, 1], [128, 1, 1], &self.stream), &mut att)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &bl.out_proj, self.i_pee_attn_o, self.i_pee_big2, t_enc)?;

            let mut ln2 = AsrOpArgs {
                b0: self.keep[self.i_pee_h].ptr(),
                b1: self.keep[bl.norm2_w].ptr(),
                b2: self.keep[bl.norm2_b].ptr(),
                b3: self.keep[self.i_pee_norm].ptr(),
                b4: self.keep[self.i_pee_big2].ptr(),
                b5: self.keep[bl.out_b].ptr(),
                a0: d32, a1: 1, f0: ln_eps,
                a2: t32, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln2)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &bl.ff_in, self.i_pee_norm, self.i_pee_big1, t_enc)?;
            let mut ge = AsrOpArgs {
                b0: self.keep[self.i_pee_big1].ptr(),
                b1: self.keep[bl.ff_in_b].ptr(),
                a0: ff32,
                ..Default::default()
            };
            unsafe { self.kernels.launch("nt_pee_bias_gelu_erf_f16", &LaunchConfig::new([(ff32 / 4).div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut ge)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &bl.ff_out, self.i_pee_big1, self.i_pee_big2, t_enc)?;
        }

        // 3. Final LayerNorm -> `out_f16_buf`
        let last = br.layers.last().unwrap();
        let mut fln = AsrOpArgs {
            b0: self.keep[self.i_pee_h].ptr(),
            b1: self.keep[br.final_ln_w].ptr(),
            b2: self.keep[br.final_ln_b].ptr(),
            b3: self.keep[out_f16_buf].ptr(),
            b4: self.keep[self.i_pee_big2].ptr(),
            b5: self.keep[last.ff_out_b].ptr(),
            a0: d32, a1: 1, f0: ln_eps,
            a2: t32, ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut fln) }
    }

    /// Encode one window (`t_mel <= PEE_MAX_WIN_FRAMES * 8`) -> returns `[t_enc, 2688]` F32 embeddings on host.
    fn encode_pee_window(&self, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize) -> Result<Vec<f32>> {
        let sub = self.pee_cfg.asr.subsampling_factor; // 8
        let n_mels = self.pee_cfg.n_mels; // 128
        let t_enc = t_mel.div_ceil(sub);
        ensure!(t_enc <= PEE_MAX_WIN_FRAMES, "PEE window t_enc={t_enc} > {PEE_MAX_WIN_FRAMES}");

        let pack_stack_f16 = |mel: &[f32]| -> Vec<u16> {
            let mut out = vec![0u16; t_enc * sub * n_mels];
            for i in 0..(t_mel * n_mels) {
                out[i] = f16::from_f32(mel[i]).to_bits();
            }
            out
        };

        // 1. ASR Branch (32L, normalized mel) -> `i_pee_asr_save [t_enc, 1280]` F16
        let asr_in_f16 = pack_stack_f16(norm_mel);
        self.stream.synchronize()?;
        self.keep[self.i_pee_in].write(0, bytemuck::cast_slice(&asr_in_f16))?;
        self.run_pee_branch(&self.asr_branch, t_enc, self.i_pee_asr_save)?;

        // 2. Diarizer Branch (31L, raw mel) -> `i_pee_norm [t_enc, 512]` F16
        let diar_in_f16 = pack_stack_f16(raw_mel);
        self.stream.synchronize()?;
        self.keep[self.i_pee_in].write(0, bytemuck::cast_slice(&diar_in_f16))?;
        self.run_pee_branch(&self.diar_branch, t_enc, self.i_pee_norm)?;

        // 3. Diarizer Head -> subpixel_upsample -> h2h -> spks
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.diar_enc_proj, self.i_pee_norm, self.i_pee_big2, t_enc)?;
        let mut up = AsrOpArgs {
            b0: self.keep[self.i_pee_big2].ptr(),
            b1: self.keep[self.i_diar_enc_proj_b].ptr(),
            b2: self.keep[self.i_diar_upsample_w].ptr(),
            b3: self.keep[self.i_diar_upsample_b].ptr(),
            b4: self.keep[self.i_pee_diar_up].ptr(),
            a0: t_enc as u32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_pee_diar_upsample_relu", &LaunchConfig::new([t_enc as u32, 192, 1], [256, 1, 1], &self.stream), &mut up)?; }
        let t8 = t_enc * 8;
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.diar_h2h, self.i_pee_diar_up, self.i_pee_diar_h1, t8)?;
        let mut br = AsrOpArgs {
            b0: self.keep[self.i_pee_diar_h1].ptr(),
            b1: self.keep[self.i_diar_h2h_b].ptr(),
            a0: self.pee_cfg.tf_d_model as u32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_pee_bias_relu_f16", &LaunchConfig::new([(self.pee_cfg.tf_d_model as u32).div_ceil(64), t8 as u32, 1], [64, 1, 1], &self.stream), &mut br)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.diar_spks, self.i_pee_diar_h1, self.i_pee_diar_spks, t8)?;

        // 4. Fusion + Modality Projection (`1280 -> 2688`)
        let mut fuse = AsrOpArgs {
            b0: self.keep[self.i_pee_diar_spks].ptr(),
            b1: self.keep[self.i_fuse_p24].ptr(),
            b2: self.keep[self.i_fuse_diar_kernel].ptr(),
            b3: self.keep[self.i_fuse_asr_ln_w].ptr(),
            b4: self.keep[self.i_fuse_asr_ln_b].ptr(),
            b5: self.keep[self.i_pee_asr_save].ptr(),
            a0: t_mel as u32,
            a1: self.pee_cfg.asr.d_model as u32,
            a2: self.pee_cfg.num_speakers as u32,
            f0: self.pee_cfg.speaker_activity_threshold,
            f1: 1e-5,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_pee_fuse_inplace_f16", &LaunchConfig::new([t_enc as u32, 1, 1], [256, 1, 1], &self.stream), &mut fuse)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.fuse_proj, self.i_pee_asr_save, self.i_pee_big2, t_enc)?;

        let proj_d = self.pee_cfg.proj_dim;
        let out_bytes = t_enc * proj_d * 4;
        // Convert F16 + bias -> F32 in a temp device slice (reuse `i_partials` which is plenty large: 512*6*2688*4 = 33 MB!)
        let mut pb = AsrOpArgs {
            b0: self.keep[self.i_pee_big2].ptr(),
            b1: self.keep[self.i_fuse_proj_b].ptr(),
            b2: self.keep[self.i_partials].ptr(),
            a0: proj_d as u32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_pee_f16_bias_to_f32", &LaunchConfig::new([(proj_d as u32).div_ceil(256), t_enc as u32, 1], [256, 1, 1], &self.stream), &mut pb)?; }
        self.stream.synchronize()?;
        let mut host_emb = vec![0.0f32; t_enc * proj_d];
        self.keep[self.i_partials].read(0, bytemuck::cast_slice_mut(&mut host_emb[..out_bytes / 4]))?;
        Ok(host_emb)
    }

    fn encode_audio(&self, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize) -> Result<(Vec<f32>, usize)> {
        if t_mel == 0 {
            return Ok((Vec::new(), 0));
        }
        let sub = self.pee_cfg.asr.subsampling_factor;
        let n_mels = self.pee_cfg.n_mels;
        let t_enc_total = t_mel.div_ceil(sub);
        let core_len = self.pee_cfg.online_inference_length; // 500 (= 40s)
        if t_enc_total <= core_len {
            let emb = self.encode_pee_window(raw_mel, norm_mel, t_mel)?;
            return Ok((emb, t_enc_total));
        }
        // Long-form sliding windows (> 40 s): 500 core + 50 left + 50 right frames!
        let left_ctx = self.pee_cfg.chunk_left_context;
        let right_ctx = self.pee_cfg.chunk_right_context;
        let proj_d = self.pee_cfg.proj_dim;
        let mut all_emb = Vec::with_capacity(t_enc_total * proj_d);
        let mut core_start = 0usize;
        while core_start < t_enc_total {
            let core_end = (core_start + core_len).min(t_enc_total);
            let win_start = core_start.saturating_sub(left_ctx);
            let win_end = (core_end + right_ctx).min(t_enc_total);
            let mel_s = win_start * sub;
            let mel_e = (win_end * sub).min(t_mel);
            let win_emb = self.encode_pee_window(
                &raw_mel[mel_s * n_mels..mel_e * n_mels],
                &norm_mel[mel_s * n_mels..mel_e * n_mels],
                mel_e - mel_s,
            )?;
            let keep_s = core_start - win_start;
            let keep_e = core_end - win_start;
            all_emb.extend_from_slice(&win_emb[keep_s * proj_d..keep_e * proj_d]);
            core_start = core_end;
        }
        Ok((all_emb, t_enc_total))
    }

    // ------------------------------------------------------------------------
    // 52-Layer Hybrid `nemotron_h_moe` LLM Forward Pass (Prefill & Graphed M=1)
    // ------------------------------------------------------------------------

    fn reset_llm_states(&mut self) -> Result<()> {
        for layer in &self.layers {
            if let LlmLayerBufs::Mamba(ml) = layer {
                memset_zero_async(self.keep[ml.conv_state].ptr(), self.keep[ml.conv_state].len(), &self.stream)?;
                memset_zero_async(self.keep[ml.ssm_state].ptr(), self.keep[ml.ssm_state].len(), &self.stream)?;
            }
        }
        if let Some(df) = &mut self.dflash {
            df.dflash.reset();
        }
        Ok(())
    }

    fn launch_argmax(&self) -> Result<()> {
        let base = self.keep[self.i_out_tok].ptr();
        let vals_ptr = base + 256;
        let idxs_ptr = base + 512;
        let mut s1 = AsrOpArgs {
            b0: self.keep[self.i_logits].ptr(),
            b1: vals_ptr,
            b2: idxs_ptr,
            a0: self.llm_cfg.vocab_size as u32,
            ..Default::default()
        };
        let mut s2 = AsrOpArgs {
            b0: vals_ptr,
            b1: idxs_ptr,
            b2: self.keep[self.i_state].ptr(),
            b3: base,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nt_argmax_bf16_s1", &LaunchConfig::new([64, 1, 1], [256, 1, 1], &self.stream), &mut s1)?;
            self.kernels.launch("nt_argmax_bf16_s2", &LaunchConfig::new([1, 1, 1], [64, 1, 1], &self.stream), &mut s2)
        }
    }

    fn launch_llm_layers(&self, n_tok: usize, pos0: usize, use_state_pos: bool) -> Result<()> {
        self.launch_llm_layers_dflash(n_tok, pos0, use_state_pos, false, false)
    }

    fn launch_llm_layers_dflash(
        &self,
        n_tok: usize,
        pos0: usize,
        use_state_pos: bool,
        capture_taps: bool,
        save_replay: bool,
    ) -> Result<()> {
        let d = self.llm_cfg.hidden_size;
        let d32 = d as u32;
        let t32 = n_tok as u32;
        let eps = self.llm_cfg.rms_norm_eps;
        let xq8_p = self.keep[self.i_xq8].ptr();
        let xds_p = self.keep[self.i_xds].ptr();
        let top_k = self.llm_cfg.num_experts_per_tok;
        let n_exp = self.llm_cfg.n_routed_experts;
        let inter = self.llm_cfg.moe_intermediate_size;
        let attn_scale = 1.0f32 / (self.llm_cfg.head_dim as f32).sqrt();
        let gqa_ratio = (self.llm_cfg.num_attention_heads / self.llm_cfg.num_key_value_heads) as u32;
        let tap_pre = std::env::var("LUNATIC_NT_DF_TAP0").ok().as_deref() == Some("1");
        let mut mamba_idx = 0usize;

        for (il, layer) in self.layers.iter().enumerate() {
            if capture_taps && tap_pre {
                if let Some(df) = &self.dflash {
                    if let Some(ti) = df.dflash.cfg.target_layers.iter().position(|&tl| tl == il) {
                        df.dflash.tap_pack_async(&self.kernels, &self.stream, self.keep[self.i_h].ptr(), false, n_tok, ti)?;
                    }
                }
            }
            match layer {
                LlmLayerBufs::Mamba(ml) => {
                    // Fused RMSNorm -> BF16 + inline Q8_1_16 (zero extra quant kernel!)
                    let mut rn = AsrOpArgs {
                        b0: self.keep[self.i_h].ptr(),
                        b1: self.keep[ml.attn_norm].ptr(),
                        b2: self.keep[self.i_xn].ptr(),
                        b4: xq8_p,
                        b5: xds_p,
                        a0: d32, f0: eps,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_rmsnorm_f32_to_bf16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut rn)?; }
                    ml.ssm_in.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), xq8_p, xds_p, self.keep[self.i_zxbcdt].ptr(), n_tok, 0, 0.0, 0)?;

                    if save_replay {
                        if let Some(df) = &self.dflash {
                            copy_dtod_async(
                                df.d_replay_zxbcdt.ptr() + (mamba_idx * df.max_b * df.zxbcdt_row_bytes) as u64,
                                self.keep[self.i_zxbcdt].ptr(),
                                n_tok * df.zxbcdt_row_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                    mamba_idx += 1;

                    let mut cv = AsrOpArgs {
                        b0: self.keep[self.i_zxbcdt].ptr(),
                        b1: self.keep[ml.conv_w].ptr(),
                        b2: self.keep[ml.conv_b].ptr(),
                        b3: self.keep[ml.conv_state].ptr(),
                        b4: self.keep[self.i_xbc_f32].ptr(),
                        a0: t32, a1: 6144, a2: 10304, a3: 4096,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_mamba2_conv1d_silu", &LaunchConfig::new([6144u32.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut cv)?; }

                    let mut sc_op = AsrOpArgs {
                        b0: self.keep[self.i_zxbcdt].ptr(),
                        b1: self.keep[self.i_xbc_f32].ptr(),
                        b2: self.keep[ml.dt_bias].ptr(),
                        b3: self.keep[ml.ssm_a].ptr(),
                        b4: self.keep[ml.ssm_d].ptr(),
                        b5: self.keep[ml.ssm_state].ptr(),
                        b6: self.keep[self.i_mamba_y].ptr(),
                        a0: t32, a1: 10304, a2: 10240,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_mamba2_ssm_scan_f32", &LaunchConfig::new([512, 1, 1], [256, 1, 1], &self.stream), &mut sc_op)?; }

                    // Fused Grouped RMSNorm -> BF16 + inline Q8_1_16!
                    let mut gn = AsrOpArgs {
                        b0: self.keep[self.i_mamba_y].ptr(),
                        b1: self.keep[ml.ssm_norm].ptr(),
                        b2: self.keep[self.i_mamba_yn].ptr(),
                        b3: xq8_p,
                        b4: xds_p,
                        f0: eps,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_mamba2_gnorm_to_bf16", &LaunchConfig::new([t32, 8, 1], [256, 1, 1], &self.stream), &mut gn)?; }
                    ml.ssm_out.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_mamba_yn].ptr(), xq8_p, xds_p, self.keep[self.i_sub_bf16].ptr(), n_tok, 0, 0.0, 0)?;

                    let mut add = AsrOpArgs {
                        b0: self.keep[self.i_h].ptr(),
                        b1: self.keep[self.i_sub_bf16].ptr(),
                        a0: (n_tok * d) as u32,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_add_bf16_to_f32", &LaunchConfig::new([((n_tok * d) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut add)?; }
                }
                LlmLayerBufs::Moe(ml) => {
                    // Fused RMSNorm -> BF16 + inline Q8_1_16 (shared by routed experts AND shared expert!)
                    let mut rn = AsrOpArgs {
                        b0: self.keep[self.i_h].ptr(),
                        b1: self.keep[ml.attn_norm].ptr(),
                        b2: self.keep[self.i_xn].ptr(),
                        b4: xq8_p,
                        b5: xds_p,
                        a0: d32, f0: eps,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_rmsnorm_f32_to_bf16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut rn)?; }

                    // 1. Router matmul + Sigmoid + bias top-6 + CSR sort
                    let mut rmm = AsrOpArgs {
                        b0: self.keep[self.i_xn].ptr(),
                        b1: self.keep[ml.router_w].ptr(),
                        b2: self.keep[self.i_router_lg].ptr(),
                        a0: d32, a1: n_exp as u32,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_router_matmul_f32", &LaunchConfig::new([t32, (n_exp as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut rmm)?; }

                    let mut rt = AsrOpArgs {
                        b0: self.keep[self.i_router_lg].ptr(),
                        b1: self.keep[ml.router_b].ptr(),
                        b2: self.keep[self.i_top_ids].ptr(),
                        b3: self.keep[self.i_top_w].ptr(),
                        b4: self.keep[self.i_exp_off].ptr(),
                        a0: t32, a1: n_exp as u32, a2: top_k as u32,
                        f0: self.llm_cfg.expert_weights_scale,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_moe_router_top6", &LaunchConfig::new([t32, 1, 1], [128, 1, 1], &self.stream), &mut rt)?; }

                    if n_tok > 1 {
                        let mut csr = AsrOpArgs {
                            b0: self.keep[self.i_top_ids].ptr(),
                            b1: self.keep[self.i_exp_off].ptr(),
                            b2: self.keep[self.i_dst2src].ptr(),
                            a0: (n_tok * top_k) as u32, a1: n_exp as u32,
                            ..Default::default()
                        };
                        unsafe { self.kernels.launch("nt_moe_sort_csr", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut csr)?; }
                    }

                    // 2. Routed experts (`i_xq8`/`i_xds` already quantized by fused RMSNorm!)
                    let up_fmt = canonical_id(ml.up_exps.canonical) as i32;
                    let dn_fmt = canonical_id(ml.down_exps.canonical) as i32;
                    let mut ma = QscMoeArgs {
                        x_bf16: self.keep[self.i_xn].ptr(),
                        x_q8: xq8_p,
                        x_ds: xds_p,
                        dst2src: self.keep[self.i_dst2src].ptr(),
                        expert_offsets: self.keep[self.i_exp_off].ptr(),
                        weights: self.keep[self.i_top_w].ptr(),
                        w13_codes: ml.up_exps.codes.ptr(),
                        w13_params: ml.up_exps.params.as_ref().map_or(0, DeviceBuffer::ptr),
                        w13_exp_scale: 0,
                        w2_codes: ml.down_exps.codes.ptr(),
                        w2_params: ml.down_exps.params.as_ref().map_or(0, DeviceBuffer::ptr),
                        w2_exp_scale: 0,
                        mid_q8: self.keep[self.i_mid_q8].ptr(),
                        mid_ds: self.keep[self.i_mid_ds].ptr(),
                        partials: self.keep[self.i_partials].ptr(),
                        tokens: n_tok as i32,
                        hidden: d as i32,
                        inter: inter as i32,
                        top_k: top_k as i32,
                        n_experts: n_exp as i32,
                        w13_fmt: up_fmt,
                        w2_fmt: dn_fmt,
                        act_kind: if n_tok == 1 { 0x100 } else { 0 },
                        gate_cap: 0.0,
                        up_cap: 0.0,
                        w3_codes: 0,
                        w3_params: 0,
                        w3_fmt: -1,
                        _pad_w3: 0,
                    };
                    if n_tok == 1 {
                        // Use 32-elem Q8_1 `nh_moe_up_relu2_*_m1` + 8-lane `qsc_moe_w2_*_m1_8l` for bit-exact parity with batch verify!
                        let k_up = match ml.up_exps.canonical {
                            Canonical::Iq4Nl => "nh_moe_up_relu2_iq4nl_m1",
                            Canonical::Nvfp4 => "nh_moe_up_relu2_nvfp4_m1",
                            _ => "nh_moe_up_relu2_generic_m1",
                        };
                        unsafe {
                            self.kernels.launch(k_up, &LaunchConfig::new([top_k as u32, (inter as u32) / 32, 1], [256, 1, 1], &self.stream), &mut ma)?;
                        }
                        let use_8l = (inter & 255) == 0
                            && matches!(ml.down_exps.canonical, Canonical::Iq4Nl | Canonical::Iq4Xs | Canonical::Q5K | Canonical::Q8);
                        if use_8l {
                            let k_dn = match ml.down_exps.canonical {
                                Canonical::Iq4Nl => "qsc_moe_w2_iq4nl_m1_8l",
                                Canonical::Iq4Xs => "qsc_moe_w2_iq4xs_m1_8l",
                                Canonical::Q5K => "qsc_moe_w2_q5k_m1_8l",
                                _ => "qsc_moe_w2_q8_m1_8l",
                            };
                            unsafe {
                                self.kernels.launch(k_dn, &LaunchConfig::new([(d as u32).div_ceil(32), top_k as u32, 1], [256, 1, 1], &self.stream), &mut ma)?;
                            }
                        } else {
                            let k_dn = match ml.down_exps.canonical {
                                Canonical::Iq4Nl => "qsc_moe_w2_iq4nl_m1",
                                Canonical::Nvfp4 => "qsc_moe_w2_nvfp4_m1",
                                Canonical::Q8 => "qsc_moe_w2_q8_m1",
                                Canonical::Iq4Xs => "qsc_moe_w2_iq4xs_m1",
                                Canonical::Q4K => "qsc_moe_w2_q4k_m1",
                                Canonical::Q5K => "qsc_moe_w2_q5k_m1",
                                _ => "qsc_moe_w2_dp4a",
                            };
                            unsafe {
                                self.kernels.launch(k_dn, &LaunchConfig::new([top_k as u32, (d as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut ma)?;
                            }
                        }
                    } else {
                        let total_pairs = n_tok * top_k;
                        let grid_b = (total_pairs.clamp(32, 256)) as u32;
                        let k_up = match ml.up_exps.canonical {
                            Canonical::Iq4Nl => "nt_moe_up_relu2_iq4nl_batch",
                            _ => "nt_moe_up_relu2_generic_batch",
                        };
                        unsafe {
                            self.kernels.launch(k_up, &LaunchConfig::new([(inter as u32) / 32, grid_b, 1], [256, 1, 1], &self.stream), &mut ma)?;
                        }
                        let has_imma32 = self.kernels.sm.has_imma_s8();
                        if total_pairs <= 128 || !has_imma32 {
                            let use_8l_lpt = total_pairs <= 128
                                && (inter & 255) == 0
                                && matches!(ml.down_exps.canonical, Canonical::Iq4Nl | Canonical::Iq4Xs | Canonical::Q5K | Canonical::Q8);
                            if use_8l_lpt {
                                let k_dn = match ml.down_exps.canonical {
                                    Canonical::Iq4Nl => "qsc_moe_w2_iq4nl_o1_8l_lpt",
                                    Canonical::Iq4Xs => "qsc_moe_w2_iq4xs_o1_8l_lpt",
                                    Canonical::Q5K => "qsc_moe_w2_q5k_o1_8l_lpt",
                                    _ => "qsc_moe_w2_q8_o1_8l_lpt",
                                };
                                unsafe {
                                    self.kernels.launch(k_dn, &LaunchConfig::new([(d as u32).div_ceil(32), total_pairs as u32, 1], [256, 1, 1], &self.stream), &mut ma)?;
                                }
                            } else {
                                let k_dn = match ml.down_exps.canonical {
                                    Canonical::Iq4Nl => "qsc_moe_w2_iq4nl_dp4a",
                                    Canonical::Nvfp4 => "qsc_moe_w2_nvfp4_dp4a",
                                    Canonical::Q8 => "qsc_moe_w2_q8_dp4a",
                                    _ => "qsc_moe_w2_dp4a",
                                };
                                unsafe {
                                    self.kernels.launch(k_dn, &LaunchConfig::new([total_pairs as u32, (d as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut ma)?;
                                }
                            }
                        } else {
                            let n2_tiles = (d as u32).div_ceil(64);
                            let (k_dn, g2) = match ml.down_exps.canonical {
                                Canonical::Iq4Nl if (inter & 63) == 0 => ("qsc_moe_w2_iq4nl_imma32", [n2_tiles, grid_b, 1]),
                                Canonical::Q8 if (inter & 63) == 0 => ("qsc_moe_w2_q8_imma32", [n2_tiles, grid_b, 1]),
                                Canonical::Nvfp4 if (inter & 63) == 0 => ("qsc_moe_w2_nvfp4_hmma", [grid_b, n2_tiles, 1]),
                                _ => ("qsc_moe_w2_imma", [grid_b, n2_tiles, 1]),
                            };
                            unsafe {
                                self.kernels.launch(k_dn, &LaunchConfig::new(g2, [128, 1, 1], &self.stream), &mut ma)?;
                            }
                        }
                    }

                    // 3. Shared expert: reuses `xq8_p/xds_p` -> fused ReLU^2+Q8_1 -> `down_shexp`!
                    ml.up_shexp.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), xq8_p, xds_p, self.keep[self.i_shexp_mid].ptr(), n_tok, 0, 0.0, 0)?;
                    let sh_d = self.llm_cfg.moe_shared_intermediate_size as u32;
                    let mut rl = AsrOpArgs {
                        b0: self.keep[self.i_shexp_mid].ptr(),
                        b1: xq8_p,
                        b2: xds_p,
                        a0: sh_d,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_relu2_bf16", &LaunchConfig::new([sh_d.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut rl)?; }
                    ml.down_shexp.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_shexp_mid].ptr(), xq8_p, xds_p, self.keep[self.i_shexp_out].ptr(), n_tok, 0, 0.0, 0)?;

                    // 4. Reduce routed partials + shared expert + residual into `i_h`
                    let mut red = AsrOpArgs {
                        b0: self.keep[self.i_h].ptr(),
                        b1: self.keep[self.i_partials].ptr(),
                        b2: self.keep[self.i_shexp_out].ptr(),
                        a0: d32, a1: top_k as u32,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_moe_reduce_add_f32", &LaunchConfig::new([d32.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut red)?; }
                }
                LlmLayerBufs::Attn(al) => {
                    // Fused RMSNorm -> BF16 + inline Q8_1_16 (reused by wq, wk, AND wv — saves 3 quant launches!)
                    let mut rn = AsrOpArgs {
                        b0: self.keep[self.i_h].ptr(),
                        b1: self.keep[al.attn_norm].ptr(),
                        b2: self.keep[self.i_xn].ptr(),
                        b4: xq8_p,
                        b5: xds_p,
                        a0: d32, f0: eps,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_rmsnorm_f32_to_bf16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut rn)?; }

                    al.wq.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), xq8_p, xds_p, self.keep[self.i_attn_q].ptr(), n_tok, 0, 0.0, 0)?;
                    al.wk.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), xq8_p, xds_p, self.keep[self.i_attn_k].ptr(), n_tok, 0, 0.0, 0)?;
                    al.wv.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), xq8_p, xds_p, self.keep[self.i_attn_v].ptr(), n_tok, 0, 0.0, 0)?;

                    let mut kvs = AsrOpArgs {
                        b0: self.keep[self.i_attn_k].ptr(),
                        b1: self.keep[self.i_attn_v].ptr(),
                        b2: self.keep[al.k_cache].ptr(),
                        b3: self.keep[al.v_cache].ptr(),
                        b4: self.keep[self.i_state].ptr(),
                        a0: self.max_ctx as u32, a1: pos0 as u32,
                        a2: self.llm_cfg.num_key_value_heads as u32, a3: u32::from(use_state_pos),
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_kv_store_f16", &LaunchConfig::new([t32, self.llm_cfg.num_key_value_heads as u32, 1], [128, 1, 1], &self.stream), &mut kvs)?; }

                    // Fused NoPE GQA Attention -> BF16 + inline Q8_1_16 for `wo`!
                    let mut att = AsrOpArgs {
                        b0: self.keep[self.i_attn_q].ptr(),
                        b1: self.keep[al.k_cache].ptr(),
                        b2: self.keep[al.v_cache].ptr(),
                        b3: self.keep[self.i_attn_o].ptr(),
                        b4: self.keep[self.i_state].ptr(),
                        b5: xq8_p,
                        b6: xds_p,
                        a0: self.max_ctx as u32, a1: pos0 as u32,
                        a2: gqa_ratio, a3: u32::from(use_state_pos), f0: attn_scale,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_attn_nope_gqa_d128", &LaunchConfig::new([self.llm_cfg.num_attention_heads as u32, t32, 1], [256, 1, 1], &self.stream), &mut att)?; }

                    al.wo.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_attn_o].ptr(), xq8_p, xds_p, self.keep[self.i_sub_bf16].ptr(), n_tok, 0, 0.0, 0)?;
                    let mut add = AsrOpArgs {
                        b0: self.keep[self.i_h].ptr(),
                        b1: self.keep[self.i_sub_bf16].ptr(),
                        a0: (n_tok * d) as u32,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_add_bf16_to_f32", &LaunchConfig::new([((n_tok * d) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut add)?; }
                }
            }
            if capture_taps && !tap_pre {
                if let Some(df) = &self.dflash {
                    if let Some(ti) = df.dflash.cfg.target_layers.iter().position(|&tl| tl == il + 1) {
                        df.dflash.tap_pack_async(&self.kernels, &self.stream, self.keep[self.i_h].ptr(), false, n_tok, ti)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn launch_verify_dflash_body(&self, m: usize) -> Result<()> {
        let df = self.dflash.as_ref().context("DFlash not attached")?;
        let d = self.llm_cfg.hidden_size;
        let d32 = d as u32;
        let q8_sc = (self.keep[self.i_xq8].ptr(), self.keep[self.i_xds].ptr());

        // Backup Mamba-2 states before speculative forward (`~60 us` for 50 MiB DtoD)
        let mut mi = 0usize;
        for layer in &self.layers {
            if let LlmLayerBufs::Mamba(ml) = layer {
                copy_dtod_async(df.d_backup_conv.ptr() + (mi * df.conv_bytes) as u64, self.keep[ml.conv_state].ptr(), df.conv_bytes, &self.stream)?;
                copy_dtod_async(df.d_backup_ssm.ptr() + (mi * df.ssm_bytes) as u64, self.keep[ml.ssm_state].ptr(), df.ssm_bytes, &self.stream)?;
                mi += 1;
            }
        }

        let mut emb = AsrOpArgs {
            b0: self.keep[self.i_tok_embd].ptr(),
            b1: self.keep[self.i_h].ptr(),
            b2: self.keep[self.i_tok_ids].ptr(),
            a0: d32, a1: 0,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut emb)?; }
        // `use_state_pos = true`: `nt_kv_store_f16` & `nt_attn_nope_gqa_d128` read `pos0` dynamically from `i_state[1]`!
        self.launch_llm_layers_dflash(m, 0, true, true, true)?;

        let mut on = AsrOpArgs {
            b0: self.keep[self.i_h].ptr(),
            b1: self.keep[self.i_output_norm].ptr(),
            b2: self.keep[self.i_xn].ptr(),
            b4: q8_sc.0,
            b5: q8_sc.1,
            a0: d32, f0: self.llm_cfg.rms_norm_eps,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_rmsnorm_f32_to_bf16", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut on)?; }
        self.lm_head.launch_prequant(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), q8_sc.0, q8_sc.1, df.d_logits.ptr(), m, 1, 0.0, 0)?;

        let vocab = self.llm_cfg.vocab_size as i32;
        let num_parts = 64.min(vocab.max(1));
        let mut aa = Q4ArgmaxArgs {
            logits: df.d_logits.ptr(),
            part_vals: df.d_am_vals.ptr(),
            part_idxs: df.d_am_idxs.ptr(),
            out_toks: df.d_argmax.ptr(),
            m: m as i32,
            vocab,
            num_parts,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
            self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, m as u32, 1], [64, 1, 1], &self.stream), &mut aa)?;
        }
        Ok(())
    }

    fn verify_dflash(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = toks.len();
        let max_b = self.dflash.as_ref().context("DFlash not attached")?.max_b;
        ensure!((2..=max_b).contains(&m), "verify_dflash m={m} out of 2..={max_b}");

        let st_pos: [u32; 4] = [0, pos0 as u32, 0, 0];
        self.keep[self.i_state].write_async(0, bytemuck::cast_slice(&st_pos), &self.stream)?;
        self.keep[self.i_tok_ids].write_async(0, bytemuck::cast_slice(toks), &self.stream)?;

        let use_graph = std::env::var("ASR_NO_GRAPH").ok().as_deref() != Some("1");
        if use_graph {
            if !self.dflash.as_ref().unwrap().verify_graphs.contains_key(&m) {
                let cap = Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_verify_dflash_body(m)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.dflash.as_mut().unwrap().verify_graphs.insert(m, ge);
            }
            self.dflash.as_ref().unwrap().verify_graphs.get(&m).unwrap().launch(&self.stream)?;
        } else {
            self.launch_verify_dflash_body(m)?;
        }
        self.stream.synchronize()?;
        let mut out_i32 = vec![0i32; m];
        self.dflash.as_ref().unwrap().d_argmax.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32.into_iter().map(|x| x as u32).collect())
    }

    fn rollback_and_replay_mamba(&self, n_keep: usize) -> Result<()> {
        let df = self.dflash.as_ref().context("DFlash not attached")?;
        let mut mi = 0usize;
        for layer in &self.layers {
            if let LlmLayerBufs::Mamba(ml) = layer {
                copy_dtod_async(self.keep[ml.conv_state].ptr(), df.d_backup_conv.ptr() + (mi * df.conv_bytes) as u64, df.conv_bytes, &self.stream)?;
                copy_dtod_async(self.keep[ml.ssm_state].ptr(), df.d_backup_ssm.ptr() + (mi * df.ssm_bytes) as u64, df.ssm_bytes, &self.stream)?;
                if n_keep > 0 {
                    let z_ptr = df.d_replay_zxbcdt.ptr() + (mi * df.max_b * df.zxbcdt_row_bytes) as u64;
                    let mut cv = AsrOpArgs {
                        b0: z_ptr,
                        b1: self.keep[ml.conv_w].ptr(),
                        b2: self.keep[ml.conv_b].ptr(),
                        b3: self.keep[ml.conv_state].ptr(),
                        b4: self.keep[self.i_xbc_f32].ptr(),
                        a0: n_keep as u32, a1: 6144, a2: 10304, a3: 4096,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_mamba2_conv1d_silu", &LaunchConfig::new([6144u32.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut cv)?; }
                    let mut sc_op = AsrOpArgs {
                        b0: z_ptr,
                        b1: self.keep[self.i_xbc_f32].ptr(),
                        b2: self.keep[ml.dt_bias].ptr(),
                        b3: self.keep[ml.ssm_a].ptr(),
                        b4: self.keep[ml.ssm_d].ptr(),
                        b5: self.keep[ml.ssm_state].ptr(),
                        b6: self.keep[self.i_mamba_y].ptr(),
                        a0: n_keep as u32, a1: 10304, a2: 10240,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("nt_mamba2_ssm_scan_f32", &LaunchConfig::new([512, 1, 1], [256, 1, 1], &self.stream), &mut sc_op)?; }
                }
                mi += 1;
            }
        }
        Ok(())
    }

    fn launch_decode_step(&self) -> Result<()> {
        let d32 = self.llm_cfg.hidden_size as u32;
        let q8_sc = (self.keep[self.i_xq8].ptr(), self.keep[self.i_xds].ptr());
        let mut emb = AsrOpArgs {
            b0: self.keep[self.i_tok_embd].ptr(),
            b1: self.keep[self.i_h].ptr(),
            b2: self.keep[self.i_state].ptr(),
            a0: d32, a1: 1,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut emb)?; }

        self.launch_llm_layers(1, 0, true)?;

        let mut on = AsrOpArgs {
            b0: self.keep[self.i_h].ptr(),
            b1: self.keep[self.i_output_norm].ptr(),
            b2: self.keep[self.i_xn].ptr(),
            a0: d32, f0: self.llm_cfg.rms_norm_eps,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_rmsnorm_f32_to_bf16", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut on)?; }
        self.lm_head.launch(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), q8_sc, self.keep[self.i_logits].ptr(), 1, 1, 0.0, 0)?;
        self.launch_argmax()
    }

    fn capture_decode_graph(&mut self) -> Result<()> {
        if std::env::var("ASR_NO_GRAPH").ok().as_deref() == Some("1") {
            return Ok(());
        }
        let st_zero = [0u32; 4];
        self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_zero))?;
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_decode_step()?;
        let ge = cap.end()?.instantiate(0)?;
        ge.upload(&self.stream)?;
        self.dec_graph = Some(ge);
        self.stream.synchronize()
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        custom_prompt: Option<&str>,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / self.pee_cfg.sample_rate as f64;
        if pcm.is_empty() {
            return Ok((String::new(), CohereTiming { audio_s, ..Default::default() }));
        }

        // 1. Mel extraction
        let t_mel_s = Instant::now();
        let (raw_mel, norm_mel, t_mel) = self.mel.extract(pcm);
        let mel_ms = t_mel_s.elapsed().as_secs_f64() * 1e3;

        // 2. PEE Audio Encoder (32L ASR + 31L Diarizer + Fusion + Projection)
        let t_enc_s = Instant::now();
        let (audio_emb, t_enc) = self.encode_audio(&raw_mel, &norm_mel, t_mel)?;
        let enc_ms = t_enc_s.elapsed().as_secs_f64() * 1e3;

        // 3. Build prompt + prefill + graphed M=1 decode
        let t_dec_s = Instant::now();
        let (prefix_txt, suffix_txt) = build_salm_prompt_parts(lang, task, custom_prompt);
        let prefix_ids = self.tok.encode(&prefix_txt)?;
        let suffix_ids = self.tok.encode(&suffix_txt)?;
        if std::env::var("NT_DEBUG").ok().as_deref() == Some("1") {
            eprintln!("NT_DEBUG: prefix_ids ({}) = {:?}", prefix_ids.len(), prefix_ids);
            eprintln!("NT_DEBUG: suffix_ids ({}) = {:?}", suffix_ids.len(), suffix_ids);
            eprintln!("NT_DEBUG: t_enc = {t_enc}, eos_id = {}", self.llm_cfg.eos_token_id);
        }
        let prompt_len = prefix_ids.len() + t_enc + suffix_ids.len();
        ensure!(
            prompt_len + 16 < self.max_ctx,
            "prompt length {prompt_len} exceeds max_ctx {} (set NEMOTRON35_MAX_CTX)",
            self.max_ctx
        );

        self.reset_llm_states()?;
        let d = self.llm_cfg.hidden_size;
        let d32 = d as u32;
        let q8_sc = (self.keep[self.i_xq8].ptr(), self.keep[self.i_xds].ptr());

        let pf_chunk = std::env::var("NEM35_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(PREFILL_CHUNK)
            .clamp(1, PREFILL_CHUNK);

        let mut pos = 0usize;
        if std::env::var("NT_PARITY").ok().as_deref() == Some("1") {
            self.debug_layer_parity(&prefix_ids[..16.min(prefix_ids.len())])?;
        }

        // Single contiguous spliced prefill when the whole prompt fits in one chunk (saves 2x 52L weight reads!),
        // falling back seamlessly to chunked prefill for long-form audio (> ~35 s).
        let has_df = self.dflash.is_some();
        let last_m: usize;
        if prompt_len <= pf_chunk {
            self.stream.synchronize()?;
            self.keep[self.i_tok_ids].write(0, bytemuck::cast_slice(&prefix_ids))?;
            let mut emb_p = AsrOpArgs {
                b0: self.keep[self.i_tok_embd].ptr(),
                b1: self.keep[self.i_h].ptr(),
                b2: self.keep[self.i_tok_ids].ptr(),
                a0: d32, a1: 0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), prefix_ids.len() as u32, 1], [256, 1, 1], &self.stream), &mut emb_p)?; }
            self.stream.synchronize()?;
            self.keep[self.i_h].write(prefix_ids.len() * d * 4, bytemuck::cast_slice(&audio_emb))?;
            self.keep[self.i_tok_ids].write(0, bytemuck::cast_slice(&suffix_ids))?;
            let mut emb_s = AsrOpArgs {
                b0: self.keep[self.i_tok_embd].ptr(),
                b1: self.keep[self.i_h].ptr() + ((prefix_ids.len() + t_enc) * d * 4) as u64,
                b2: self.keep[self.i_tok_ids].ptr(),
                a0: d32, a1: 0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), suffix_ids.len() as u32, 1], [256, 1, 1], &self.stream), &mut emb_s)?; }
            self.launch_llm_layers_dflash(prompt_len, 0, false, has_df, false)?;
            if let Some(df) = &mut self.dflash {
                df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, &self.lm_head, &prefix_ids)?;
                df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, &self.lm_head, &suffix_ids)?;
                df.dflash.commit_taps_async(&self.kernels, &self.stream, 0, 0, prompt_len)?;
            }
            pos = prompt_len;
            last_m = prompt_len;
        } else {
            for ch in prefix_ids.chunks(pf_chunk) {
                let m = ch.len();
                self.stream.synchronize()?;
                self.keep[self.i_tok_ids].write(0, bytemuck::cast_slice(ch))?;
                let mut emb = AsrOpArgs {
                    b0: self.keep[self.i_tok_embd].ptr(),
                    b1: self.keep[self.i_h].ptr(),
                    b2: self.keep[self.i_tok_ids].ptr(),
                    a0: d32, a1: 0,
                    ..Default::default()
                };
                unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut emb)?; }
                self.launch_llm_layers_dflash(m, pos, false, has_df, false)?;
                if let Some(df) = &mut self.dflash {
                    df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, &self.lm_head, ch)?;
                    df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, m)?;
                }
                pos += m;
            }
            for ch_s in (0..t_enc).step_by(pf_chunk) {
                let m = (t_enc - ch_s).min(pf_chunk);
                self.stream.synchronize()?;
                self.keep[self.i_h].write(0, bytemuck::cast_slice(&audio_emb[ch_s * d..(ch_s + m) * d]))?;
                self.launch_llm_layers_dflash(m, pos, false, has_df, false)?;
                if let Some(df) = &mut self.dflash {
                    df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, m)?;
                }
                pos += m;
            }
            for ch in suffix_ids.chunks(pf_chunk) {
                let m = ch.len();
                self.stream.synchronize()?;
                self.keep[self.i_tok_ids].write(0, bytemuck::cast_slice(ch))?;
                let mut emb = AsrOpArgs {
                    b0: self.keep[self.i_tok_embd].ptr(),
                    b1: self.keep[self.i_h].ptr(),
                    b2: self.keep[self.i_tok_ids].ptr(),
                    a0: d32, a1: 0,
                    ..Default::default()
                };
                unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut emb)?; }
                self.launch_llm_layers_dflash(m, pos, false, has_df, false)?;
                if let Some(df) = &mut self.dflash {
                    df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, &self.lm_head, ch)?;
                    df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, m)?;
                }
                pos += m;
            }
            last_m = ((suffix_ids.len() - 1) % pf_chunk) + 1;
        }

        // Emit first token from the last row of prefill (`i_h[(last_m - 1) * d]`)
        let last_h_ptr = self.keep[self.i_h].ptr() + ((last_m - 1) * d * 4) as u64;
        let mut on = AsrOpArgs {
            b0: last_h_ptr,
            b1: self.keep[self.i_output_norm].ptr(),
            b2: self.keep[self.i_xn].ptr(),
            a0: d32, f0: self.llm_cfg.rms_norm_eps,
            ..Default::default()
        };
        unsafe { self.kernels.launch("nt_rmsnorm_f32_to_bf16", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut on)?; }
        self.lm_head.launch(&self.kernels, &self.stream, self.keep[self.i_xn].ptr(), q8_sc, self.keep[self.i_logits].ptr(), 1, 1, 0.0, 0)?;

        // `nt_argmax_bf16_s2` increments `state[1]` by 1, so initialize to `pos - 1`
        // making `state[1] == pos` (the exact next KV slot) for the first decode step!
        let st_init: [u32; 4] = [0, (pos - 1) as u32, 0, 0];
        self.stream.synchronize()?;
        self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_init))?;
        self.launch_argmax()?;
        self.stream.synchronize()?;
        let prefill_ms = t_dec_s.elapsed().as_secs_f64() * 1e3;
        let t_gen_s = Instant::now();

        let mut tok_out = [0u32; 1];
        self.keep[self.i_out_tok].read(0, bytemuck::cast_slice_mut(&mut tok_out))?;
        let eos_id = self.llm_cfg.eos_token_id;
        let max_gen = max_tokens.min(self.max_ctx.saturating_sub(prompt_len + 4));
        let mut out_ids = Vec::with_capacity(max_gen.min(256));

        let mut cur_tok = tok_out[0];
        if self.dflash.is_some() {
            let mut st = CudaSpecStats {
                prefill_secs: prefill_ms * 1e-3,
                ..Default::default()
            };
            let cfg_bs = self.dflash.as_ref().unwrap().dflash.cfg.block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs);
            let emb_base = self.keep[self.i_tok_embd].ptr();
            while cur_tok != eos_id && out_ids.len() < max_gen {
                out_ids.push(cur_tok);
                if out_ids.len() >= max_gen {
                    break;
                }
                let rem_ctx = self.max_ctx.saturating_sub(pos);
                let rem_gen = max_gen - out_ids.len();
                let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
                if block_len < 2 {
                    let st_cur: [u32; 4] = [cur_tok, pos as u32, 0, 0];
                    self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_cur))?;
                    if let Some(ref g) = self.dec_graph {
                        g.launch(&self.stream)?;
                    } else {
                        self.launch_decode_step()?;
                    }
                    self.stream.synchronize()?;
                    self.keep[self.i_out_tok].read(0, bytemuck::cast_slice_mut(&mut tok_out))?;
                    cur_tok = tok_out[0];
                    pos += 1;
                    st.rounds += 1;
                    continue;
                }

                let td = Instant::now();
                let anc_ptr = emb_base + (cur_tok as u64) * (d as u64) * 2;
                let prop = self.dflash.as_mut().unwrap().dflash.propose_block(
                    &self.kernels,
                    &self.stream,
                    None,
                    &self.lm_head,
                    cur_tok,
                    Some((anc_ptr, true)),
                    pos,
                    block_len,
                )?;
                let d_use = prop.tokens.len();
                st.draft_secs += td.elapsed().as_secs_f64();

                let mut batch = Vec::with_capacity(1 + d_use);
                batch.push(cur_tok);
                batch.extend_from_slice(&prop.tokens[..d_use]);

                let tv = Instant::now();
                let preds = self.verify_dflash(&batch, pos)?;
                let n_acc = (0..d_use).take_while(|&j| preds[j] == batch[j + 1]).count();
                let bonus = preds[n_acc];

                let mut stopped_at: Option<usize> = None;
                for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                    if dt == eos_id {
                        stopped_at = Some(j + 1);
                        break;
                    }
                    out_ids.push(dt);
                    if out_ids.len() >= max_gen {
                        stopped_at = Some(j + 1);
                        break;
                    }
                }
                let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                if eff_keep < batch.len() {
                    self.rollback_and_replay_mamba(eff_keep)?;
                }
                if let Some(df) = &mut self.dflash {
                    df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, &self.lm_head, &batch[..eff_keep])?;
                    df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                }
                st.verify_secs += tv.elapsed().as_secs_f64();
                st.rounds += 1;
                st.drafted += d_use;
                st.accepted += n_acc;
                pos += eff_keep;

                if stopped_at.is_some() || out_ids.len() >= max_gen {
                    break;
                }
                cur_tok = bonus;
            }
            self.last_spec_stats = Some(st);
        } else {
            self.last_spec_stats = None;
            while cur_tok != eos_id && out_ids.len() < max_gen {
                out_ids.push(cur_tok);
                if out_ids.len() >= max_gen {
                    break;
                }
                if let Some(ref g) = self.dec_graph {
                    g.launch(&self.stream)?;
                } else {
                    self.launch_decode_step()?;
                }
                self.stream.synchronize()?;
                self.keep[self.i_out_tok].read(0, bytemuck::cast_slice_mut(&mut tok_out))?;
                cur_tok = tok_out[0];
            }
        }

        let gen_ms = t_gen_s.elapsed().as_secs_f64() * 1e3;
        let dec_ms = t_dec_s.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        if std::env::var("NT_DEBUG").ok().as_deref() == Some("1") {
            let gen_toks = out_ids.len().saturating_sub(1);
            eprintln!(
                "NT_PROFILE: mel={mel_ms:.2}ms enc={enc_ms:.2}ms ({t_enc}f) | llm_prefill={prefill_ms:.2}ms ({prompt_len} tok, {:.0} t/s) | llm_decode={gen_ms:.2}ms ({gen_toks} tok, {:.1} tok/s)",
                prompt_len as f64 / (prefill_ms * 1e-3),
                if gen_ms > 0.0 { gen_toks as f64 / (gen_ms * 1e-3) } else { 0.0 }
            );
        }
        let raw_text = self.tok.decode(&out_ids)?;
        let text = raw_text.trim().to_string();

        Ok((
            text,
            CohereTiming {
                audio_s,
                mel_ms,
                enc_ms,
                dec_ms,
                total_ms,
                enc_frames: t_enc,
                n_tokens: out_ids.len(),
                ..Default::default()
            },
        ))
    }

    fn debug_layer_parity(&mut self, toks: &[u32]) -> Result<()> {
        let m = toks.len();
        let d = self.llm_cfg.hidden_size;
        let d32 = d as u32;
        // Run M-token batch through layers 0..8, save h after each layer
        self.reset_llm_states()?;
        self.stream.synchronize()?;
        self.keep[self.i_tok_ids].write(0, bytemuck::cast_slice(toks))?;
        let mut emb = AsrOpArgs {
            b0: self.keep[self.i_tok_embd].ptr(), b1: self.keep[self.i_h].ptr(), b2: self.keep[self.i_tok_ids].ptr(),
            a0: d32, a1: 0, ..Default::default()
        };
        unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut emb)?; }
        self.launch_llm_layers(m, 0, false)?;
        self.stream.synchronize()?;
        let mut h_batch = vec![0.0f32; m * d];
        self.keep[self.i_h].read(0, bytemuck::cast_slice_mut(&mut h_batch))?;

        // Run M x 1-token step-by-step through ALL layers
        self.reset_llm_states()?;
        self.stream.synchronize()?;
        let mut h_step = vec![0.0f32; m * d];
        for (i, &tk) in toks.iter().enumerate() {
            self.keep[self.i_tok_ids].write(0, bytemuck::cast_slice(&[tk]))?;
            let mut e1 = AsrOpArgs {
                b0: self.keep[self.i_tok_embd].ptr(), b1: self.keep[self.i_h].ptr(), b2: self.keep[self.i_tok_ids].ptr(),
                a0: d32, a1: 0, ..Default::default()
            };
            unsafe { self.kernels.launch("nt_embed_bf16_to_f32", &LaunchConfig::new([d32.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut e1)?; }
            self.launch_llm_layers(1, i, false)?;
            self.stream.synchronize()?;
            self.keep[self.i_h].read(0, bytemuck::cast_slice_mut(&mut h_step[i * d..(i + 1) * d]))?;
        }
        let max_err = h_batch.iter().zip(&h_step).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = h_batch.iter().zip(&h_step).map(|(&a, &b)| a as f64 * b as f64).sum();
        let nb: f64 = h_batch.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let ns: f64 = h_step.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (nb * ns).max(1e-12);
        eprintln!("NT_PARITY (52L, m={m}): cos={cos:.6} max_err={max_err:.4} norm_b={nb:.2} norm_s={ns:.2}");
        for i in [0usize, 1, m - 1] {
            let hb = &h_batch[i * d..(i + 1) * d];
            let hs = &h_step[i * d..(i + 1) * d];
            let me = hb.iter().zip(hs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dd: f64 = hb.iter().zip(hs).map(|(&a, &b)| a as f64 * b as f64).sum();
            let c = dd / (hb.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() * hs.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt()).max(1e-12);
            eprintln!("  tok[{i}]: cos={c:.6} max_err={me:.4} b[0..4]={:?} s[0..4]={:?}", &hb[..4], &hs[..4]);
        }
        self.reset_llm_states()?;
        Ok(())
    }
}
