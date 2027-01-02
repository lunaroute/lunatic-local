//! Configuration, NeMo Mel frontend, prompt builder, and verified Mamba-2 reference for
//! **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** (`nemotron_h_moe` 52L Hybrid
//! Mamba-2 + MoE + NoPE-Attention LLM + Parallel Expert Encoder `pee`: 32L ASR Transformer
//! + 31L Diarizer Transformer + Speaker Fusion + Projection).

use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronHBlock {
    Mamba,
    Moe,
    Attention,
    Mlp,
}

#[derive(Debug, Clone)]
pub struct Nemotron35TranscribeConfig {
    // 32-layer Transformer ASR audio encoder
    pub audio_layers: usize,
    pub audio_dim: usize,
    pub audio_heads: usize,
    pub audio_inter: usize,
    pub num_mel_bins: usize,
    pub audio_subsampling_factor: usize,

    // 52-layer `nemotron_h` hybrid Mamba-2 + MoE + Attention LLM backbone
    pub hidden_size: usize,
    pub num_layers: usize,
    pub block_types: Vec<NemotronHBlock>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_intermediate_size: usize,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub mamba_n_groups: usize,
    pub conv_kernel: usize,
    pub vocab_size: usize,
    pub audio_token_id: u32,
}

impl Nemotron35TranscribeConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(txt: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(txt).context("parse config.json")?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        if mt != "nemo_speechlm" && mt != "nemotron3_5_transcribe" {
            bail!("expected model_type=\"nemo_speechlm\", got \"{mt}\"");
        }
        let tc = root
            .get("text_config")
            .or_else(|| root.get("llm_config"))
            .context("missing text_config / llm_config")?;
        let ac = root
            .get("audio_config")
            .and_then(|a| a.get("asr_config"))
            .context("missing audio_config.asr_config")?;

        let u = |v: &serde_json::Value, k: &str, def: usize| {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
        };

        let mut block_types = Vec::new();
        if let Some(arr) = tc.get("layers_block_type").and_then(|v| v.as_array()) {
            for item in arr {
                let s = item.as_str().unwrap_or("");
                block_types.push(match s {
                    "mamba" | "linear_attention" => NemotronHBlock::Mamba,
                    "moe" => NemotronHBlock::Moe,
                    "attention" | "full_attention" => NemotronHBlock::Attention,
                    _ => NemotronHBlock::Mlp,
                });
            }
        }

        Ok(Self {
            audio_layers: u(ac, "num_hidden_layers", 32),
            audio_dim: u(ac, "hidden_size", 1280),
            audio_heads: u(ac, "num_attention_heads", 10),
            audio_inter: u(ac, "intermediate_size", 5120),
            num_mel_bins: u(ac, "num_mel_bins", 128),
            audio_subsampling_factor: u(ac, "subsampling_factor", 8),

            hidden_size: u(tc, "hidden_size", 2688),
            num_layers: if block_types.is_empty() { u(tc, "num_hidden_layers", 52) } else { block_types.len() },
            block_types,
            num_attention_heads: u(tc, "num_attention_heads", 32),
            num_key_value_heads: u(tc, "num_key_value_heads", 2),
            n_routed_experts: u(tc, "n_routed_experts", 128),
            num_experts_per_tok: u(tc, "num_experts_per_tok", 6),
            moe_intermediate_size: u(tc, "moe_intermediate_size", 1856),
            moe_shared_intermediate_size: u(tc, "moe_shared_expert_intermediate_size", 3712),
            mamba_num_heads: u(tc, "mamba_num_heads", 64),
            mamba_head_dim: u(tc, "mamba_head_dim", 64),
            ssm_state_size: u(tc, "ssm_state_size", 128),
            mamba_n_groups: u(tc, "n_groups", 8),
            conv_kernel: u(tc, "conv_kernel", 4),
            vocab_size: u(tc, "vocab_size", 131_072),
            audio_token_id: u(&root, "audio_token_id", 131_072) as u32,
        })
    }
}

// ============================================================================
// GGUF Configs for PEE Audio Encoder (`Encoder-F16.gguf`) & `nemotron_h_moe` LLM
// ============================================================================

#[derive(Debug, Clone)]
pub struct PeeBranchConfig {
    pub feat_in: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub ff_hidden: usize,
    pub subsampling_factor: usize,
    pub rotary_dims: usize,
    pub qk_norm: bool,
    pub pre_block_norm: bool,
}

#[derive(Debug, Clone)]
pub struct PeeConfig {
    pub asr: PeeBranchConfig,
    pub diar: PeeBranchConfig,
    pub num_speakers: usize,
    pub tf_d_model: usize,
    pub upsample_factor: usize,
    pub speaker_activity_threshold: f32,
    pub proj_dim: usize,
    pub sample_rate: usize,
    pub n_fft: usize,
    pub n_mels: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub online_inference_length: usize,
    pub chunk_left_context: usize,
    pub chunk_right_context: usize,
}

impl PeeConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.meta.get_str("general.architecture").unwrap_or("");
        ensure!(arch == "pee", "expected PEE encoder GGUF (general.architecture=\"pee\"), got \"{arch}\"");
        let u = |k: &str, def: usize| g.meta.get_u32(k).map(|x| x as usize).unwrap_or(def);
        let b = |k: &str, def: bool| g.meta.get_bool(k).unwrap_or(def);
        let f = |k: &str, def: f32| g.meta.get_f32(k).unwrap_or(def);

        let parse_branch = |p: &str, dm: usize, nh: usize, nl: usize, ff: usize, rd: usize, qkn: bool| {
            let d_model = u(&format!("{p}.d_model"), dm);
            let n_heads = u(&format!("{p}.n_heads"), nh);
            PeeBranchConfig {
                feat_in: u(&format!("{p}.feat_in"), 128),
                d_model,
                n_heads,
                head_dim: d_model / n_heads,
                n_layers: u(&format!("{p}.n_layers"), nl),
                ff_hidden: u(&format!("{p}.ff_hidden"), ff),
                subsampling_factor: u(&format!("{p}.subsampling_factor"), 8),
                rotary_dims: u(&format!("{p}.rotary_dims"), rd),
                qk_norm: b(&format!("{p}.qk_norm"), qkn),
                pre_block_norm: b(&format!("{p}.pre_block_norm"), true),
            }
        };

        let sr = u("pee.preprocessor.sample_rate", 16000);
        let win_s = f("pee.preprocessor.window_size", 0.025);
        let hop_s = f("pee.preprocessor.window_stride", 0.01);

        Ok(Self {
            asr: parse_branch("pee.asr", 1280, 10, 32, 5120, 64, true),
            diar: parse_branch("pee.diar", 512, 8, 31, 2048, 64, false),
            num_speakers: u("pee.diar.num_speakers", 8),
            tf_d_model: u("pee.diar.tf_d_model", 192),
            upsample_factor: u("pee.diar.upsample_factor", 8),
            speaker_activity_threshold: f("pee.fusion.speaker_activity_threshold", 0.5),
            proj_dim: u("pee.fusion.proj_dim", 2688),
            sample_rate: sr,
            n_fft: u("pee.preprocessor.n_fft", 512),
            n_mels: u("pee.preprocessor.features", 128),
            win_length: (sr as f32 * win_s).round() as usize,
            hop_length: (sr as f32 * hop_s).round() as usize,
            online_inference_length: u("pee.online.inference_length", 500),
            chunk_left_context: u("pee.online.chunk_left_context", 50),
            chunk_right_context: u("pee.online.chunk_right_context", 50),
        })
    }
}

#[derive(Debug, Clone)]
pub struct NemotronHMoeConfig {
    pub hidden_size: usize,
    pub num_layers: usize, // trunk layers only (52), excluding trailing NextN/MTP blocks
    pub block_types: Vec<NemotronHBlock>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_intermediate_size: usize,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_heads: usize,
    pub ssm_head_dim: usize,
    pub ssm_n_groups: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub speech_model_filename: Option<String>,
}

impl NemotronHMoeConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.meta.get_str("general.architecture").unwrap_or("");
        ensure!(
            arch == "nemotron_h_moe" || arch == "nemotron_h",
            "expected nemotron_h_moe GGUF, got \"{arch}\""
        );
        let p = arch;
        let u = |k: &str, def: usize| g.meta.get_u32(&format!("{p}.{k}")).map(|x| x as usize).unwrap_or(def);
        let f = |k: &str, def: f32| g.meta.get_f32(&format!("{p}.{k}")).unwrap_or(def);
        let b = |k: &str, def: bool| g.meta.get_bool(&format!("{p}.{k}")).unwrap_or(def);

        let total_blocks = u("block_count", 52);
        let nextn = u("nextn_predict_layers", 0);
        let num_layers = total_blocks.saturating_sub(nextn);

        let kv_heads_arr = g.meta.get_u32_array(&format!("{p}.attention.head_count_kv"));
        let ff_arr = g.meta.get_u32_array(&format!("{p}.feed_forward_length"));

        let mut block_types = Vec::with_capacity(num_layers);
        let mut n_kv_heads = 2usize;
        for l in 0..num_layers {
            let kv_h = kv_heads_arr.as_ref().and_then(|a| a.get(l).copied()).unwrap_or(0);
            let ff_l = ff_arr.as_ref().and_then(|a| a.get(l).copied()).unwrap_or(0);
            if kv_h > 0 {
                n_kv_heads = kv_h as usize;
                block_types.push(NemotronHBlock::Attention);
            } else if ff_l > 0 {
                block_types.push(NemotronHBlock::Moe);
            } else {
                block_types.push(NemotronHBlock::Mamba);
            }
        }

        let ssm_d_inner = u("ssm.inner_size", 4096);
        let ssm_n_heads = u("ssm.time_step_rank", 64);

        Ok(Self {
            hidden_size: u("embedding_length", 2688),
            num_layers,
            block_types,
            num_attention_heads: u("attention.head_count", 32),
            num_key_value_heads: n_kv_heads,
            head_dim: u("attention.key_length", 128),
            n_routed_experts: u("expert_count", 128),
            num_experts_per_tok: u("expert_used_count", 6),
            moe_intermediate_size: u("expert_feed_forward_length", 1856),
            moe_shared_intermediate_size: u("expert_shared_feed_forward_length", 3712),
            expert_weights_norm: b("expert_weights_norm", true),
            expert_weights_scale: f("expert_weights_scale", 2.5),
            ssm_d_conv: u("ssm.conv_kernel", 4),
            ssm_d_inner,
            ssm_d_state: u("ssm.state_size", 128),
            ssm_n_heads,
            ssm_head_dim: ssm_d_inner / ssm_n_heads.max(1),
            ssm_n_groups: u("ssm.group_count", 8),
            rms_norm_eps: f("attention.layer_norm_rms_epsilon", 1e-5),
            vocab_size: u("vocab_size", 131_072),
            eos_token_id: g.meta.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(11),
            speech_model_filename: g.meta.get_str("nemo_speech.speech_model").map(str::to_string),
        })
    }
}

/// Resolve `(llm_gguf, encoder_gguf)` from either a directory or a `.gguf` file path.
pub fn resolve_nemotron35_transcribe_paths(path: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
            return Ok(None);
        }
        let (meta, _, _) = Gguf::open_header_only(path)?;
        let arch = meta.get_str("general.architecture").unwrap_or("");
        if arch != "nemotron_h_moe" && arch != "nemotron_h" {
            return Ok(None);
        }
        let Some(enc_name) = meta.get_str("nemo_speech.speech_model") else {
            return Ok(None);
        };
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let enc = parent.join(enc_name);
        if enc.is_file() {
            return Ok(Some((path.to_path_buf(), enc)));
        }
        bail!("Nemotron 3.5 Transcribe decoder references encoder '{}' not found in {}", enc_name, parent.display());
    }
    if path.is_dir() {
        let mut llm_cands = Vec::new();
        let mut enc_path = None;
        for entry in std::fs::read_dir(path)?.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("gguf") {
                continue;
            }
            let Ok((meta, _, _)) = Gguf::open_header_only(&p) else { continue };
            match meta.get_str("general.architecture").unwrap_or("") {
                "pee" => enc_path = Some(p),
                "nemotron_h_moe" | "nemotron_h" if meta.get_str("nemo_speech.speech_model").is_some() => {
                    llm_cands.push(p);
                }
                _ => {}
            }
        }
        llm_cands.sort();
        // Prefer IQ4_NL ahead of NVFP4 for single-24GB compatibility
        llm_cands.sort_by_key(|p| {
            let s = p.to_string_lossy().to_ascii_lowercase();
            if s.contains("iq4_nl") { 0 } else if s.contains("nvfp4") { 1 } else { 2 }
        });
        if let (Some(llm), Some(enc)) = (llm_cands.into_iter().next(), enc_path) {
            return Ok(Some((llm, enc)));
        }
    }
    Ok(None)
}

// ============================================================================
// Exact NeMo AudioToMelSpectrogramPreprocessor (FP64 radix-2 512-FFT)
// Matches NeMo-Speech.cpp `fe.cpp` + `pee_model.cpp` bit-faithfully!
// ============================================================================

pub struct Nemotron35MelFrontend {
    pub n_fft: usize,
    pub n_bins: usize,
    pub n_mels: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemph: f32,
    pub log_zero_guard: f64,
    window: Vec<f64>,
    mel_basis: Vec<f32>, // [n_mels, n_bins] row-major (same as GGUF preprocessor.fb [ne0=257, ne1=128])
    swaps: Vec<(usize, usize)>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
}

impl Nemotron35MelFrontend {
    pub fn new(cfg: &PeeConfig, mel_basis: Vec<f32>) -> Result<Self> {
        let n_fft = cfg.n_fft;
        ensure!(n_fft.is_power_of_two(), "n_fft={n_fft} must be a power of 2");
        let n_bins = n_fft / 2 + 1;
        ensure!(
            mel_basis.len() == cfg.n_mels * n_bins,
            "mel_basis len {} != {}*{}",
            mel_basis.len(),
            cfg.n_mels,
            n_bins
        );
        // Periodic Hann window (`hann_periodic = true` in NeMo-Speech.cpp MelSpecConfig)
        let win = cfg.win_length;
        let window: Vec<f64> = (0..win)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / (win as f64)).cos())
            .collect();

        // Bit-reversal swaps + FP64 radix-2 twiddles
        let mut swaps = Vec::new();
        let mut j = 0usize;
        for i in 1..n_fft {
            let mut bit = n_fft >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                swaps.push((i, j));
            }
        }
        let mut tw_re = vec![0.0f64; n_fft - 1];
        let mut tw_im = vec![0.0f64; n_fft - 1];
        let mut len = 2usize;
        while len <= n_fft {
            let half = len / 2;
            let off = half - 1;
            for k in 0..half {
                let ang = -2.0 * PI * (k as f64) / (len as f64);
                tw_re[off + k] = ang.cos();
                tw_im[off + k] = ang.sin();
            }
            len <<= 1;
        }

        Ok(Self {
            n_fft,
            n_bins,
            n_mels: cfg.n_mels,
            win_length: win,
            hop_length: cfg.hop_length,
            preemph: 0.97,
            log_zero_guard: 1.0 / 16_777_216.0, // 2^-24
            window,
            mel_basis,
            swaps,
            tw_re,
            tw_im,
        })
    }

    /// Returns `(raw_log_mel, norm_log_mel, n_frames)` each `[n_frames, n_mels]` frame-major!
    /// - `raw_log_mel` feeds the Diarizer branch (`normalize_type = NA`).
    /// - `norm_log_mel` (per-feature unbiased z-score normalized, `+1e-5`) feeds the ASR branch.
    pub fn extract(&self, pcm: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
        if pcm.is_empty() {
            return (Vec::new(), Vec::new(), 0);
        }
        let n = pcm.len();
        let mut pre = pcm.to_vec();
        if self.preemph != 0.0 && n >= 2 {
            for i in (1..n).rev() {
                pre[i] = pre[i] - self.preemph * pre[i - 1];
            }
        }
        let half = self.n_fft / 2;
        let mut padded = vec![0.0f32; n + self.n_fft];
        padded[half..half + n].copy_from_slice(&pre);

        let n_frames = (padded.len() - self.n_fft) / self.hop_length + 1;
        let mut raw = vec![0.0f32; n_frames * self.n_mels];

        let n_threads = std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(4)
            .clamp(1, 16)
            .min(n_frames.max(1));
        let chunk_frames = n_frames.div_ceil(n_threads);
        let n_mels = self.n_mels;
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let win_len = self.win_length;
        let hop = self.hop_length;
        let log_guard = self.log_zero_guard;
        let window = &self.window;
        let mel_basis = &self.mel_basis;
        let swaps = &self.swaps;
        let tw_re = &self.tw_re;
        let tw_im = &self.tw_im;

        std::thread::scope(|s| {
            for (tid, out_chunk) in raw.chunks_mut(chunk_frames * n_mels).enumerate() {
                let f_start = tid * chunk_frames;
                let f_cnt = out_chunk.len() / n_mels;
                let padded_ref = &padded;
                s.spawn(move || {
                    // Four frames at a time: each lane runs the same f64 ops in the same order,
                    // so the result stays bit-identical while LLVM vectorises the lane loops.
                    const LANES: usize = 4;
                    let mut re = vec![[0.0f64; LANES]; n_fft];
                    let mut im = vec![[0.0f64; LANES]; n_fft];
                    for lf0 in (0..f_cnt).step_by(LANES) {
                        let nb = LANES.min(f_cnt - lf0);
                        let mut out_idx = [0usize; LANES];
                        for l in 0..LANES {
                            out_idx[l] = f_start + lf0 + l.min(nb - 1);
                        }
                        re[win_len..].fill([0.0f64; LANES]);
                        im.fill([0.0f64; LANES]);
                        for i in 0..win_len {
                            let w = window[i];
                            for l in 0..LANES {
                                re[i][l] = (padded_ref[out_idx[l] * hop + i] as f64) * w;
                            }
                        }
                        for &(a, b) in swaps {
                            re.swap(a, b);
                            im.swap(a, b);
                        }
                        let mut len = 2usize;
                        while len <= n_fft {
                            let h = len / 2;
                            let off = h - 1;
                            let mut i = 0;
                            while i < n_fft {
                                for k in 0..h {
                                    let wr = tw_re[off + k];
                                    let wi = tw_im[off + k];
                                    for l in 0..LANES {
                                        let ur = re[i + k][l];
                                        let ui = im[i + k][l];
                                        let br = re[i + k + h][l];
                                        let bi = im[i + k + h][l];
                                        let vr = br * wr - bi * wi;
                                        let vi = br * wi + bi * wr;
                                        re[i + k][l] = ur + vr;
                                        im[i + k][l] = ui + vi;
                                        re[i + k + h][l] = ur - vr;
                                        im[i + k + h][l] = ui - vi;
                                    }
                                }
                                i += len;
                            }
                            len <<= 1;
                        }
                        for k in 0..n_bins {
                            for l in 0..LANES {
                                re[k][l] = re[k][l] * re[k][l] + im[k][l] * im[k][l];
                            }
                        }
                        for m in 0..n_mels {
                            let basis = &mel_basis[m * n_bins..(m + 1) * n_bins];
                            let mut acc = [0.0f64; LANES];
                            for k in 0..n_bins {
                                let b = basis[k] as f64;
                                for ll in 0..LANES {
                                    acc[ll] += b * re[k][ll];
                                }
                            }
                            for l in 0..nb {
                                out_chunk[(lf0 + l) * n_mels + m] = (acc[l] + log_guard).ln() as f32;
                            }
                        }
                    }
                });
            }
        });

        // Per-feature unbiased z-score normalization (`pee_model.cpp::per_feature_normalize`)
        let mut norm = vec![0.0f32; raw.len()];
        for m in 0..self.n_mels {
            let mut mean = 0.0f64;
            for f in 0..n_frames {
                mean += raw[f * self.n_mels + m] as f64;
            }
            mean /= n_frames as f64;
            let mut ss = 0.0f64;
            for f in 0..n_frames {
                let d = (raw[f * self.n_mels + m] as f64) - mean;
                ss += d * d;
            }
            let std = if n_frames > 1 { (ss / ((n_frames - 1) as f64)).sqrt() as f32 } else { 0.0 } + 1e-5;
            for f in 0..n_frames {
                norm[f * self.n_mels + m] = (((raw[f * self.n_mels + m] as f64) - mean) as f32) / std;
            }
        }
        (raw, norm, n_frames)
    }
}

// ============================================================================
// Exact SALM Prompt Formatting (matching NeMo-Speech.cpp `salm_policy.cpp`)
// ============================================================================

pub const SALM_CHAT_PREFIX: &str = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n";
pub const SALM_CHAT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
pub const SALM_DEFAULT_TRANSCRIBE_PROMPT: &str =
    "Produce a verbatim transcript of the audio. Preserve named entities, abbreviations, numbers, dates, measurements, acronyms, and technical terms as clearly as possible. Keep the same language as spoken and do not translate.";

pub fn salm_language_name(code: &str) -> Option<&'static str> {
    let primary = code.trim().to_ascii_lowercase().replace('_', "-");
    let primary = primary.split('-').next().unwrap_or("");
    match primary {
        "en" => Some("English"),
        "ar" => Some("Arabic"),
        "zh" => Some("Chinese"),
        "fr" => Some("French"),
        "de" => Some("German"),
        "hi" => Some("Hindi"),
        "it" => Some("Italian"),
        "ja" => Some("Japanese"),
        "es" => Some("Spanish"),
        "ko" => Some("Korean"),
        "pt" => Some("Portuguese"),
        "ru" => Some("Russian"),
        "th" => Some("Thai"),
        "hy" => Some("Armenian"),
        "nn" | "nb" | "no" => Some("Norwegian"),
        "bg" => Some("Bulgarian"),
        "hr" => Some("Croatian"),
        "cs" => Some("Czech"),
        "da" => Some("Danish"),
        "nl" => Some("Dutch"),
        "et" => Some("Estonian"),
        "fi" => Some("Finnish"),
        "el" => Some("Greek"),
        "he" => Some("Hebrew"),
        "hu" => Some("Hungarian"),
        "id" => Some("Indonesian"),
        "lv" => Some("Latvian"),
        "lt" => Some("Lithuanian"),
        "mt" => Some("Maltese"),
        "ta" => Some("Tamil"),
        "bn" => Some("Bengali"),
        "pl" => Some("Polish"),
        "ro" => Some("Romanian"),
        "sk" => Some("Slovak"),
        "sl" => Some("Slovenian"),
        "sv" => Some("Swedish"),
        "tr" => Some("Turkish"),
        "tl" | "fil" => Some("Filipino"),
        "uk" => Some("Ukrainian"),
        "vi" => Some("Vietnamese"),
        _ => None,
    }
}

/// Build `(prefix_text, suffix_text)` flanking the spliced PEE audio embeddings.
pub fn build_salm_prompt_parts(lang: Option<&str>, task: &str, custom_prompt: Option<&str>) -> (String, String) {
    let user_before = if let Some(p) = custom_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(pos) = p.find("<|audio|>") {
            let before = &p[..pos];
            let after = &p[pos + "<|audio|>".len()..];
            return (format!("{SALM_CHAT_PREFIX}{before}"), format!("{after}{SALM_CHAT_SUFFIX}"));
        }
        format!("{p} ")
    } else if task.eq_ignore_ascii_case("translate") {
        let target = lang.and_then(salm_language_name).unwrap_or("English");
        format!("Translate the audio into {target}. ")
    } else {
        let mut s = SALM_DEFAULT_TRANSCRIBE_PROMPT.to_string();
        if let Some(name) = lang.and_then(salm_language_name) {
            s.push_str(" The speech is in ");
            s.push_str(name);
            s.push('.');
        }
        s.push(' ');
        s
    };
    (format!("{SALM_CHAT_PREFIX}{user_before}"), SALM_CHAT_SUFFIX.to_string())
}

/// CPU reference Mamba-2 single-token SSM step (`y = C @ s_new + D * x`, `s_new = exp(dt*A)*s + dt*B*x`).
pub fn mamba2_step_cpu(
    x: &[f32],
    b_vec: &[f32],
    c_vec: &[f32],
    dt: &[f32],
    a: &[f32],
    d_skip: &[f32],
    state: &mut [f32],
    h_heads: usize,
    p_dim: usize,
    n_state: usize,
    n_groups: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; h_heads * p_dim];
    let heads_per_group = h_heads / n_groups;
    for h in 0..h_heads {
        let g = h / heads_per_group;
        let da = (dt[h] * a[h]).exp();
        for p in 0..p_dim {
            let xp = x[h * p_dim + p];
            let st = &mut state[(h * p_dim + p) * n_state..(h * p_dim + p + 1) * n_state];
            let mut y = d_skip[h] * xp;
            for n in 0..n_state {
                let s = da * st[n] + (dt[h] * b_vec[g * n_state + n]) * xp;
                st[n] = s;
                y += s * c_vec[g * n_state + n];
            }
            out[h * p_dim + p] = y;
        }
    }
    out
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use kernels::nemotron_asr::{nem_push, pipe_nem_op, NEM_OP_MAMBA2_STEP};
    use vk::{Gpu, Item};

    #[test]
    fn mamba2_gpu_step_matches_cpu_reference() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
            Err(_) => return Ok(()),
        };
        #[cfg(not(target_os = "macos"))]
        if crate::cohere_asr_gpu::check_asr_device(&gpu).is_err() { return Ok(()); }
        let (h_heads, p_dim, n_state, n_groups) = (64usize, 64usize, 128usize, 8usize);
        let r#gen = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| ((((i + seed) * 2654435761) >> 16) as i16 as f32 / 32768.0) * scale).collect()
        };
        let x = r#gen(h_heads * p_dim, 1, 0.5);
        let b_vec = r#gen(n_groups * n_state, 2, 0.2);
        let c_vec = r#gen(n_groups * n_state, 3, 0.2);
        let dt: Vec<f32> = (0..h_heads).map(|i| 0.02 + 0.001 * i as f32).collect();
        let a: Vec<f32> = (0..h_heads).map(|i| -0.5 - 0.02 * i as f32).collect();
        let d_skip = r#gen(h_heads, 4, 1.0);
        let mut st_cpu = r#gen(h_heads * p_dim * n_state, 5, 0.1);
        let st_init = st_cpu.clone();

        let ref_y = mamba2_step_cpu(&x, &b_vec, &c_vec, &dt, &a, &d_skip, &mut st_cpu, h_heads, p_dim, n_state, n_groups);

        let mut dt_a_d = Vec::with_capacity(h_heads * 3);
        dt_a_d.extend_from_slice(&dt);
        dt_a_d.extend_from_slice(&a);
        dt_a_d.extend_from_slice(&d_skip);

        let b_x = gpu.alloc((x.len() * 4) as u64)?; gpu.write_buf(&b_x, bytemuck::cast_slice(&x))?;
        let b_b = gpu.alloc((b_vec.len() * 4) as u64)?; gpu.write_buf(&b_b, bytemuck::cast_slice(&b_vec))?;
        let b_c = gpu.alloc((c_vec.len() * 4) as u64)?; gpu.write_buf(&b_c, bytemuck::cast_slice(&c_vec))?;
        let b_p = gpu.alloc((dt_a_d.len() * 4) as u64)?; gpu.write_buf(&b_p, bytemuck::cast_slice(&dt_a_d))?;
        let b_s = gpu.alloc((st_init.len() * 4) as u64)?; gpu.write_buf(&b_s, bytemuck::cast_slice(&st_init))?;
        let b_o = gpu.alloc((ref_y.len() * 4) as u64)?;
        let b_d = gpu.alloc(64)?;

        let pipe = pipe_nem_op(&gpu, NEM_OP_MAMBA2_STEP, 64, &b_x, &b_b, &b_c, &b_p, &b_s, &b_o, &b_d)?;
        let pc = nem_push(h_heads as u32, p_dim as u32, n_state as u32, n_groups as u32, 0, 0, 0.0, 0.0);
        let cmd = gpu.record_items(&[Item::Dispatch3(&pipe, &pc, h_heads as u32, 1, 1, false)])?;
        let _ = gpu.submit_recorded(&cmd)?;

        let mut got_y = vec![0.0f32; ref_y.len()];
        gpu.read_buf(&b_o, bytemuck::cast_slice_mut(&mut got_y))?;
        let max_err = got_y.iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "Mamba-2 GPU step max_err={max_err}");
        Ok(())
    }
}
