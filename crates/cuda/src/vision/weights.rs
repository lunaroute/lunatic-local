//! Import both on-disk tensor layouts into one CUDA projector.
use super::*;
use crate::safetensors::{Dtype, Safetensors};

enum Source {
    Gguf(Gguf),
    Native(Safetensors),
}

fn native_config(dir: &Path) -> Result<Option<VisionConfig>> {
    let root: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let v = &root["vision_config"];
    if v.is_null() || root["language_model_only"] == true {
        return Ok(None);
    }
    let ink = match v["model_type"].as_str() {
        Some("inkling2_vision") => true,
        Some("qwen3_5" | "qwen3_5_moe" | "qwen4_moe_vision") => false,
        _ => anyhow::bail!("unsupported native vision configuration"),
    };
    let field = |q: &str, i: &str| -> Result<usize> {
        let name = if ink { i } else { q };
        Ok(v[name]
            .as_u64()
            .with_context(|| format!("missing vision_config.{name}"))? as usize)
    };
    let e = field("hidden_size", "hidden_size")?;
    let heads = field("num_heads", "num_attention_heads")?;
    ensure!(heads > 0 && e % heads == 0, "invalid vision head count");
    let f = if ink {
        4096
    } else {
        field("intermediate_size", "")?
    };
    if ink {
        ensure!(
            v["posemb_grid_size"] == 32 && v["projection_hidden_dim"] == 4096,
            "unsupported Inkling vision geometry"
        );
    } else {
        ensure!(
            v["temporal_patch_size"] == 2 && v["num_position_embeddings"] == 2304,
            "unsupported Qwen vision geometry"
        );
    }
    // Match the processor defaults and patch budget of the GGUF reader.
    Ok(Some(VisionConfig {
        arch: if ink {
            VisionArch::Inkling2v
        } else {
            VisionArch::Qwen3Vl
        },
        n_layer: field("depth", "num_hidden_layers")?,
        n_embd: e,
        n_head: heads,
        d_head: e / heads,
        n_ff: f,
        n_ff_pad: f.next_multiple_of(32),
        proj_dim: field("out_hidden_size", "text_hidden_size")?,
        patch_size: field("patch_size", "native_patch_size")?,
        image_size: if ink { 640 } else { 768 },
        n_merge: field("spatial_merge_size", "adapter_merge_size")?,
        eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        rope_base: 10_000.,
        use_erf: ink,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        max_pixels: if ink { 920 * 920 } else { 768 * 768 },
        min_pixels: if ink { 40 * 40 } else { 64 * 64 },
    }))
}

impl Source {
    fn tensor(&self, gg: &str, hf: &str, dims: &[usize]) -> Result<(Canonical, &[u8])> {
        let (fmt, bytes) = match self {
            Self::Gguf(g) => {
                let t = g
                    .tensors
                    .iter()
                    .find(|t| t.name == gg)
                    .with_context(|| format!("mmproj missing {gg}"))?;
                let fmt = Canonical::from_ggml(t.ty.context("unknown mmproj type")?)
                    .context("unknown mmproj format")?;
                ensure!(
                    matches!(fmt, Canonical::F16 | Canonical::F32 | Canonical::Bf16),
                    "unsupported projector tensor {gg}"
                );
                (fmt, g.tensor_bytes(gg)?)
            }
            Self::Native(st) => {
                let name = format!("model.visual.{hf}");
                let (ty, data) = st.get_any_dtype(&name, dims)?;
                let fmt = match ty {
                    Dtype::Bf16 => Canonical::Bf16,
                    Dtype::F16 => Canonical::F16,
                    Dtype::F32 => Canonical::F32,
                    _ => anyhow::bail!("unsupported visual tensor type for {name}"),
                };
                (fmt, data)
            }
        };
        let n = dims.iter().product::<usize>();
        ensure!(
            bytes.len() == n * if fmt == Canonical::F32 { 4 } else { 2 },
            "wrong projector shape for {gg}"
        );
        Ok((fmt, bytes))
    }

    fn floats(&self, gg: &str, hf: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let (fmt, bytes) = self.tensor(gg, hf, dims)?;
        let mut values = vec![0.; dims.iter().product()];
        dequant_row(fmt, bytes, &mut values);
        Ok(values)
    }

    fn matrix(&self, ctx: &Context, gg: &str, hf: &str, dims: &[usize]) -> Result<DeviceBuffer> {
        let (fmt, bytes) = self.tensor(gg, hf, dims)?;
        if fmt == Canonical::F16 {
            return upload_bytes(ctx, bytes);
        }
        upload_half(ctx, &self.floats(gg, hf, dims)?)
    }
}

fn upload_half(ctx: &Context, values: &[f32]) -> Result<DeviceBuffer> {
    let bits: Vec<u16> = values
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    upload_bytes(ctx, bytemuck::cast_slice(&bits))
}

// HF conv3d layout [out, RGB, time, y, x]. Both slices keep RGB planar.
fn temporal_slices(src: &[f32], area: usize) -> [Vec<f32>; 2] {
    let mut parts = [
        Vec::with_capacity(src.len() / 2),
        Vec::with_capacity(src.len() / 2),
    ];
    for channel in src.chunks_exact(2 * area) {
        parts[0].extend_from_slice(&channel[..area]);
        parts[1].extend_from_slice(&channel[area..]);
    }
    parts
}

#[test]
fn slice_each_channel_before_joining_patch_planes() {
    let data: Vec<_> = (0..12).map(|i| i as f32).collect();
    assert_eq!(
        temporal_slices(&data, 2),
        [vec![0., 1., 4., 5., 8., 9.], vec![2., 3., 6., 7., 10., 11.]]
    );
}

// Inkling's native linear layer flattens each patch as [y, x, RGB].
// The shared processor and GGUF convolution both use [RGB, y, x].
fn planar_patch_weights(src: &[f32], area: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len());
    for row in src.chunks_exact(3 * area) {
        for c in 0..3 {
            out.extend(row[c..].iter().step_by(3).copied());
        }
    }
    out
}

#[test]
fn inkling_patch_preserves_channel_and_output_order() {
    let data: Vec<_> = (0..12).map(|i| i as f32).collect();
    assert_eq!(
        planar_patch_weights(&data, 2),
        [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]
    );
}

impl VisionEncoder {
    pub fn open(ctx: &Context, path: &Path, hidden: usize) -> Result<Self> {
        let g = Gguf::open(path)?;
        let cfg = VisionConfig::from_gguf(&g)?;
        Self::load(ctx, Source::Gguf(g), cfg, hidden)
    }

    pub fn native(ctx: &Context, dir: &Path, hidden: usize) -> Result<Option<Self>> {
        let Some(cfg) = native_config(dir)? else {
            return Ok(None);
        };
        let st = Safetensors::open_dir(dir)?;
        if !st.has("model.visual.pos_embed.weight")
            && !st.has("model.visual.backbone.embeddings.position_embedding")
        {
            return Ok(None);
        }
        Self::load(ctx, Source::Native(st), cfg, hidden).map(Some)
    }

    fn load(ctx: &Context, src: Source, cfg: VisionConfig, hidden: usize) -> Result<Self> {
        let (e, f) = (cfg.n_embd, cfg.n_ff);
        let ink = cfg.arch == VisionArch::Inkling2v;
        // Hidden width and head width together determine the number of heads.
        let shape = (e, cfg.d_head, cfg.n_layer, f, cfg.patch_size);
        ensure!(
            cfg.n_merge == 2
                && cfg.proj_dim == hidden
                && hidden > 0
                && hidden.is_multiple_of(16)
                && if ink {
                    shape == (1024, 64, 23, 4096, 20) && hidden == 2304
                } else {
                    matches!(
                        shape,
                        (768, 64, 12, 3072, 16)
                            | (1024, 64, 24, 4096, 16)
                            | (1152, 72, 27, 4304, 16)
                    )
                },
            "incompatible CUDA vision projector: {cfg:?}"
        );
        let affine = |gg: &str, hf: &str, k: usize, n: usize, bias: bool| -> Result<Affine> {
            let (gw, hw) = (format!("{gg}.weight"), format!("{hf}.weight"));
            let w = if k == 1 {
                upload_f32s(ctx, &src.floats(&gw, &hw, &[n])?)?
            } else {
                src.matrix(ctx, &gw, &hw, &[n, k])?
            };
            let b = if bias {
                src.floats(&format!("{gg}.bias"), &format!("{hf}.bias"), &[n])?
            } else {
                vec![0.; n]
            };
            Ok(Affine {
                w,
                b: upload_f32s(ctx, &b)?,
            })
        };
        let side = if ink { 32 } else { 48 };
        let pos = src.floats(
            "v.position_embd.weight",
            if ink {
                "backbone.embeddings.position_embedding"
            } else {
                "pos_embed.weight"
            },
            &[side * side, e],
        )?;
        let pixels = 3 * cfg.patch_size * cfg.patch_size;
        let (patch, patch_next, cls) = if ink {
            let mut cls =
                src.floats("v.class_embd", "backbone.embeddings.class_embedding", &[e])?;
            let offset = src.floats(
                "v.class_position_embd.weight",
                "backbone.embeddings.cls_position_embedding",
                &[e],
            )?;
            for (c, p) in cls.iter_mut().zip(offset) {
                *c += p;
            }
            let w = match &src {
                Source::Gguf(_) => src.matrix(ctx, "v.patch_embd.weight", "", &[e, pixels])?,
                Source::Native(_) => {
                    let data = src.floats(
                        "",
                        "backbone.embeddings.patch_embedding.weight",
                        &[e, pixels],
                    )?;
                    upload_half(ctx, &planar_patch_weights(&data, pixels / 3))?
                }
            };
            (
                Affine {
                    w,
                    b: upload_f32s(ctx, &vec![0.; e])?,
                },
                None,
                Some(cls),
            )
        } else {
            let (w, next) = match &src {
                Source::Gguf(_) => (
                    src.matrix(ctx, "v.patch_embd.weight", "", &[e, pixels])?,
                    src.matrix(ctx, "v.patch_embd.weight.1", "", &[e, pixels])?,
                ),
                Source::Native(_) => {
                    let data = src.floats(
                        "",
                        "patch_embed.proj.weight",
                        &[e, 3, 2, cfg.patch_size, cfg.patch_size],
                    )?;
                    let [a, b] = temporal_slices(&data, cfg.patch_size * cfg.patch_size);
                    (upload_half(ctx, &a)?, upload_half(ctx, &b)?)
                }
            };
            let b = upload_f32s(
                ctx,
                &src.floats("v.patch_embd.bias", "patch_embed.proj.bias", &[e])?,
            )?;
            (Affine { w, b }, Some(next), None)
        };
        let mut layers = Vec::new();
        for i in 0..cfg.n_layer {
            let gg = format!("v.blk.{i}");
            let hf = if ink {
                format!("backbone.layers.{i}")
            } else {
                format!("blocks.{i}")
            };
            let load = |name: &str, q: &str, ik: &str, k, n| {
                affine(
                    &format!("{gg}.{name}"),
                    &format!("{hf}.{}", if ink { ik } else { q }),
                    k,
                    n,
                    true,
                )
            };
            let qkv = if ink {
                let mut w = Vec::with_capacity(3 * e * e);
                let mut b = Vec::with_capacity(3 * e);
                for c in ["q", "k", "v"] {
                    let gg = format!("{gg}.attn_{c}");
                    let hf = format!("{hf}.self_attn.{c}_proj");
                    w.extend(src.floats(
                        &format!("{gg}.weight"),
                        &format!("{hf}.weight"),
                        &[e, e],
                    )?);
                    b.extend(src.floats(&format!("{gg}.bias"), &format!("{hf}.bias"), &[e])?);
                }
                Affine {
                    w: upload_half(ctx, &w)?,
                    b: upload_f32s(ctx, &b)?,
                }
            } else {
                load("attn_qkv", "attn.qkv", "", e, 3 * e)?
            };
            let scale = |idx: usize| -> Result<Option<DeviceBuffer>> {
                if !ink {
                    return Ok(None);
                }
                let v = src.floats(
                    &format!("{gg}.ls{idx}.weight"),
                    &format!("{hf}.ls_{idx}.gamma"),
                    &[e],
                )?;
                Ok(Some(upload_f32s(ctx, &v)?))
            };
            layers.push(Layer {
                ln1: load("ln1", "norm1", "ln_1", 1, e)?,
                qkv,
                out: load("attn_out", "attn.proj", "self_attn.out_proj", e, e)?,
                ln2: load("ln2", "norm2", "ln_2", 1, e)?,
                up: load("ffn_up", "mlp.linear_fc1", "mlp.c_fc", e, f)?,
                down: load("ffn_down", "mlp.linear_fc2", "mlp.c_proj", f, e)?,
                ls1: scale(1)?,
                ls2: scale(2)?,
            });
        }
        let (norm, merge, project) = if ink {
            (
                affine("v.pre_ln", "backbone.ln_pre", 1, e, true)?,
                affine("mm.1", "proj_in", 4 * e, 4 * e, false)?,
                affine("mm.2", "proj_out", 4 * e, hidden, false)?,
            )
        } else {
            (
                affine("v.post_ln", "merger.norm", 1, e, true)?,
                affine("mm.0", "merger.linear_fc1", 4 * e, 4 * e, true)?,
                affine("mm.2", "merger.linear_fc2", 4 * e, hidden, true)?,
            )
        };
        Ok(Self {
            cfg,
            pos,
            cls,
            patch,
            patch_next,
            layers,
            norm,
            merge,
            project,
        })
    }
}
