//! CUDA vision projection. Uses the text runner's context, kernels and stream.
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::weights::{upload_bytes, upload_f32s};
use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use model::vision_input::{EncodedImage, PatchProcessor, VisionArch, VisionConfig};
use quant::{dequant_row, Canonical};
use std::{path::Path, time::Instant};

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct VisionArgs {
    x: u64,
    w: u64,
    bias: u64,
    y: u64,
    residual: u64,
    scale: u64,
    m: i32,
    k: i32,
    n: i32,
    param: f32,
}
// SAFETY: six pointers followed by four scalar words as in qwen4_vision.cu.
unsafe impl crate::params::KernelArgs for VisionArgs {}
const _: () = assert!(std::mem::size_of::<VisionArgs>() == 64);

struct Affine {
    w: DeviceBuffer,
    b: DeviceBuffer,
}
struct Layer {
    ln1: Affine,
    qkv: Affine,
    out: Affine,
    ln2: Affine,
    up: Affine,
    down: Affine,
    ls1: Option<DeviceBuffer>,
    ls2: Option<DeviceBuffer>,
}

pub struct VisionEncoder {
    cfg: VisionConfig,
    pos: Vec<f32>,
    patch: Affine,
    patch_next: Option<DeviceBuffer>,
    cls: Option<Vec<f32>>,
    layers: Vec<Layer>,
    norm: Affine,
    merge: Affine,
    project: Affine,
}

mod weights;

impl VisionEncoder {
    /// A still supplies the same frame to both temporal convolution slices.
    pub fn encode(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        first: &[u8],
        next: Option<&[u8]>,
    ) -> Result<EncodedImage> {
        self.project(kernels, stream, first, next, None)
    }

    fn project(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        first: &[u8],
        next: Option<&[u8]>,
        rgb: Option<(u32, u32)>,
    ) -> Result<EncodedImage> {
        let start = Instant::now();
        let ctx = stream.context();
        ctx.bind()?;
        let cfg = &self.cfg;
        let ink = cfg.arch == VisionArch::Inkling2v;
        ensure!(
            !ink || next.is_none(),
            "Inkling requires separate image spans"
        );
        let e = cfg.n_embd;
        let k = 3 * cfg.patch_size * cfg.patch_size;
        let prep = PatchProcessor {
            cfg,
            pos_embd: &self.pos,
            pos_side: if ink { 32 } else { 48 },
            cls_embd: self.cls.as_deref(),
            k_patch_pad: k,
        };
        let unpack = |data: &[u8]| -> Result<_> {
            let img = if let Some((w, h)) = rgb {
                let frame =
                    image::RgbImage::from_raw(w, h, data.to_vec()).context("invalid RGB frame")?;
                image::DynamicImage::ImageRgb8(frame)
            } else {
                let mut reader =
                    image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format()?;
                let mut limits = image::Limits::default();
                limits.max_image_width = Some(16384);
                limits.max_image_height = Some(16384);
                limits.max_alloc = Some(256 << 20);
                reader.limits(limits);
                reader.decode()?
            };
            ensure!(img.width() > 0 && img.height() > 0, "empty visual grid");
            let (w, h, rgb) = prep.preprocess(&img, img.width() as usize, img.height() as usize);
            let (x, y) = (w / cfg.patch_size, h / cfg.patch_size);
            ensure!(
                x * y + usize::from(ink) <= 2304 && x * y > 0,
                "image exceeds projector patch capacity"
            );
            Ok((x, y, prep.pack_patches_and_pos(&rgb, w, x, y)))
        };
        let (x, y, (patch, pos, yx)) = unpack(first)?;
        let m = x * y + usize::from(ink);
        let rows = x * y / 4;
        let (nx, ny) = (x / 2, y / 2);
        let padded = m.next_multiple_of(16);
        let alloc = |size| DeviceBuffer::alloc(ctx, size);
        let input = alloc(padded * k * 2)?;
        input.zero()?;
        input.write(0, bytemuck::cast_slice(&patch))?;
        let other = if let Some(frame) = next {
            let (xx, yy, (patch, _, _)) = unpack(frame)?;
            ensure!((x, y) == (xx, yy), "video frame dimensions changed");
            let second = alloc(padded * k * 2)?;
            second.zero()?;
            second.write(0, bytemuck::cast_slice(&patch))?;
            Some(second)
        } else {
            None
        };
        let coords = upload_bytes(ctx, bytemuck::cast_slice(&yx))?;
        let h = upload_f32s(ctx, &pos)?;
        // FP16 input scratch also holds four adjacent normalized rows per merged token.
        let a = alloc(2 * (padded * cfg.n_ff).max(rows.next_multiple_of(16) * 4 * e))?;
        a.zero()?;
        let big = alloc(4 * m * cfg.n_ff)?;
        let result = alloc(4 * rows * cfg.proj_dim)?;
        let run = |name: &str, gx: usize, gy: usize, threads: u32, mut args: VisionArgs| {
            let lc = LaunchConfig::new([gx as u32, gy as u32, 1], [threads, 1, 1], stream);
            unsafe { kernels.launch(name, &lc, &mut args) }
        };
        let mm = |m: usize,
                  k: usize,
                  n: usize,
                  x: u64,
                  w: u64,
                  bias: u64,
                  y: u64,
                  residual: u64,
                  scale: u64| {
            run(
                "q4_vision_linear",
                n / 16,
                m.div_ceil(16),
                32,
                VisionArgs {
                    x,
                    w,
                    bias,
                    y,
                    residual,
                    scale,
                    m: m as i32,
                    k: k as i32,
                    n: n as i32,
                    param: 0.,
                },
            )
        };
        let norm = |l: &Affine, in_place: bool| {
            run(
                "q4_vision_norm",
                m,
                1,
                256,
                VisionArgs {
                    x: h.ptr(),
                    w: l.w.ptr(),
                    bias: l.b.ptr(),
                    y: if in_place { h.ptr() } else { a.ptr() },
                    k: e as i32,
                    param: cfg.eps,
                    ..Default::default()
                },
            )
        };
        let gelu = |m: usize, k: usize| {
            run(
                "q4_vision_gelu",
                (m * k).div_ceil(256),
                1,
                256,
                VisionArgs {
                    x: big.ptr(),
                    y: a.ptr(),
                    m: m as i32,
                    k: k as i32,
                    n: i32::from(ink),
                    ..Default::default()
                },
            )
        };
        mm(
            m,
            k,
            e,
            input.ptr(),
            self.patch.w.ptr(),
            self.patch.b.ptr(),
            h.ptr(),
            h.ptr(),
            0,
        )?;
        if let Some(next) = &self.patch_next {
            mm(
                m,
                k,
                e,
                other.as_ref().unwrap_or(&input).ptr(),
                next.ptr(),
                0,
                h.ptr(),
                h.ptr(),
                0,
            )?;
        } else {
            norm(&self.norm, true)?;
        }
        for l in &self.layers {
            norm(&l.ln1, false)?;
            mm(
                m,
                e,
                3 * e,
                a.ptr(),
                l.qkv.w.ptr(),
                l.qkv.b.ptr(),
                big.ptr(),
                0,
                0,
            )?;
            let args = VisionArgs {
                x: big.ptr(),
                y: a.ptr(),
                m: m as i32,
                k: cfg.d_head as i32,
                n: e as i32,
                ..Default::default()
            };
            run(
                "q4_vision_rope",
                m,
                cfg.n_head,
                64,
                VisionArgs {
                    w: coords.ptr(),
                    y: big.ptr(),
                    param: cfg.rope_base,
                    m: i32::from(ink), // adjacent pair mode for vision RoPE
                    ..args
                },
            )?;
            run("q4_vision_attention", m, cfg.n_head, 256, args)?;
            mm(
                m,
                e,
                e,
                a.ptr(),
                l.out.w.ptr(),
                l.out.b.ptr(),
                h.ptr(),
                h.ptr(),
                l.ls1.as_ref().map_or(0, |v| v.ptr()),
            )?;
            norm(&l.ln2, false)?;
            mm(
                m,
                e,
                cfg.n_ff,
                a.ptr(),
                l.up.w.ptr(),
                l.up.b.ptr(),
                big.ptr(),
                0,
                0,
            )?;
            gelu(m, cfg.n_ff)?;
            mm(
                m,
                cfg.n_ff,
                e,
                a.ptr(),
                l.down.w.ptr(),
                l.down.b.ptr(),
                h.ptr(),
                h.ptr(),
                l.ls2.as_ref().map_or(0, |v| v.ptr()),
            )?;
        }
        if ink {
            run(
                "vision_merge",
                rows,
                1,
                256,
                VisionArgs {
                    x: h.ptr(),
                    y: a.ptr(),
                    k: e as i32,
                    n: x as i32,
                    ..Default::default()
                },
            )?;
        } else {
            norm(&self.norm, false)?;
        }
        mm(
            rows,
            4 * e,
            4 * e,
            a.ptr(),
            self.merge.w.ptr(),
            self.merge.b.ptr(),
            big.ptr(),
            0,
            0,
        )?;
        gelu(rows, 4 * e)?;
        mm(
            rows,
            4 * e,
            cfg.proj_dim,
            a.ptr(),
            self.project.w.ptr(),
            self.project.b.ptr(),
            result.ptr(),
            0,
            0,
        )?;
        stream.synchronize()?;
        let mut embds = vec![0f32; rows * cfg.proj_dim];
        result.read(0, bytemuck::cast_slice_mut(&mut embds))?;
        ensure!(
            embds.iter().all(|v| v.is_finite()),
            "non-finite projected vision embedding"
        );
        Ok(EncodedImage {
            embds,
            nx,
            ny,
            n_tokens: rows,
            is_mrope: !ink,
            encode_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
}

pub(crate) struct VisualPrompt {
    pub positions: DeviceBuffer,
    features: DeviceBuffer,
    width: usize,
    len: usize,
}

fn layout(
    chunks: &[Vec<u32>],
    images: &[EncodedImage],
    image_id: u32,
    cap: usize,
    width: usize,
) -> Result<(Vec<u32>, Vec<[u32; 4]>, Vec<f32>)> {
    ensure!(
        !images.is_empty() && chunks.len() == images.len() + 1,
        "expected one more text chunk than images"
    );
    let mut ids = Vec::new();
    let mut coords = Vec::with_capacity(cap);
    let mut features = Vec::new();
    let mut base = 0u32;
    for (i, text) in chunks.iter().enumerate() {
        ensure!(
            text.len() <= cap - ids.len(),
            "visual prompt exceeds context"
        );
        for &id in text {
            ids.push(id);
            coords.push([base, base, base, 0]);
            base += 1;
        }
        if let Some(img) = images.get(i) {
            ensure!(
                img.n_tokens > 0 && img.n_tokens <= cap - ids.len(),
                "visual prompt exceeds context"
            );
            ensure!(
                img.nx.checked_mul(img.ny) == Some(img.n_tokens)
                    && img.embds.len() == img.n_tokens * width,
                "visual feature shape mismatch"
            );
            let offset = features.len() / width;
            features.extend_from_slice(&img.embds);
            for j in 0..img.n_tokens {
                ids.push(image_id);
                coords.push([
                    base,
                    base + (j / img.nx) as u32,
                    base + (j % img.nx) as u32,
                    (offset + j + 1) as u32,
                ]);
            }
            base += img.nx.max(img.ny) as u32;
        }
    }
    // The coordinate advance after a grid can be smaller than its KV footprint.
    for _ in ids.len()..cap {
        coords.push([base, base, base, 0]);
        base += 1;
    }
    Ok((ids, coords, features))
}

impl VisualPrompt {
    pub fn upload(
        ctx: &Context,
        chunks: &[Vec<u32>],
        images: &[EncodedImage],
        image_id: u32,
        cap: usize,
        width: usize,
    ) -> Result<(Vec<u32>, Self)> {
        let (ids, coords, features) = layout(chunks, images, image_id, cap, width)?;
        let len = ids.len();
        Ok((
            ids,
            Self {
                width,
                positions: upload_bytes(ctx, bytemuck::cast_slice(&coords))?,
                features: upload_f32s(ctx, &features)?,
                len,
            },
        ))
    }

    pub fn inject(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        start: usize,
        m: usize,
        hc: usize,
        dst: u64,
        bf16: bool,
    ) -> Result<()> {
        if start >= self.len {
            return Ok(());
        }
        ensure!(start + m <= self.len, "visual chunk exceeds prepared rows");
        let mut args = VisionArgs {
            x: self.features.ptr(),
            w: self.positions.ptr() + (start * 16) as u64,
            y: dst,
            m: m as i32,
            k: self.width as i32,
            n: hc as i32,
            param: if bf16 { 1. } else { 0. },
            ..Default::default()
        };
        let cfg = LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], stream);
        unsafe { kernels.launch("q4_vision_inject", &cfg, &mut args) }
    }
}

#[test]
fn visual_coordinates_follow_grid_and_continue_through_decode() {
    let img = EncodedImage {
        embds: vec![0.; 6 * 2048],
        nx: 3,
        ny: 2,
        n_tokens: 6,
        is_mrope: true,
        encode_ms: 0.,
    };
    let chunks = [vec![4], vec![5], vec![6]];
    let imgs = [img.clone(), img];
    let (ids, c, _) = layout(&chunks, &imgs, 9, 16, 2048).unwrap();
    assert_eq!(ids, [4, 9, 9, 9, 9, 9, 9, 5, 9, 9, 9, 9, 9, 9, 6]);
    assert_eq!(c[6], [1, 2, 3, 6]);
    assert_eq!(c[7], [4, 4, 4, 0]);
    assert_eq!(c[8], [5, 5, 5, 7]);
    assert_eq!(c[15], [9, 9, 9, 0]);
    assert!(layout(&chunks, &imgs, 9, 14, 2048).is_err());
    assert!(layout(&chunks, &imgs, 9, 16, 2560).is_err());
    let mut wide = imgs;
    for img in &mut wide {
        img.embds.resize(img.n_tokens * 5120, 1.0);
    }
    let (_, coords, rows) = layout(&chunks, &wide, 9, 16, 5120).unwrap();
    assert_eq!(rows.len(), 12 * 5120);
    assert_eq!(coords[8][3], 7);
}

/// Shared admission and lifetime rules for the GGUF and native HF runners.
pub struct VisionState {
    pub(crate) encoder: Option<VisionEncoder>,
    pub(crate) prompt: Option<VisualPrompt>,
}

impl Default for VisionState {
    fn default() -> Self {
        Self {
            encoder: None,
            prompt: None,
        }
    }
}

pub trait VisionRunner {
    fn resources(&self) -> (&VisionState, &Kernels, &Stream);
    fn vision_mut(&mut self) -> &mut VisionState;
    fn dimensions(&self) -> (usize, u32, usize);
    fn clear_sequence(&mut self) -> Result<()>;
    fn score(&mut self, ids: &[u32]) -> Result<Vec<f32>>;
    fn stream_visual(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&crate::CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<()>;

    fn open_projector(&mut self, path: &Path) -> Result<()> {
        if path.is_dir() {
            self.open_native_vision(path)?;
            ensure!(
                self.has_projector(),
                "no native visual tensors in {}",
                path.display()
            );
            return Ok(());
        }
        let (width, _, _) = self.dimensions();
        let encoder = VisionEncoder::open(self.resources().2.context(), path, width)?;
        self.vision_mut().encoder = Some(encoder);
        Ok(())
    }
    fn open_native_vision(&mut self, dir: &Path) -> Result<()> {
        let (width, _, _) = self.dimensions();
        let encoder = VisionEncoder::native(self.resources().2.context(), dir, width)?;
        self.vision_mut().encoder = encoder;
        Ok(())
    }
    fn has_projector(&self) -> bool {
        self.resources().0.encoder.is_some()
    }
    fn encode_media(&self, first: &[u8], next: Option<&[u8]>) -> Result<EncodedImage> {
        let (state, kernels, stream) = self.resources();
        state
            .encoder
            .as_ref()
            .context("no CUDA projector loaded")?
            .encode(kernels, stream, first, next)
    }
    fn encode_frames(
        &self,
        first: &[u8],
        second: Option<&[u8]>,
        w: u32,
        h: u32,
    ) -> Result<EncodedImage> {
        let (state, kernels, stream) = self.resources();
        state
            .encoder
            .as_ref()
            .context("no CUDA projector loaded")?
            .project(kernels, stream, first, second, Some((w, h)))
    }
    fn begin_visual(&mut self, chunks: &[Vec<u32>], images: &[EncodedImage]) -> Result<Vec<u32>> {
        ensure!(self.has_projector(), "no CUDA projector loaded");
        let (width, image_id, cap) = self.dimensions();
        let (ids, prompt) = VisualPrompt::upload(
            self.resources().2.context(),
            chunks,
            images,
            image_id,
            cap,
            width,
        )?;
        self.clear_sequence()?;
        self.vision_mut().prompt = Some(prompt);
        Ok(ids)
    }
    fn end_visual(&mut self) -> Result<()> {
        let result = self.clear_sequence();
        self.vision_mut().prompt = None;
        result
    }
}

pub fn with_visual<T>(
    runner: &mut dyn VisionRunner,
    chunks: &[Vec<u32>],
    images: &[EncodedImage],
    f: impl FnOnce(&mut dyn VisionRunner, &[u32]) -> Result<T>,
) -> Result<T> {
    let ids = runner.begin_visual(chunks, images)?;
    let result = f(runner, &ids);
    runner.end_visual()?;
    result
}
