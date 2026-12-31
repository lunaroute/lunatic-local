//! Opens the `.qsc` image of a resident model or drafter for a given GPU.

use anyhow::Result;
use gguf::Gguf;
use sidecar::{Room, Sidecar};
use vk::Gpu;

/// Reuse a fresh `.qsc`, or build the image in memory or on disk (see [`sidecar::SidecarMode`]).
/// `reserved` is the working set the caller needs besides this image: for a drafter, all of its
/// trunk's ([`Sidecar::working_set`]).
pub fn open(g: &Gguf, gpu: &Gpu, align: u64, reserved: u64) -> Result<Sidecar> {
    open_trunk(g, gpu, align, reserved, 0)
}

/// As [`open`], for a model whose drafter of `drafter` bytes will be opened after it.
pub fn open_trunk(g: &Gguf, gpu: &Gpu, align: u64, reserved: u64, drafter: u64) -> Result<Sidecar> {
    let room = Room { working_set: gpu.device_local_heap_bytes(), total_ram: gpu.total_heap_bytes(), reserved, drafter };
    sidecar::open_or_build(g, align, room)
}

/// Bytes of KV cache the Metal engine for `g` allocates, from the model's own shape and the engine's
/// default KV format. This device-independent estimate assumes Q8 for long Qwen4 contexts.
/// For Qwen4 placement use [`crate::qwen4_gpu::kv_reservation_bytes`] instead.
/// `None` when the architecture is not one of these.
pub fn kv_bytes(g: &Gguf, ctx: u32, slots: u64) -> Option<u64> {
    let arch = g.meta.get_str("general.architecture")?;
    let n = u64::from(ctx);
    let attn_layers = g.tensors.iter().filter(|t| t.name.ends_with(".attn_q.weight")).count() as u64;
    // KV rows over all layers, KV heads per row, elements per head.
    let (rows, heads, head_dim) = match arch {
        "qwen35" | "hunyuan-dense" => {
            let c = crate::Config::from_gguf(g).ok()?;
            (attn_layers * n, c.head_count_kv as u64, c.head_dim as u64)
        }
        "qwen35moe" => {
            let c = crate::qwen35::Qwen35Config::from_gguf(g).ok()?;
            (attn_layers * n, c.head_count_kv as u64, c.head_dim as u64)
        }
        "qwen4exp" => {
            let c = crate::qwen4::Qwen4Config::from_gguf(g).ok()?;
            (attn_layers * n, c.head_count_kv as u64, c.head_dim as u64)
        }
        "flint" => {
            let c = crate::flint::FlintConfig::from_gguf(g).ok()?;
            let ring = c.n_swa as u64 + n.min(2048);
            (c.n_global_layers() as u64 * n + c.n_swa_layers() as u64 * ring, c.n_kv as u64, c.head_dim as u64)
        }
        "inkling2_loop" => {
            let c = crate::inkling::InklingConfig::from_gguf(g).ok()?;
            let swa = c.schedule().iter().filter(|&&(_, phys, _)| c.is_swa[phys]).count() as u64;
            let ring = (c.n_swa as u64 + 256).next_power_of_two();
            let full = c.n_slots() as u64 - swa;
            (full * n.max(64).next_power_of_two() + swa * ring, c.n_head_kv as u64, c.head_dim as u64)
        }
        "nemotron_h" | "nemotron_h_moe" => {
            let c = crate::nemotron_h::NemotronHConfig::from_gguf(g).ok()?;
            ((c.n_attn_layers as u64 + c.has_inline_mtp as u64) * n, c.n_kv as u64, c.head_dim as u64)
        }
        _ => return None,
    };
    // Q8_0 heads have a fixed size in these engines: 34 bytes per 32 elements of 128 or 256.
    let head_bytes = match arch {
        "flint" => 136,
        "qwen35moe" => 272,
        "qwen4exp" if ctx > 8192 => 272,
        _ => head_dim * 2,
    };
    Some(rows * heads * 2 * head_bytes * slots.max(1))
}
