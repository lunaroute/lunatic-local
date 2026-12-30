//! Linux UMA budget policy. All costs and limits are bytes, not MiB.
use super::MoeStreamMode;
use anyhow::{Context, Result, ensure};
use std::path::Path;

const MIB: u64 = 1 << 20;

#[derive(Clone, Copy, Default)]
pub struct Feature {
    pub bytes: u64,
    pub required: bool,
}

#[derive(Clone, Copy)]
struct LoadInputs {
    available: u64,
    resident: u64,
    streaming: u64,
    mode: MoeStreamMode,
    history: u64,
    draft: Feature,
    vision: Feature,
    compact: bool,
    direct_device: bool,
}

/// Linux integrated-Vulkan UMA devices where automatic `O_DIRECT` bundle streaming is used:
/// Intel Arc B390 (`8086:b082`) and AMD (`1002:*`; the TTM bounce path in
/// `Gpu::alloc_expert_storage` and the four `O_DIRECT` readers are vendor-generic across
/// Strix Point / Strix Halo / RDNA APUs). Callers additionally require `Gpu::is_integrated()`.
pub fn supports_direct_bundle_io(vendor_id: u32, device_id: u32) -> bool {
    matches!((vendor_id, device_id), (0x8086, 0xb082)) || vendor_id == 0x1002
}

#[derive(Debug, Clone, Copy)]
struct Choice {
    streaming: bool,
    history: bool,
    draft: bool,
    vision: bool,
    direct_candidate: bool,
    required: u64,
}

fn select_load(i: LoadInputs) -> Result<Choice> {
    let mandatory = [i.draft, i.vision]
        .into_iter()
        .filter(|f| f.required)
        .try_fold(0u64, |s, f| s.checked_add(f.bytes))
        .context("feature size overflow")?;
    let oversized = i.resident.saturating_add(mandatory) > i.available;
    let streaming = i.mode == MoeStreamMode::On || (i.mode == MoeStreamMode::Auto && oversized);
    let base = if streaming { i.streaming } else { i.resident };
    let mut required = base
        .checked_add(i.history)
        .and_then(|n| n.checked_add(i.draft.bytes))
        .and_then(|n| n.checked_add(i.vision.bytes))
        .context("working set overflow")?;
    let mut history = i.history > 0;
    let mut draft = i.draft.bytes > 0;
    let mut vision = i.vision.bytes > 0;
    if required > i.available {
        history = false;
        required -= i.history;
    }
    if required > i.available && !i.draft.required {
        draft = false;
        required -= i.draft.bytes;
    }
    if required > i.available && !i.vision.required {
        vision = false;
        required -= i.vision.bytes;
    }
    ensure!(
        required <= i.available,
        "MoE needs {required} bytes, {} available (short by {}); reduce --ctx or --moe-cache-mb{}",
        i.available,
        required.saturating_sub(i.available),
        if i.mode == MoeStreamMode::Off {
            " or enable --moe-stream auto"
        } else {
            ""
        }
    );
    Ok(Choice {
        streaming,
        history,
        draft,
        vision,
        required,
        direct_candidate: streaming && oversized && !i.compact && i.direct_device,
    })
}

fn cgroup_headroom(mount: &Path, leaf: &Path) -> Option<u64> {
    let number = |path| {
        std::fs::read_to_string(path)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    };
    leaf.ancestors()
        .take_while(|p| p.starts_with(mount))
        .filter_map(|dir| {
            let limit = number(dir.join("memory.max"))?;
            let current = number(dir.join("memory.current"))?;
            let stat = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
            let field = |name| {
                stat.lines()
                    .filter_map(|s| s.split_once(' '))
                    .find_map(|(k, v)| (k == name).then(|| v.parse::<u64>().ok()).flatten())
            };
            let credit = (|| -> Option<u64> {
                Some(
                    field("inactive_file")?.min(
                        field("file")?
                            .saturating_sub(field("shmem")?)
                            .saturating_sub(field("file_dirty")?)
                            .saturating_sub(field("file_writeback")?),
                    ),
                )
            })()
            .unwrap_or(0);
            Some(limit.saturating_sub(current.saturating_sub(credit)))
        })
        .min()
}

fn process_headroom() -> Option<u64> {
    let cg = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = Path::new(cg.lines().find_map(|s| s.strip_prefix("0::"))?);
    let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    mounts
        .lines()
        .filter(|s| s.contains(" - cgroup2 "))
        .filter_map(|s| {
            let mut fields = s.split_ascii_whitespace().skip(3);
            let root = fields.next()?.replace("\\040", " ");
            let mount = fields.next()?.replace("\\040", " ");
            let mount = Path::new(&mount);
            let rel = path
                .strip_prefix(root)
                .or_else(|_| path.strip_prefix("/"))
                .ok()?;
            if rel
                .components()
                .any(|p| !matches!(p, std::path::Component::Normal(_)))
            {
                return None;
            }
            cgroup_headroom(mount, &mount.join(rel))
        })
        .min()
}

pub fn available_bytes() -> Option<u64> {
    let mem = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|l| l.strip_prefix("MemAvailable:"))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        });
    mem.into_iter().chain(process_headroom()).min()
}

pub fn safe_bytes(gpu: &vk::Gpu) -> u64 {
    let free = gpu
        .remaining_local_budget()
        .into_iter()
        .chain(available_bytes())
        .fold(gpu.device_local_heap_bytes(), u64::min);
    free.saturating_sub((512 * MIB).max(free / 20))
}

fn override_value(s: &str, unit: u64) -> Result<Option<u64>> {
    let n = s
        .trim()
        .parse::<u64>()
        .context("expected a nonnegative MoE cache size")?;
    let bytes = n.checked_mul(unit).context("MoE cache size overflow")?;
    Ok((n > 0).then_some(bytes))
}

fn fits_build(disk: Option<u64>, file: u64, available: u64, scratch: u64) -> bool {
    disk.is_none_or(|d| file <= d) && scratch <= available
}

use super::{
    available_disk_bytes,
    plan::{PoolBudget, PoolLimits, PoolPlan, plan_pools},
    split_gguf_moe_bytes,
};
use gguf::Gguf;
use sidecar::{MoeBundleOpts, Sidecar};
use vk::Gpu;

#[derive(Clone)]
pub struct LoadRequest {
    pub mode: MoeStreamMode,
    pub pool: Option<PoolBudget>,
    pub ctx: u32,
    pub slots: usize,
    pub width: u32,
    pub auto_history: bool,
    pub mtp: bool,
    pub draft: Feature,
    pub vision: Feature,
    pub ple: Option<std::path::PathBuf>,
}

impl LoadRequest {
    pub fn from_env(ctx: u32, slots: usize, width: usize) -> Result<Self> {
        ensure!(
            ctx > 0 && slots > 0 && width > 0,
            "MoE context, slots and verify width must be positive"
        );
        let mode = match std::env::var("LUNATIC_MOE_STREAM")
            .as_deref()
            .map(str::trim)
        {
            Err(_) | Ok("auto") => MoeStreamMode::Auto,
            Ok("1" | "on" | "true" | "always" | "force") => MoeStreamMode::On,
            Ok("0" | "off" | "false" | "never") => MoeStreamMode::Off,
            _ => anyhow::bail!("expected --moe-stream auto|on|off"),
        };
        let mb = override_value(
            &std::env::var("LUNATIC_MOE_CACHE_MB").unwrap_or_else(|_| "0".into()),
            MIB,
        )?;
        let count = override_value(
            &std::env::var("LUNATIC_MOE_CACHE_SLOTS").unwrap_or_else(|_| "0".into()),
            1,
        )?;
        let pool = if let Some(n) = count {
            Some(PoolBudget::SlotsPerClass(u32::try_from(n)?))
        } else {
            mb.map(PoolBudget::Bytes)
        };
        Ok(Self {
            mode,
            pool,
            ctx,
            slots,
            width: u32::try_from(width)?,
            auto_history: false,
            mtp: false,
            draft: Feature::default(),
            vision: Feature::default(),
            ple: None,
        })
    }
}

pub struct LoadPlan {
    pub pool: Option<PoolPlan>,
    pub new_layout: Option<MoeBundleOpts>,
    planned_header: Option<sidecar::SidecarHeader>,
    pub compact: bool,
    pub automatic: bool,
    override_budget: Option<PoolBudget>,
    pub history: bool,
    pub draft: bool,
    pub mtp: bool,
    pub vision: bool,
    pub omissions: Vec<&'static str>,
    pub available: u64,
    pub non_pool: u64,
    pub start_allocated: u64,
    // Only oversized bundled loads on a supported direct-IO device may attempt direct I/O.
    pub(super) direct_candidate: bool,
    pub draft_path: Option<std::path::PathBuf>,
    pub projector: Option<std::path::PathBuf>,
    pub draft_required: bool,
}

fn recheck(pool: u64, automatic: bool, remaining: u64, pending: u64) -> Result<u64> {
    let free = remaining.saturating_sub(pending);
    ensure!(
        free > 0 && (automatic || pool <= free),
        "MoE pool needs {pool} bytes with {pending} pending, only {remaining} available; reduce --moe-cache-mb or --ctx"
    );
    Ok(free.min(pool))
}

pub fn open_planned_sidecar(g: &Gguf, plan: &LoadPlan) -> Result<Sidecar> {
    eprintln!("{}", plan.summary());
    if plan.pool.is_none() {
        let path = g.path.with_extension("qsc");
        if let Ok(sc) = Sidecar::open(&path) {
            if !sc.needs_rebuild(g) && sc.header().align >= 4096 {
                return Ok(sc);
            }
        }
        sidecar::build(g, &path, 4096)?;
        return Sidecar::open(&path);
    }
    let path = sidecar::moe_sidecar_path(&g.path);
    if let Some(opts) = &plan.new_layout {
        let planned = plan.planned_header.as_ref().context("missing planned MoE layout")?;
        let valid = Sidecar::inspect(&path).is_ok_and(|s| {
            !s.needs_rebuild(g)
                && !s.bundles().is_empty()
                && s.header().align == planned.align
                && s.tensors() == planned.tensors
                && s.bundles() == planned.bundles
        });
        if !valid {
            sidecar::build_moe_streaming(g, &path, sidecar::BUNDLE_ALIGN, opts.clone())?;
        }
    }
    let sc = Sidecar::open(&path)?;
    let planned = plan.planned_header.as_ref().context("missing planned MoE layout")?;
    ensure!(
        !sc.needs_rebuild(g)
            && sc.header().align == planned.align
            && sc.tensors() == planned.tensors
            && sc.bundles() == planned.bundles,
        "MoE sidecar changed during startup; retry"
    );
    Ok(sc)
}

impl LoadPlan {
    pub(super) fn recheck(
        &self,
        gpu: &Gpu,
        layers: &[sidecar::ExpertBundleGroup],
        k: u32,
        width: u32,
    ) -> Result<PoolPlan> {
        let pool = self.pool.as_ref().context("expected a streaming plan")?;
        let charged = gpu
            .allocated
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(self.start_allocated);
        let pending = self.non_pool.saturating_sub(charged);
        let bytes = recheck(pool.pool_bytes, self.automatic, safe_bytes(gpu), pending)?;
        let budget = if bytes == pool.pool_bytes {
            self.override_budget.unwrap_or(PoolBudget::Bytes(bytes))
        } else {
            PoolBudget::Bytes(bytes)
        };
        let current = plan_pools(layers, k, width, budget, PoolLimits::from_gpu(gpu))?;
        ensure!(
            current.pool_bytes <= bytes && current.stage_bytes <= pool.stage_bytes,
            "MoE layout changed during load"
        );
        Ok(current)
    }

    pub fn summary(&self) -> String {
        let mtp = if self.mtp { "+mtp" } else { "" };
        let layout = match &self.pool {
            None => format!("resident{mtp}"),
            Some(pool) => format!(
                "moe-stream {}{mtp}: {} bytes in {} groups, 2 x {} stage bytes",
                if self.compact {
                    "compact GGUF"
                } else {
                    "bundled"
                },
                pool.pool_bytes,
                pool.groups.len(),
                pool.stage_bytes
            ),
        };
        let omitted = if self.omissions.is_empty() {
            String::new()
        } else {
            format!("; omitted {}", self.omissions.join(", "))
        };
        format!(
            "{layout}; non-pool {} MiB, safe budget {} MiB{omitted}",
            self.non_pool / MIB,
            self.available / MIB
        )
    }
}

fn enabled(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1" | "true"))
}

// Return active layers, top-k, live allocations and optional full-history storage.
fn geometry(g: &Gguf, r: &LoadRequest, limits: PoolLimits) -> Result<(usize, u32, u64, u64)> {
    use crate::qwen4::{Qwen4Config, default_ple_path};
    use crate::qwen35::{Qwen35Config, Qwen35Ffn};
    let q4 = g.meta.get_str("general.architecture") == Some("qwen4exp");
    let (layers, k, attn, heads, hd, gdn, rank, state, conv, kernel, idx, ple) = if q4 {
        let c = Qwen4Config::from_gguf(g)?;
        let ple = if c.ple_layer.is_some() {
            let path = r
                .ple
                .clone()
                .or_else(|| std::env::var_os("LUNATIC_PLE_PATH").map(Into::into))
                .or_else(|| {
                    g.tensors
                        .iter()
                        .any(|t| t.name == "per_layer_token_embd.weight")
                        .then(|| g.path.clone())
                })
                .or_else(|| default_ple_path(&g.path))
                .context("required Qwen4 PLE table missing; use --ple <path>")?;
            ensure!(path.is_file(), "missing PLE table {}", path.display());
            // PleTable's mmap cache can grow to 2 GiB on large-memory systems with >= 96 GiB effective RAM.
            if crate::qwen4::effective_host_ram_bytes() >= 96 << 30 {
                2048 * MIB
            } else {
                544 * MIB
            }
        } else {
            0
        };
        (
            c.n_layer(),
            c.n_expert_used,
            c.n_qsa_layers(),
            c.head_count_kv,
            c.head_dim,
            c.n_gdn_layers(),
            c.dt_rank,
            c.d_state,
            c.conv_dim(),
            c.conv_kernel,
            c.idx_head_dim,
            ple,
        )
    } else {
        let c = Qwen35Config::from_gguf(g)?;
        let Qwen35Ffn::Moe { n_expert_used, .. } = c.ffn else {
            anyhow::bail!("expected Qwen MoE");
        };
        (
            c.n_layer(),
            n_expert_used,
            c.n_attn(),
            c.head_count_kv,
            c.head_dim,
            c.n_gdn(),
            c.dt_rank,
            c.d_state,
            c.conv_dim(),
            c.conv_kernel,
            0,
            0,
        )
    };
    let rows = if q4 {
        (r.ctx as u64).next_multiple_of(8).max(64)
    } else {
        r.ctx as u64
    };
    let q8 = if q4 {
        match std::env::var("QWEN4_KV_Q8").as_deref() {
            Ok("1" | "true") => true,
            Ok("0" | "false") => false,
            _ => rows > 8192,
        }
    } else {
        !enabled("LUNATIC_KV_F16")
    };
    let attn = attn as u128 + u128::from(r.mtp);
    let kv = rows as u128 * attn * 2 * heads as u128 * if q8 { 272 } else { hd as u128 * 2 };
    ensure!(
        kv <= limits.descriptor.min(limits.allocation) as u128,
        "KV buffer exceeds device range; reduce --ctx"
    );
    let bank = kv + rows as u128 / 4 * attn * idx as u128 * 2;
    let state_elem = if enabled(if q4 {
        "QWEN4_GDN_F32"
    } else {
        "QWEN35_GDN_F32"
    }) {
        4
    } else {
        2
    };
    let ssm = gdn as u128 * state_elem * rank as u128 * state as u128 * state as u128;
    let conv = gdn as u128 * conv as u128 * kernel.saturating_sub(1) as u128 * 4;
    let recurrent = ssm + conv;
    let state_slots = if q4 && r.width > 1 && enabled("QWEN4_NO_REPLAY_SSM") {
        r.width as u128 + 1
    } else if !q4 && r.mtp {
        r.width.clamp(2, 4) as u128 + 1
    } else {
        1
    };
    ensure!(ssm.max(conv) * state_slots <= limits.descriptor.min(limits.allocation) as u128,
        "recurrent state exceeds device range; reduce --n-draft");
    let (required, extra) = if q4 {
        let anchors = if r.slots > 1 {
            r.slots
        } else if rows <= 65536 {
            4
        } else {
            3
        };
        let required = recurrent * anchors as u128
            + if r.slots > 1 {
                bank * r.slots as u128
            } else {
                0
            };
        (
            required,
            if r.slots == 1 {
                bank * 6 + recurrent * (12 - anchors as u128)
            } else {
                0
            },
        )
    } else {
        (
            (128 * MIB as u128).max(recurrent * 2) + (r.slots as u128 - 1) * bank,
            128 * MIB as u128,
        )
    };
    // Decoder + grouped prefill scratch, indexer ring and lookahead matrices are not weights.
    let fixed = (768 * MIB + ple) as u128 + 4096 * idx as u128 * attn * 2;
    let extra = if r.auto_history && !enabled("LUNATIC_SINGLE_BANK") {
        extra
    } else {
        0
    };
    Ok((
        layers as usize,
        k,
        u64::try_from(fixed + bank + recurrent * state_slots + required)?,
        u64::try_from(extra)?,
    ))
}

pub fn plan_load(g: &Gguf, gpu: &Gpu, r: &LoadRequest) -> Result<LoadPlan> {
    let result = plan_configuration(g, gpu, r);
    if !r.mtp || r.draft.required || result.as_ref().is_ok_and(|p| p.draft) {
        return result;
    }
    // Removing MTP also removes its KV layer and verification states, not just its weights.
    let mut plain = r.clone();
    plain.mtp = false;
    plain.draft = Feature::default();
    if g.meta.get_str("general.architecture") == Some("qwen35moe") {
        plain.width = 1;
    }
    let mut plan = plan_configuration(g, gpu, &plain)?;
    plan.omissions.push("automatic MTP (memory or device limits)");
    Ok(plan)
}

fn plan_configuration(g: &Gguf, gpu: &Gpu, r: &LoadRequest) -> Result<LoadPlan> {
    ensure!(
        gpu.is_integrated(),
        "UMA planner requires integrated Vulkan"
    );
    let limits = PoolLimits::from_gpu(gpu);
    let (layers, top_k, fixed, history) = geometry(g, r, limits)?;
    let available = safe_bytes(gpu);
    let start_allocated = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let (trunk, routed) = split_gguf_moe_bytes(g);
    let emb = g
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .map_or(0, |t| t.nbytes);
    let untied = g.tensors.iter().any(|t| t.name == "output.weight");
    let resident = trunk
        .saturating_add(routed)
        .saturating_add(fixed)
        .saturating_add(if untied { emb } else { 0 });
    let mode = if r.mode == MoeStreamMode::Auto && r.pool.is_some() {
        MoeStreamMode::On
    } else {
        r.mode
    };
    let mut input = LoadInputs {
        available,
        resident,
        streaming: 0,
        mode,
        history,
        draft: r.draft,
        vision: r.vision,
        compact: false,
        direct_device: supports_direct_bundle_io(gpu.props.vendor_id, gpu.props.device_id),
    };
    let make = |c: Choice, pool: Option<PoolPlan>, new_layout, compact, non_pool| {
        let mut omissions = Vec::new();
        if history > 0 && !c.history {
            omissions.push("extra history banks");
        }
        if r.draft.bytes > 0 && !c.draft {
            omissions.push("automatic drafter");
        }
        if r.vision.bytes > 0 && !c.vision {
            omissions.push("sibling vision projector");
        }
        LoadPlan {
            pool,
            new_layout,
            planned_header: None,
            compact,
            automatic: r.pool.is_none(),
            override_budget: r.pool,
            history: c.history,
            draft: c.draft,
            mtp: r.mtp && c.draft,
            vision: c.vision,
            omissions,
            available,
            non_pool,
            start_allocated,
            direct_candidate: c.direct_candidate,
            draft_path: None,
            projector: None,
            draft_required: r.draft.required,
        }
    };
    let c = select_load(input)?;
    if !c.streaming {
        return Ok(make(c, None, None, false, c.required));
    }
    let path = sidecar::moe_sidecar_path(&g.path);
    let cost = |hdr: &sidecar::SidecarHeader, opts: Option<MoeBundleOpts>| -> Result<LoadPlan> {
        let groups = hdr
            .bundles
            .get(..layers)
            .context("missing active MoE layers")?;
        input.compact = groups.first().context("no MoE layers")?.direct_gguf;
        ensure!(
            groups.iter().all(|b| b.direct_gguf == input.compact),
            "mixed MoE storage layouts"
        );
        let scales = groups
            .iter()
            .filter(|b| b.params_pinned)
            .flat_map(|b| b.pinned_params_lens)
            .sum::<u64>();
        let weights = hdr
            .tensors
            .iter()
            .map(|e| e.codes_len + e.params_len)
            .sum::<u64>();
        let min = plan_pools(
            groups,
            top_k,
            r.width,
            r.pool.unwrap_or(PoolBudget::Minimum),
            limits,
        )?;
        input.streaming = weights
            .saturating_add(scales)
            .saturating_add(fixed)
            .saturating_add(min.pool_bytes)
            .saturating_add(2 * min.stage_bytes);
        let c = select_load(input)?;
        let non_pool = c.required - min.pool_bytes;
        let pool = if r.pool.is_some() {
            min
        } else {
            plan_pools(
                groups,
                top_k,
                r.width,
                PoolBudget::Bytes(available - non_pool),
                limits,
            )?
        };
        let mut plan = make(c, Some(pool), opts, input.compact, non_pool);
        plan.planned_header = Some(hdr.clone());
        Ok(plan)
    };
    let mut cost = cost;
    if path.exists() {
        let sc = Sidecar::inspect(&path).context("cannot validate existing MoE sidecar")?;
        // Pre-MTP-resident layouts bundled the NEXTN/MTP layer too; rebuild instead of using stubs.
        if !sc.needs_rebuild(g) && !sc.bundles().is_empty() && sc.bundles().len() == layers {
            return cost(sc.header(), None).context("existing MoE layout cannot be used unchanged");
        }
    }
    let disk = available_disk_bytes(&path);
    let model = trunk.saturating_add(routed);
    let explicit = std::env::var("LUNATIC_MOE_DIRECT_GGUF");
    let needs_pinned = crate::moe_stream::routed_experts_need_pinned_params(g);
    let compact = match explicit.as_deref() {
        Ok("1" | "true" | "on") => true,
        Ok("0" | "false" | "off") => false,
        // A compact direct-GGUF bundle cannot pin expert params, which per-expert `.scale` needs;
        // fall through to the bundled layout so a short disk reports its real disk requirement.
        _ => !needs_pinned && disk.is_some_and(|bytes| bytes < model.saturating_add(model / 8)),
    };
    let mut attempt = |direct_gguf, pin_params| {
        let opts = MoeBundleOpts {
            direct_gguf,
            pin_params,
            ..Default::default()
        };
        let layout = sidecar::plan_moe_streaming(g, sidecar::BUNDLE_ALIGN, &opts)?;
        ensure!(
            fits_build(
                disk,
                layout.file_bytes,
                available,
                layout.peak_scratch_bytes
            ),
            "MoE build needs {} temp disk bytes and {} scratch bytes; available {:?} disk, {available} RAM",
            layout.file_bytes,
            layout.peak_scratch_bytes,
            disk
        );
        cost(&layout.header, Some(opts))
    };
    if compact {
        ensure!(
            !needs_pinned,
            "per-expert NVFP4 `.scale` tensors need pinned expert params, which the compact direct-GGUF MoE layout cannot carry; set LUNATIC_MOE_DIRECT_GGUF=0 and free disk for the bundled `.moe.qsc`"
        );
        return attempt(true, Some(false));
    }
    if needs_pinned {
        // Per-expert NVFP4 `.scale` is indexed by the logical expert id, which only the pinned-params
        // streamed id word carries — an unpinned bundle would fail at load.
        let pinned = attempt(false, Some(true))?;
        return Ok(pinned);
    }
    let result = attempt(false, None).or_else(|_| attempt(false, Some(false)));
    if explicit.is_ok() {
        result
    } else {
        result.or_else(|_| attempt(true, Some(false)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn moe_recheck() -> Result<()> {
        assert_eq!(recheck(8 << 30, true, 4 << 30, 1 << 30)?, 3 << 30);
        assert!(recheck(4 << 30, false, 4 << 30, 1 << 30).is_err());
        assert!(recheck(4 << 30, true, 0, 1 << 30).is_err());
        Ok(())
    }

    #[test]
    fn moe_linux_live_headroom() {
        if let Ok(limit) = std::env::var("MOE_TEST_LIMIT_MIB") {
            let limit = limit.parse::<u64>().unwrap() * MIB;
            let measured = available_bytes().unwrap();
            eprintln!("scope headroom {measured} of {limit} bytes");
            assert!(measured <= limit && measured > limit - 128 * MIB);
        }
    }

    #[test]
    fn moe_linux_headroom() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let parent = tmp.path().join("slice");
        let leaf = parent.join("app.scope");
        fs::create_dir_all(&leaf)?;
        let remaining = || cgroup_headroom(tmp.path(), &leaf);
        fs::write(leaf.join("memory.max"), "max\n")?;
        assert_eq!(remaining(), None);
        fs::write(parent.join("memory.max"), "1000\n")?;
        fs::write(parent.join("memory.current"), "900\n")?;
        assert_eq!(remaining(), Some(100));
        fs::write(
            parent.join("memory.stat"),
            "file 500\ninactive_file 400\nshmem 200\nfile_dirty 60\nfile_writeback 40\n",
        )?;
        assert_eq!(remaining(), Some(300));
        fs::write(leaf.join("memory.max"), "150")?;
        fs::write(leaf.join("memory.current"), "130")?;
        assert_eq!(remaining(), Some(20));
        fs::write(leaf.join("memory.current"), "180")?;
        assert_eq!(remaining(), Some(0));
        Ok(())
    }

    fn oversized() -> LoadInputs {
        LoadInputs {
            available: 100,
            resident: 200,
            streaming: 50,
            mode: MoeStreamMode::Auto,
            history: 10,
            draft: Feature {
                bytes: 20,
                required: false,
            },
            vision: Feature {
                bytes: 30,
                required: false,
            },
            compact: false,
            direct_device: true,
        }
    }

    #[test]
    fn moe_linux_selection() -> Result<()> {
        assert!(supports_direct_bundle_io(0x8086, 0xb082));
        assert!(supports_direct_bundle_io(0x1002, 0x150e));
        assert!(supports_direct_bundle_io(0x1002, 0x1586));
        assert!(!supports_direct_bundle_io(0x10de, 0x2684));
        assert!(!supports_direct_bundle_io(0x8086, 0x56a0));
        let mut i = oversized();
        let c = select_load(i)?;
        assert!(c.streaming && !c.history && c.draft && c.vision && c.direct_candidate);
        i.direct_device = false;
        assert!(!select_load(i)?.direct_candidate);
        i.direct_device = true;
        assert_eq!(c.required, 100);
        i.available = 80;
        let c = select_load(i)?;
        assert!(!c.history && !c.draft && c.vision);
        i.available = 79;
        let c = select_load(i)?;
        assert!(!c.history && !c.draft && !c.vision);
        i.vision.required = true;
        assert!(select_load(i).is_err());
        i = oversized();
        i.compact = true;
        assert!(!select_load(i)?.direct_candidate);
        i.compact = false;
        i.mode = MoeStreamMode::Off;
        assert!(select_load(i).is_err());
        i.available = 260;
        assert!(!select_load(i)?.streaming);
        i.mode = MoeStreamMode::On;
        let c = select_load(i)?;
        assert!(c.streaming && !c.direct_candidate);
        assert_eq!(override_value("512", MIB)?, Some(512 << 20));
        assert_eq!(override_value("0", MIB)?, None);
        for s in ["-1", "junk", "18446744073709551615"] {
            assert!(override_value(s, MIB).is_err());
        }
        Ok(())
    }

    #[test]
    fn moe_linux_layout() {
        let mut i = oversized();
        i.streaming = 101;
        assert!(select_load(i).is_err());
        i.streaming = 99;
        assert!(select_load(i).is_ok());
        assert!(!fits_build(Some(10), 11, 100, 10));
        assert!(!fits_build(Some(10), 500, 100, 10));
        assert!(!fits_build(None, 500, 100, 101));
        assert!(fits_build(Some(500), 500, 100, 100));
    }
}
