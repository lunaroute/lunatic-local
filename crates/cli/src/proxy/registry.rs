//! Cold model metadata, child argv construction and diarization eligibility for the proxy registry.

use crate::asr::{AsrDeviceArg, parse_device_arg};
use crate::asr_http::format_asr_model_entry;
use crate::kv_snapshot_disabled;
use crate::proxy::config::{Config, Model, PATH_FLAGS, moe_profile_disabled};
use crate::tts_http::format_tts_model_entry;
use crate::voice_http::{format_speaker_model_entry, format_voice_id_capability};
use anyhow::{Context, Result, bail, ensure};
use lunatic_asr::voice_id::SpeakerModelInfo;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_TEXT_CTX_GGUF: u32 = 2048;
const DEFAULT_TEXT_CTX_DIR: u32 = 32768;

/// Validated proxy configuration and the cold metadata for every configured model ID.
#[derive(Debug, Clone)]
pub struct Registry {
    pub config: Config,
    pub entries: BTreeMap<String, Entry>,
    pub warnings: Vec<String>,
}

/// One configured model, its group and the child `serve` argument vector.
#[derive(Debug, Clone)]
pub struct Entry {
    pub id: String,
    pub group: String,
    pub kind: Kind,
    pub argv: Vec<String>,
    pub cold: Value,
    /// Cold `config.json` speaker metadata: the standalone speaker model itself, or an ASR entry's
    /// attached `--speaker-model` checkpoint.
    pub speaker_info: Option<SpeakerModelInfo>,
    /// Cold ASR metadata for pre-eviction request validation.
    pub asr_info: Option<lunatic_asr::ModelInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Text,
    Decision,
    Asr { translate: bool },
    Tts,
    SpeakerEmbedding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiarDevice {
    Eligible,
    Unsupported,
    Unvalidated,
}

#[derive(Debug, Clone, Default)]
pub(super) struct DiarHost {
    pub(super) metal: bool,
    pub(super) vulkan: bool,
    pub(super) cuda: bool,
    pub(super) caps: Vec<Option<(i32, i32)>>,
    pub(super) env: Option<String>,
}

enum Facts {
    Text(TextFacts),
    Decision { trained_ctx: u32, supports_vision: bool, supports_locate: bool },
    Asr(lunatic_asr::ModelInfo),
    Tts(lunatic_tts::ModelInfo),
    SpeakerEmbedding(SpeakerModelInfo),
}

struct TextFacts {
    dialect: serve::ModelDialect,
    is_qwen4: bool,
    supports_tools: bool,
    trained_ctx: u32,
}

enum HfKind {
    Qwen4,
    Inkling,
}

impl Facts {
    fn kind(&self) -> Kind {
        match self {
            Facts::Text(_) => Kind::Text,
            Facts::Decision { .. } => Kind::Decision,
            Facts::Asr(info) => Kind::Asr { translate: info.supports_translate },
            Facts::Tts(_) => Kind::Tts,
            Facts::SpeakerEmbedding(_) => Kind::SpeakerEmbedding,
        }
    }
}

impl DiarHost {
    fn detect() -> Self {
        let metal = cfg!(all(feature = "vulkan", target_os = "macos"))
            && lunatic_asr::devices().iter().any(|d| d.backend == lunatic_asr::BackendKind::Metal);
        Self {
            metal,
            vulkan: vulkan_diar_eligible(),
            cuda: cfg!(feature = "cuda"),
            caps: cuda_capabilities(),
            env: std::env::var("LUNATIC_CUDA_DEVICE").ok(),
        }
    }
}

#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
fn vulkan_diar_eligible() -> bool {
    vk::enumerate_devices()
        .ok()
        .and_then(|devs| devs.into_iter().next())
        .is_some_and(|d| {
            d.supports_asr
                && d.device_type != vk::VkDeviceKind::Cpu
                && matches!(d.vendor_id, 0x8086 | 0x1002)
        })
}

#[cfg(not(all(feature = "vulkan", not(target_os = "macos"))))]
fn vulkan_diar_eligible() -> bool {
    false
}

#[cfg(feature = "cuda")]
fn cuda_capabilities() -> Vec<Option<(i32, i32)>> {
    let Ok(count) = cuda::runtime::Device::count() else { return Vec::new(); };
    (0..count)
        .map(|i| cuda::runtime::Device::get(i).ok().and_then(|d| d.compute_capability().ok()))
        .collect()
}

#[cfg(not(feature = "cuda"))]
fn cuda_capabilities() -> Vec<Option<(i32, i32)>> {
    Vec::new()
}

/// Select the ASR child's device and decide whether diarization is validated there.
pub(super) fn diar_device(
    device: AsrDeviceArg,
    env: Option<&str>,
    caps: &[Option<(i32, i32)>],
    metal: bool,
    vulkan: bool,
    cuda: bool,
) -> DiarDevice {
    if device == AsrDeviceArg::Cpu {
        return DiarDevice::Unsupported;
    }
    if metal {
        return match device {
            AsrDeviceArg::Auto | AsrDeviceArg::Gpu(0) => DiarDevice::Eligible,
            AsrDeviceArg::Gpu(_) => DiarDevice::Unvalidated,
            AsrDeviceArg::Cpu => unreachable!(),
        };
    }
    if cuda && !caps.is_empty() {
        let cc = match device {
            AsrDeviceArg::Auto => match select_cuda_ordinal(caps, env) {
                Some(ord) => caps.get(ord).copied().flatten(),
                None if vulkan && env.is_none() => return DiarDevice::Eligible,
                None => return DiarDevice::Unsupported,
            },
            AsrDeviceArg::Gpu(ord) => match caps.get(ord).copied() {
                Some(cc) => cc,
                None => return DiarDevice::Unvalidated,
            },
            AsrDeviceArg::Cpu => unreachable!(),
        };
        return match cc {
            Some((8, 6)) | Some((8, 9)) | Some((12, 0)) | Some((12, 1)) => DiarDevice::Eligible,
            _ => DiarDevice::Unvalidated,
        };
    }
    if vulkan && !(cuda && env.is_some()) {
        return match device {
            AsrDeviceArg::Auto | AsrDeviceArg::Gpu(0) => DiarDevice::Eligible,
            AsrDeviceArg::Gpu(_) => DiarDevice::Unvalidated,
            AsrDeviceArg::Cpu => unreachable!(),
        };
    }
    if cuda {
        return match device {
            AsrDeviceArg::Auto => DiarDevice::Unsupported,
            AsrDeviceArg::Gpu(_) => DiarDevice::Unvalidated,
            AsrDeviceArg::Cpu => unreachable!(),
        };
    }
    DiarDevice::Unsupported
}

fn select_cuda_ordinal(caps: &[Option<(i32, i32)>], env: Option<&str>) -> Option<usize> {
    let supported = |cc: Option<(i32, i32)>| matches!(cc, Some((8, 6)) | Some((8, 9)) | Some((12, 0)) | Some((12, 1)));
    if let Some(raw) = env {
        let ord: usize = raw.trim().parse().ok()?;
        return (ord < caps.len() && supported(caps[ord])).then_some(ord);
    }
    caps.iter().position(|cc| supported(*cc))
}

impl Registry {
    /// Validate `config` and inspect every referenced checkpoint without loading weights.
    pub fn inspect(config: Config) -> Result<Registry> {
        let needs_probe = config.groups.values().any(|g| g.diarizer.is_some());
        let host = if needs_probe { DiarHost::detect() } else { DiarHost::default() };
        Self::inspect_with_devices(config, host)
    }

    pub(super) fn inspect_with_devices(config: Config, host: DiarHost) -> Result<Registry> {
        let mut id_group = BTreeMap::new();
        for (gid, group) in &config.groups {
            for mid in &group.models {
                ensure!(config.models.contains_key(mid), "groups.{gid}.models: unknown model ID '{mid}'");
                if let Some(prev) = id_group.insert(mid.clone(), gid.clone()) {
                    bail!("groups.{gid}.models: model ID '{mid}' already belongs to group '{prev}'");
                }
            }
        }
        for id in config.models.keys() {
            ensure!(id_group.contains_key(id), "groups: model ID '{id}' is not assigned to any group");
        }

        let mut facts = BTreeMap::new();
        for (id, model) in &config.models {
            let fact = inspect_model(id, model)?;
            if model.args.iter().any(|a| a == "--peer") {
                match &fact {
                    Facts::Text(tf)
                        if !matches!(
                            tf.dialect,
                            serve::ModelDialect::Hunyuan | serve::ModelDialect::Dory2
                        ) => {}
                    Facts::Text(tf) => {
                        bail!(
                            "models.{id}.args: '--peer' is not supported for single-node model dialect {:?}",
                            tf.dialect
                        );
                    }
                    Facts::Decision { .. } => {
                        bail!("models.{id}.args: '--peer' is not supported for single-node decision models");
                    }
                    Facts::Asr(_) | Facts::Tts(_) | Facts::SpeakerEmbedding(_) => {
                        bail!(
                            "models.{id}.args: '--peer' is only supported for CUDA TP=2 LLM models, not {} models",
                            kind_label(fact.kind())
                        );
                    }
                }
            }
            facts.insert(id.clone(), fact);
        }

        let mut diar_groups: BTreeMap<String, (PathBuf, BTreeSet<String>)> = BTreeMap::new();
        for (gid, group) in &config.groups {
            let Some(diar) = &group.diarizer else { continue };
            let field = format!("groups.{gid}.diarizer");
            ensure!(
                lunatic_asr::is_diarizer_dir(&diar.path),
                "{field}.path: {} is not a Nemotron-3-Diarization checkpoint",
                diar.path.display()
            );
            let selected: BTreeSet<String> = match &diar.attach_to {
                None => group
                    .models
                    .iter()
                    .filter(|id| matches!(facts.get(*id).map(Facts::kind), Some(Kind::Asr { .. })))
                    .cloned()
                    .collect(),
                Some(ids) => {
                    ensure!(!ids.is_empty(), "{field}.attach_to: must not be empty");
                    let mut seen = BTreeSet::new();
                    for id in ids {
                        ensure!(seen.insert(id.as_str()), "{field}.attach_to: duplicate model ID '{id}'");
                        ensure!(
                            group.models.contains(id),
                            "{field}.attach_to: model ID '{id}' is not in this group"
                        );
                        ensure!(
                            matches!(facts.get(id).map(Facts::kind), Some(Kind::Asr { .. })),
                            "{field}.attach_to: model ID '{id}' is not an ASR model"
                        );
                    }
                    ids.iter().cloned().collect()
                }
            };
            diar_groups.insert(gid.clone(), (diar.path.clone(), selected));
        }

        let mut speaker_groups: BTreeMap<String, (PathBuf, SpeakerModelInfo, BTreeSet<String>)> = BTreeMap::new();
        for (gid, group) in &config.groups {
            let Some(spk) = &group.speaker_model else { continue };
            let field = format!("groups.{gid}.speaker_model");
            let Some((_diar_path, diar_selected)) = diar_groups.get(gid) else {
                bail!("{field}: requires groups.{gid}.diarizer (Voice ID attributes diarised speakers)");
            };
            let info = lunatic_asr::voice_id::inspect_speaker_model(&spk.path)
                .with_context(|| format!("{field}.path: inspect speaker model {}", spk.path.display()))?
                .with_context(|| {
                    format!("{field}.path: {} is not an ecapa_tdnn_speaker checkpoint", spk.path.display())
                })?;
            let selected: BTreeSet<String> = match &spk.attach_to {
                None => diar_selected.clone(),
                Some(ids) => {
                    ensure!(!ids.is_empty(), "{field}.attach_to: must not be empty");
                    let mut seen = BTreeSet::new();
                    for id in ids {
                        ensure!(seen.insert(id.as_str()), "{field}.attach_to: duplicate model ID '{id}'");
                        ensure!(
                            group.models.contains(id),
                            "{field}.attach_to: model ID '{id}' is not in this group"
                        );
                        ensure!(
                            matches!(facts.get(id).map(Facts::kind), Some(Kind::Asr { .. })),
                            "{field}.attach_to: model ID '{id}' is not an ASR model"
                        );
                        ensure!(
                            diar_selected.contains(id),
                            "{field}.attach_to: model ID '{id}' is not eligible for this group's diarizer"
                        );
                    }
                    ids.iter().cloned().collect()
                }
            };
            speaker_groups.insert(gid.clone(), (spk.path.clone(), info, selected));
        }

        #[cfg(target_os = "macos")]
        let (weights, ram, env) = (
            config.models.iter().map(|(id, m)| (id.as_str(), resident_bytes(m))).collect::<BTreeMap<_, _>>(),
            crate::probe::sysctl_u64("hw.memsize").unwrap_or(u64::MAX),
            std::env::var(sidecar::SidecarMode::ENV).ok(),
        );
        let created = unix_now();
        let mut entries = BTreeMap::new();
        let mut kv_warnings = Vec::new();
        for (id, model) in &config.models {
            let group_id = id_group[id].clone();
            let fact = &facts[id];
            let kind = fact.kind();
            let ctx = match fact {
                Facts::Text(_) | Facts::Decision { .. } => Some(text_ctx(model).0),
                Facts::Asr(_) | Facts::Tts(_) | Facts::SpeakerEmbedding(_) => None,
            };
            let mut argv = build_argv(id, model, ctx)?;
            // Only text engines snapshot; with a `kv_cache_dir` configured the YAML is authoritative, so a model
            // without `kv_cache` (or an explicit `args: --kv-snapshot`) is switched off even if the parent shell
            // exports `LUNATIC_KV_SNAPSHOT_DIR`.
            let text = matches!(kind, Kind::Text | Kind::Decision);
            if let Some(path) = model.kv_snapshot.as_ref().filter(|_| text) {
                argv.push("--kv-snapshot".to_string());
                argv.push(lexical_absolute(path, &format!("models.{id}.kv_cache"))?.to_string_lossy().into_owned());
            } else if model.kv_snapshot.is_some() {
                kv_warnings.push(format!("models.{id}.kv_cache: ignored for audio models"));
            } else if text && config.kv_cache_dir.is_some() && !has_kv_snapshot_arg(model) {
                argv.extend(["--kv-snapshot".to_string(), "off".to_string()]);
            }
            #[cfg(target_os = "macos")]
            if ctx.is_some() && wants_sidecar_file(&config, id, &weights, ram, env.as_deref()) {
                argv.extend(["--sidecar".to_string(), "file".to_string()]);
            }
            let mut diar_cap = None;
            let mut voice_cap = None;
            let mut speaker_info = None;
            if let Facts::Asr(info) = fact {
                let (attached, reason) = diar_state(id, &group_id, info, model, &diar_groups, &host)?;
                if attached {
                    let path = lexical_absolute(&diar_groups[&group_id].0, &format!("groups.{group_id}.diarizer.path"))?;
                    argv.push("--diarizer".to_string());
                    argv.push(path.to_string_lossy().into_owned());
                }
                diar_cap = Some(if attached {
                    json!({ "supported": true })
                } else {
                    json!({ "supported": false, "reason": reason.unwrap_or("not_configured") })
                });
                voice_cap = Some(match speaker_groups.get(&group_id) {
                    None => format_voice_id_capability(None, Some("not_configured")),
                    Some((_path, _, selected)) if !selected.contains(id) => {
                        format_voice_id_capability(None, Some("not_selected"))
                    }
                    // Voice ID needs the diarizer, so it soft-skips with the diarizer's reason.
                    Some(_) if !attached => {
                        format_voice_id_capability(None, Some(reason.unwrap_or("unsupported_backend")))
                    }
                    Some((path, spk_info, _)) => {
                        let path = lexical_absolute(path, &format!("groups.{group_id}.speaker_model.path"))?;
                        argv.push("--speaker-model".to_string());
                        argv.push(path.to_string_lossy().into_owned());
                        speaker_info = Some(spk_info.clone());
                        format_voice_id_capability(Some(spk_info), None)
                    }
                });
            }
            if let Facts::SpeakerEmbedding(info) = fact {
                speaker_info = Some(info.clone());
            }
            let asr_info = match fact {
                Facts::Asr(info) => Some(info.clone()),
                _ => None,
            };
            let cold = build_cold(id, model, fact, diar_cap, voice_cap, created);
            entries.insert(
                id.clone(),
                Entry { id: id.clone(), group: group_id, kind, argv, cold, speaker_info, asr_info },
            );
        }

        let mut warnings = Vec::new();
        warnings.extend(kv_warnings);
        if !config.addr.ip().is_loopback() {
            warnings.push(format!(
                "binding to {} is not loopback: the proxy has no authentication layer",
                config.addr
            ));
        }
        for (gid, (_path, selected)) in &diar_groups {
            let mut attached = 0usize;
            for id in selected {
                let entry = &entries[id];
                let cap = &entry.cold["capabilities"]["audio_diarization"];
                if cap["supported"] == Value::Bool(true) {
                    attached += 1;
                } else {
                    let reason = cap["reason"].as_str().unwrap_or("ineligible");
                    warnings.push(format!("groups.{gid}.diarizer: model '{id}' skipped ({reason})"));
                }
            }
            if attached == 0 {
                warnings.push(format!(
                    "groups.{gid}.diarizer: no eligible ASR models; ordinary ASR remains available"
                ));
            }
        }
        for (gid, (_path, _info, selected)) in &speaker_groups {
            let mut attached = 0usize;
            for id in selected {
                let cap = &entries[id].cold["capabilities"]["voice_id"];
                if cap["supported"] == Value::Bool(true) {
                    attached += 1;
                } else {
                    let reason = cap["reason"].as_str().unwrap_or("ineligible");
                    warnings.push(format!("groups.{gid}.speaker_model: model '{id}' skipped ({reason})"));
                }
            }
            if attached == 0 {
                warnings.push(format!(
                    "groups.{gid}.speaker_model: no eligible ASR models; ordinary ASR remains available"
                ));
            }
        }

        Ok(Registry { config, entries, warnings })
    }

    /// Human-readable `--check` summary: members, diarizer attachments/copies and warnings.
    pub fn report(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("proxy configuration OK: bind {}\n", self.config.addr));
        if let Some(d) = &self.config.default_model {
            out.push_str(&format!("default_model: {d}\n"));
        }
        out.push_str(&format!("wait_timeout_s: {}\n", self.config.wait.as_secs()));
        if let Some(d) = &self.config.kv_cache_dir {
            out.push_str(&format!("kv_cache_dir: {}\n", d.display()));
        }

        out.push_str("\ngroups:\n");
        for (gid, group) in &self.config.groups {
            let startup = if group.eager { "eager" } else { "lazy" };
            let pool = group.pool.as_deref().map(|p| format!(", pool {p}")).unwrap_or_default();
            out.push_str(&format!("  {gid} ({startup}{pool}): {}\n", group.models.join(", ")));
            if let Some(d) = &group.diarizer {
                out.push_str(&format!("    diarizer: {}\n", d.path.display()));
                let attached: Vec<&str> = self
                    .entries
                    .values()
                    .filter(|e| e.group == *gid && matches!(e.kind, Kind::Asr { .. }) && is_diar_supported(&e.cold))
                    .map(|e| e.id.as_str())
                    .collect();
                if attached.is_empty() {
                    out.push_str("      attached: none (0 copies)\n");
                } else {
                    let plural = if attached.len() == 1 { "copy" } else { "copies" };
                    out.push_str(&format!("      attached: {} ({} {plural})\n", attached.join(", "), attached.len()));
                }
            }
            if let Some(s) = &group.speaker_model {
                out.push_str(&format!("    speaker_model: {}\n", s.path.display()));
                let attached: Vec<&str> = self
                    .entries
                    .values()
                    .filter(|e| e.group == *gid && matches!(e.kind, Kind::Asr { .. }) && is_voice_supported(&e.cold))
                    .map(|e| e.id.as_str())
                    .collect();
                if attached.is_empty() {
                    out.push_str("      attached: none (0 copies)\n");
                } else {
                    let plural = if attached.len() == 1 { "copy" } else { "copies" };
                    out.push_str(&format!("      attached: {} ({} {plural})\n", attached.join(", "), attached.len()));
                }
            }
        }

        let copies = self
            .entries
            .values()
            .filter(|e| matches!(e.kind, Kind::Asr { .. }) && is_diar_supported(&e.cold))
            .count();
        out.push_str(&format!("\ndiarizer copies: {copies}\n"));
        let voice_copies = self
            .entries
            .values()
            .filter(|e| matches!(e.kind, Kind::Asr { .. }) && is_voice_supported(&e.cold))
            .count();
        out.push_str(&format!("speaker_model copies: {voice_copies}\n"));

        out.push_str("\nmodels:\n");
        for (id, entry) in &self.entries {
            let mut line = format!("  {id} (group {}, {})", entry.group, kind_label(entry.kind));
            if entry.argv.windows(2).any(|w| w[0] == "--kv-snapshot" && !kv_snapshot_disabled(&w[1])) {
                line.push_str(", kv cache");
            }
            if matches!(entry.kind, Kind::Asr { .. }) {
                let cap = &entry.cold["capabilities"]["audio_diarization"];
                if is_diar_supported(&entry.cold) {
                    line.push_str(": diarization supported");
                } else {
                    line.push_str(&format!(
                        ": diarization {}",
                        cap["reason"].as_str().unwrap_or("unsupported")
                    ));
                }
                let voice = &entry.cold["capabilities"]["voice_id"];
                if is_voice_supported(&entry.cold) {
                    line.push_str(", voice id supported");
                } else {
                    line.push_str(&format!(
                        ", voice id {}",
                        voice["reason"].as_str().unwrap_or("unsupported")
                    ));
                }
            }
            out.push_str(&line);
            out.push('\n');
        }

        if !self.warnings.is_empty() {
            out.push_str("\nwarnings:\n");
            for warning in &self.warnings {
                out.push_str(&format!("warning: {warning}\n"));
            }
        }
        out
    }
}

fn diar_state(
    id: &str,
    group_id: &str,
    info: &lunatic_asr::ModelInfo,
    model: &Model,
    diar_groups: &BTreeMap<String, (PathBuf, BTreeSet<String>)>,
    host: &DiarHost,
) -> Result<(bool, Option<&'static str>)> {
    if lunatic_asr::diarization_support(info).is_err() {
        return Ok((false, Some("estimated_word_timestamps")));
    }
    let Some((_path, selected)) = diar_groups.get(group_id) else {
        return Ok((false, Some("not_configured")));
    };
    if !selected.contains(id) {
        return Ok((false, Some("not_selected")));
    }
    let device = parse_device_arg(arg_value(&model.args, "--device"))
        .with_context(|| format!("models.{id}.args: invalid --device for ASR diarization"))?;
    Ok(match diar_device(device, host.env.as_deref(), &host.caps, host.metal, host.vulkan, host.cuda) {
        DiarDevice::Eligible => (true, None),
        DiarDevice::Unsupported => (false, Some("unsupported_backend")),
        DiarDevice::Unvalidated => (false, Some("unvalidated_device")),
    })
}

fn inspect_model(id: &str, model: &Model) -> Result<Facts> {
    let field = format!("models.{id}.path");
    let path = &model.path;
    ensure!(path.exists(), "{field}: {} does not exist", path.display());
    if path.is_dir() {
        if let Some(info) = lunatic_asr::inspect_model(path)
            .with_context(|| format!("{field}: inspect ASR checkpoint {}", path.display()))?
        {
            ensure!(model.ctx.is_none(), "models.{id}.ctx: ASR models do not accept a context length");
            return Ok(Facts::Asr(info));
        }
        if let Some(info) = lunatic_tts::inspect_model(path)
            .with_context(|| format!("{field}: inspect TTS checkpoint {}", path.display()))?
        {
            ensure!(model.ctx.is_none(), "models.{id}.ctx: TTS models do not accept a context length");
            return Ok(Facts::Tts(info));
        }
        if let Some(info) = lunatic_asr::voice_id::inspect_speaker_model(path)
            .with_context(|| format!("{field}: inspect speaker model {}", path.display()))?
        {
            ensure!(
                model.ctx.is_none(),
                "models.{id}.ctx: speaker models do not accept a context length"
            );
            return Ok(Facts::SpeakerEmbedding(info));
        }
        if model::glm5_config::Glm5Config::is_glm5_dir(path) {
            let cfg = model::glm5_config::Glm5Config::from_dir(path)
                .with_context(|| format!("{field}: read GLM-5.3-Flash config.json"))?;
            return Ok(Facts::Text(TextFacts {
                dialect: serve::ModelDialect::Qwen,
                is_qwen4: false,
                supports_tools: true,
                trained_ctx: cfg.max_position_embeddings.min(u32::MAX as usize) as u32,
            }));
        }
        if model::nemochonk_config::NemoChonkConfig::is_nemochonk_dir(path) {
            let raw = std::fs::read_to_string(path.join("params.json"))
                .with_context(|| format!("{field}: read NemoChonk params.json"))?;
            let value: Value = serde_json::from_str(&raw)
                .with_context(|| format!("{field}: parse NemoChonk params.json"))?;
            let trained_ctx = value
                .get("max_position_embeddings")
                .and_then(Value::as_u64)
                .map(|n| n.min(u64::from(u32::MAX)) as u32)
                .unwrap_or(0);
            return Ok(Facts::Text(TextFacts {
                dialect: serve::ModelDialect::Mistral,
                is_qwen4: false,
                supports_tools: true,
                trained_ctx,
            }));
        }
        if model::nemotron_decision_hf::is_nemotron_decision_hf_dir(path) {
            let sum = model::nemotron_decision_hf::summarize_nemotron_decision_hf(path)
                .with_context(|| format!("{field}: inspect Nemotron-3.5-Decision HF dir {}", path.display()))?;
            return Ok(Facts::Decision {
                trained_ctx: sum.ctx_len,
                supports_vision: false,
                supports_locate: false,
            });
        }
        if model::pplx_decider_hf::is_pplx_decider_v4_hf_dir(path) {
            let cfg_val = std::fs::read_to_string(path.join("config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
            let trained_ctx = cfg_val
                .as_ref()
                .and_then(|v| {
                    v.pointer("/text_config/max_position_embeddings")
                        .or_else(|| v.get("max_position_embeddings"))
                        .and_then(|x| x.as_u64())
                })
                .unwrap_or(262_144) as u32;
            let no_mm = model.args.iter().any(|a| a == "--no-mmproj");
            let has_mm = !no_mm
                && (model.args.iter().any(|a| a == "--mmproj")
                    || cfg_val.as_ref().and_then(|v| v.get("vision_config")).is_some());
            let no_loc = model.args.iter().any(|a| a == "--no-locate");
            let has_loc = cfg!(feature = "vulkan")
                && !no_loc
                && (model.args.iter().any(|a| a == "--locate")
                    || model::pplx_locate::discover_locate_dir(path).is_some());
            return Ok(Facts::Decision { trained_ctx, supports_vision: has_mm, supports_locate: has_loc });
        }
        if let Some((kind, trained_ctx)) = inspect_hf_dir(path, &field)? {
            let (dialect, is_qwen4, supports_tools) = match kind {
                HfKind::Qwen4 => (serve::ModelDialect::Qwen, true, true),
                HfKind::Inkling => (serve::ModelDialect::Inkling, false, true),
            };
            return Ok(Facts::Text(TextFacts { dialect, is_qwen4, supports_tools, trained_ctx }));
        }
        bail!(
            "{field}: unsupported model directory {} (expected ASR, TTS, NemoChonk, Qwen4 or Inkling metadata)",
            path.display()
        );
    }
    if let Some(info) = lunatic_asr::inspect_model(path)
        .with_context(|| format!("{field}: inspect ASR checkpoint {}", path.display()))?
    {
        ensure!(model.ctx.is_none(), "models.{id}.ctx: ASR models do not accept a context length");
        return Ok(Facts::Asr(info));
    }
    let (meta, tensors, _data_start) = gguf::Gguf::open_header_only(path)
        .with_context(|| format!("{field}: invalid GGUF header"))?;
    let arch = meta
        .get_str("general.architecture")
        .with_context(|| format!("{field}: missing general.architecture"))?
        .to_string();
    match arch.as_str() {
        "mistral3" if meta.get_str("mistral3.decision.type") == Some("nvidia-nemotron-decision") => {
            Ok(Facts::Decision {
                trained_ctx: meta.get_u32("mistral3.context_length").unwrap_or(131_072),
                supports_vision: false,
                supports_locate: false,
            })
        }
        "qwen35"
            if meta.get_str("qwen35.decision.type") == Some("pplx-decider-v4")
                || (meta.get_bool("qwen35.attention.causal") == Some(false)
                    && (tensors.iter().any(|t| t.name == "readout.weight")
                        || meta
                            .get_str("qwen35.decision.type")
                            .is_some_and(|s| s.starts_with("pplx-decider")))) =>
        {
            let no_mm = model.args.iter().any(|a| a == "--no-mmproj");
            let has_mm = !no_mm
                && (model.args.iter().any(|a| a == "--mmproj")
                    || path
                        .parent()
                        .and_then(|d| std::fs::read_dir(d).ok())
                        .into_iter()
                        .flatten()
                        .flatten()
                        .any(|e| {
                            let n = e.file_name();
                            let s = n.to_string_lossy();
                            s.starts_with("mmproj") && s.ends_with(".gguf")
                        }));
            let no_loc = model.args.iter().any(|a| a == "--no-locate");
            let has_loc = cfg!(feature = "vulkan")
                && !no_loc
                && (model.args.iter().any(|a| a == "--locate")
                    || model::pplx_locate::discover_locate_dir(path).is_some());
            Ok(Facts::Decision {
                trained_ctx: meta.get_u32("qwen35.context_length").unwrap_or(262_144),
                supports_vision: has_mm,
                supports_locate: has_loc,
            })
        }
        "qwen4exp" | "qwen4" => {
            let trained_ctx = meta
                .get_u32("qwen4exp.context_length")
                .or_else(|| meta.get_u32("qwen4.context_length"))
                .unwrap_or(1_048_576);
            Ok(Facts::Text(TextFacts {
                dialect: serve::ModelDialect::Qwen,
                is_qwen4: true,
                supports_tools: true,
                trained_ctx,
            }))
        }
        "qwen35" | "qwen35moe" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Qwen,
            is_qwen4: false,
            supports_tools: true,
            trained_ctx: meta.get_u32(&format!("{arch}.context_length")).unwrap_or(262_144),
        })),
        "flint" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Flint,
            is_qwen4: false,
            supports_tools: false,
            trained_ctx: meta.get_u32("flint.context_length").unwrap_or(262_144),
        })),
        "muse-glimmer" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Glimmer,
            is_qwen4: false,
            supports_tools: true,
            trained_ctx: meta.get_u32("muse-glimmer.context_length").unwrap_or(1_048_576),
        })),
        "hunyuan-dense" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Hunyuan,
            is_qwen4: false,
            supports_tools: false,
            trained_ctx: meta.get_u32("hunyuan-dense.context_length").unwrap_or(0),
        })),
        "inkling2_loop" | "inkling2" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Inkling,
            is_qwen4: false,
            supports_tools: true,
            trained_ctx: meta.get_u32(&format!("{arch}.context_length")).unwrap_or(262_144),
        })),
        "dory2" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Dory2,
            is_qwen4: false,
            supports_tools: true,
            // `Dory2Config::from_gguf` refuses a file without it, so the proxy must not advertise one.
            trained_ctx: meta
                .get_u32("dory2.context_length")
                .with_context(|| format!("{field}: dory2 GGUF has no dory2.context_length"))?,
        })),
        "nemotron_h" | "nemotron_h_moe" => Ok(Facts::Text(TextFacts {
            dialect: serve::ModelDialect::Qwen,
            is_qwen4: false,
            supports_tools: false,
            trained_ctx: meta.get_u32(&format!("{arch}.context_length")).unwrap_or(262_144),
        })),
        other => bail!("{field}: unsupported GGUF architecture '{other}'"),
    }
}

fn inspect_hf_dir(dir: &Path, field: &str) -> Result<Option<(HfKind, u32)>> {
    let config_path = dir.join("config.json");
    if !config_path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&config_path)
        .with_context(|| format!("{field}: read {}", config_path.display()))?;
    let value: Value = serde_json::from_str(&raw)
        .with_context(|| format!("{field}: parse {}", config_path.display()))?;
    fn model_type(obj: &Value) -> &str {
        obj.get("model_type").and_then(Value::as_str).unwrap_or("")
    }
    let text = value.get("text_config");
    let qwen4 = model_type(&value).starts_with("qwen4")
        || text.is_some_and(|t| model_type(t).starts_with("qwen4"))
        || value
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|x| x.as_str().is_some_and(|s| s.starts_with("Qwen4"))));
    if qwen4 {
        let trained_ctx = value
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .or_else(|| {
                text.and_then(|t| t.get("max_position_embeddings")).and_then(Value::as_u64)
            })
            .map(|n| n.min(u64::from(u32::MAX)) as u32)
            .unwrap_or(0);
        return Ok(Some((HfKind::Qwen4, trained_ctx)));
    }
    if matches!(model_type(&value), "inkling2" | "inkling2_loop") {
        let trained_ctx = text
            .and_then(|t| t.get("model_max_length").or_else(|| t.get("max_position_embeddings")))
            .and_then(Value::as_u64)
            .map(|n| n.min(u64::from(u32::MAX)) as u32)
            .unwrap_or(0);
        return Ok(Some((HfKind::Inkling, trained_ctx)));
    }
    Ok(None)
}

fn text_ctx(model: &Model) -> (u32, usize) {
    let default_ctx = if model.path.is_dir() { DEFAULT_TEXT_CTX_DIR } else { DEFAULT_TEXT_CTX_GGUF };
    let ctx = model.ctx.unwrap_or(default_ctx);
    let slots = arg_value(&model.args, "--slots").and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    (ctx, slots)
}

fn has_kv_snapshot_arg(model: &Model) -> bool {
    model.args.windows(2).any(|w| w[0] == "--kv-snapshot")
}

/// GGUF weights `model` and its explicit drafter keep resident. PLE tables stay memory-mapped, so not those.
#[cfg(any(test, target_os = "macos"))]
fn resident_bytes(model: &Model) -> u64 {
    let draft = arg_value(&model.args, "--draft").filter(|_| !model.args.iter().any(|a| a == "--no-draft"));
    std::iter::once(model.path.clone())
        .chain(gguf::sibling_split_shards(&model.path))
        .chain(draft.map(PathBuf::from))
        .filter_map(|p| gguf::Gguf::open_header_only(&p).ok())
        .flat_map(|(_, tensors, _)| tensors)
        .filter(|t| !t.name.starts_with("per_layer_token_embd."))
        .map(|t| t.nbytes)
        .sum()
}

/// Whether to give model `id` `--sidecar file` on macOS. Each child sizes itself against the whole Mac,
/// so when `id` and the models that can be resident beside it do not fit in `ram` together, their
/// weights must be pages macOS can drop. A model that is always alone is left to its own check.
#[cfg(any(test, target_os = "macos"))]
fn wants_sidecar_file(config: &Config, id: &str, weights: &BTreeMap<&str, u64>, ram: u64, env: Option<&str>) -> bool {
    let mut homes: BTreeMap<(bool, &str), (bool, u64, usize)> = BTreeMap::new();
    for (gid, group) in &config.groups {
        let sizes = || group.models.iter().map(|m| weights[m.as_str()]).filter(|&b| b > 0);
        let home = group.pool.as_deref().map_or((false, gid.as_str()), |pool| (true, pool));
        // Of the groups sharing a pool, only one is resident: this model's own, else the largest.
        let entry = (group.models.iter().any(|m| m == id), sizes().sum(), sizes().count());
        let slot = homes.entry(home).or_default();
        *slot = entry.max(*slot);
    }
    let (total, models) = homes.values().fold((0u64, 0), |(b, n), h| (b.saturating_add(h.1), n + h.2));
    weights[id] > 0
        && models > 1
        && total.saturating_add(sidecar::FREE_RAM) > ram
        && !config.models[id].args.iter().any(|a| a == "--sidecar")
        && env.is_none_or(|v| v.trim().is_empty())
}

fn build_argv(id: &str, model: &Model, ctx: Option<u32>) -> Result<Vec<String>> {
    let field = format!("models.{id}");
    let path = lexical_absolute(&model.path, &format!("{field}.path"))?;
    let mut argv = vec![
        "serve".to_string(),
        path.to_string_lossy().into_owned(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "0".to_string(),
        "--served-model-name".to_string(),
        id.to_string(),
    ];
    if let Some(ctx) = ctx {
        argv.push("--ctx".to_string());
        argv.push(ctx.to_string());
    }
    let mut args = model.args.clone();
    for i in 0..args.len() {
        if !PATH_FLAGS.contains(&args[i].as_str()) {
            continue;
        }
        let flag = args[i].clone();
        let raw = args
            .get(i + 1)
            .with_context(|| format!("{field}.args: {flag} requires a value"))?
            .clone();
        if flag == "--moe-profile" && moe_profile_disabled(&raw) {
            continue;
        }
        let resolved = lexical_absolute(Path::new(&raw), &format!("{field}.args"))?;
        if !matches!(flag.as_str(), "--moe-profile" | "--kv-snapshot") {
            ensure!(
                resolved.exists(),
                "{field}.args: {flag} path '{}' does not exist",
                resolved.display()
            );
            if flag == "--locate" {
                ensure!(
                    model::pplx_locate::is_locate_adapter_dir(&resolved),
                    "{field}.args: --locate path '{}' is not a valid pplx-decider-locate-span-v1 directory",
                    resolved.display()
                );
            }
        }
        args[i + 1] = resolved.to_string_lossy().into_owned();
    }
    argv.extend(args);
    Ok(argv)
}

fn build_cold(
    id: &str,
    model: &Model,
    fact: &Facts,
    diar_cap: Option<Value>,
    voice_cap: Option<Value>,
    created: u64,
) -> Value {
    match fact {
        Facts::Text(text) => {
            let (ctx, slots) = text_ctx(model);
            let mut entry = serve::http::format_model_entry(serve::http::ModelMetadata {
                model_name: id,
                created,
                max_model_len: ctx,
                trained_ctx_len: text.trained_ctx,
                num_slots: slots,
                dialect: text.dialect,
                is_qwen4: text.is_qwen4,
                supports_vision: false,
                supports_locate: false,
                supports_tools: text.supports_tools,
                supports_presence_penalty: cfg!(feature = "vulkan") && !cfg!(feature = "cuda"),
                decision_only: false,
            });
            entry["display_name"] = json!(model.name);
            entry["status"] = json!({ "value": "unloaded" });
            entry
        }
        Facts::Decision { trained_ctx, supports_vision, supports_locate } => {
            let (ctx, slots) = text_ctx(model);
            let mut entry = serve::http::format_model_entry(serve::http::ModelMetadata {
                model_name: id,
                created,
                max_model_len: ctx,
                trained_ctx_len: *trained_ctx,
                num_slots: slots,
                dialect: serve::ModelDialect::NemotronDecision,
                is_qwen4: false,
                supports_vision: *supports_vision,
                supports_locate: *supports_locate,
                supports_tools: false,
                supports_presence_penalty: false,
                decision_only: true,
            });
            entry["display_name"] = json!(model.name);
            entry["status"] = json!({ "value": "unloaded" });
            entry
        }
        Facts::Asr(info) => {
            let mut entry = format_asr_model_entry(id, info.supports_translate);
            entry["display_name"] = json!(model.name);
            entry["status"] = json!({ "value": "unloaded" });
            entry["capabilities"]["audio_diarization"] =
                diar_cap.unwrap_or_else(|| json!({ "supported": false, "reason": "not_configured" }));
            entry["capabilities"]["voice_id"] =
                voice_cap.unwrap_or_else(|| json!({ "supported": false, "reason": "not_configured" }));
            entry
        }
        Facts::Tts(info) => {
            let mut entry = format_tts_model_entry(id, info);
            entry["display_name"] = json!(model.name);
            entry["status"] = json!({ "value": "unloaded" });
            entry
        }
        Facts::SpeakerEmbedding(info) => {
            let mut entry = format_speaker_model_entry(id, info);
            entry["display_name"] = json!(model.name);
            entry["status"] = json!({ "value": "unloaded" });
            entry
        }
    }
}

fn lexical_absolute(path: &Path, field: &str) -> Result<PathBuf> {
    use std::path::Component;
    let absolute = std::path::absolute(path).with_context(|| format!("{field}: resolve {}", path.display()))?;
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

fn arg_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn is_diar_supported(cold: &Value) -> bool {
    cold["capabilities"]["audio_diarization"]["supported"] == Value::Bool(true)
}

fn is_voice_supported(cold: &Value) -> bool {
    cold["capabilities"]["voice_id"]["supported"] == Value::Bool(true)
}

fn kind_label(kind: Kind) -> &'static str {
    match kind {
        Kind::Text => "text",
        Kind::Decision => "decision",
        Kind::Asr { .. } => "asr",
        Kind::Tts => "tts",
        Kind::SpeakerEmbedding => "speaker",
    }
}

#[cfg(test)]
mod tests {
    use super::{DiarDevice, DiarHost, Kind, Registry, diar_device};
    use crate::asr::AsrDeviceArg;
    use crate::proxy::config::Config;
    use crate::proxy::fixtures;
    use serde_json::json;

    fn host(metal: bool, caps: &[Option<(i32, i32)>], env: Option<&str>) -> DiarHost {
        DiarHost { metal, vulkan: false, cuda: !metal, caps: caps.to_vec(), env: env.map(str::to_string) }
    }

    fn inspect_yaml(dir: &std::path::Path, yaml: &str, host: DiarHost) -> anyhow::Result<Registry> {
        let cfg = Config::parse(yaml, dir).unwrap();
        Registry::inspect_with_devices(cfg, host)
    }

    /// A header that claims `gib` GiB of `tensor`, with none of the data.
    fn claim_gguf(path: &std::path::Path, tensor: &str, gib: u64) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensors
        b.extend(1u64.to_le_bytes()); // key-value pairs
        for s in ["general.architecture", "flint"] {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
            if s != "flint" {
                b.extend(8u32.to_le_bytes()); // string
            }
        }
        b.extend((tensor.len() as u64).to_le_bytes());
        b.extend(tensor.as_bytes());
        b.extend(1u32.to_le_bytes()); // dimensions
        b.extend((gib << 28).to_le_bytes()); // F32 elements
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(0u64.to_le_bytes()); // offset
        std::fs::write(path, b).unwrap();
    }

    /// Which of the models get `--sidecar file` on a Mac with 48 GiB.
    fn flagged(models: &str, groups: &str, env: Option<&str>) -> Vec<String> {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| dir.path().join(name);
        claim_gguf(&file("qwen4-00001-of-00002.gguf"), "output.weight", 22);
        claim_gguf(&file("qwen4-00002-of-00002.gguf"), "per_layer_token_embd.weight", 11);
        claim_gguf(&file("flint.gguf"), "output.weight", 24);
        claim_gguf(&file("small.gguf"), "output.weight", 2);
        claim_gguf(&file("draft.gguf"), "output.weight", 17);
        let cfg = Config::parse(&format!("models:\n{models}groups:\n{groups}"), dir.path()).unwrap();
        let weights = cfg.models.iter().map(|(id, m)| (id.as_str(), super::resident_bytes(m))).collect();
        let wants = |id: &&String| super::wants_sidecar_file(&cfg, id, &weights, 48 << 30, env);
        cfg.models.keys().filter(wants).cloned().collect()
    }

    const BIG: &str = "  q: {path: qwen4-00001-of-00002.gguf}\n  f: {path: flint.gguf}\n";

    #[test]
    fn weights_go_to_files_only_when_resident_models_do_not_fit_together() {
        let none: [&str; 0] = [];
        // --example-config: small models always resident, two large ones taking turns. 2 + 24 + 8 <= 48.
        let example = format!("{BIG}  hy: {{path: small.gguf}}\n  tts: {{path: .}}\n");
        let groups = "  audio: {models: [hy, tts]}\n  c: {models: [q], exclusive_pool: large}\n  r: {models: [f], exclusive_pool: large}\n";
        assert_eq!(flagged(&example, groups, None), none);
        assert_eq!(flagged(BIG, "  g: {models: [q, f]}\n", None), ["f", "q"]);
        assert_eq!(flagged(BIG, "  g: {models: [q]}\n  h: {models: [f]}\n", None), ["f", "q"]);
        assert_eq!(flagged(BIG, "  g: {models: [q], exclusive_pool: a}\n  h: {models: [f], exclusive_pool: b}\n", None), ["f", "q"]);
        assert_eq!(flagged(BIG, "  g: {models: [q], exclusive_pool: a}\n  h: {models: [f], exclusive_pool: a}\n", None), none);
        // Alone, 22 + 17 GiB is the child's own decision. Beside a small model it is not.
        let drafted = "  q: {path: qwen4-00001-of-00002.gguf, args: [\"--draft\", \"draft.gguf\"]}\n";
        assert_eq!(flagged(drafted, "  g: {models: [q]}\n", None), none);
        let beside = format!("{drafted}  s: {{path: small.gguf}}\n");
        assert_eq!(flagged(&beside, "  g: {models: [q, s]}\n", None), ["q", "s"]);
        // In a pool, a model that takes turns with an oversized group is judged by its own.
        let pool = "  g: {models: [q, f], exclusive_pool: a}\n  h: {models: [s], exclusive_pool: a}\n";
        assert_eq!(flagged(&format!("{BIG}  s: {{path: small.gguf}}\n"), pool, None), ["f", "q"]);
    }

    #[test]
    fn an_explicit_sidecar_choice_wins() {
        let models = BIG.replace("flint.gguf", "flint.gguf, args: [\"--sidecar\", \"auto\"]");
        let groups = "  g: {models: [q, f]}\n";
        assert_eq!(flagged(&models, groups, None), ["q"]);
        assert!(flagged(&models, groups, Some("memory")).is_empty());
        assert_eq!(flagged(&models, groups, Some(" ")), ["q"], "blank means unset to `serve` too");
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn sidecar_file_reaches_the_child_argv() {
        if std::env::var_os(sidecar::SidecarMode::ENV).is_some() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.gguf", "b.gguf"] {
            claim_gguf(&dir.path().join(name), "output.weight", 1024);
        }
        let flags = |groups: &str| {
            let yaml = format!("models:\n  a: {{path: a.gguf}}\n  b: {{path: b.gguf}}\ngroups:\n{groups}");
            let reg = inspect_yaml(dir.path(), &yaml, host(true, &[], None)).unwrap();
            reg.entries["a"].argv.windows(2).filter(|w| *w == ["--sidecar", "file"]).count()
        };
        assert_eq!(flags("  g: {models: [a, b]}\n"), 1);
        assert_eq!(flags("  g: {models: [a], exclusive_pool: p}\n  h: {models: [b], exclusive_pool: p}\n"), 0);
    }

    #[test]
    fn cold_registry() {
        let (dir, cfg) = fixtures::demo();
        let reg = Registry::inspect_with_devices(cfg, host(true, &[], None)).unwrap();

        assert_eq!(reg.entries.len(), 6);
        assert_eq!(reg.entries["qwen4"].cold["context_length"], 65536);
        assert_eq!(reg.entries["qwen4"].cold["display_name"], "Qwen4 Coding Assistant");
        assert_eq!(reg.entries["qwen4"].cold["status"]["value"], "unloaded");
        assert_eq!(reg.entries["qwen4"].kind, Kind::Text);
        assert_eq!(reg.entries["flint"].cold["context_length"], 32768);
        assert_eq!(reg.entries["hy-mt3"].cold["context_length"], 8192);
        assert_eq!(reg.entries["whisper"].kind, Kind::Asr { translate: true });
        assert_eq!(reg.entries["cohere"].kind, Kind::Asr { translate: false });
        assert_eq!(reg.entries["tts"].kind, Kind::Tts);
        assert_eq!(reg.entries["whisper"].cold["capabilities"]["audio_diarization"]["reason"], "estimated_word_timestamps");
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        assert_eq!(reg.entries["cohere"].argv.iter().filter(|a| a.as_str() == "--diarizer").count(), 1);
        assert!(!reg.entries["whisper"].argv.iter().any(|a| a == "--diarizer"));

        let argv = &reg.entries["qwen4"].argv;
        let qwen4 = dir.path().join("models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        assert_eq!(argv[0], "serve");
        assert_eq!(argv[1], qwen4.to_string_lossy().into_owned());
        assert!(qwen4.is_absolute());
        let head: Vec<&str> = argv[2..8].iter().map(String::as_str).collect();
        assert_eq!(head, ["--host", "127.0.0.1", "--port", "0", "--served-model-name", "qwen4"]);
        let ctx: Vec<&str> = argv[8..10].iter().map(String::as_str).collect();
        assert_eq!(ctx, ["--ctx", "65536"]);
        assert!(argv.contains(&"--no-draft".to_string()));
        // `kv_cache: true` names the snapshot file; other text models are switched off explicitly and
        // audio children get nothing.
        let kv = |id: &str| -> Option<String> {
            let a = &reg.entries[id].argv;
            a.windows(2).find(|w| w[0] == "--kv-snapshot").map(|w| w[1].clone())
        };
        assert_eq!(
            kv("qwen4").as_deref(),
            crate::kv_snapshot_file(&dir.path().join("kv-cache"), "qwen4").to_str()
        );
        assert_eq!(kv("flint").as_deref(), Some("off"));
        assert_eq!(kv("hy-mt3").as_deref(), Some("off"));
        assert_eq!(kv("whisper"), None);
        assert_eq!(kv("tts"), None);

        assert!(!dir.path().join("models/flint-Q4_K_M.qsc").exists());
        let report = reg.report();
        assert!(report.contains("kv_cache_dir: ") && report.contains("qwen4 (group coding, text), kv cache"), "{report}");
        assert!(report.contains("diarizer copies: 1"), "{report}");
        assert!(report.contains("audio") && report.contains("cohere"), "{report}");

        let yaml = r#"
models:
  decision: {path: ./models/nemotron-decision.gguf}
  q4hf: {path: ./models/qwen4-hf}
  inkling: {path: ./models/inkling-hf}
groups:
  g: {models: [decision, q4hf, inkling]}
"#;
        let reg = inspect_yaml(dir.path(), yaml, host(false, &[], None)).unwrap();
        let d = &reg.entries["decision"];
        assert_eq!(d.kind, Kind::Decision);
        assert_eq!(d.cold["surfaces"], json!(["decisions", "systemone"]));
        assert_eq!(d.cold["endpoints"], json!(["/v1/decisions", "/v1/systemone"]));
        assert_eq!(d.cold["capabilities"]["chat"]["supported"], false);
        assert_eq!(d.cold["capabilities"]["decisions"]["supported"], true);
        assert_eq!(d.cold["context_length"], 2048);
        assert_eq!(reg.entries["q4hf"].kind, Kind::Text);
        assert_eq!(reg.entries["q4hf"].cold["context_length"], 32768);
        assert_eq!(reg.entries["q4hf"].cold["capabilities"]["tool_calling"]["supported"], true);
        assert!(reg.entries["q4hf"].argv.windows(2).any(|w| w[0] == "--ctx" && w[1] == "32768"));
        assert_eq!(reg.entries["inkling"].kind, Kind::Text);
        assert_eq!(reg.entries["inkling"].cold["context_length"], 32768);

        let yaml = r#"
models:
  q: {path: ./models/../models/flint-Q4_K_M.gguf, args: ["--moe-profile", "out.prof", "--kv-snapshot", "kv/model.kv"]}
groups:
  g: {models: [q]}
"#;
        let reg = inspect_yaml(dir.path(), yaml, host(false, &[], None)).unwrap();
        let argv = &reg.entries["q"].argv;
        assert_eq!(argv[1], dir.path().join("models/flint-Q4_K_M.gguf").to_string_lossy().into_owned());
        let profile = dir.path().join("out.prof").to_string_lossy().into_owned();
        assert!(argv.windows(2).any(|w| w[0] == "--moe-profile" && w[1] == profile));
        assert!(!dir.path().join("out.prof").exists());
        let kv = dir.path().join("kv/model.kv").to_string_lossy().into_owned();
        assert!(argv.windows(2).any(|w| w[0] == "--kv-snapshot" && w[1] == kv));
        assert!(!dir.path().join("kv").exists());

        let yaml = r#"
models:
  q: {path: ./models/flint-Q4_K_M.gguf, args: ["--draft", "missing.gguf"]}
groups:
  g: {models: [q]}
"#;
        let err = inspect_yaml(dir.path(), yaml, host(false, &[], None)).unwrap_err().to_string();
        assert!(err.contains("--draft") && err.contains("does not exist"), "{err}");

        for (flag, opt_out) in [("--draft", "--no-draft"), ("--mmproj", "--no-mmproj")] {
            let yaml = format!(
                "models:\n  q: {{path: ./models/flint-Q4_K_M.gguf, args: [\"{flag}\", \"missing.gguf\", \"{opt_out}\"]}}\ngroups:\n  g: {{models: [q]}}\n"
            );
            let err = inspect_yaml(dir.path(), &yaml, host(false, &[], None)).unwrap_err().to_string();
            assert!(err.contains(flag) && err.contains("does not exist"), "{err}");
        }

        let yaml = r#"
host: 0.0.0.0
models:
  q: {path: ./models/flint-Q4_K_M.gguf}
groups:
  g: {models: [q]}
"#;
        let reg = inspect_yaml(dir.path(), yaml, host(false, &[], None)).unwrap();
        assert!(reg.warnings.iter().any(|w| w.contains("authentication")), "{:?}", reg.warnings);

        let unknown = dir.path().join("models/unknown");
        std::fs::create_dir_all(&unknown).unwrap();
        std::fs::write(unknown.join("config.json"), r#"{"model_type":"bogus"}"#).unwrap();
        let yaml = r#"
models:
  u: {path: ./models/unknown}
groups:
  g: {models: [u]}
"#;
        let err = inspect_yaml(dir.path(), yaml, host(false, &[], None)).unwrap_err().to_string();
        assert!(err.contains("models.u.path") && err.contains("unsupported model directory"), "{err}");

        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano, ctx: 1024}
groups:
  g: {models: [cohere]}
"#;
        let err = inspect_yaml(dir.path(), yaml, host(false, &[], None)).unwrap_err().to_string();
        assert!(err.contains("models.cohere.ctx"), "{err}");

        let file = dir.path().join("models.yaml");
        std::fs::write(
            &file,
            "models:\n  q: {path: ./models/flint-Q4_K_M.gguf}\ngroups:\n  g: {models: [q]}\n",
        )
        .unwrap();
        let report = crate::proxy::check(&file).unwrap();
        assert!(report.contains("q (group g, text)") && report.contains("models:"), "{report}");
        assert!(!dir.path().join("models/flint-Q4_K_M.qsc").exists());
    }

    #[test]
    fn moe_profile_sentinels() {
        let (dir, _) = fixtures::demo();
        for value in ["0", "off", "false", "none", " off "] {
            let yaml = format!(
                "models:\n  q: {{path: ./models/flint-Q4_K_M.gguf, args: [\"--moe-profile\", \"{value}\"]}}\ngroups:\n  g: {{models: [q]}}\n"
            );
            let reg = inspect_yaml(dir.path(), &yaml, host(false, &[], None)).unwrap();
            let argv = &reg.entries["q"].argv;
            let i = argv.iter().position(|a| a == "--moe-profile").unwrap();
            assert_eq!(argv[i + 1], value, "sentinel {value:?}");
        }
        for (value, expected) in [("out.prof", dir.path().join("out.prof")), ("./off", dir.path().join("off"))] {
            let yaml = format!(
                "models:\n  q: {{path: ./models/flint-Q4_K_M.gguf, args: [\"--moe-profile\", \"{value}\"]}}\ngroups:\n  g: {{models: [q]}}\n"
            );
            let reg = inspect_yaml(dir.path(), &yaml, host(false, &[], None)).unwrap();
            let argv = &reg.entries["q"].argv;
            let i = argv.iter().position(|a| a == "--moe-profile").unwrap();
            assert_eq!(argv[i + 1], expected.to_string_lossy(), "path {value:?}");
            assert!(!expected.exists());
        }
    }

    #[test]
    fn selected_device() {
        let caps = [Some((12, 0)), Some((8, 6))];
        assert_eq!(diar_device(AsrDeviceArg::Gpu(1), Some("0"), &caps, false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, Some("1"), &caps, false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), Some("1"), &caps, false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &caps, false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, Some("0"), &caps, false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(2), None, &caps, false, false, true), DiarDevice::Unvalidated);
        assert_eq!(diar_device(AsrDeviceArg::Cpu, Some("0"), &caps, true, false, false), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[], true, false, false), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[], true, false, false), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(1), None, &[], true, false, false), DiarDevice::Unvalidated);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[], false, true, false), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[], false, true, false), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(1), None, &[], false, true, false), DiarDevice::Unvalidated);
        assert_eq!(diar_device(AsrDeviceArg::Cpu, None, &[], false, true, false), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[], false, true, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[], false, true, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, Some("0"), &[], false, true, true), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[Some((8, 6))], false, true, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[Some((7, 5))], false, false, true), DiarDevice::Unvalidated);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[Some((7, 5))], false, false, true), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[None], false, true, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[None], false, true, true), DiarDevice::Unvalidated);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[Some((12, 1))], false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[Some((8, 9))], false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[Some((8, 9))], false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[Some((8, 6))], false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[None, Some((12, 0))], false, false, true), DiarDevice::Eligible);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[None], false, false, true), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[], false, false, true), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[], false, false, true), DiarDevice::Unvalidated);
        assert_eq!(diar_device(AsrDeviceArg::Gpu(0), None, &[], false, false, false), DiarDevice::Unsupported);
        assert_eq!(diar_device(AsrDeviceArg::Auto, None, &[], false, false, false), DiarDevice::Unsupported);
    }

    #[test]
    fn speaker_model_attachment() {
        let (dir, _) = fixtures::demo();
        let base = dir.path();
        let metal = || host(true, &[], None);

        // A standalone speaker checkpoint inspects as Kind::SpeakerEmbedding and rejects `ctx`.
        let yaml = r#"
models:
  speaker-id: {path: ./models/ecapa-tdnn-voxceleb}
groups:
  voice: {models: [speaker-id]}
"#;
        let reg = inspect_yaml(base, yaml, host(false, &[], None)).unwrap();
        let entry = &reg.entries["speaker-id"];
        assert_eq!(entry.kind, Kind::SpeakerEmbedding);
        let info = entry.speaker_info.as_ref().unwrap();
        assert_eq!(info.dimension, 16);
        assert_eq!(entry.cold["surfaces"], json!(["audio/embeddings"]));
        assert_eq!(entry.cold["status"]["value"], "unloaded");
        assert_eq!(entry.cold["capabilities"]["voice_id"]["supported"], true);
        assert_eq!(entry.cold["capabilities"]["voice_id"]["model_key"], json!(info.model_key));
        assert_eq!(entry.cold["capabilities"]["voice_id"]["dimension"], 16);
        assert_eq!(entry.cold["capabilities"]["voice_id"]["calibrated"], false);
        assert!(!entry.argv.iter().any(|a| a == "--kv-snapshot"));
        assert!(!entry.cold.to_string().contains(base.to_str().unwrap()));
        assert!(reg.report().contains("speaker-id (group voice, speaker)"), "{}", reg.report());

        let yaml = r#"
models:
  speaker-id: {path: ./models/ecapa-tdnn-voxceleb, ctx: 1024}
groups:
  voice: {models: [speaker-id]}
"#;
        let err = inspect_yaml(base, yaml, host(false, &[], None)).unwrap_err().to_string();
        assert!(err.contains("models.speaker-id.ctx"), "{err}");

        // speaker_model requires diarizer on the same group.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio:
    models: [cohere]
    speaker_model: {path: ./models/ecapa-tdnn-voxceleb}
"#;
        let err = inspect_yaml(base, yaml, metal()).unwrap_err().to_string();
        assert!(err.contains("groups.audio.speaker_model") && err.contains("diarizer"), "{err}");

        // attach_to must be a subset of the group's diarizer-eligible ASR models.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
  cohere2: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio:
    models: [cohere, whisper, cohere2]
    diarizer:
      path: ./models/Nemotron-3-Diarization
      attach_to: [cohere, whisper]
    speaker_model:
      path: ./models/ecapa-tdnn-voxceleb
      attach_to: [cohere2]
"#;
        let err = inspect_yaml(base, yaml, metal()).unwrap_err().to_string();
        assert!(err.contains("groups.audio.speaker_model.attach_to") && err.contains("cohere2"), "{err}");
        assert!(err.contains("diarizer"), "{err}");

        // A missing or non-speaker checkpoint path is an error.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model: {path: ./models/missing-speaker}
"#;
        let err = inspect_yaml(base, yaml, metal()).unwrap_err().to_string();
        assert!(err.contains("groups.audio.speaker_model.path") && err.contains("missing-speaker"), "{err}");

        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model: {path: ./models/cohere-transcribe-2.0-nano}
"#;
        let err = inspect_yaml(base, yaml, metal()).unwrap_err().to_string();
        assert!(err.contains("groups.audio.speaker_model.path"), "{err}");

        // Attached on an eligible host: argv, speaker_info, capability, report and no path leak.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [cohere, whisper]
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model:
      path: ./models/ecapa-tdnn-voxceleb
      attach_to: [cohere]
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        let cohere = &reg.entries["cohere"];
        assert_eq!(cohere.speaker_info.as_ref().unwrap().dimension, 16);
        assert_eq!(cohere.asr_info.as_ref().unwrap().name, "cohere-transcribe-2.0-nano");
        assert_eq!(cohere.cold["capabilities"]["voice_id"]["supported"], true);
        assert_eq!(cohere.cold["capabilities"]["voice_id"]["dimension"], 16);
        let spk_path = base.join(fixtures::SPEAKER_DIR).to_string_lossy().into_owned();
        let i = cohere.argv.iter().position(|a| a == "--speaker-model").unwrap();
        assert_eq!(cohere.argv[i + 1], spk_path);
        assert_eq!(cohere.argv.iter().filter(|a| a.as_str() == "--speaker-model").count(), 1);
        assert_eq!(cohere.argv.iter().filter(|a| a.as_str() == "--diarizer").count(), 1);
        let whisper = &reg.entries["whisper"];
        assert_eq!(whisper.cold["capabilities"]["voice_id"]["supported"], false);
        assert_eq!(whisper.cold["capabilities"]["voice_id"]["reason"], "not_selected");
        assert!(whisper.speaker_info.is_none());
        assert!(!whisper.argv.iter().any(|a| a == "--speaker-model"));
        let report = reg.report();
        assert!(report.contains("speaker_model: "), "{report}");
        assert!(report.contains("attached: cohere (1 copy)"), "{report}");
        assert!(report.contains("speaker_model copies: 1"), "{report}");
        for id in ["cohere", "whisper"] {
            assert!(
                !reg.entries[id].cold.to_string().contains(base.to_str().unwrap()),
                "{id} cold entry leaked a path"
            );
        }

        // A host that soft-skips the diarizer soft-skips the speaker model alongside it.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [cohere, whisper]
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model: {path: ./models/ecapa-tdnn-voxceleb}
"#;
        let non_cuda = DiarHost { metal: false, vulkan: false, cuda: false, caps: Vec::new(), env: None };
        let reg = inspect_yaml(base, yaml, non_cuda).unwrap();
        assert_eq!(
            reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"],
            "unsupported_backend"
        );
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["voice_id"]["supported"], false);
        assert_eq!(
            reg.entries["cohere"].cold["capabilities"]["voice_id"]["reason"],
            "unsupported_backend"
        );
        assert!(reg.entries["cohere"].speaker_info.is_none());
        assert!(!reg.entries["cohere"].argv.iter().any(|a| a == "--speaker-model"));
        assert!(
            reg.warnings
                .iter()
                .any(|w| w.contains("groups.audio.speaker_model") && w.contains("cohere")),
            "{:?}",
            reg.warnings
        );
        assert_eq!(
            reg.entries["whisper"].cold["capabilities"]["voice_id"]["reason"],
            "estimated_word_timestamps"
        );
        assert!(reg.report().contains("speaker_model copies: 0"), "{}", reg.report());

        // No group speaker_model: ASR entries report voice_id not_configured.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio: {models: [cohere]}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["voice_id"]["supported"], false);
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["voice_id"]["reason"], "not_configured");
    }

    #[test]
    fn attachment_rules() {
        let (dir, cfg) = fixtures::demo();
        let base = dir.path();
        let metal = || host(true, &[], None);

        // No filter: every ASR is considered; cohere qualifies, whisper does not.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [cohere, whisper]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        assert_eq!(
            reg.entries["whisper"].cold["capabilities"]["audio_diarization"]["reason"],
            "estimated_word_timestamps"
        );
        assert!(reg.warnings.iter().any(|w| w.contains("whisper") && w.contains("estimated_word_timestamps")));
        assert_eq!(reg.entries["cohere"].argv.iter().filter(|a| a.as_str() == "--diarizer").count(), 1);
        assert!(!reg.entries["whisper"].argv.iter().any(|a| a == "--diarizer"));
        assert!(reg.report().contains("diarizer copies: 1"));

        // Two eligible IDs load two copies.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  cohere2: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [cohere, cohere2, whisper]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        for id in ["cohere", "cohere2"] {
            assert_eq!(reg.entries[id].cold["capabilities"]["audio_diarization"]["supported"], true);
            assert_eq!(reg.entries[id].argv.iter().filter(|a| a.as_str() == "--diarizer").count(), 1);
        }
        assert!(reg.report().contains("diarizer copies: 2"));

        // attach_to narrows; timestamp eligibility still takes precedence over not_selected.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  cohere2: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [cohere, cohere2, whisper]
    diarizer:
      path: ./models/Nemotron-3-Diarization
      attach_to: [cohere]
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        assert_eq!(reg.entries["cohere2"].cold["capabilities"]["audio_diarization"]["reason"], "not_selected");
        assert_eq!(
            reg.entries["whisper"].cold["capabilities"]["audio_diarization"]["reason"],
            "estimated_word_timestamps"
        );
        assert!(reg.report().contains("diarizer copies: 1"));

        // No eligible ASR: zero matches are reported and warned.
        let yaml = r#"
models:
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [whisper]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert!(reg.warnings.iter().any(|w| w.contains("no eligible ASR models")));
        assert!(reg.report().contains("diarizer copies: 0"));
        assert!(reg.report().contains("no eligible ASR models"));
        assert!(!reg.entries["whisper"].argv.iter().any(|a| a == "--diarizer"));

        // No diarizer configured: cohere is not_configured; whisper still timestamp-ineligible.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio:
    models: [cohere, whisper]
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"], "not_configured");
        assert_eq!(
            reg.entries["whisper"].cold["capabilities"]["audio_diarization"]["reason"],
            "estimated_word_timestamps"
        );
        assert!(reg.warnings.is_empty());

        // Explicit CUDA ordinal on a build without CUDA reports unsupported_backend.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano, args: ["--device", "0"]}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let non_cuda = DiarHost { metal: false, vulkan: false, cuda: false, caps: Vec::new(), env: None };
        let reg = inspect_yaml(base, yaml, non_cuda).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"], "unsupported_backend");
        assert!(!reg.entries["cohere"].argv.iter().any(|a| a == "--diarizer"));

        // Eligible Intel Arc / AMD RDNA Vulkan host (device 0) attaches --diarizer for Auto and --device 0,
        // marks ordinal > 0 unvalidated, and falls back to Vulkan in unified CUDA+Vulkan builds when no CUDA GPU exists.
        let vk_only = || DiarHost { metal: false, vulkan: true, cuda: false, caps: Vec::new(), env: None };
        let reg = inspect_yaml(base, yaml, vk_only()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        assert_eq!(reg.entries["cohere"].argv.iter().filter(|a| a.as_str() == "--diarizer").count(), 1);

        let yaml_auto = "models:\n  cohere: {path: ./models/cohere-transcribe-2.0-nano}\ngroups:\n  audio:\n    models: [cohere]\n    diarizer: {path: ./models/Nemotron-3-Diarization}\n";
        let reg = inspect_yaml(base, yaml_auto, vk_only()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);

        let unified_no_cuda = DiarHost { metal: false, vulkan: true, cuda: true, caps: Vec::new(), env: None };
        let reg = inspect_yaml(base, yaml_auto, unified_no_cuda).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);

        let yaml_d1 = "models:\n  cohere: {path: ./models/cohere-transcribe-2.0-nano, args: [\"--device\", \"1\"]}\ngroups:\n  audio:\n    models: [cohere]\n    diarizer: {path: ./models/Nemotron-3-Diarization}\n";
        let reg = inspect_yaml(base, yaml_d1, vk_only()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"], "unvalidated_device");

        // CPU device mode is unsupported even on an eligible host.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano, args: ["--device", "cpu"]}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"], "unsupported_backend");
        assert!(!reg.entries["cohere"].argv.iter().any(|a| a == "--diarizer"));
        assert!(reg.warnings.iter().any(|w| w.contains("no eligible ASR models")));

        // Explicit Metal ordinal 1 is unvalidated; device 0 qualifies.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano, args: ["--device", "1"]}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"], "unvalidated_device");

        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano, args: ["--device", "0"]}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, metal()).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);

        // CUDA: Ampere/Ada (sm_86/sm_89), Blackwell 0 and DGX Spark GB10 (sm_121a) qualify; the selected
        // ordinal's compute capability decides. An unsupported architecture is unvalidated and skips attachment.
        let yaml = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml, host(false, &[Some((12, 0)), Some((8, 6))], Some("0"))).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        let reg = inspect_yaml(base, yaml, host(false, &[Some((12, 0)), Some((8, 6))], Some("1"))).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        let reg = inspect_yaml(base, yaml, host(false, &[Some((8, 6))], None)).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        let reg = inspect_yaml(base, yaml, host(false, &[Some((12, 1))], None)).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["supported"], true);
        let yaml_d0 = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano, args: ["--device", "0"]}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
"#;
        let reg = inspect_yaml(base, yaml_d0, host(false, &[Some((7, 5))], None)).unwrap();
        assert_eq!(reg.entries["cohere"].cold["capabilities"]["audio_diarization"]["reason"], "unvalidated_device");
        assert!(!reg.entries["cohere"].argv.iter().any(|a| a == "--diarizer"));

        // Invalid attach_to filters are configuration errors, not silent skips.
        let mut cfg = cfg.clone();
        cfg.groups.get_mut("audio").unwrap().diarizer.as_mut().unwrap().attach_to =
            Some(vec!["cohere".to_string(), "cohere".to_string()]);
        let err = Registry::inspect_with_devices(cfg.clone(), metal()).unwrap_err().to_string();
        assert!(err.contains("diarizer.attach_to") && err.contains("duplicate"), "{err}");
        assert!(err.contains("cohere"), "{err}");

        let mut cfg = cfg.clone();
        cfg.groups.get_mut("audio").unwrap().diarizer.as_mut().unwrap().attach_to = Some(vec!["qwen4".to_string()]);
        let err = Registry::inspect_with_devices(cfg.clone(), metal()).unwrap_err().to_string();
        assert!(err.contains("diarizer.attach_to") && err.contains("qwen4"), "{err}");
        assert!(err.contains("not in this group"), "{err}");

        let mut cfg = cfg.clone();
        cfg.groups.get_mut("audio").unwrap().diarizer.as_mut().unwrap().attach_to = Some(vec!["tts".to_string()]);
        let err = Registry::inspect_with_devices(cfg.clone(), metal()).unwrap_err().to_string();
        assert!(err.contains("diarizer.attach_to") && err.contains("tts"), "{err}");
        assert!(err.contains("not an ASR model"), "{err}");

        // A missing or non-diarizer checkpoint path is an error.
        let mut cfg = cfg.clone();
        cfg.groups.get_mut("audio").unwrap().diarizer.as_mut().unwrap().path = base.join("models/missing-diarizer");
        let err = Registry::inspect_with_devices(cfg.clone(), metal()).unwrap_err().to_string();
        assert!(err.contains("groups.audio.diarizer.path") && err.contains("missing-diarizer"), "{err}");

        let mut cfg = cfg;
        cfg.groups.get_mut("audio").unwrap().diarizer.as_mut().unwrap().path =
            base.join("models/cohere-transcribe-2.0-nano");
        let err = Registry::inspect_with_devices(cfg, metal()).unwrap_err().to_string();
        assert!(err.contains("groups.audio.diarizer.path"), "{err}");
    }

    #[test]
    fn inspect_model_accepts_tinyasr_dir_and_single_tzf_file() {
        let dir = tempfile::tempdir().unwrap();
        let pack_dir = dir.path().join("tinyasr");
        std::fs::create_dir_all(&pack_dir).unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(b"TZF3");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&7u16.to_le_bytes());
        buf.extend_from_slice(b"n_langs");
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        for (i, l) in ["en", "de"].iter().enumerate() {
            let k = format!("lang.{i}");
            buf.extend_from_slice(&(k.len() as u16).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&(l.len() as u16).to_le_bytes());
            buf.extend_from_slice(l.as_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let file = pack_dir.join("en-de.tzf");
        std::fs::write(&file, &buf).unwrap();

        let yaml = format!(
            "models:\n  tiny_dir:\n    path: {}\n  tiny_file:\n    path: {}\ngroups:\n  audio:\n    models: [tiny_dir, tiny_file]\n",
            pack_dir.display(),
            file.display()
        );
        let reg = inspect_yaml(dir.path(), &yaml, host(true, &[], None)).unwrap();
        assert_eq!(reg.entries.len(), 2);
        for id in ["tiny_dir", "tiny_file"] {
            let surfaces = reg.entries[id].cold["surfaces"].as_array().unwrap();
            assert!(surfaces.iter().any(|s| s == "audio/transcriptions"), "{id}: {surfaces:?}");
        }
    }

    #[test]
    fn registry_validates_peer_by_model_kind() {
        let (dir, _cfg) = fixtures::demo();
        let base = dir.path();

        // TP=2-capable LLM (qwen4) accepts `--peer`.
        let ok_yaml = r#"
models:
  qwen4: {path: ./models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf, ctx: 8192, args: ["--peer", "sparky2"]}
groups:
  g: {models: [qwen4]}
"#;
        let reg = inspect_yaml(base, ok_yaml, host(false, &[Some((12, 1))], None)).unwrap();
        assert!(reg.entries["qwen4"].argv.windows(2).any(|w| w == ["--peer", "sparky2"]));

        // Single-node models (decision, ASR, TTS, speaker, hunyuan-dense) must reject `--peer`.
        for (name, path, expect) in [
            ("decision", fixtures::DECISION_GGUF, "decision"),
            ("asr", "./models/cohere-transcribe-2.0-nano", "CUDA TP=2 LLM"),
            ("tts", "./models/Qwen3-TTS-12Hz-0.6B-CustomVoice", "CUDA TP=2 LLM"),
            ("speaker", fixtures::SPEAKER_DIR, "CUDA TP=2 LLM"),
            ("hunyuan", "./models/Hy-MT3-1.8B-Q4_K_M.gguf", "Hunyuan"),
        ] {
            let yaml = format!(
                "models:\n  m: {{path: {path}, args: [\"--peer\", \"sparky2\"]}}\ngroups:\n  g: {{models: [m]}}\n"
            );
            let err = inspect_yaml(base, &yaml, host(false, &[Some((12, 1))], None))
                .unwrap_err()
                .to_string();
            assert!(err.contains("--peer") && err.contains(expect), "{name}: unexpected error {err}");
        }
    }

    #[test]
    fn pplx_decider_v4_gguf_and_hf_dir_resolve_as_decision() {
        let dir = tempfile::tempdir().unwrap();
        let gguf_p = dir.path().join("pplx-v4.gguf");
        fixtures::write_gguf(
            &gguf_p,
            &[
                ("general.architecture", fixtures::GgufVal::Str("qwen35")),
                ("qwen35.decision.type", fixtures::GgufVal::Str("pplx-decider-v4")),
                ("qwen35.context_length", fixtures::GgufVal::U32(262_144)),
            ],
        );

        // Finding #7: community non-causal qwen35 GGUF with readout.weight (no qwen35.decision.type)
        let gguf_comm = dir.path().join("pplx-v4-comm.gguf");
        {
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor: readout.weight
            hdr.extend_from_slice(&3u64.to_le_bytes()); // 3 kvs
            let put_s = |v: &mut Vec<u8>, s: &str| {
                v.extend_from_slice(&(s.len() as u64).to_le_bytes());
                v.extend_from_slice(s.as_bytes());
            };
            put_s(&mut hdr, "general.architecture");
            hdr.extend_from_slice(&8u32.to_le_bytes());
            put_s(&mut hdr, "qwen35");
            put_s(&mut hdr, "qwen35.attention.causal");
            hdr.extend_from_slice(&7u32.to_le_bytes());
            hdr.push(0);
            put_s(&mut hdr, "qwen35.context_length");
            hdr.extend_from_slice(&4u32.to_le_bytes());
            hdr.extend_from_slice(&262_144u32.to_le_bytes());
            // tensor descriptor: readout.weight [8, 4] F32
            put_s(&mut hdr, "readout.weight");
            hdr.extend_from_slice(&2u32.to_le_bytes());
            hdr.extend_from_slice(&8u64.to_le_bytes());
            hdr.extend_from_slice(&4u64.to_le_bytes());
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&0u64.to_le_bytes());
            while hdr.len() % 32 != 0 { hdr.push(0); }
            hdr.extend_from_slice(&vec![0u8; 8 * 4 * 4]);
            std::fs::write(&gguf_comm, hdr).unwrap();
        }

        let hf_dir = dir.path().join("pplx-v4-hf");
        std::fs::create_dir_all(&hf_dir).unwrap();
        std::fs::write(
            hf_dir.join("config.json"),
            r#"{"model_type":"qwen3_5","text_config":{"max_position_embeddings":262144}}"#,
        )
        .unwrap();
        std::fs::write(hf_dir.join("decision_config.json"), r#"{"temperature":1.226388}"#).unwrap();
        std::fs::write(
            hf_dir.join("joint_config.json"),
            r#"{"version":4,"template":"joint-chunked-readout-v1"}"#,
        )
        .unwrap();
        std::fs::write(hf_dir.join("readout.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();

        let yaml = format!(
            "models:\n  p_gguf: {{path: {}}}\n  p_comm: {{path: {}}}\n  p_hf: {{path: {}, args: [\"--quant\", \"q8_0\"]}}\ngroups:\n  g: {{models: [p_gguf, p_comm, p_hf]}}\n",
            gguf_p.display(),
            gguf_comm.display(),
            hf_dir.display()
        );
        let reg = inspect_yaml(dir.path(), &yaml, host(true, &[], None)).unwrap();
        for id in ["p_gguf", "p_comm", "p_hf"] {
            let surfaces = reg.entries[id].cold["surfaces"].as_array().unwrap();
            assert_eq!(surfaces, &vec![serde_json::json!("decisions"), serde_json::json!("systemone")]);
        }

        // Nemotron-3.5-Decision HF safetensors directory resolves cold as Decision
        let nd_hf = dir.path().join("nemotron-decision-hf");
        std::fs::create_dir_all(&nd_hf).unwrap();
        std::fs::write(
            nd_hf.join("config.json"),
            r#"{"architectures":["NemotronForDecision"],"model_type":"ministral3","is_causal":false,"hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"vocab_size":64,"max_position_embeddings":262144,"model_max_length":131072}"#,
        )
        .unwrap();
        std::fs::write(nd_hf.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(nd_hf.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
        let yaml_nd = format!(
            "models:\n  nd_hf: {{path: {}, args: [\"--quant\", \"q4_1\"]}}\ngroups:\n  g: {{models: [nd_hf]}}\n",
            nd_hf.display()
        );
        let reg_nd = inspect_yaml(dir.path(), &yaml_nd, host(true, &[], None)).unwrap();
        assert_eq!(
            reg_nd.entries["nd_hf"].cold["surfaces"],
            serde_json::json!(["decisions", "systemone"])
        );
        assert_eq!(reg_nd.entries["nd_hf"].cold["vision"], false);
        assert_eq!(reg_nd.entries["nd_hf"].cold["capabilities"]["locate"]["supported"], false);
    }
}
