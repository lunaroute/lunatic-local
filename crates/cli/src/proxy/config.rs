//! Strict parsing of the machine-local proxy YAML and validation of child `serve` arguments.

use anyhow::{Context, Result, anyhow, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use yaml_rust2::{Yaml, YamlLoader};

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8080;
const DEFAULT_WAIT_TIMEOUT_S: u64 = 300;

/// `serve` options that take one following value.
const VALUE_FLAGS: &[&str] = &[
    "--slots",
    "--slot-ctx",
    "--draft",
    "--n-draft",
    "--spec-margin",
    "--spec-reject",
    "--reasoning-effort",
    "--default-temperature",
    "--mmproj",
    "--chunk",
    "--tp",
    "--pp",
    "--peer",
    "--devices",
    "--ple",
    "--sidecar",
    "--moe-stream",
    "--moe-cache-mb",
    "--moe-cache-bias",
    "--moe-profile",
    "--kv-snapshot",
    "--quant",
    "--max-pixels",
    "--locate",
    "--device",
    "--mode",
    "--max-tokens",
    "--vad-model",
    "--vad-threshold",
    "--vad-min-speech-ms",
    "--vad-min-silence-ms",
    "--vad-pad-ms",
    "--no-speech-threshold",
    "--logprob-threshold",
    "--compression-ratio-threshold",
];

/// `serve` options that take no value.
const SWITCH_FLAGS: &[&str] = &[
    "--no-draft",
    "--bf16",
    "--kv-bf16",
    "--kv-fp8",
    "--kv-q8",
    "--host-kv",
    "--no-host-kv",
    "--nvfp4-moe",
    "--no-mmproj",
    "--no-locate",
    "--ple-gpu",
    "--ple-cpu",
    "--no-moe-profile",
    "--leading-space-words",
    "--cpu",
    "--vad",
    "--no-vad",
    "--no-whisper-filter",
];

/// Options with relative paths resolved from the YAML directory. `--moe-profile` and `--kv-snapshot` are
/// outputs the child creates at shutdown, so they need not exist beforehand.
pub(crate) const PATH_FLAGS: &[&str] = &["--draft", "--ple", "--mmproj", "--locate", "--moe-profile", "--kv-snapshot", "--vad-model"];

/// `serve` treats these `--moe-profile` values as disabled instead of a path.
pub(crate) fn moe_profile_disabled(value: &str) -> bool {
    matches!(value.trim(), "0" | "off" | "false" | "none")
}

/// Options the proxy owns; a model cannot override them.
const PROXY_OWNED_FLAGS: &[&str] = &["--host", "--port", "--served-model-name", "--ctx", "--diarizer", "--speaker-model"];

#[derive(Debug, Clone)]
pub struct Config {
    pub addr: SocketAddr,
    pub default_model: Option<String>,
    pub wait: Duration,
    /// `kv_cache_dir`: directory for the per-model KV cache snapshots of `models.<id>.kv_cache`.
    pub kv_cache_dir: Option<PathBuf>,
    pub models: BTreeMap<String, Model>,
    pub groups: BTreeMap<String, Group>,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub ctx: Option<u32>,
    pub args: Vec<String>,
    /// `kv_cache: true`: the `--kv-snapshot` file the child dumps its conversation state to when the
    /// proxy stops it and reloads when it starts, so a switch back skips the cold re-prefill.
    pub kv_snapshot: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct Group {
    pub models: Vec<String>,
    pub eager: bool,
    pub pool: Option<String>,
    pub diarizer: Option<Diarizer>,
    /// `speaker_model`: Voice ID checkpoint attached to the group's diarizer-eligible ASR models.
    pub speaker_model: Option<SpeakerModel>,
}

#[derive(Debug, Clone)]
pub struct Diarizer {
    pub path: PathBuf,
    pub attach_to: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct SpeakerModel {
    pub path: PathBuf,
    pub attach_to: Option<Vec<String>>,
}

impl Config {
    pub fn read(file: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
        let absolute = std::path::absolute(file).with_context(|| format!("resolve {}", file.display()))?;
        let base = absolute.parent().context("config file has no parent directory")?;
        Config::parse(&text, base)
    }

    pub fn parse(yaml: &str, base: &Path) -> Result<Config> {
        ensure!(base.is_absolute(), "config directory must be absolute");
        let docs = YamlLoader::load_from_str(yaml).map_err(|e| anyhow!("invalid YAML: {e}"))?;
        ensure!(docs.len() == 1, "expected exactly one YAML document, found {}", docs.len());
        let root = entries(&docs[0], "top level")?;

        let host_raw = optional_string(&root, "host", "")?.unwrap_or_else(|| DEFAULT_HOST.to_string());
        let host: IpAddr = host_raw.parse().map_err(|_| anyhow!("host: invalid IP address '{host_raw}'"))?;
        let port_raw = optional_i64(&root, "port", "")?.unwrap_or(i64::from(DEFAULT_PORT));
        let port = u16::try_from(port_raw)
            .ok()
            .filter(|&p| p > 0)
            .with_context(|| format!("port: expected 1..=65535, got {port_raw}"))?;
        let addr = SocketAddr::new(host, port);

        let wait_raw = optional_i64(&root, "wait_timeout_s", "")?.unwrap_or(DEFAULT_WAIT_TIMEOUT_S as i64);
        ensure!(wait_raw > 0, "wait_timeout_s: expected a positive integer, got {wait_raw}");
        let wait = Duration::from_secs(wait_raw as u64);
        ensure!(
            Instant::now().checked_add(wait).is_some(),
            "wait_timeout_s: {wait_raw} seconds is not a representable deadline"
        );

        let kv_cache_dir = match optional_string(&root, "kv_cache_dir", "")? {
            Some(raw) => {
                ensure!(!raw.trim().is_empty(), "kv_cache_dir: must not be blank");
                Some(resolve_path(&raw, "kv_cache_dir", base)?)
            }
            None => None,
        };

        let models_node = root.get("models").context("models: required field is missing")?;
        let models_map = entries(models_node, "models")?;
        ensure!(!models_map.is_empty(), "models: must not be empty");
        let mut models = BTreeMap::new();
        for (id, node) in &models_map {
            validate_model_id(id, "models")?;
            models.insert(id.clone(), parse_model(id, node, base, kv_cache_dir.as_deref())?);
        }

        let default_model = optional_string(&root, "default_model", "")?;
        if let Some(id) = &default_model {
            validate_model_id(id, "default_model")?;
            ensure!(models.contains_key(id), "default_model: unknown model ID '{id}'");
        }

        let groups_node = root.get("groups").context("groups: required field is missing")?;
        let groups_map = entries(groups_node, "groups")?;
        ensure!(!groups_map.is_empty(), "groups: must not be empty");
        let mut groups = BTreeMap::new();
        for (id, node) in &groups_map {
            ensure!(!id.trim().is_empty(), "groups: group name must not be blank");
            groups.insert(id.clone(), parse_group(id, node, base, &models)?);
        }

        let mut owners: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (gid, group) in &groups {
            for mid in &group.models {
                owners.entry(mid.as_str()).or_default().push(gid.as_str());
            }
        }
        for model_id in models.keys() {
            match owners.get(model_id.as_str()).map(Vec::as_slice) {
                None | Some([]) => bail!("groups: model ID '{model_id}' is not assigned to any group"),
                Some([_]) => {}
                Some(gs) => {
                    bail!("groups: model ID '{model_id}' appears in more than one group ({})", gs.join(", "))
                }
            }
        }

        let mut eager_pools: BTreeMap<&str, &str> = BTreeMap::new();
        for (gid, group) in &groups {
            if group.eager {
                if let Some(pool) = &group.pool {
                    if let Some(other) = eager_pools.insert(pool.as_str(), gid.as_str()) {
                        bail!(
                            "groups.{gid}.exclusive_pool: eager groups '{other}' and '{gid}' share pool '{pool}'"
                        );
                    }
                }
            }
        }

        check_unknown(
            &root,
            &["host", "port", "default_model", "wait_timeout_s", "kv_cache_dir", "models", "groups"],
            "",
        )?;

        Ok(Config { addr, default_model, wait, kv_cache_dir, models, groups })
    }
}

fn parse_model(id: &str, node: &Yaml, base: &Path, kv_cache_dir: Option<&Path>) -> Result<Model> {
    let parent = format!("models.{id}");
    let map = entries(node, &parent)?;

    let name = optional_string(&map, "name", &parent)?.unwrap_or_else(|| id.to_string());
    let path_raw = required_string(&map, "path", &parent)?;
    let path = resolve_path(&path_raw, &format!("{parent}.path"), base)?;
    let ctx = match optional_i64(&map, "ctx", &parent)? {
        None => None,
        Some(n) => Some(
            u32::try_from(n)
                .ok()
                .filter(|&n| n > 0)
                .with_context(|| format!("{parent}.ctx: expected a positive integer, got {n}"))?,
        ),
    };
    let args = match map.get("args") {
        None => Vec::new(),
        Some(node) => {
            let mut args = string_list(node, &format!("{parent}.args"))?;
            normalize_args(&mut args, base).map_err(|e| anyhow!("{parent}.args: {e}"))?;
            args
        }
    };

    let kv_snapshot = if optional_bool(&map, "kv_cache", &parent)?.unwrap_or(false) {
        ensure!(
            !args.windows(2).any(|w| w[0] == "--kv-snapshot"),
            "{parent}.kv_cache: conflicts with args --kv-snapshot"
        );
        Some(crate::kv_snapshot_file(
            kv_cache_dir.with_context(|| format!("{parent}.kv_cache: needs kv_cache_dir"))?,
            id,
        ))
    } else {
        None
    };

    check_unknown(&map, &["name", "path", "ctx", "args", "kv_cache"], &parent)?;
    Ok(Model { name, path, ctx, args, kv_snapshot })
}

fn parse_group(
    id: &str,
    node: &Yaml,
    base: &Path,
    models: &BTreeMap<String, Model>,
) -> Result<Group> {
    let parent = format!("groups.{id}");
    let map = entries(node, &parent)?;

    let models_field = format!("{parent}.models");
    let models_node = map.get("models").with_context(|| format!("{models_field}: required field is missing"))?;
    let group_models = string_list(models_node, &models_field)?;
    ensure!(!group_models.is_empty(), "{models_field}: must not be empty");
    let mut seen = BTreeSet::new();
    for mid in &group_models {
        validate_model_id(mid, &models_field)?;
        ensure!(models.contains_key(mid), "{models_field}: unknown model ID '{mid}'");
        ensure!(seen.insert(mid.as_str()), "{models_field}: duplicate model ID '{mid}'");
    }

    let eager = match optional_string(&map, "startup", &parent)?.as_deref() {
        None | Some("lazy") => false,
        Some("eager") => true,
        Some(other) => bail!("{parent}.startup: expected 'lazy' or 'eager', got '{other}'"),
    };

    let pool = match optional_string(&map, "exclusive_pool", &parent)? {
        None => None,
        Some(pool) => {
            ensure!(!pool.trim().is_empty(), "{parent}.exclusive_pool: must not be blank");
            Some(pool)
        }
    };

    let diarizer = match map.get("diarizer") {
        None => None,
        Some(node) => Some(parse_diarizer(&format!("{parent}.diarizer"), node, base, &group_models)?),
    };
    let speaker_model = match map.get("speaker_model") {
        None => None,
        Some(node) => Some(parse_speaker_model(&format!("{parent}.speaker_model"), node, base, &group_models)?),
    };

    check_unknown(&map, &["models", "startup", "exclusive_pool", "diarizer", "speaker_model"], &parent)?;
    Ok(Group { models: group_models, eager, pool, diarizer, speaker_model })
}

fn parse_diarizer(field: &str, node: &Yaml, base: &Path, group_models: &[String]) -> Result<Diarizer> {
    let (path, attach_to) = parse_attached(field, node, base, group_models)?;
    Ok(Diarizer { path, attach_to })
}

fn parse_speaker_model(field: &str, node: &Yaml, base: &Path, group_models: &[String]) -> Result<SpeakerModel> {
    let (path, attach_to) = parse_attached(field, node, base, group_models)?;
    Ok(SpeakerModel { path, attach_to })
}

/// Parse a `{ path, attach_to? }` group attachment (shared by `diarizer:` and `speaker_model:`).
fn parse_attached(field: &str, node: &Yaml, base: &Path, group_models: &[String]) -> Result<(PathBuf, Option<Vec<String>>)> {
    let map = entries(node, field)?;

    let path_raw = required_string(&map, "path", field)?;
    let path = resolve_path(&path_raw, &format!("{field}.path"), base)?;

    let attach_to = match map.get("attach_to") {
        None => None,
        Some(node) => {
            let attach_field = format!("{field}.attach_to");
            let ids = string_list(node, &attach_field)?;
            ensure!(!ids.is_empty(), "{attach_field}: must not be empty");
            let mut seen = BTreeSet::new();
            for id in &ids {
                validate_model_id(id, &attach_field)?;
                ensure!(
                    group_models.contains(id),
                    "{attach_field}: model ID '{id}' is not in this group"
                );
                ensure!(seen.insert(id.as_str()), "{attach_field}: duplicate model ID '{id}'");
            }
            Some(ids)
        }
    };

    check_unknown(&map, &["path", "attach_to"], field)?;
    Ok((path, attach_to))
}

/// Validate child `serve` arguments and resolve relative paths from `base`.
pub fn normalize_args(args: &mut [String], base: &Path) -> Result<()> {
    let mut seen = BTreeSet::new();
    let mut peer_val: Option<String> = None;
    let mut tp_val: Option<String> = None;
    let mut pp_val: Option<String> = None;
    let mut slots_val: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        if PROXY_OWNED_FLAGS.contains(&flag.as_str()) {
            bail!("args: '{flag}' is set by the proxy and cannot appear in model args");
        }
        if SWITCH_FLAGS.contains(&flag.as_str()) {
            ensure!(seen.insert(flag.clone()), "args: duplicate flag '{flag}'");
            i += 1;
            continue;
        }
        if VALUE_FLAGS.contains(&flag.as_str()) {
            ensure!(seen.insert(flag.clone()), "args: duplicate flag '{flag}'");
            let Some(value) = args.get(i + 1) else {
                bail!("args: '{flag}' requires a value");
            };
            ensure!(!value.is_empty(), "args: '{flag}' requires a non-empty value");
            let signed_num = flag == "--logprob-threshold"
                && value.parse::<f32>().is_ok_and(|v| v.is_finite() && v <= 0.0);
            ensure!(
                !value.starts_with('-') || signed_num,
                "args: '{flag}' requires a value, got flag-like '{value}'"
            );
            match flag.as_str() {
                "--peer" => peer_val = Some(value.clone()),
                "--tp" => tp_val = Some(value.clone()),
                "--pp" => pp_val = Some(value.clone()),
                "--slots" => slots_val = Some(value.clone()),
                "--slot-ctx" => {
                    let n: u32 = value.parse().map_err(|_| {
                        anyhow!("args: '--slot-ctx' requires a positive integer (got '{value}')")
                    })?;
                    ensure!(n > 0, "args: '--slot-ctx' must be > 0 (got 0)");
                }
                _ => {}
            }
            if PATH_FLAGS.contains(&flag.as_str()) && !(flag == "--moe-profile" && moe_profile_disabled(value)) {
                args[i + 1] = base.join(&*value).to_string_lossy().into_owned();
            }
            i += 2;
            continue;
        }
        bail!("args: unsupported argument '{flag}'");
    }
    ensure!(
        !(seen.contains("--host-kv") && seen.contains("--no-host-kv")),
        "args: '--host-kv' and '--no-host-kv' cannot both be set"
    );
    ensure!(
        !(seen.contains("--locate") && seen.contains("--no-locate")),
        "args: '--locate' and '--no-locate' cannot both be set"
    );
    if let Some(peer) = peer_val.as_deref() {
        validate_peer_value(peer)?;
        ensure!(
            !seen.contains("--cpu"),
            "args: '--peer' requires CUDA GPUs and cannot be combined with '--cpu'"
        );
        if let Some(tp) = tp_val.as_deref() {
            let n: u32 = tp
                .parse()
                .map_err(|_| anyhow!("args: '--peer' requires --tp 2 (got --tp '{tp}')"))?;
            ensure!(n == 2, "args: '--peer' requires --tp 2 (got --tp {n})");
        }
        if let Some(pp) = pp_val.as_deref() {
            let n: u32 = pp
                .parse()
                .map_err(|_| anyhow!("args: '--peer' requires --pp 1 (got --pp '{pp}')"))?;
            ensure!(
                n == 1,
                "args: '--peer' does not support pipeline parallelism (--pp {n}); only --pp 1 --tp 2 is supported"
            );
        }
        if let Some(slots) = slots_val.as_deref() {
            let n: u32 = slots
                .parse()
                .map_err(|_| anyhow!("args: '--peer' requires --slots 1 (got --slots '{slots}')"))?;
            ensure!(
                n == 1,
                "args: '--peer' only supports --slots 1 (got --slots {n})"
            );
        }
    }
    Ok(())
}

/// Portable syntax validation for `--peer <host[:port]>` (matching `cuda::cluster::PeerSpec::parse`
/// without requiring the `cuda` feature).
fn validate_peer_value(raw: &str) -> Result<()> {
    let s = raw.trim();
    ensure!(!s.is_empty(), "args: '--peer' requires a non-empty <host[:port]>");
    ensure!(
        !s.chars().any(char::is_whitespace),
        "args: invalid '--peer' '{s}': whitespace is not allowed"
    );
    ensure!(
        !s.starts_with('-'),
        "args: invalid '--peer' '{s}': host must not start with '-'"
    );
    if let Some(rest) = s.strip_prefix('[') {
        let (inner, after) = rest
            .split_once(']')
            .ok_or_else(|| anyhow!("args: invalid '--peer' '{s}': missing closing ']'"))?;
        ensure!(!inner.is_empty(), "args: invalid '--peer' '{s}': empty IPv6 address");
        if let Some(port_s) = after.strip_prefix(':') {
            let port: u16 = port_s
                .parse()
                .with_context(|| format!("args: invalid port in '--peer' '{s}'"))?;
            ensure!(port > 0, "args: invalid port 0 in '--peer' '{s}'");
            return Ok(());
        }
        ensure!(
            after.is_empty(),
            "args: invalid '--peer' '{s}': unexpected suffix '{after}'"
        );
        return Ok(());
    }
    if s.parse::<std::net::Ipv6Addr>().is_ok() {
        return Ok(());
    }
    if let Some((host, port_s)) = s.split_once(':') {
        ensure!(!host.is_empty(), "args: invalid '--peer' '{s}': missing host before ':'");
        ensure!(
            !port_s.contains(':'),
            "args: invalid '--peer' '{s}': wrap IPv6 addresses with ports in brackets (e.g. [::1]:29500)"
        );
        let port: u16 = port_s
            .parse()
            .with_context(|| format!("args: invalid port in '--peer' '{s}'"))?;
        ensure!(port > 0, "args: invalid port 0 in '--peer' '{s}'");
    }
    Ok(())
}

fn validate_model_id(id: &str, field: &str) -> Result<()> {
    ensure!(!id.is_empty(), "{field}: invalid model ID '{id}'");
    ensure!(id != "default", "{field}: model ID 'default' is reserved");
    let valid = id.split('/').all(|segment| {
        let mut chars = segment.chars();
        matches!(chars.next(), Some(c) if c.is_ascii_alphanumeric())
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '+' | '-'))
    });
    ensure!(valid, "{field}: invalid model ID '{id}'");
    Ok(())
}

fn resolve_path(raw: &str, field: &str, base: &Path) -> Result<PathBuf> {
    ensure!(!raw.trim().is_empty(), "{field}: must not be blank");
    Ok(base.join(raw))
}

fn entries<'a>(node: &'a Yaml, field: &str) -> Result<BTreeMap<String, &'a Yaml>> {
    let Yaml::Hash(hash) = node else {
        bail!("{field}: expected a mapping");
    };
    let mut out = BTreeMap::new();
    for (k, v) in hash {
        let Yaml::String(key) = k else {
            bail!("{field}: mapping keys must be strings");
        };
        out.insert(key.clone(), v);
    }
    Ok(out)
}

fn check_unknown(map: &BTreeMap<String, &Yaml>, allowed: &[&str], parent: &str) -> Result<()> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            let place = if parent.is_empty() { "top level" } else { parent };
            bail!("{place}: unknown field '{key}'");
        }
    }
    Ok(())
}

fn field_path(parent: &str, key: &str) -> String {
    if parent.is_empty() { key.to_string() } else { format!("{parent}.{key}") }
}

fn optional_string(map: &BTreeMap<String, &Yaml>, key: &str, parent: &str) -> Result<Option<String>> {
    match map.get(key) {
        None => Ok(None),
        Some(Yaml::String(s)) => Ok(Some(s.clone())),
        Some(_) => bail!("{}: expected a string", field_path(parent, key)),
    }
}

fn required_string(map: &BTreeMap<String, &Yaml>, key: &str, parent: &str) -> Result<String> {
    optional_string(map, key, parent)?.with_context(|| format!("{}: required field is missing", field_path(parent, key)))
}

fn optional_bool(map: &BTreeMap<String, &Yaml>, key: &str, parent: &str) -> Result<Option<bool>> {
    match map.get(key) {
        None => Ok(None),
        Some(Yaml::Boolean(b)) => Ok(Some(*b)),
        Some(_) => bail!("{}: expected true or false", field_path(parent, key)),
    }
}

fn optional_i64(map: &BTreeMap<String, &Yaml>, key: &str, parent: &str) -> Result<Option<i64>> {
    match map.get(key) {
        None => Ok(None),
        Some(Yaml::Integer(n)) => Ok(Some(*n)),
        Some(_) => bail!("{}: expected an integer", field_path(parent, key)),
    }
}

fn string_list(node: &Yaml, field: &str) -> Result<Vec<String>> {
    let Yaml::Array(items) = node else {
        bail!("{field}: expected a list of strings");
    };
    items
        .iter()
        .map(|item| match item {
            Yaml::String(s) => Ok(s.clone()),
            _ => bail!("{field}: expected a list of strings"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::Config;
    use crate::proxy::EXAMPLE;
    use std::path::Path;
    use std::time::Duration;

    const BASE: &str = "/tmp/proxy-config-test";
    const OK_MODELS: &str = "  a: {path: a.gguf}\n";
    const OK_GROUPS: &str = "  g: {models: [a]}\n";

    fn doc(header: &str, models: &str, groups: &str) -> String {
        format!("{header}models:\n{models}groups:\n{groups}")
    }

    fn minimal_yaml() -> &'static str {
        "models:\n  a:\n    path: a.gguf\ngroups:\n  g:\n    models: [a]\n"
    }

    #[test]
    fn defaults_and_example() {
        let minimal = Config::parse(minimal_yaml(), Path::new(BASE)).unwrap();
        assert_eq!(minimal.addr.to_string(), "127.0.0.1:8080");
        assert_eq!(minimal.wait, Duration::from_secs(300));
        assert!(!minimal.groups["g"].eager);
        assert_eq!(minimal.default_model, None);
        assert_eq!(minimal.models["a"].name, "a");
        assert_eq!(minimal.models["a"].path, Path::new(BASE).join("a.gguf"));
        assert_eq!(minimal.models["a"].ctx, None);
        assert!(minimal.models["a"].args.is_empty());

        let custom = Config::parse(
            "host: 0.0.0.0\nport: 9000\nwait_timeout_s: 5\ndefault_model: a\nmodels:\n  a: {path: a.gguf}\ngroups:\n  g: {models: [a]}\n",
            Path::new(BASE),
        )
        .unwrap();
        assert_eq!(custom.addr.to_string(), "0.0.0.0:9000");
        assert_eq!(custom.wait, Duration::from_secs(5));
        assert_eq!(custom.default_model.as_deref(), Some("a"));

        let demo = Config::parse(EXAMPLE, Path::new(BASE)).unwrap();
        assert_eq!((demo.models.len(), demo.groups.len()), (6, 3));
        assert_eq!(demo.default_model.as_deref(), Some("qwen4"));
        assert_eq!(demo.models["qwen4"].name, "Qwen4 Coding Assistant");
        assert_eq!(demo.models["qwen4"].ctx, Some(65536));
        assert_eq!(demo.models["qwen4"].args, ["--no-draft"]);
        let kv_dir = Path::new(BASE).join("kv-cache");
        assert_eq!(demo.kv_cache_dir, Some(kv_dir.clone()));
        assert_eq!(demo.models["qwen4"].kv_snapshot, Some(kv_dir.join("qwen4.kv")));
        assert_eq!(demo.models["flint"].kv_snapshot, None);
        assert!(demo.groups["audio"].eager);
        assert!(!demo.groups["coding"].eager);
        assert_eq!(demo.groups["coding"].pool.as_deref(), Some("large"));
        assert_eq!(
            demo.groups["audio"].diarizer.as_ref().unwrap().attach_to,
            Some(vec!["cohere".to_string()])
        );
    }

    #[test]
    fn speaker_model_group_field() {
        let yaml = "models:\n  a: {path: a.gguf}\n  b: {path: b.gguf}\ngroups:\n  g:\n    models: [a, b]\n    speaker_model:\n      path: spk/ecapa\n      attach_to: [a]\n";
        let cfg = Config::parse(yaml, Path::new(BASE)).unwrap();
        let spk = cfg.groups["g"].speaker_model.as_ref().unwrap();
        assert_eq!(spk.path, Path::new(BASE).join("spk/ecapa"));
        assert_eq!(spk.attach_to, Some(vec!["a".to_string()]));

        let yaml = "models:\n  a: {path: a.gguf}\ngroups:\n  g: {models: [a], speaker_model: {path: spk/ecapa}}\n";
        let cfg = Config::parse(yaml, Path::new(BASE)).unwrap();
        let spk = cfg.groups["g"].speaker_model.as_ref().unwrap();
        assert_eq!(spk.path, Path::new(BASE).join("spk/ecapa"));
        assert_eq!(spk.attach_to, None);
    }

    #[test]
    fn relative_argv() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        let cfg = Config::parse(
            "models:\n  a:\n    path: my model/a.gguf\n    args: [\"--draft\", \"my drafts/d.gguf\"]\ngroups:\n  g:\n    models: [a]\n",
            base,
        )
        .unwrap();
        assert_eq!(cfg.models["a"].path, base.join("my model/a.gguf"));
        assert_eq!(cfg.models["a"].args, ["--draft", base.join("my drafts/d.gguf").to_str().unwrap()]);
    }

    #[test]
    fn normalizes_serve_args() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        let cfg = Config::parse(
            "models:\n  a:\n    path: a.gguf\n    args: [\"--draft\", \"my drafts/d.gguf\", \"--ple\", \"tables/p.gguf\", \"--mmproj\", \"/abs/mmproj.gguf\", \"--vad-model\", \"vad/silero.bin\", \"--vad-threshold\", \"0.45\", \"--vad-min-speech-ms\", \"80\", \"--vad-min-silence-ms\", \"300\", \"--vad-pad-ms\", \"250\", \"--vad\", \"--no-speech-threshold\", \"0.75\", \"--logprob-threshold\", \"-1.5\", \"--compression-ratio-threshold\", \"2.8\", \"--no-whisper-filter\", \"--no-draft\", \"--kv-q8\", \"--tp\", \"2\", \"--devices\", \"0,1\", \"--quant\", \"q4_1\", \"--device\", \"0\", \"--mode\", \"clean\", \"--default-temperature\", \"0.7\", \"--spec-reject\", \"off\", \"--sidecar\", \"memory\", \"--cpu\"]\ngroups:\n  g:\n    models: [a]\n",
            base,
        )
        .unwrap();
        assert_eq!(
            cfg.models["a"].args,
            [
                "--draft",
                base.join("my drafts/d.gguf").to_str().unwrap(),
                "--ple",
                base.join("tables/p.gguf").to_str().unwrap(),
                "--mmproj",
                "/abs/mmproj.gguf",
                "--vad-model",
                base.join("vad/silero.bin").to_str().unwrap(),
                "--vad-threshold",
                "0.45",
                "--vad-min-speech-ms",
                "80",
                "--vad-min-silence-ms",
                "300",
                "--vad-pad-ms",
                "250",
                "--vad",
                "--no-speech-threshold",
                "0.75",
                "--logprob-threshold",
                "-1.5",
                "--compression-ratio-threshold",
                "2.8",
                "--no-whisper-filter",
                "--no-draft",
                "--kv-q8",
                "--tp",
                "2",
                "--devices",
                "0,1",
                "--quant",
                "q4_1",
                "--device",
                "0",
                "--mode",
                "clean",
                "--default-temperature",
                "0.7",
                "--spec-reject",
                "off",
                "--sidecar",
                "memory",
                "--cpu",
            ]
        );
    }

    #[test]
    fn host_kv_flags_accepted_individually_and_rejected_together() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        for flag in ["--host-kv", "--no-host-kv"] {
            let yaml = format!(
                "models:\n  a:\n    path: a.gguf\n    args: [\"{flag}\"]\ngroups:\n  g:\n    models: [a]\n"
            );
            let cfg = Config::parse(&yaml, base).unwrap();
            assert_eq!(cfg.models["a"].args, [flag]);
        }
        let both = "models:\n  a:\n    path: a.gguf\n    args: [\"--host-kv\", \"--no-host-kv\"]\ngroups:\n  g:\n    models: [a]\n";
        let err = Config::parse(both, base).unwrap_err();
        assert!(format!("{err:#}").contains("--host-kv"));
    }

    #[test]
    fn moe_profile_sentinels_and_paths() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        for value in ["0", "off", "false", "none", " off "] {
            let yaml = format!(
                "models:\n  a:\n    path: a.gguf\n    args: [\"--moe-profile\", \"{value}\"]\ngroups:\n  g:\n    models: [a]\n"
            );
            let cfg = Config::parse(&yaml, base).unwrap();
            assert_eq!(cfg.models["a"].args, ["--moe-profile", value], "sentinel {value:?}");
        }
        for value in ["out.prof", "./off", "/abs/off"] {
            let yaml = format!(
                "models:\n  a:\n    path: a.gguf\n    args: [\"--moe-profile\", \"{value}\"]\ngroups:\n  g:\n    models: [a]\n"
            );
            let cfg = Config::parse(&yaml, base).unwrap();
            assert_eq!(
                cfg.models["a"].args,
                ["--moe-profile", base.join(value).to_str().unwrap()],
                "path {value:?}"
            );
        }
    }

    #[test]
    fn read_uses_config_directory() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_dir = dir.path().join("configs");
        std::fs::create_dir(&cfg_dir).unwrap();
        let file = cfg_dir.join("models.yaml");
        std::fs::write(
            &file,
            "models:\n  a:\n    path: a.gguf\n    args: [\"--draft\", \"drafts/d.gguf\"]\ngroups:\n  g:\n    models: [a]\n",
        )
        .unwrap();
        let cfg = Config::read(&file).unwrap();
        assert_eq!(cfg.models["a"].path, cfg_dir.join("a.gguf"));
        assert_eq!(cfg.models["a"].args, ["--draft", cfg_dir.join("drafts/d.gguf").to_str().unwrap()]);
    }

    #[test]
    fn rejects_invalid_config() {
        let cases: Vec<(&str, String, &str)> = vec![
            // Duplicate keys at each depth.
            (
                "duplicate top-level key",
                doc("host: 127.0.0.1\nhost: 127.0.0.1\n", OK_MODELS, OK_GROUPS),
                "duplicated key",
            ),
            (
                "duplicate model ID",
                doc("", "  a: {path: a.gguf}\n  a: {path: b.gguf}\n", OK_GROUPS),
                "duplicated key",
            ),
            (
                "duplicate model field",
                doc("", "  a:\n    path: a.gguf\n    path: b.gguf\n", OK_GROUPS),
                "duplicated key",
            ),
            (
                "duplicate group ID",
                doc("", OK_MODELS, "  g: {models: [a]}\n  g: {models: [a]}\n"),
                "duplicated key",
            ),
            (
                "duplicate group field",
                doc("", OK_MODELS, "  g:\n    models: [a]\n    models: [a]\n"),
                "duplicated key",
            ),
            (
                "duplicate diarizer field",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      path: d\n      path: e\n",
                ),
                "duplicated key",
            ),
            (
                "duplicate speaker_model field",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    speaker_model:\n      path: d\n      path: e\n",
                ),
                "duplicated key",
            ),
            // Documents.
            (
                "two documents",
                format!("{}---\nmodels:\n  b: {{path: b.gguf}}\n", doc("", OK_MODELS, OK_GROUPS)),
                "document",
            ),
            ("empty input", String::new(), "document"),
            // Unknown fields.
            ("unknown top-level field", doc("bogus: 1\n", OK_MODELS, OK_GROUPS), "bogus"),
            (
                "unknown model field",
                doc("", "  a:\n    path: a.gguf\n    bogus: 1\n", OK_GROUPS),
                "bogus",
            ),
            (
                "unknown group field",
                doc("", OK_MODELS, "  g:\n    models: [a]\n    bogus: 1\n"),
                "bogus",
            ),
            (
                "unknown diarizer field",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      path: d\n      bogus: 1\n",
                ),
                "bogus",
            ),
            (
                "unknown speaker_model field",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    speaker_model:\n      path: d\n      bogus: 1\n",
                ),
                "bogus",
            ),
            // Bad scalar types and missing fields.
            ("root not a mapping", "- a\n- b\n".to_string(), "mapping"),
            ("host not a string", doc("host: 123\n", OK_MODELS, OK_GROUPS), "host"),
            ("port not an integer", doc("port: \"8080\"\n", OK_MODELS, OK_GROUPS), "port"),
            (
                "timeout not an integer",
                doc("wait_timeout_s: \"300\"\n", OK_MODELS, OK_GROUPS),
                "wait_timeout_s",
            ),
            (
                "default_model not a string",
                doc("default_model: 5\n", OK_MODELS, OK_GROUPS),
                "default_model",
            ),
            (
                "models not a mapping",
                "models: []\ngroups:\n  g: {models: [a]}\n".to_string(),
                "models",
            ),
            (
                "model path not a string",
                doc("", "  a: {path: 7}\n", OK_GROUPS),
                "path",
            ),
            (
                "model name not a string",
                doc("", "  a:\n    name: 7\n    path: a.gguf\n", OK_GROUPS),
                "name",
            ),
            (
                "model ctx not an integer",
                doc("", "  a: {path: a.gguf, ctx: \"8\"}\n", OK_GROUPS),
                "ctx",
            ),
            (
                "model args not a list",
                doc("", "  a: {path: a.gguf, args: \"--no-draft\"}\n", OK_GROUPS),
                "args",
            ),
            (
                "model args item not a string",
                doc("", "  a: {path: a.gguf, args: [\"--no-draft\", 5]}\n", OK_GROUPS),
                "args",
            ),
            (
                "model path missing",
                doc("", "  a: {ctx: 8}\n", OK_GROUPS),
                "path",
            ),
            (
                "group models not a list",
                doc("", OK_MODELS, "  g: {models: a}\n"),
                "models",
            ),
            (
                "group startup not a string",
                doc("", OK_MODELS, "  g: {models: [a], startup: true}\n"),
                "startup",
            ),
            (
                "group startup invalid",
                doc("", OK_MODELS, "  g: {models: [a], startup: always}\n"),
                "startup",
            ),
            (
                "diarizer path not a string",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      path: [x]\n",
                ),
                "path",
            ),
            (
                "diarizer path missing",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      attach_to: [a]\n",
                ),
                "path",
            ),
            (
                "diarizer attach_to not a list",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      path: d\n      attach_to: a\n",
                ),
                "attach_to",
            ),
            (
                "models section missing",
                "groups:\n  g: {models: [a]}\n".to_string(),
                "models",
            ),
            (
                "groups section missing",
                "models:\n  a: {path: a.gguf}\n".to_string(),
                "groups",
            ),
            (
                "models empty",
                "models: {}\ngroups:\n  g: {models: [a]}\n".to_string(),
                "models",
            ),
            (
                "groups empty",
                "models:\n  a: {path: a.gguf}\ngroups: {}\n".to_string(),
                "groups",
            ),
            // IDs.
            (
                "empty model ID",
                doc("", "  \"\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "model ID with space",
                doc("", "  \"bad id\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "model ID double slash",
                doc("", "  \"a//b\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "model ID leading slash",
                doc("", "  \"/a\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "model ID trailing slash",
                doc("", "  \"a/\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "model ID segment leading dot",
                doc("", "  \"a/.b\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "model ID leading dash",
                doc("", "  \"-a\": {path: a.gguf}\n", OK_GROUPS),
                "invalid model ID",
            ),
            (
                "reserved model ID",
                doc("", "  default: {path: a.gguf}\n", OK_GROUPS),
                "reserved",
            ),
            (
                "invalid default_model ID",
                doc("default_model: \"bad id\"\n", OK_MODELS, OK_GROUPS),
                "invalid model ID",
            ),
            (
                "unknown default_model",
                doc("default_model: missing\n", OK_MODELS, OK_GROUPS),
                "default_model",
            ),
            (
                "group membership invalid ID",
                doc("", OK_MODELS, "  g: {models: [\"bad id\"]}\n"),
                "invalid model ID",
            ),
            (
                "blank group name",
                doc("", OK_MODELS, "  \"\": {models: [a]}\n"),
                "groups",
            ),
            (
                "blank exclusive_pool",
                doc("", OK_MODELS, "  g: {models: [a], exclusive_pool: \"  \"}\n"),
                "exclusive_pool",
            ),
            // Membership and pools.
            (
                "empty group models",
                doc("", OK_MODELS, "  g: {models: []}\n"),
                "models",
            ),
            (
                "duplicate membership in group",
                doc(
                    "",
                    "  a: {path: a.gguf}\n  b: {path: b.gguf}\n",
                    "  g: {models: [a, a]}\n",
                ),
                "duplicate",
            ),
            (
                "missing membership",
                doc(
                    "",
                    "  a: {path: a.gguf}\n  b: {path: b.gguf}\n",
                    "  g: {models: [a]}\n",
                ),
                "not assigned",
            ),
            (
                "unknown group member",
                doc("", OK_MODELS, "  g: {models: [a, missing]}\n"),
                "unknown model ID",
            ),
            (
                "model in two groups",
                doc("", OK_MODELS, "  g: {models: [a]}\n  h: {models: [a]}\n"),
                "more than one group",
            ),
            (
                "diarizer attach_to out of group",
                doc(
                    "",
                    "  a: {path: a.gguf}\n  b: {path: b.gguf}\n",
                    "  g: {models: [a]}\n  h:\n    models: [b]\n    diarizer:\n      path: d\n      attach_to: [a]\n",
                ),
                "not in this group",
            ),
            (
                "diarizer attach_to empty",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      path: d\n      attach_to: []\n",
                ),
                "attach_to",
            ),
            (
                "diarizer attach_to duplicate",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    diarizer:\n      path: d\n      attach_to: [a, a]\n",
                ),
                "duplicate",
            ),
            (
                "speaker_model path missing",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    speaker_model:\n      attach_to: [a]\n",
                ),
                "path",
            ),
            (
                "speaker_model attach_to not a list",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    speaker_model:\n      path: s\n      attach_to: a\n",
                ),
                "attach_to",
            ),
            (
                "speaker_model attach_to empty",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    speaker_model:\n      path: s\n      attach_to: []\n",
                ),
                "attach_to",
            ),
            (
                "speaker_model attach_to out of group",
                doc(
                    "",
                    "  a: {path: a.gguf}\n  b: {path: b.gguf}\n",
                    "  g: {models: [a]}\n  h:\n    models: [b]\n    speaker_model:\n      path: s\n      attach_to: [a]\n",
                ),
                "not in this group",
            ),
            (
                "speaker_model attach_to duplicate",
                doc(
                    "",
                    OK_MODELS,
                    "  g:\n    models: [a]\n    speaker_model:\n      path: s\n      attach_to: [a, a]\n",
                ),
                "duplicate",
            ),
            (
                "two eager peers",
                doc(
                    "",
                    "  a: {path: a.gguf}\n  b: {path: b.gguf}\n",
                    "  g: {models: [a], startup: eager, exclusive_pool: large}\n  h: {models: [b], startup: eager, exclusive_pool: large}\n",
                ),
                "exclusive_pool",
            ),
            // Ranges.
            ("port zero", doc("port: 0\n", OK_MODELS, OK_GROUPS), "port"),
            ("port too large", doc("port: 65536\n", OK_MODELS, OK_GROUPS), "port"),
            ("port negative", doc("port: -1\n", OK_MODELS, OK_GROUPS), "port"),
            ("port fractional", doc("port: 8080.5\n", OK_MODELS, OK_GROUPS), "port"),
            ("timeout zero", doc("wait_timeout_s: 0\n", OK_MODELS, OK_GROUPS), "wait_timeout_s"),
            ("timeout negative", doc("wait_timeout_s: -5\n", OK_MODELS, OK_GROUPS), "wait_timeout_s"),
            ("timeout fractional", doc("wait_timeout_s: 1.5\n", OK_MODELS, OK_GROUPS), "wait_timeout_s"),
            (
                "timeout unrepresentable",
                doc("wait_timeout_s: 9223372036854775807\n", OK_MODELS, OK_GROUPS),
                "wait_timeout_s",
            ),
            (
                "ctx zero",
                doc("", "  a: {path: a.gguf, ctx: 0}\n", OK_GROUPS),
                "ctx",
            ),
            (
                "ctx negative",
                doc("", "  a: {path: a.gguf, ctx: -1}\n", OK_GROUPS),
                "ctx",
            ),
            (
                "ctx too large",
                doc("", "  a: {path: a.gguf, ctx: 4294967296}\n", OK_GROUPS),
                "ctx",
            ),
            (
                "ctx fractional",
                doc("", "  a: {path: a.gguf, ctx: 1.5}\n", OK_GROUPS),
                "ctx",
            ),
            // KV cache snapshots.
            (
                "kv_cache_dir blank",
                doc("kv_cache_dir: \"  \"\n", OK_MODELS, OK_GROUPS),
                "kv_cache_dir: must not be blank",
            ),
            (
                "kv_cache without kv_cache_dir",
                doc("", "  a: {path: a.gguf, kv_cache: true}\n", OK_GROUPS),
                "models.a.kv_cache: needs kv_cache_dir",
            ),
            (
                "kv_cache not a boolean",
                doc("kv_cache_dir: kv\n", "  a: {path: a.gguf, kv_cache: yes}\n", OK_GROUPS),
                "models.a.kv_cache: expected true or false",
            ),
            (
                "kv_cache with args --kv-snapshot",
                doc(
                    "kv_cache_dir: kv\n",
                    "  a: {path: a.gguf, kv_cache: true, args: [\"--kv-snapshot\", \"x.kv\"]}\n",
                    OK_GROUPS,
                ),
                "models.a.kv_cache: conflicts with args --kv-snapshot",
            ),
            // Malformed and reserved args.
            (
                "args positional",
                doc("", "  a: {path: a.gguf, args: [extra]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args unknown flag",
                doc("", "  a: {path: a.gguf, args: [\"--bogus\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args --host",
                doc("", "  a: {path: a.gguf, args: [\"--host\", \"0.0.0.0\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args --port",
                doc("", "  a: {path: a.gguf, args: [\"--port\", \"9000\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args --served-model-name",
                doc("", "  a: {path: a.gguf, args: [\"--served-model-name\", \"x\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args --ctx",
                doc("", "  a: {path: a.gguf, args: [\"--ctx\", \"4096\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args --diarizer",
                doc("", "  a: {path: a.gguf, args: [\"--diarizer\", \"d\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args --speaker-model",
                doc("", "  a: {path: a.gguf, args: [\"--speaker-model\", \"s\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args duplicate switch",
                doc("", "  a: {path: a.gguf, args: [\"--no-draft\", \"--no-draft\"]}\n", OK_GROUPS),
                "duplicate",
            ),
            (
                "args duplicate value flag",
                doc("", "  a: {path: a.gguf, args: [\"--draft\", \"a\", \"--draft\", \"b\"]}\n", OK_GROUPS),
                "duplicate",
            ),
            (
                "args missing value",
                doc("", "  a: {path: a.gguf, args: [\"--draft\"]}\n", OK_GROUPS),
                "requires a value",
            ),
            (
                "args empty value",
                doc("", "  a: {path: a.gguf, args: [\"--draft\", \"\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args flag disguised as value",
                doc("", "  a: {path: a.gguf, args: [\"--draft\", \"--no-draft\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args help",
                doc("", "  a: {path: a.gguf, args: [\"--help\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args version",
                doc("", "  a: {path: a.gguf, args: [\"-V\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args mode flag",
                doc("", "  a: {path: a.gguf, args: [\"--stdin-jsonl\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args equals form",
                doc("", "  a: {path: a.gguf, args: [\"--draft=foo\"]}\n", OK_GROUPS),
                "args",
            ),
            (
                "args trailing positional",
                doc("", "  a: {path: a.gguf, args: [\"--no-draft\", \"extra\"]}\n", OK_GROUPS),
                "args",
            ),
        ];

        for (name, input, field) in cases {
            let err = Config::parse(&input, Path::new(BASE))
                .map_err(|e| e.to_string())
                .expect_err(name);
            assert!(err.contains(field), "{name}: expected {field:?} in {err:?}");
        }
    }

    #[test]
    fn proxy_config_accepts_peer_and_rejects_invalid_combinations() {
        // Valid `--peer` forms: bare host, host:port, explicit `--tp 2`, `--pp 1`, `--slots 1`.
        for (name, args) in [
            ("bare host", r#"["--peer", "sparky2"]"#),
            ("host:port", r#"["--peer", "192.168.100.11:29500"]"#),
            ("explicit tp 2", r#"["--peer", "sparky2", "--tp", "2"]"#),
            ("explicit tp 2 pp 1 slots 1", r#"["--peer", "sparky2", "--tp", "2", "--pp", "1", "--slots", "1"]"#),
            ("ipv6 bracketed", r#"["--peer", "[::1]:29500"]"#),
        ] {
            let yaml = doc("", &format!("  a: {{path: a.gguf, args: {args}}}\n"), OK_GROUPS);
            let cfg = Config::parse(&yaml, Path::new(BASE))
                .unwrap_or_else(|e| panic!("{name} should parse: {e}"));
            assert!(cfg.models["a"].args.iter().any(|a| a == "--peer"), "{name}");
        }

        // Invalid `--peer` combinations must fail fast with clear diagnostics.
        let bad_cases = [
            ("peer with tp 1", r#"["--peer", "sparky2", "--tp", "1"]"#, "--tp"),
            ("peer with tp 4", r#"["--peer", "sparky2", "--tp", "4"]"#, "--tp"),
            ("peer with pp 2", r#"["--peer", "sparky2", "--pp", "2"]"#, "--pp"),
            ("peer with slots 2", r#"["--peer", "sparky2", "--slots", "2"]"#, "--slots"),
            ("peer with cpu", r#"["--peer", "sparky2", "--cpu"]"#, "--cpu"),
            ("peer missing value", r#"["--peer"]"#, "requires a value"),
            ("peer whitespace", r#"["--peer", "sparky 2"]"#, "--peer"),
            ("peer port 0", r#"["--peer", "192.168.100.11:0"]"#, "--peer"),
            ("peer bad port", r#"["--peer", "192.168.100.11:abc"]"#, "--peer"),
        ];
        for (name, args, expect) in bad_cases {
            let yaml = doc("", &format!("  a: {{path: a.gguf, args: {args}}}\n"), OK_GROUPS);
            let err = Config::parse(&yaml, Path::new(BASE))
                .map_err(|e| e.to_string())
                .expect_err(name);
            assert!(
                err.contains(expect),
                "{name}: expected {expect:?} in error {err:?}"
            );
        }
    }

    #[test]
    fn proxy_config_validates_slot_ctx_flag() {
        let yaml = doc(
            "",
            "  a: {path: a.gguf, args: [\"--slots\", \"4\", \"--kv-q8\", \"--slot-ctx\", \"262144\"]}\n",
            OK_GROUPS,
        );
        let cfg = Config::parse(&yaml, Path::new(BASE)).expect("--slot-ctx 262144 should parse");
        assert!(cfg.models["a"].args.windows(2).any(|w| w == ["--slot-ctx", "262144"]));

        for (name, args, expect) in [
            ("slot-ctx zero", r#"["--slot-ctx", "0"]"#, "--slot-ctx"),
            ("slot-ctx non-numeric", r#"["--slot-ctx", "abc"]"#, "--slot-ctx"),
            ("slot-ctx missing value", r#"["--slot-ctx"]"#, "requires a value"),
            ("slot-ctx duplicate", r#"["--slot-ctx", "65536", "--slot-ctx", "131072"]"#, "duplicate"),
        ] {
            let yaml = doc("", &format!("  a: {{path: a.gguf, args: {args}}}\n"), OK_GROUPS);
            let err = Config::parse(&yaml, Path::new(BASE))
                .map_err(|e| e.to_string())
                .expect_err(name);
            assert!(
                err.contains(expect),
                "{name}: expected {expect:?} in error {err:?}"
            );
        }
    }
}
