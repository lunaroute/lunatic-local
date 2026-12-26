//! Dory 2.0 HF checkpoint cache importer (`open_or_build_dory2_hf_cache`):
//! the `--bf16` pair and the native pair (canonical NVFP4, MXFP8 → Q8_0).
//! No GPU, no real model: every fixture is a toy HF directory.

use gguf::GgufType;
use half::bf16;
use model::dory2::{toy_hf_dequant, write_toy_dory2_hf_dir, Dory2Config, Dory2ToyOpts, ToyHfKind};
use model::dory2_hf::{dory2_hf_cache_paths, estimate_dory2_hf_budget, open_or_build_dory2_hf_cache};
use model::safetensors::{write_safetensors, Safetensors};
use quant::{dequant_row, Canonical};
use sidecar::{Entry, Sidecar};
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

/// Every test in this binary resolves the cache (which reads the process-wide
/// `LUNATIC_QSC_CACHE_DIR`), so they run one at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// One layer of kind `M` (GDP), every key `hf_metadata` reads.
const MINIMAL_CONFIG: &str = r#"{
  "model_type": "dory2",
  "architectures": ["Dory2ForCausalLM"],
  "num_hidden_layers": 1,
  "max_position_embeddings": 4096,
  "hidden_size": 128,
  "intermediate_size": 256,
  "num_attention_heads": 6,
  "num_key_value_heads": 2,
  "head_dim": 16,
  "rms_norm_eps": 1e-5,
  "n_input_layers": 1,
  "n_recurrent_layers": 0,
  "n_output_layers": 0,
  "n_recurrent_loops": 1,
  "recurrent_kv_cache_mode": "per_loop",
  "loop_conditioning_hidden_size": 16,
  "loop_conditioning_max_loops": 1,
  "loop_adapter_rank": 64,
  "loop_input_mixing": true,
  "linear_conv_kernel_dim": 4,
  "linear_num_value_heads": 24,
  "linear_value_head_dim": 4,
  "linear_key_head_dim": 8,
  "linear_num_key_heads": 2,
  "linear_num_householder": 3,
  "eos_token_id": 11,
  "vocab_size": 2
}"#;

fn minimal_dir(tensors: &[(&str, &str, &[usize], &[u8])]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), MINIMAL_CONFIG).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"model":{"vocab":{"a":0,"b":1}}}"#).unwrap();
    write_safetensors(&dir.path().join("model.safetensors"), tensors).unwrap();
    dir
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect()
}

fn sidecar_f32(codes: &[u8]) -> Vec<f32> {
    codes.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
}

fn mtime(path: &Path) -> std::time::SystemTime {
    std::fs::metadata(path).unwrap().modified().unwrap()
}

/// Every big matrix a mix of all three source formats; the conditioning set
/// (and the 16-wide matrices) stay BF16.
fn toy_kind(name: &str) -> ToyHfKind {
    match name {
        "blk.0.attn_q.weight"
        | "blk.0.attn_v.weight"
        | "blk.0.ssm_alpha.weight"
        | "blk.0.ssm_beta.weight"
        | "blk.14.loop_adapter_down.weight"
        | "blk.14.loop_adapter_up.weight" => ToyHfKind::Nvfp4,
        "blk.0.attn_k.weight" | "blk.0.ssm_out.weight" | "blk.1.ffn_up.weight" | "blk.1.ffn_down.weight"
        | "blk.5.attn_q.weight" | "blk.5.attn_k.weight" | "blk.5.attn_v.weight" | "blk.5.attn_output.weight"
        | "output.weight" | "loop_cond_up.weight" => ToyHfKind::Mxfp8,
        _ => ToyHfKind::Bf16,
    }
}

#[test]
fn bf16_cache_matches_the_toy_config() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 5, logit_bias: None }, &toy_kind).unwrap();

    let (g, sc) = open_or_build_dory2_hf_cache(dir.path(), true).unwrap();

    let got = Dory2Config::from_gguf(&g).unwrap();
    assert_eq!(got.n_embd, 128);
    assert_eq!(got.n_ff, 256);
    assert_eq!(got.layers, cfg.layers);
    assert_eq!(got.eos_ids, cfg.eos_ids);
    assert_eq!(format!("{got:?}"), format!("{cfg:?}"));

    // The fingerprint is recorded so the next open can detect a stale cache.
    let fp = g.meta.get_str("lunatic.hf_fingerprint").expect("lunatic.hf_fingerprint");
    assert_eq!(fp.len(), 64, "{fp}");

    // Every sidecar entry is BF16; the engine reads only the matrices `MatW::upload` takes.
    let entries = sc.tensors();
    assert!(!entries.is_empty());
    for e in entries {
        assert_eq!(e.canonical, Canonical::Bf16, "{}", e.name);
    }
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
        "blk.1.ffn_up.weight",
        "blk.1.ffn_down.weight",
        "blk.5.attn_q.weight",
        "blk.5.attn_k.weight",
        "blk.5.attn_v.weight",
        "blk.5.attn_output.weight",
        "blk.14.loop_adapter_down.weight",
        "blk.14.loop_adapter_up.weight",
        "state_update.weight",
        "output.weight",
    ] {
        assert!(sc.tensor(name).is_some(), "missing sidecar entry {name}");
    }
    assert!(sc.tensor("loop_entry_gamma.weight").is_none(), "conditioning set is a GGUF payload");
    assert!(sc.tensor("token_embd.weight").is_none(), "token_embd is a GGUF payload");

    // The embedding and the conditioning set stay real GGUF payloads.
    assert_eq!(g.tensor_bytes("token_embd.weight").unwrap().len(), 288 * 128 * 2);
    let cond = g.tensor_bytes("loop_entry_gamma.weight").unwrap();
    assert_eq!(cond.len(), 128 * 16 * 2);

    // Values: NVFP4, MXFP8 and BF16 sources all dequantize to the reference decoder's f32.
    for (gguf, hf) in [
        ("blk.0.attn_q.weight", "model.layers.0.mixer.q_proj"),
        ("blk.0.attn_k.weight", "model.layers.0.mixer.k_proj"),
        ("blk.0.attn_gate.weight", "model.layers.0.mixer.z_proj"),
        ("blk.1.ffn_down.weight", "model.layers.1.mixer.down_proj"),
        ("blk.14.loop_adapter_down.weight", "model.layers.14.loop_conditioning.down_proj"),
        ("output.weight", "lm_head"),
    ] {
        let (_, want) = toy_hf_dequant(dir.path(), hf).unwrap();
        assert!(want.iter().any(|&v| v != 0.0), "{hf} is all zero");
        let e = sc.tensor(gguf).unwrap();
        let got = sidecar_f32(sc.codes(e));
        assert_eq!(got.len(), want.len(), "{gguf}");
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-2 * w.abs() + 1e-3,
                "{gguf}[{i}]: got {g}, want {w}"
            );
        }
    }
}

#[test]
fn cache_reuses_and_rebuilds() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 1, logit_bias: None }, &|_| ToyHfKind::Bf16).unwrap();
    let (_, qsc) = dory2_hf_cache_paths(dir.path(), true).unwrap();

    open_or_build_dory2_hf_cache(dir.path(), true).unwrap();
    let first = mtime(&qsc);
    open_or_build_dory2_hf_cache(dir.path(), true).unwrap();
    assert_eq!(mtime(&qsc), first, "a second open rebuilt the cache");

    let cfg = dir.path().join("config.json");
    let mut raw = std::fs::read_to_string(&cfg).unwrap();
    raw.push(' ');
    std::fs::write(&cfg, raw).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    open_or_build_dory2_hf_cache(dir.path(), true).unwrap();
    assert_ne!(mtime(&qsc), first, "a config.json edit did not rebuild the cache");
}

#[test]
fn cache_goes_to_override_when_dir_is_unused() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 2, logit_bias: None }, &|_| ToyHfKind::Bf16).unwrap();

    unsafe { std::env::set_var("LUNATIC_QSC_CACHE_DIR", cache.path()) };
    let paths = dory2_hf_cache_paths(dir.path(), true);
    let built = open_or_build_dory2_hf_cache(dir.path(), true);
    unsafe { std::env::remove_var("LUNATIC_QSC_CACHE_DIR") };

    let (gguf_path, qsc_path) = paths.unwrap();
    built.unwrap();
    for p in [&gguf_path, &qsc_path] {
        assert!(p.starts_with(cache.path()), "{} is not under the override", p.display());
        assert!(p.is_file(), "{} was not written", p.display());
    }
    let cache_dir = gguf_path.parent().unwrap();
    for entry in std::fs::read_dir(cache_dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".tmp"), "leftover temp file {name}");
    }
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.starts_with(".lunatic-"), "wrote {name} into the checkpoint dir");
    }
}

#[test]
fn odd_width_and_unknown_dtype_are_errors() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // A matrix width that is not a multiple of 32.
    let dir = minimal_dir(&[(
        "model.layers.0.mixer.up_proj.weight",
        "BF16",
        &[8, 40],
        &vec![0u8; 8 * 40 * 2],
    )]);
    let err = open_or_build_dory2_hf_cache(dir.path(), true).err().expect("expected an error").to_string();
    assert!(err.contains("model.layers.0.mixer.up_proj.weight"), "{err}");
    assert!(err.contains("40"), "{err}");

    // An unexpected matrix dtype.
    let dir = minimal_dir(&[(
        "model.layers.0.mixer.up_proj.weight",
        "I8",
        &[8, 32],
        &vec![0u8; 8 * 32],
    )]);
    let err = open_or_build_dory2_hf_cache(dir.path(), true).err().expect("expected an error").to_string();
    assert!(err.contains("model.layers.0.mixer.up_proj.weight"), "{err}");
    assert!(err.contains("I8"), "{err}");
}

#[test]
fn conv1d_keeps_the_hf_flat_order_under_kcd_dims() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // HF `[cd, 1, K]` flat `c*K + k` → GGUF `[K, cd]` dims, values copied verbatim (the
    // official GGUF keeps the channel-major order).
    let (cd, k) = (4usize, 3usize);
    let vals: Vec<f32> = (0..cd * k).map(|i| i as f32).collect();
    let conv = bf16_bytes(&vals);
    let dir = minimal_dir(&[
        ("model.layers.0.mixer.conv1d.weight", "BF16", &[cd, 1, k], &conv),
        // `a_proj` names the layer kind (`M`).
        ("model.layers.0.mixer.a_proj.weight", "BF16", &[8, 32], &vec![0u8; 8 * 32 * 2]),
    ]);
    let (g, _sc) = open_or_build_dory2_hf_cache(dir.path(), true).unwrap();

    let t = g.tensors.iter().find(|t| t.name == "blk.0.ssm_conv1d.weight").expect("blk.0.ssm_conv1d.weight");
    assert_eq!(t.dims, vec![k as u64, cd as u64]);
    let got = sidecar_f32(g.tensor_bytes("blk.0.ssm_conv1d.weight").unwrap());
    assert_eq!(got, vals);
}

#[test]
fn nvfp4_scale_2_accepts_a_zero_dim_scalar() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 8x32 NVFP4 matrix whose E4M3 scales are 1.0 and whose global scale is a 0-dim `[]` scalar.
    let codes = vec![0x22u8; 8 * 16];
    let scales = vec![0x38u8; 8 * 2];
    let s2 = 1.0f32.to_le_bytes();
    let dir = minimal_dir(&[
        ("model.layers.0.mixer.a_proj.weight", "U8", &[8, 16], &codes),
        ("model.layers.0.mixer.a_proj.weight_scale", "F8_E4M3", &[8, 2], &scales),
        ("model.layers.0.mixer.a_proj.weight_scale_2", "F32", &[], &s2),
    ]);
    let (_g, sc) = open_or_build_dory2_hf_cache(dir.path(), true).unwrap();
    let e = sc.tensor("blk.0.ssm_alpha.weight").expect("blk.0.ssm_alpha.weight");
    assert_eq!(e.dims, vec![32, 8]);
    assert!(sidecar_f32(sc.codes(e)).iter().all(|&v| v == 1.0));
}

/// Native-friendly toy: every matrix whose stored width is a multiple of 64
/// (d 128, ff 256, rank 64) is NVFP4; the 96-wide `ssm_out` / `attn_output`
/// and the 16/32-wide conditioning matrices stay BF16.
fn nvfp4_where_wide(name: &str) -> ToyHfKind {
    const BF16: &[&str] = &[
        "attn_output.weight",
        "ssm_out.weight",
        "loop_adapter_gate.weight",
        "loop_gamma.weight",
        "loop_beta.weight",
        "loop_gate.weight",
        "loop_cond_up.weight",
        "loop_cond_down.weight",
        "loop_entry_gamma.weight",
        "loop_entry_beta.weight",
        "loop_exit_gate.weight",
        "loop_input_mix.weight",
    ];
    if BF16.iter().any(|s| name.ends_with(s)) {
        ToyHfKind::Bf16
    } else {
        ToyHfKind::Nvfp4
    }
}

#[test]
fn budget_sums_the_headers() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 4, logit_bias: None }, &nvfp4_where_wide).unwrap();

    // `--bf16`: the cache holds every tensor as BF16, so the weight figure is
    // the bytes it stores.
    let bf16 = estimate_dory2_hf_budget(dir.path(), 4096, true).unwrap();
    assert!(!bf16.nvfp4);
    let (g, sc) = open_or_build_dory2_hf_cache(dir.path(), true).unwrap();
    let stored: u64 = sc.tensors().iter().map(|e| e.codes_len).sum::<u64>()
        + g.tensors.iter().filter(|t| sc.tensor(&t.name).is_none()).map(|t| t.nbytes).sum::<u64>();
    assert_eq!(bf16.weights_bytes, stored);

    // Only the weight term of `dory2_memory_bytes` is replaced.
    let cfg = Dory2Config::from_gguf(&g).unwrap();
    let hf_cfg = model::dory2_hf::hf_config(dir.path()).unwrap();
    assert_eq!(format!("{hf_cfg:?}"), format!("{cfg:?}"), "hf_config matches the cache GGUF's config");
    let loops = cfg.max_loops;
    let rest = model::dory2::dory2_memory_bytes(&cfg, 4096, loops) - model::dory2::dory2_weight_bytes(&cfg);
    assert_eq!(bf16.kv_bytes + bf16.state_bytes + bf16.fixed_bytes, rest);
    assert_eq!(bf16.kv_bytes, (cfg.attn_caches(loops) * 4096 * 2 * cfg.n_head_kv * cfg.head_dim * 2) as u64);

    // Native keeps the shards' own formats: smaller, and flagged NVFP4.
    let native = estimate_dory2_hf_budget(dir.path(), 4096, false).unwrap();
    assert!(native.nvfp4);
    assert!(native.weights_bytes < bf16.weights_bytes, "{} vs {}", native.weights_bytes, bf16.weights_bytes);
    let raw = std::fs::read(dir.path().join("model.safetensors")).unwrap();
    let hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    assert_eq!(native.weights_bytes, (raw.len() - 8 - hlen) as u64, "the shards' stored bytes");
    assert_eq!(native.kv_bytes, bf16.kv_bytes);
    assert_eq!(native.fixed_bytes, bf16.fixed_bytes);

    // The native pair builds from the same toy, with one `<stem>.scale` per
    // NVFP4 sidecar entry (non-sidecar NVFP4 matrices are dequantized payloads).
    let (ng, nsc) = open_or_build_dory2_hf_cache(dir.path(), false).unwrap();
    assert_eq!(Dory2Config::from_gguf(&ng).unwrap().layers, cfg.layers);
    let scales = ng.tensors.iter().filter(|t| t.name.ends_with(".scale")).count();
    let nvfp4_entries = nsc.tensors().iter().filter(|e| e.canonical == Canonical::Nvfp4).count();
    assert!(nvfp4_entries > 0);
    assert_eq!(scales, nvfp4_entries);
}

/// Layer 0 GDP (`M`): all three source formats side by side, BF16 elsewhere.
fn three_format_kind(name: &str) -> ToyHfKind {
    match name {
        "blk.0.attn_q.weight" => ToyHfKind::Nvfp4,
        "blk.0.attn_k.weight" => ToyHfKind::Mxfp8,
        _ => ToyHfKind::Bf16,
    }
}

/// One sidecar entry decoded through `quant::dequant_row` (blocks re-interleaved
/// params + codes, as the canonical decoder takes them).
fn sidecar_decode(sc: &Sidecar, e: &Entry) -> Vec<f32> {
    let (be, bb) = (e.canonical.block_elems() as usize, e.canonical.block_bytes() as usize);
    let n_blocks = (e.dims.iter().product::<u64>() / be as u64) as usize;
    let (codes, params) = (sc.codes(e), sc.params(e));
    let (cb, pb) = (codes.len() / n_blocks, params.len() / n_blocks);
    let mut buf = Vec::with_capacity(n_blocks * bb);
    for b in 0..n_blocks {
        buf.extend_from_slice(&params[b * pb..][..pb]);
        buf.extend_from_slice(&codes[b * cb..][..cb]);
    }
    let mut out = vec![0f32; n_blocks * be];
    dequant_row(e.canonical, &buf, &mut out);
    out
}

#[test]
fn native_cache_keeps_the_three_formats() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 7, logit_bias: None }, &three_format_kind).unwrap();

    let (g, sc) = open_or_build_dory2_hf_cache(dir.path(), false).unwrap();

    for (name, want) in [
        ("blk.0.attn_q.weight", Canonical::Nvfp4),
        ("blk.0.attn_k.weight", Canonical::Q8),
        ("blk.0.attn_v.weight", Canonical::Bf16),
    ] {
        let e = sc.tensor(name).unwrap_or_else(|| panic!("missing sidecar entry {name}"));
        assert_eq!(e.canonical, want, "{name}");
    }

    // An NVFP4 matrix is header-only in the GGUF; its global scale is the F32
    // tensor `<stem>.scale` holding the source `weight_scale_2`.
    let t = g.tensors.iter().find(|t| t.name == "blk.0.attn_q.weight").unwrap();
    assert_eq!(t.ty, Some(GgufType::Nvfp4));
    let s = g.tensors.iter().find(|t| t.name == "blk.0.attn_q.scale").unwrap();
    assert_eq!(s.ty, Some(GgufType::F32));
    assert_eq!(s.dims, vec![1]);
    let raw = g.tensor_bytes("blk.0.attn_q.scale").unwrap();
    let got = f32::from_le_bytes(raw.try_into().unwrap());
    let st = Safetensors::open_dir(dir.path()).unwrap();
    let (_, s2_raw) = st.raw("model.layers.0.mixer.q_proj.weight_scale_2").unwrap();
    let want = f32::from_le_bytes(s2_raw[..4].try_into().unwrap());
    assert_eq!(got, want);
}

#[test]
fn native_nvfp4_decodes_like_the_source() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 8, logit_bias: None }, &three_format_kind).unwrap();

    let (g, sc) = open_or_build_dory2_hf_cache(dir.path(), false).unwrap();
    let e = sc.tensor("blk.0.attn_q.weight").unwrap();
    let raw = g.tensor_bytes("blk.0.attn_q.scale").unwrap();
    let scale = f32::from_le_bytes(raw.try_into().unwrap());
    let got: Vec<f32> = sidecar_decode(&sc, e).into_iter().map(|v| v * scale).collect();

    let (logical, want) = toy_hf_dequant(dir.path(), "model.layers.0.mixer.q_proj").unwrap();
    assert_eq!(logical, vec![e.dims[1] as usize, e.dims[0] as usize]);
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-6, "blk.0.attn_q.weight[{i}]: got {g}, want {w}");
    }
}

#[test]
fn native_mxfp8_q8_is_within_tolerance() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 9, logit_bias: None }, &three_format_kind).unwrap();

    let (_g, sc) = open_or_build_dory2_hf_cache(dir.path(), false).unwrap();
    let e = sc.tensor("blk.0.attn_k.weight").unwrap();
    let got = sidecar_decode(&sc, e);

    let (_logical, want) = toy_hf_dequant(dir.path(), "model.layers.0.mixer.k_proj").unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-2 * w.abs() + 1e-3, "blk.0.attn_k.weight[{i}]: got {g}, want {w}");
    }
}

#[test]
fn nvfp4_width_must_be_multiple_of_64() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Stored width 80 weights (U8 `[8, 40]`): 64-weight blocks do not divide it.
    let dir = minimal_dir(&[
        ("model.layers.0.mixer.up_proj.weight", "U8", &[8, 40], &vec![0u8; 8 * 40]),
        ("model.layers.0.mixer.up_proj.weight_scale", "F8_E4M3", &[8, 5], &vec![0u8; 8 * 5]),
        ("model.layers.0.mixer.up_proj.weight_scale_2", "F32", &[1], &1.0f32.to_le_bytes()),
    ]);
    let err = open_or_build_dory2_hf_cache(dir.path(), false).err().expect("expected an error").to_string();
    assert!(err.contains("model.layers.0.mixer.up_proj.weight"), "{err}");
    assert!(err.contains("64"), "{err}");
}

/// The payload tensors that need a convention fix-up between the HF checkpoint and the
/// GGUF: `ssm_a = -exp(A_log)` and a verbatim `ssm_conv1d` (the official GGUF keeps the
/// HF channel-major flat order under `[K, cd]` dims).
#[test]
fn payload_tensors_follow_the_gguf_conventions() {
    let _g = ENV_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 7, logit_bias: None }, &|_: &str| ToyHfKind::Bf16).unwrap();
    let (g, _sc) = open_or_build_dory2_hf_cache(dir.path(), true).unwrap();
    let hf = Safetensors::open_dir(dir.path()).unwrap();
    let a_log = hf.read_f32("model.layers.0.mixer.A_log").unwrap();
    let got: Vec<f32> = g
        .tensor_bytes("blk.0.ssm_a")
        .unwrap()
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect();
    assert_eq!(got.len(), a_log.len());
    for (i, (&x, &a)) in got.iter().zip(a_log.iter()).enumerate() {
        let want = -a.exp();
        assert!(
            (x - want).abs() <= want.abs() * 0.01 + 1e-4,
            "ssm_a[{i}] = {x}, want -exp({a}) = {want}"
        );
    }
    assert!(got.iter().all(|v| *v < 0.0), "ssm_a must be negative (a decay)");
    let (_, raw) = hf.raw("model.layers.0.mixer.conv1d.weight").unwrap();
    assert_eq!(g.tensor_bytes("blk.0.ssm_conv1d.weight").unwrap(), raw, "conv1d bytes must be copied verbatim");
}
