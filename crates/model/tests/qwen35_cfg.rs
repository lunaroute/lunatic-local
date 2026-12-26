//! Pure unit tests for unified `Qwen35Config` (`qwen35` dense + `qwen35moe` MoE) and CPU oracle math.

use gguf::Gguf;
use model::qwen35::{qwen35_cpu_step, Qwen35Config, Qwen35CpuState, Qwen35Ffn};
use std::io::Write;
use tempfile::NamedTempFile;

fn write_gguf(kvs: &[(&str, u32, Vec<u8>)], tensors: &[(&str, Vec<u64>, u32, &[u8])]) -> NamedTempFile {
    let mut f = NamedTempFile::new().unwrap();
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, vty, val) in kvs {
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k.as_bytes());
        hdr.extend_from_slice(&vty.to_le_bytes());
        hdr.extend_from_slice(val);
    }
    let mut off = 0u64;
    for (name, dims, ty, data) in tensors {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        off = (off + data.len() as u64).next_multiple_of(32);
    }
    let aligned = hdr.len().next_multiple_of(32);
    hdr.resize(aligned, 0);
    f.write_all(&hdr).unwrap();
    for (_, _, _, data) in tensors {
        f.write_all(data).unwrap();
        let pad = data.len().next_multiple_of(32) - data.len();
        if pad > 0 {
            f.write_all(&vec![0u8; pad]).unwrap();
        }
    }
    f.flush().unwrap();
    f
}

fn kv_str(k: &'static str, s: &str) -> (&'static str, u32, Vec<u8>) {
    let mut b = Vec::new();
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
    (k, 8, b)
}
fn kv_u32(k: &'static str, v: u32) -> (&'static str, u32, Vec<u8>) {
    (k, 4, v.to_le_bytes().to_vec())
}
fn kv_f32(k: &'static str, v: f32) -> (&'static str, u32, Vec<u8>) {
    (k, 6, v.to_le_bytes().to_vec())
}
fn kv_bool_arr(k: &'static str, vals: &[bool]) -> (&'static str, u32, Vec<u8>) {
    let mut b = Vec::new();
    b.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL = 7
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        b.push(u8::from(v));
    }
    (k, 9, b)
}
fn kv_i32_arr(k: &'static str, vals: &[i32]) -> (&'static str, u32, Vec<u8>) {
    let mut b = Vec::new();
    b.extend_from_slice(&5u32.to_le_bytes()); // GGUF_TYPE_INT32 = 5
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    (k, 9, b)
}

#[test]
fn qwen35_dense_tied_and_no_mtp_config_and_oracle() {
    // Tiny synthetic 2-layer dense qwen35 (1 GDN + 1 full attn, tied embeddings, nextn=0, explicit recurrent_layers)
    let e = 8u64;
    let ff = 16u64;
    let vocab = 4u64;
    let hd = 4u64;
    let nh = 2u64;
    let nkv = 1u64;
    let ds = 4u64;
    let nk = 1u64;
    let nv = 2u64;
    let d_inner = ds * nv; // 8
    let conv_dim = nk * ds * 2 + d_inner; // 16
    let kvs = vec![
        kv_str("general.architecture", "qwen35"),
        kv_u32("qwen35.block_count", 2),
        kv_u32("qwen35.embedding_length", e as u32),
        kv_u32("qwen35.feed_forward_length", ff as u32),
        kv_u32("qwen35.attention.head_count", nh as u32),
        kv_u32("qwen35.attention.head_count_kv", nkv as u32),
        kv_u32("qwen35.attention.key_length", hd as u32),
        kv_u32("qwen35.attention.value_length", hd as u32),
        kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("qwen35.rope.dimension_count", 4),
        kv_f32("qwen35.rope.freq_base", 10_000_000.0),
        kv_i32_arr("qwen35.rope.dimension_sections", &[11, 11, 10, 0]),
        kv_u32("qwen35.ssm.inner_size", d_inner as u32),
        kv_u32("qwen35.ssm.state_size", ds as u32),
        kv_u32("qwen35.ssm.conv_kernel", 4),
        kv_u32("qwen35.ssm.group_count", nk as u32),
        kv_u32("qwen35.ssm.time_step_rank", nv as u32),
        kv_bool_arr("qwen35.attention.recurrent_layers", &[true, false]),
    ];
    let f32s = |n: u64, val: f32| -> Vec<u8> {
        let v: Vec<f32> = (0..n).map(|i| val * (1.0 + ((i % 5) as f32) * 0.05)).collect();
        bytemuck::cast_slice(&v).to_vec()
    };
    let tok_e = f32s(e * vocab, 0.25);
    let norm_e = f32s(e, 1.0);
    let norm_hd = f32s(hd, 1.0);
    let norm_ds = f32s(ds, 1.0);
    let w_qkv = f32s(e * conv_dim, 0.05);
    let w_gate = f32s(e * d_inner, 0.05);
    let w_conv = f32s(4 * conv_dim, 0.1);
    let w_dt = f32s(nv, 0.1);
    let w_a = f32s(nv, -0.5);
    let w_ab = f32s(e * nv, 0.05);
    let w_so = f32s(d_inner * e, 0.05);
    let w_q = f32s(e * nh * hd * 2, 0.05);
    let w_kv = f32s(e * nkv * hd, 0.05);
    let w_ao = f32s(nh * hd * e, 0.05);
    let w_gu = f32s(e * ff, 0.05);
    let w_dn = f32s(ff * e, 0.05);
    // Note: NO `output.weight` -> tests tied word embeddings fallback!
    let tensors: Vec<(&str, Vec<u64>, u32, &[u8])> = vec![
        ("token_embd.weight", vec![e, vocab], 0, &tok_e),
        ("output_norm.weight", vec![e], 0, &norm_e),
        ("blk.0.attn_norm.weight", vec![e], 0, &norm_e),
        ("blk.0.post_attention_norm.weight", vec![e], 0, &norm_e),
        ("blk.0.attn_qkv.weight", vec![e, conv_dim], 0, &w_qkv),
        ("blk.0.attn_gate.weight", vec![e, d_inner], 0, &w_gate),
        ("blk.0.ssm_conv1d.weight", vec![4, conv_dim], 0, &w_conv),
        ("blk.0.ssm_dt.bias", vec![nv], 0, &w_dt),
        ("blk.0.ssm_a", vec![nv], 0, &w_a),
        ("blk.0.ssm_alpha.weight", vec![e, nv], 0, &w_ab),
        ("blk.0.ssm_beta.weight", vec![e, nv], 0, &w_ab),
        ("blk.0.ssm_norm.weight", vec![ds], 0, &norm_ds),
        ("blk.0.ssm_out.weight", vec![d_inner, e], 0, &w_so),
        ("blk.0.ffn_gate.weight", vec![e, ff], 0, &w_gu),
        ("blk.0.ffn_up.weight", vec![e, ff], 0, &w_gu),
        ("blk.0.ffn_down.weight", vec![ff, e], 0, &w_dn),
        ("blk.1.attn_norm.weight", vec![e], 0, &norm_e),
        ("blk.1.post_attention_norm.weight", vec![e], 0, &norm_e),
        ("blk.1.attn_q.weight", vec![e, nh * hd * 2], 0, &w_q),
        ("blk.1.attn_k.weight", vec![e, nkv * hd], 0, &w_kv),
        ("blk.1.attn_v.weight", vec![e, nkv * hd], 0, &w_kv),
        ("blk.1.attn_q_norm.weight", vec![hd], 0, &norm_hd),
        ("blk.1.attn_k_norm.weight", vec![hd], 0, &norm_hd),
        ("blk.1.attn_output.weight", vec![nh * hd, e], 0, &w_ao),
        ("blk.1.ffn_gate.weight", vec![e, ff], 0, &w_gu),
        ("blk.1.ffn_up.weight", vec![e, ff], 0, &w_gu),
        ("blk.1.ffn_down.weight", vec![ff, e], 0, &w_dn),
    ];
    let f = write_gguf(&kvs, &tensors);
    let g = Gguf::open(f.path()).unwrap();
    let cfg = Qwen35Config::from_gguf(&g).unwrap();
    assert!(!cfg.is_moe());
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.output_weight_name(), "token_embd.weight");
    assert!(!cfg.has_mtp_block());
    assert_eq!(cfg.n_layer(), 2);
    assert_eq!(cfg.n_gdn(), 1);
    assert_eq!(cfg.n_attn(), 1);
    assert_eq!(cfg.vocab_size, 4);

    // Run CPU oracle for 2 positions and check finite non-trivial logits
    let mut st = Qwen35CpuState::new(&cfg);
    let l0 = qwen35_cpu_step(&g, &cfg, &mut st, 1, 0).unwrap();
    let l1 = qwen35_cpu_step(&g, &cfg, &mut st, 2, 1).unwrap();
    assert_eq!(l0.len(), 4);
    assert!(l0.iter().all(|v| v.is_finite()) && l1.iter().all(|v| v.is_finite()));
    assert!(l0.iter().any(|&v| v.abs() > 1e-4));
}

#[test]
fn qwen35moe_fused_and_split_config_parsing() {
    for fused in [false, true] {
        let kvs = vec![
            kv_str("general.architecture", "qwen35moe"),
            kv_u32("qwen35moe.block_count", 41),
            kv_u32("qwen35moe.nextn_predict_layers", 1),
            kv_u32("qwen35moe.embedding_length", 2048),
            kv_u32("qwen35moe.attention.head_count", 16),
            kv_u32("qwen35moe.attention.head_count_kv", 2),
            kv_u32("qwen35moe.attention.key_length", 256),
            kv_u32("qwen35moe.attention.value_length", 256),
            kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6),
            kv_u32("qwen35moe.rope.dimension_count", 64),
            kv_f32("qwen35moe.rope.freq_base", 10_000_000.0),
            kv_i32_arr("qwen35moe.rope.dimension_sections", &[11, 11, 10, 0]),
            kv_u32("qwen35moe.expert_count", 256),
            kv_u32("qwen35moe.expert_used_count", 8),
            kv_u32("qwen35moe.expert_feed_forward_length", 512),
            kv_u32("qwen35moe.expert_shared_feed_forward_length", 512),
            kv_u32("qwen35moe.ssm.inner_size", 4096),
            kv_u32("qwen35moe.ssm.state_size", 128),
            kv_u32("qwen35moe.ssm.conv_kernel", 4),
            kv_u32("qwen35moe.ssm.group_count", 16),
            kv_u32("qwen35moe.ssm.time_step_rank", 32),
            kv_u32("qwen35moe.full_attention_interval", 4),
        ];
        let dummy = vec![0u8; 32];
        let mut tensors: Vec<(&str, Vec<u64>, u32, &[u8])> = vec![
            ("token_embd.weight", vec![2048, 248320], 0, &dummy),
            ("output.weight", vec![2048, 248320], 0, &dummy),
        ];
        if fused {
            tensors.push(("blk.0.ffn_gate_up_exps.weight", vec![2048, 1024, 256], 0, &dummy));
        } else {
            tensors.push(("blk.0.ffn_gate_exps.weight", vec![2048, 512, 256], 0, &dummy));
            tensors.push(("blk.0.ffn_up_exps.weight", vec![2048, 512, 256], 0, &dummy));
        }
        let f = write_gguf(&kvs, &tensors);
        let g = Gguf::open(f.path()).unwrap();
        let cfg = Qwen35Config::from_gguf(&g).unwrap();
        assert!(cfg.is_moe());
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.output_weight_name(), "output.weight");
        assert!(cfg.has_mtp_block());
        assert_eq!(cfg.n_layer(), 40);
        assert_eq!(cfg.n_gdn(), 30);
        assert_eq!(cfg.n_attn(), 10);
        assert_eq!(cfg.vocab_size, 248320);
        match cfg.ffn {
            Qwen35Ffn::Moe { n_expert, n_expert_used, n_ff_exp, n_ff_shexp, fused_gate_up, .. } => {
                assert_eq!((n_expert, n_expert_used, n_ff_exp, n_ff_shexp), (256, 8, 512, 512));
                assert_eq!(fused_gate_up, fused);
            }
            _ => panic!("expected Moe"),
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn qwen35_gpu_prefill_ctx_bounds_and_short_mtp_slot0() {
    use model::qwen35_gpu::Qwen35Gpu;
    // Tiny real Vulkan synthetic 2-layer + 1-MTP dense qwen35 (e=256, ff=256, hd=256, nh=2, nkv=1, ds=128, nk=1, nv=2)
    let (e, ff, vocab, hd, nh, nkv, ds, nk, nv) = (256u64, 256u64, 16u64, 256u64, 2u64, 1u64, 128u64, 1u64, 2u64);
    let d_inner = ds * nv; // 256
    let conv_dim = nk * ds * 2 + d_inner; // 512
    let kvs = vec![
        kv_str("general.architecture", "qwen35"),
        kv_u32("qwen35.block_count", 3),
        kv_u32("qwen35.nextn_predict_layers", 1),
        kv_u32("qwen35.embedding_length", e as u32),
        kv_u32("qwen35.feed_forward_length", ff as u32),
        kv_u32("qwen35.attention.head_count", nh as u32),
        kv_u32("qwen35.attention.head_count_kv", nkv as u32),
        kv_u32("qwen35.attention.key_length", hd as u32),
        kv_u32("qwen35.attention.value_length", hd as u32),
        kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("qwen35.rope.dimension_count", 64),
        kv_f32("qwen35.rope.freq_base", 10_000_000.0),
        kv_i32_arr("qwen35.rope.dimension_sections", &[11, 11, 10, 0]),
        kv_u32("qwen35.ssm.inner_size", d_inner as u32),
        kv_u32("qwen35.ssm.state_size", ds as u32),
        kv_u32("qwen35.ssm.conv_kernel", 4),
        kv_u32("qwen35.ssm.group_count", nk as u32),
        kv_u32("qwen35.ssm.time_step_rank", nv as u32),
        kv_bool_arr("qwen35.attention.recurrent_layers", &[true, false, false]),
    ];
    let f32s = |n: u64, val: f32| -> Vec<u8> {
        let v: Vec<f32> = (0..n).map(|i| val * (1.0 + ((i % 7) as f32 - 3.0) * 0.05)).collect();
        bytemuck::cast_slice(&v).to_vec()
    };
    let tok_e = f32s(e * vocab, 0.15);
    let norm_e = f32s(e, 1.0);
    let norm_hd = f32s(hd, 1.0);
    let norm_ds = f32s(ds, 1.0);
    let w_qkv = f32s(e * conv_dim, 0.01);
    let w_gate = f32s(e * d_inner, 0.01);
    let w_conv = f32s(4 * conv_dim, 0.05);
    let w_dt = f32s(nv, 0.1);
    let w_a = f32s(nv, -0.5);
    let w_ab = f32s(e * nv, 0.01);
    let w_so = f32s(d_inner * e, 0.01);
    let w_q = f32s(e * nh * hd * 2, 0.01);
    let w_kv = f32s(e * nkv * hd, 0.01);
    let w_ao = f32s(nh * hd * e, 0.01);
    let w_gu = f32s(e * ff, 0.01);
    let w_dn = f32s(ff * e, 0.01);
    let w_eh = f32s(2 * e * e, 0.01);
    let tensors: Vec<(&str, Vec<u64>, u32, &[u8])> = vec![
        ("token_embd.weight", vec![e, vocab], 0, &tok_e),
        ("output_norm.weight", vec![e], 0, &norm_e),
        ("blk.0.attn_norm.weight", vec![e], 0, &norm_e),
        ("blk.0.post_attention_norm.weight", vec![e], 0, &norm_e),
        ("blk.0.attn_qkv.weight", vec![e, conv_dim], 0, &w_qkv),
        ("blk.0.attn_gate.weight", vec![e, d_inner], 0, &w_gate),
        ("blk.0.ssm_conv1d.weight", vec![4, conv_dim], 0, &w_conv),
        ("blk.0.ssm_dt.bias", vec![nv], 0, &w_dt),
        ("blk.0.ssm_a", vec![nv], 0, &w_a),
        ("blk.0.ssm_alpha.weight", vec![e, nv], 0, &w_ab),
        ("blk.0.ssm_beta.weight", vec![e, nv], 0, &w_ab),
        ("blk.0.ssm_norm.weight", vec![ds], 0, &norm_ds),
        ("blk.0.ssm_out.weight", vec![d_inner, e], 0, &w_so),
        ("blk.0.ffn_gate.weight", vec![e, ff], 0, &w_gu),
        ("blk.0.ffn_up.weight", vec![e, ff], 0, &w_gu),
        ("blk.0.ffn_down.weight", vec![ff, e], 0, &w_dn),
        ("blk.1.attn_norm.weight", vec![e], 0, &norm_e),
        ("blk.1.post_attention_norm.weight", vec![e], 0, &norm_e),
        ("blk.1.attn_q.weight", vec![e, nh * hd * 2], 0, &w_q),
        ("blk.1.attn_k.weight", vec![e, nkv * hd], 0, &w_kv),
        ("blk.1.attn_v.weight", vec![e, nkv * hd], 0, &w_kv),
        ("blk.1.attn_q_norm.weight", vec![hd], 0, &norm_hd),
        ("blk.1.attn_k_norm.weight", vec![hd], 0, &norm_hd),
        ("blk.1.attn_output.weight", vec![nh * hd, e], 0, &w_ao),
        ("blk.1.ffn_gate.weight", vec![e, ff], 0, &w_gu),
        ("blk.1.ffn_up.weight", vec![e, ff], 0, &w_gu),
        ("blk.1.ffn_down.weight", vec![ff, e], 0, &w_dn),
        ("blk.2.nextn.enorm.weight", vec![e], 0, &norm_e),
        ("blk.2.nextn.hnorm.weight", vec![e], 0, &norm_e),
        ("blk.2.nextn.eh_proj.weight", vec![2 * e, e], 0, &w_eh),
        ("blk.2.attn_norm.weight", vec![e], 0, &norm_e),
        ("blk.2.post_attention_norm.weight", vec![e], 0, &norm_e),
        ("blk.2.attn_q.weight", vec![e, nh * hd * 2], 0, &w_q),
        ("blk.2.attn_k.weight", vec![e, nkv * hd], 0, &w_kv),
        ("blk.2.attn_v.weight", vec![e, nkv * hd], 0, &w_kv),
        ("blk.2.attn_q_norm.weight", vec![hd], 0, &norm_hd),
        ("blk.2.attn_k_norm.weight", vec![hd], 0, &norm_hd),
        ("blk.2.attn_output.weight", vec![nh * hd, e], 0, &w_ao),
        ("blk.2.ffn_gate.weight", vec![e, ff], 0, &w_gu),
        ("blk.2.ffn_up.weight", vec![e, ff], 0, &w_gu),
        ("blk.2.ffn_down.weight", vec![ff, e], 0, &w_dn),
    ];
    let f = write_gguf(&kvs, &tensors);
    let g = Gguf::open(f.path()).unwrap();
    let sc_path = f.path().with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let Ok(gpu) = vk::Gpu::new() else {
        let _ = std::fs::remove_file(&sc_path);
        return;
    };
    let cfg = Qwen35Config::from_gguf(&g).unwrap();
    let mut q35 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 16, 2, true).unwrap();

    // Finding #1: eval_logits / prefill_fast MUST return Err when prompt exceeds ctx=16!
    let err = q35.eval_logits(&gpu, &[0u32; 20]);
    assert!(err.is_err(), "expected error when prompt len 20 exceeds ctx 16");

    // Finding #4: short-prompt (< 8 toks) MTP must populate MTP KV slot 0 and match plain M=1 even after dirty KV!
    q35.reset_state(&gpu).unwrap();
    let mut dummy_out = Vec::new();
    q35.generate_stream_mtp(&gpu, &[15, 14, 13, 12, 11, 10, 9, 8, 7, 6], 2, 1, &mut |t| { dummy_out.push(t); true }).unwrap();
    q35.reset_state(&gpu).unwrap();
    let mut short_mtp = Vec::new();
    q35.generate_stream_mtp(&gpu, &[1, 2, 3], 4, 1, &mut |t| { short_mtp.push(t); true }).unwrap();
    q35.reset_state(&gpu).unwrap();
    let mut short_plain = Vec::new();
    q35.generate_stream(&gpu, &[1, 2, 3], 4, None, &mut |t| { short_plain.push(t); true }).unwrap();
    assert_eq!(short_mtp, short_plain, "short-prompt MTP diverged from plain M=1");
    let _ = std::fs::remove_file(&sc_path);
}


#[test]
fn qwen35_nvfp4_companion_scale_is_scalar_and_nvfp4_only() {
    let nv = [0u8; 36];
    let f8 = [0u8; 64];
    let s = 0.5f32.to_le_bytes();
    let f = write_gguf(
        &[],
        &[
            ("blk.0.ffn_gate.weight", vec![64, 1], 40, &nv),
            ("blk.0.ffn_gate.scale", vec![1], 0, &s),
            ("blk.0.attn_qkv.weight", vec![64, 1], 43, &f8),
            ("blk.0.attn_qkv.scale", vec![1], 0, &s),
        ],
    );
    let g = Gguf::open(f.path()).unwrap();
    assert_eq!(model::qwen35::nvfp4_weight_scale(&g, "blk.0.ffn_gate.weight").unwrap(), Some(0.5));
    assert_eq!(model::qwen35::nvfp4_weight_scale(&g, "blk.0.attn_qkv.weight").unwrap(), None);
    assert_eq!(model::qwen35::nvfp4_weight_scale(&g, "missing.weight").unwrap(), None);
}
