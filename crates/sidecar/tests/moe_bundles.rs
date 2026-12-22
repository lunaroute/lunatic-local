mod common;
use common::{bytes, make_gguf};
use quant::{segments, Canonical, STREAM_CODES, STREAM_PARAMS};

fn raw_quant_bytes(c: Canonical, elems: u64, seed: u64) -> Vec<u8> {
    let n_blocks = elems / c.block_elems();
    bytes(seed, (n_blocks * c.block_bytes()) as usize)
}

fn split_streams(c: Canonical, raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let bb = c.block_bytes() as usize;
    let mut codes = Vec::new();
    let mut params = Vec::new();
    for blk in raw.chunks_exact(bb) {
        for (stream, start, len) in segments(c) {
            let seg = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == STREAM_CODES {
                codes.extend_from_slice(seg);
            } else if *stream == STREAM_PARAMS {
                params.extend_from_slice(seg);
            }
        }
    }
    (codes, params)
}

#[test]
fn builds_16k_aligned_moe_bundles_with_pinned_or_inline_params_and_preserves_every_expert_byte() {
    let tmp = tempfile::tempdir().unwrap();
    let hidden = 256u64;
    let inter = 64u64;
    let n_exp = 8u64;

    // Type 23 = IQ4_XS (compact scales: 8B params / 136B block = 5.88% <= 6% -> params_pinned by default)
    let gate_raw = raw_quant_bytes(Canonical::Iq4Xs, hidden * inter * n_exp, 11);
    let up_raw = raw_quant_bytes(Canonical::Iq4Xs, hidden * inter * n_exp, 22);
    let down_raw = raw_quant_bytes(Canonical::Iq4Xs, inter * hidden * n_exp, 33);
    let q_raw = raw_quant_bytes(Canonical::Iq4Xs, hidden * hidden, 44);

    let gguf_path = tmp.path().join("moe.gguf");
    make_gguf(
        &gguf_path,
        &[
            ("blk.0.attn_q.weight", &[hidden, hidden], 23, q_raw.clone()),
            ("blk.0.ffn_gate_inp.weight", &[hidden, n_exp], 0, bytes(55, (hidden * n_exp * 4) as usize)),
            ("blk.0.ffn_gate_exps.weight", &[hidden, inter, n_exp], 23, gate_raw.clone()),
            ("blk.0.ffn_up_exps.weight", &[hidden, inter, n_exp], 23, up_raw.clone()),
            ("blk.0.ffn_down_exps.weight", &[inter, hidden, n_exp], 23, down_raw.clone()),
        ],
    );
    let g = gguf::Gguf::open(&gguf_path).unwrap();

    // 1. Pinned-params mode (auto for IQ4_XS)
    let pinned_path = tmp.path().join("moe_pinned.moe.qsc");
    let hdr = sidecar::build_moe_streaming(&g, &pinned_path, 16384, sidecar::MoeBundleOpts::default()).unwrap();
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.bundles.len(), 1);

    let sc = sidecar::Sidecar::open(&pinned_path).unwrap();
    // Trunk tensors remain directly accessible via standard `sc.tensor()`!
    assert!(sc.tensor("blk.0.attn_q.weight").is_some());
    assert!(sc.tensor("blk.0.ffn_gate_inp.weight").is_some());
    assert!(sc.tensor("blk.0.ffn_gate_exps.weight").is_none());

    let b0 = sc.bundle_for_layer(0).expect("layer 0 bundle");
    assert_eq!(b0.n_experts, n_exp as u32);
    assert_eq!(b0.hidden, hidden as u32);
    assert_eq!(b0.inter, inter as u32);
    assert_eq!(b0.kind, sidecar::BundleProjKind::SplitGateUpDown);
    assert!(b0.params_pinned, "IQ4_XS should pin compact scale params");
    assert_eq!(b0.file_off % 16384, 0);
    assert_eq!(b0.bundle_stride % 16384, 0);
    for &so in &b0.sub_offs {
        assert_eq!(so % 256, 0, "sub-offset {so} must be 256B aligned");
    }

    let (gc_ref, gp_ref) = split_streams(Canonical::Iq4Xs, &gate_raw);
    let (uc_ref, up_ref) = split_streams(Canonical::Iq4Xs, &up_raw);
    let (dc_ref, dp_ref) = split_streams(Canonical::Iq4Xs, &down_raw);
    let gc_per = gc_ref.len() / n_exp as usize;
    let uc_per = uc_ref.len() / n_exp as usize;
    let dc_per = dc_ref.len() / n_exp as usize;
    let gp_per = gp_ref.len() / n_exp as usize;
    let up_per = up_ref.len() / n_exp as usize;
    let dp_per = dp_ref.len() / n_exp as usize;

    for eid in 0..n_exp as usize {
        let slab = sc.expert_bundle_bytes(b0, eid);
        assert_eq!(slab.len(), b0.bundle_stride as usize);
        let gc = &slab[b0.sub_offs[0] as usize..b0.sub_offs[0] as usize + b0.sub_lens[0] as usize];
        let uc = &slab[b0.sub_offs[1] as usize..b0.sub_offs[1] as usize + b0.sub_lens[1] as usize];
        let dc = &slab[b0.sub_offs[2] as usize..b0.sub_offs[2] as usize + b0.sub_lens[2] as usize];
        assert_eq!(gc, &gc_ref[eid * gc_per..(eid + 1) * gc_per]);
        assert_eq!(uc, &uc_ref[eid * uc_per..(eid + 1) * uc_per]);
        assert_eq!(dc, &dc_ref[eid * dc_per..(eid + 1) * dc_per]);
    }
    assert_eq!(sc.pinned_bundle_params(b0, 0), &gp_ref[..]);
    assert_eq!(sc.pinned_bundle_params(b0, 1), &up_ref[..]);
    assert_eq!(sc.pinned_bundle_params(b0, 2), &dp_ref[..]);

    // 2. Inline-params mode (forced `pin_params: Some(false)`, e.g. tight-RAM Q4_K/Q6_K)
    let inline_path = tmp.path().join("moe_inline.moe.qsc");
    sidecar::build_moe_streaming(
        &g,
        &inline_path,
        16384,
        sidecar::MoeBundleOpts { pin_params: Some(false), disk_orders: None, direct_gguf: false },
    )
    .unwrap();
    let sc_in = sidecar::Sidecar::open(&inline_path).unwrap();
    let bi = sc_in.bundle_for_layer(0).unwrap();
    assert!(!bi.params_pinned);
    for eid in 0..n_exp as usize {
        let slab = sc_in.expert_bundle_bytes(bi, eid);
        let gp = &slab[bi.sub_offs[3] as usize..bi.sub_offs[3] as usize + bi.sub_lens[3] as usize];
        let up = &slab[bi.sub_offs[4] as usize..bi.sub_offs[4] as usize + bi.sub_lens[4] as usize];
        let dp = &slab[bi.sub_offs[5] as usize..bi.sub_offs[5] as usize + bi.sub_lens[5] as usize];
        assert_eq!(gp, &gp_ref[eid * gp_per..(eid + 1) * gp_per]);
        assert_eq!(up, &up_ref[eid * up_per..(eid + 1) * up_per]);
        assert_eq!(dp, &dp_ref[eid * dp_per..(eid + 1) * dp_per]);
    }
}

fn fused_fixture(dir: &std::path::Path) -> gguf::Gguf {
    let path = dir.join("fused.gguf");
    make_gguf(&path, &[
        ("blk.0.ffn_gate_up_exps.weight", &[256, 128, 4], 12, raw_quant_bytes(Canonical::Q4K, 256 * 128 * 4, 1)),
        ("blk.0.ffn_down_exps.weight", &[64, 256, 4], 12, raw_quant_bytes(Canonical::Q4K, 64 * 256 * 4, 2)),
    ]);
    gguf::Gguf::open(&path).unwrap()
}

#[test]
fn moe_layout_matches_build() -> anyhow::Result<()> {
    use std::os::unix::fs::FileExt;
    let tmp = tempfile::tempdir()?;
    let g = fused_fixture(tmp.path());
    for (pinned, compact) in [(true, false), (false, false), (false, true)] {
        let out = tmp.path().join(format!("{pinned}-{compact}.qsc"));
        let opts = sidecar::MoeBundleOpts { pin_params: Some(pinned), direct_gguf: compact, ..Default::default() };
        let plan = sidecar::plan_moe_streaming(&g, 4096, &opts)?;
        assert!(!out.exists());
        let mut hdr = sidecar::build_moe_streaming(&g, &out, 4096, opts)?;
        assert_eq!(plan.file_bytes, out.metadata()?.len());
        hdr.src_sha256 = [0; 32];
        assert_eq!(plan.header.to_bytes(), hdr.to_bytes());
        if !compact {
            assert!(plan.peak_scratch_bytes >= 110592 + 4 * hdr.bundles[0].bundle_stride);
        }
        let sc = sidecar::Sidecar::inspect(&out)?;
        #[cfg(target_os = "linux")]
        if !compact {
            use std::os::fd::AsRawFd;
            let mut flags: libc::c_int = 0;
            if unsafe { libc::ioctl(sc.file().as_raw_fd(), libc::FS_IOC_GETFLAGS, &mut flags) } == 0 {
                eprintln!("new bundled sidecar flags: {flags:#x}");
            }
        }
        std::fs::rename(&out, out.with_extension("old"))?;
        std::fs::write(&out, b"new!")?;
        let mut magic = [0; 4];
        sc.file().read_exact_at(&mut magic, 0)?;
        assert_eq!(magic, hdr.to_bytes()[..4]);
    }
    Ok(())
}

#[test]
fn failed_build_keeps_previous_file() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let g = fused_fixture(tmp.path());
    let out = tmp.path().join("existing.qsc");
    std::fs::create_dir(&out)?; // force rename failure after all writes
    std::fs::write(out.join("prior"), b"old")?;
    assert!(sidecar::build_moe_streaming(&g, &out, 4096, Default::default()).is_err());
    assert_eq!(std::fs::read(out.join("prior"))?, b"old");
    assert_eq!(tmp.path().read_dir()?.count(), 2);
    Ok(())
}

#[test]
fn malformed_bundle_rejected() -> anyhow::Result<()> {
    use std::os::unix::fs::FileExt;
    let tmp = tempfile::tempdir()?;
    let g = fused_fixture(tmp.path());
    let out = tmp.path().join("bad.qsc");
    let hdr = sidecar::build_moe_streaming(&g, &out, 4096, Default::default())?;
    for i in 0..3 {
        let mut bad = hdr.clone();
        let b = &mut bad.bundles[0];
        match i {
            0 => b.disk_order[0] = 1,
            1 => b.bundle_stride = 0,
            _ => b.sub_lens[0] -= 1,
        }
        std::fs::OpenOptions::new().write(true).open(&out)?.write_all_at(&bad.to_bytes(), 0)?;
        assert!(sidecar::Sidecar::open(&out).is_err(), "case {i}");
    }
    Ok(())
}

#[test]
fn supports_fused_gate_up_and_two_proj_nemotron_and_custom_disk_order() {
    let tmp = tempfile::tempdir().unwrap();
    let hidden = 256u64;
    let inter = 64u64;
    let n_exp = 4u64;

    // Layer 0: pre-fused `ffn_gate_up_exps.weight` [hidden, 2*inter, n_exp]
    // Layer 1: 2-proj `ffn_up_exps.weight` + `ffn_down_exps.weight` (Nemotron-H ReLU^2)
    let gu0 = raw_quant_bytes(Canonical::Q4K, hidden * (2 * inter) * n_exp, 101);
    let dn0 = raw_quant_bytes(Canonical::Q4K, inter * hidden * n_exp, 102);
    let up1 = raw_quant_bytes(Canonical::Q4K, hidden * inter * n_exp, 103);
    let dn1 = raw_quant_bytes(Canonical::Q4K, inter * hidden * n_exp, 104);

    let gguf_path = tmp.path().join("hybrid_moe.gguf");
    make_gguf(
        &gguf_path,
        &[
            ("blk.0.ffn_gate_up_exps.weight", &[hidden, 2 * inter, n_exp], 12, gu0.clone()),
            ("blk.0.ffn_down_exps.weight", &[inter, hidden, n_exp], 12, dn0.clone()),
            ("blk.1.ffn_up_exps.weight", &[hidden, inter, n_exp], 12, up1.clone()),
            ("blk.1.ffn_down_exps.weight", &[inter, hidden, n_exp], 12, dn1.clone()),
        ],
    );
    let g = gguf::Gguf::open(&gguf_path).unwrap();
    let mut orders = std::collections::HashMap::new();
    // Expert 3 hottest -> disk slot 0, expert 1 -> disk slot 1, etc.
    orders.insert(0u32, vec![2u16, 1, 3, 0]);
    let out = tmp.path().join("hybrid.moe.qsc");
    sidecar::build_moe_streaming(
        &g,
        &out,
        16384,
        sidecar::MoeBundleOpts { pin_params: Some(false), disk_orders: Some(orders), direct_gguf: false },
    )
    .unwrap();

    let sc = sidecar::Sidecar::open(&out).unwrap();
    let b0 = sc.bundle_for_layer(0).unwrap();
    let b1 = sc.bundle_for_layer(1).unwrap();
    assert_eq!(b0.kind, sidecar::BundleProjKind::FusedGateUpDown);
    assert_eq!(b1.kind, sidecar::BundleProjKind::TwoProjUpDown);

    // Expert 3 was mapped to disk_idx 0 -> earliest LBA!
    assert_eq!(b0.disk_order[3], 0);
    assert!(sc.expert_bundle_file_offset(b0, 3) < sc.expert_bundle_file_offset(b0, 0));

    let (gu0_c, _) = split_streams(Canonical::Q4K, &gu0);
    let gu0_per = gu0_c.len() / n_exp as usize;
    for eid in 0..n_exp as usize {
        let slab = sc.expert_bundle_bytes(b0, eid);
        let c = &slab[b0.sub_offs[0] as usize..b0.sub_offs[0] as usize + b0.sub_lens[0] as usize];
        assert_eq!(c, &gu0_c[eid * gu0_per..(eid + 1) * gu0_per]);
    }
}
