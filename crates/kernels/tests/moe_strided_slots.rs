//! GPU parity & direct-NVMe DMA tests for strided MoE expert slot pools (`SPEC_5..7`)
//! and `GpuExpertIo` (`F_NOCACHE` `pread` + `MTLIOCommandQueue` hardware DMA).

use kernels::inkling::{pipe_id_misc_m_tab_strided, PcIdMisc, MISC_IQ4_XS, MISC_Q4_K};
use kernels::qwen4::{pipe_q4_moe_mm_strided, PcQ4MoeMm, Q4_MOE_Q4K};
use quant::{segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use std::io::Write;
use vk::{Gpu, Item, LbaIoOp};

fn det_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push((s >> 24) as u8);
    }
    out
}

/// Build valid quantized blocks (finite non-NaN FP16 scales in `params`, deterministic `codes`).
fn make_valid_expert_streams(c: Canonical, rows: usize, k: usize, n_exp: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let be = c.block_elems() as usize;
    let n_blocks = (rows * k / be) * n_exp;
    let cpb: usize = segments(c)
        .iter()
        .filter(|(s, _, _)| *s == STREAM_CODES)
        .map(|(_, _, l)| *l as usize)
        .sum();
    let ppb: usize = segments(c)
        .iter()
        .filter(|(s, _, _)| *s == STREAM_PARAMS)
        .map(|(_, _, l)| *l as usize)
        .sum();
    let codes = det_bytes(seed, n_blocks * cpb);
    let mut params = det_bytes(seed ^ 0x55AA, n_blocks * ppb);
    // Replace leading FP16 `d` / `dmin` scale words in each block with clean finite half values (`0.0625h` / `0.015625h`).
    let h_d = half::f16::from_f32(0.0625).to_le_bytes();
    let h_m = half::f16::from_f32(0.015625).to_le_bytes();
    for b in 0..n_blocks {
        let base = b * ppb;
        if ppb >= 2 {
            params[base] = h_d[0];
            params[base + 1] = h_d[1];
        }
        if c == Canonical::Q4K && ppb >= 4 {
            params[base + 2] = h_m[0];
            params[base + 3] = h_m[1];
        }
    }
    (codes, params)
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "set TMPDIR to a local Btrfs directory with direct I/O"]
fn cold_bundle_import() {
    use std::process::Command;
    let gpu = Gpu::new().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("bundle");
    let mut file = std::fs::File::create_new(&path).unwrap();
    assert!(Command::new("chattr").arg("+m").arg(&path).status().unwrap().success());
    let bytes = det_bytes(123, 128 * 1024);
    file.write_all(&bytes).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let file = std::fs::File::open(&path).unwrap();
    let pages = || {
        let res = Command::new("fincore").args(["-nro", "PAGES"]).arg(&path).output().unwrap();
        assert!(res.status.success());
        String::from_utf8(res.stdout).unwrap().trim().parse::<usize>().unwrap()
    };
    let output = Command::new("filefrag").arg("-v").arg(&path).output().unwrap();
    assert!(output.status.success() && !String::from_utf8_lossy(&output.stdout).contains("encoded"));
    let mut io = gpu.open_bundle_io(&file, true).unwrap();
    let slots = gpu.alloc_imported_expert(bytes.len() as u64).unwrap();
    let alias = gpu.subview(&slots, 16384, 16384).unwrap();
    let out = gpu.alloc_readback(bytes.len() as u64).unwrap();
    let ops: Vec<_> = (0..8).map(|i| LbaIoOp { file_off: i * 16384, dst_off: i * 16384, byte_len: 16384 }).collect();
    for direct in [false, true] {
        assert!(Command::new("python3").args(["-c", "import sys,os; f=open(sys.argv[1],'rb'); os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)"]).arg(&path).status().unwrap().success());
        assert_eq!(pages(), 0);
        let buf = if direct { &slots } else { &out };
        let tk = unsafe { io.submit_reads(buf, &ops, false) }.unwrap();
        if direct {
            assert_ne!(tk.0, 0);
            assert!(unsafe { io.submit_reads(&alias, &ops[..1], true) }.is_err());
        }
        io.wait(tk).unwrap();
        let resident_pages_after = pages();
        eprintln!("imported={direct}: {resident_pages_after} resident pages");
        if direct {
            assert_eq!(resident_pages_after, 0);
            assert!(io.wait(tk).is_err());
        } else {
            assert!(resident_pages_after > 0);
        }
    }
    gpu.write_buf(&out, &vec![0; bytes.len()]).unwrap();
    let pipe = vk::consume_pipe(&gpu, &out, &slots, &out).unwrap();
    gpu.run(&pipe, &vk::flag_push(5, 0, (bytes.len() / 4) as u32), 1, 1).unwrap();
    let mut got = vec![0; bytes.len()];
    gpu.read_buf(&out, &mut got).unwrap();
    assert_eq!(got.iter().zip(std::fs::read(&path).unwrap()).position(|(&a, b)| a != b), None);
    std::fs::rename(&path, tmp.path().join("old")).unwrap();
    std::fs::write(&path, vec![0; bytes.len()]).unwrap();
    let misaligned = LbaIoOp { file_off: 1, ..ops[0] };
    let tk = unsafe { io.submit_reads(&slots, &[misaligned], true) }.unwrap();
    io.wait(tk).unwrap();
    gpu.read_buf(&slots, &mut got[..16384]).unwrap();
    assert_eq!(&got[..16384], &bytes[1..16385]);
    assert!(unsafe { io.submit_reads(&slots, &[ops[0], ops[0]], true) }.is_err());
    let eof = LbaIoOp { file_off: bytes.len() as u64, ..ops[1] };
    let failed = unsafe { io.submit_reads(&slots, &[ops[0], eof], false) }.unwrap();
    assert!(io.wait(failed).is_err());
    io.shutdown().unwrap();
    io.shutdown().unwrap();
    assert!(unsafe { io.submit_reads(&slots, &ops, false) }.is_err());
    let pending = gpu.open_bundle_io(&file, true).unwrap();
    let tk = unsafe { pending.submit_reads(&slots, &ops, true) }.unwrap();
    assert_ne!(tk.0, 0);
    drop(pending);
    gpu.read_buf(&slots, &mut got).unwrap();
    assert_eq!(got.iter().zip(&bytes).position(|(a,b)| a != b), None);
}

#[test]
fn direct_expert_io_streams_single_and_batched_16k_bundles_into_wired_gpu_slots() {
    let Ok(gpu) = Gpu::new() else {
        eprintln!("skipping GPU test: no GPU device");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let file_path = tmp.path().join("bundles.moe.qsc");
    let stride = 16_384usize;
    let n_disk_bundles = 8usize;
    let mut disk_data = Vec::with_capacity(n_disk_bundles * stride);
    for i in 0..n_disk_bundles {
        disk_data.extend_from_slice(&det_bytes(1000 + i as u64, stride));
    }
    {
        let mut f = std::fs::File::create(&file_path).unwrap();
        f.write_all(&disk_data).unwrap();
        f.sync_all().unwrap();
    }

    let pool_slots = 4usize;
    let pool_buf = gpu.alloc((pool_slots * stride) as u64).unwrap();
    let io = gpu.open_expert_io(&file_path).unwrap();

    // 1. Single synchronous miss (`n_ops == 1`, high_priority = true -> `F_NOCACHE` pread fast path)
    let t1 = unsafe { io
        .submit_reads(
            &pool_buf,
            &[LbaIoOp {
                file_off: (5 * stride) as u64,
                dst_off: (2 * stride) as u64,
                byte_len: stride,
            }],
            true,
        ) }.unwrap();
    io.wait(t1).unwrap();

    // 2. Batched LBA-sorted DMA (`n_ops == 3` -> `MTLIOCommandQueue` + `MTLSharedEvent` hardware DMA path!)
    let t2 = unsafe { io
        .submit_reads(
            &pool_buf,
            &[
                LbaIoOp { file_off: (1 * stride) as u64, dst_off: (3 * stride) as u64, byte_len: stride },
                LbaIoOp { file_off: (3 * stride) as u64, dst_off: (0 * stride) as u64, byte_len: stride },
                LbaIoOp { file_off: (7 * stride) as u64, dst_off: (1 * stride) as u64, byte_len: stride },
            ],
            false,
        ) }.unwrap();
    io.wait(t2).unwrap();

    let mut got = vec![0u8; pool_slots * stride];
    gpu.read_buf(&pool_buf, &mut got).unwrap();
    assert_eq!(&got[0 * stride..1 * stride], &disk_data[3 * stride..4 * stride]);
    assert_eq!(&got[1 * stride..2 * stride], &disk_data[7 * stride..8 * stride]);
    assert_eq!(&got[2 * stride..3 * stride], &disk_data[5 * stride..6 * stride]);
    assert_eq!(&got[3 * stride..4 * stride], &disk_data[1 * stride..2 * stride]);
}

#[test]
fn strided_slot_pool_gemv_and_moe_mm_match_packed_bit_identically() {
    let Ok(gpu) = Gpu::new() else {
        eprintln!("skipping GPU test: no GPU device");
        return;
    };

    let rows = 64usize;
    let k = 256usize;
    let n_exp = 8usize;
    let n_slots = 4usize;
    // Arbitrary physical slot permutation: logical experts [5, 2, 7, 1] reside in slots [0, 1, 2, 3]!
    let active_eids: [u32; 4] = [5, 2, 7, 1];

    let tv = kernels::tables_u32();
    let b_tab = gpu.alloc((tv.len() * 4) as u64).unwrap();
    gpu.write_buf(&b_tab, bytemuck::cast_slice(&tv)).unwrap();

    // ---- Case A: `IQ4_XS` with `params_pinned = true` (`slot_id | (logical_eid << 16)`) & `M = 1` + `M = 4` ----
    {
        let (codes_all, params_all) = make_valid_expert_streams(Canonical::Iq4Xs, rows, k, n_exp, 77);
        let c_per = codes_all.len() / n_exp;
        let p_per = params_all.len() / n_exp;
        let bundle_stride = 16_384usize;
        let sub_off_c = 512usize; // non-zero 256B-aligned sub-offset inside each 16 KiB slot!

        let b_codes_packed = gpu.alloc(codes_all.len() as u64).unwrap();
        gpu.write_buf(&b_codes_packed, &codes_all).unwrap();
        let b_params_pinned = gpu.alloc(params_all.len() as u64).unwrap();
        gpu.write_buf(&b_params_pinned, &params_all).unwrap();

        let mut pool_bytes = vec![0xCDu8; n_slots * bundle_stride];
        for (slot, &eid) in active_eids.iter().enumerate() {
            let dst = slot * bundle_stride + sub_off_c;
            pool_bytes[dst..dst + c_per]
                .copy_from_slice(&codes_all[eid as usize * c_per..(eid as usize + 1) * c_per]);
        }
        let b_pool = gpu.alloc(pool_bytes.len() as u64).unwrap();
        gpu.write_buf(&b_pool, &pool_bytes).unwrap();
        let b_pool_sub = gpu.subview(&b_pool, sub_off_c as u64, (pool_bytes.len() - sub_off_c) as u64).unwrap();

        let act_i8: Vec<i8> = (0..(4 * k)).map(|i| ((i * 17 + 3) % 127) as i8 - 63).collect();
        let act_sa: Vec<f32> = (0..(4 * (k / 32))).map(|i| 0.02 + 0.005 * (i as f32)).collect();
        let rw: Vec<f32> = vec![0.40, 0.30, 0.20, 0.10];

        let b_q8 = gpu.alloc(act_i8.len() as u64).unwrap();
        gpu.write_buf(&b_q8, bytemuck::cast_slice(&act_i8)).unwrap();
        let b_sa = gpu.alloc((act_sa.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_sa, bytemuck::cast_slice(&act_sa)).unwrap();
        let b_rw = gpu.alloc((rw.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_rw, bytemuck::cast_slice(&rw)).unwrap();

        // M = 1 test (`4` experts on 1 token)
        let b_ids_ref = gpu.alloc(16).unwrap();
        gpu.write_buf(&b_ids_ref, bytemuck::cast_slice(&active_eids)).unwrap();
        let packed_ids: [u32; 4] = std::array::from_fn(|slot| (slot as u32) | (active_eids[slot] << 16));
        let b_ids_str = gpu.alloc(16).unwrap();
        gpu.write_buf(&b_ids_str, bytemuck::cast_slice(&packed_ids)).unwrap();

        let b_out_ref = gpu.alloc((4 * rows * 4) as u64).unwrap();
        let b_out_str = gpu.alloc((4 * rows * 4) as u64).unwrap();

        let p_ref = pipe_id_misc_m_tab_strided(
            &gpu, MISC_IQ4_XS, 1, false, 0, 0, false,
            &b_codes_packed, &b_params_pinned, &b_q8, &b_sa, &b_ids_ref, &b_rw, &b_out_ref, &b_tab,
        ).unwrap();
        let p_str = pipe_id_misc_m_tab_strided(
            &gpu, MISC_IQ4_XS, 1, false, bundle_stride as u32, p_per as u32, true,
            &b_pool_sub, &b_params_pinned, &b_q8, &b_sa, &b_ids_str, &b_rw, &b_out_str, &b_tab,
        ).unwrap();
        let pc = PcIdMisc { n_rows: rows as u32, n_blocks: 1, act_stride_u32: 0, sa_stride: 0, apply_rw: 1 };
        let pc_b = bytemuck::bytes_of(&pc);
        let gx = (rows as u32).div_ceil(8);
        gpu.run_items(&[Item::Dispatch2(&p_ref, pc_b, gx, 4, true)], 1).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p_str, pc_b, gx, 4, true)], 1).unwrap();

        let mut y_ref = vec![0.0f32; 4 * rows];
        let mut y_str = vec![0.0f32; 4 * rows];
        gpu.read_buf(&b_out_ref, bytemuck::cast_slice_mut(&mut y_ref)).unwrap();
        gpu.read_buf(&b_out_str, bytemuck::cast_slice_mut(&mut y_str)).unwrap();
        assert_eq!(y_ref, y_str, "IQ4_XS M=1 strided+pinned_params must be bit-identical to packed");
    }

    // ---- Case B: `Q4_K` with inline bundled params (`PINNED_PARAMS = false`) across BOTH `M=4` dedup GEMV & `qwen4_moe_mm` ----
    {
        let (codes_all, params_all) = make_valid_expert_streams(Canonical::Q4K, rows, k, n_exp, 99);
        let c_per = codes_all.len() / n_exp;
        let p_per = params_all.len() / n_exp;
        let bundle_stride = 32_768usize;
        let sub_off_c = 256usize;
        let sub_off_p = 16_640usize; // 256B-aligned inline params sub-offset

        let b_codes_packed = gpu.alloc(codes_all.len() as u64).unwrap();
        gpu.write_buf(&b_codes_packed, &codes_all).unwrap();
        let b_params_packed = gpu.alloc(params_all.len() as u64).unwrap();
        gpu.write_buf(&b_params_packed, &params_all).unwrap();

        let mut pool_bytes = vec![0u8; n_slots * bundle_stride];
        for (slot, &eid) in active_eids.iter().enumerate() {
            let dc = slot * bundle_stride + sub_off_c;
            let dp = slot * bundle_stride + sub_off_p;
            pool_bytes[dc..dc + c_per]
                .copy_from_slice(&codes_all[eid as usize * c_per..(eid as usize + 1) * c_per]);
            pool_bytes[dp..dp + p_per]
                .copy_from_slice(&params_all[eid as usize * p_per..(eid as usize + 1) * p_per]);
        }
        let b_pool = gpu.alloc(pool_bytes.len() as u64).unwrap();
        gpu.write_buf(&b_pool, &pool_bytes).unwrap();
        let b_pool_c = gpu.subview(&b_pool, sub_off_c as u64, (pool_bytes.len() - sub_off_c) as u64).unwrap();
        let b_pool_p = gpu.subview(&b_pool, sub_off_p as u64, (pool_bytes.len() - sub_off_p) as u64).unwrap();

        // `M = 4` dedup table: 2 unique experts (`active_eids[1] = 2` shared by tokens 0 & 2, `active_eids[3] = 1` on token 1)
        // Each M=4 dedup entry has `2 + 4 = 6` u32s: `[eid, cnt, sl0, sl1, sl2, sl3]`
        let dedup_ref: [u32; 1 + 2 * 6] = [
            2,
            active_eids[1], 2, 0, 16, 0, 0,
            active_eids[3], 1, 8,  0, 0, 0,
        ];
        let dedup_str: [u32; 1 + 2 * 6] = [
            2,
            1, 2, 0, 16, 0, 0, // physical slot 1 holds active_eids[1]
            3, 1, 8,  0, 0, 0, // physical slot 3 holds active_eids[3]
        ];
        let b_dd_ref = gpu.alloc((dedup_ref.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_dd_ref, bytemuck::cast_slice(&dedup_ref)).unwrap();
        let b_dd_str = gpu.alloc((dedup_str.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_dd_str, bytemuck::cast_slice(&dedup_str)).unwrap();

        let act_i8: Vec<i8> = (0..(4 * k)).map(|i| ((i * 11 + 5) % 120) as i8 - 60).collect();
        let act_sa: Vec<f32> = (0..(4 * (k / 32))).map(|i| 0.03 + 0.002 * (i as f32)).collect();
        let rw: Vec<f32> = vec![0.25; 32];
        let b_q8 = gpu.alloc(act_i8.len() as u64).unwrap();
        gpu.write_buf(&b_q8, bytemuck::cast_slice(&act_i8)).unwrap();
        let b_sa = gpu.alloc((act_sa.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_sa, bytemuck::cast_slice(&act_sa)).unwrap();
        let b_rw = gpu.alloc((rw.len() * 4) as u64).unwrap();
        gpu.write_buf(&b_rw, bytemuck::cast_slice(&rw)).unwrap();

        let b_out_ref = gpu.alloc((32 * rows * 4) as u64).unwrap();
        let b_out_str = gpu.alloc((32 * rows * 4) as u64).unwrap();
        gpu.write_buf(&b_out_ref, &vec![0u8; 32 * rows * 4]).unwrap();
        gpu.write_buf(&b_out_str, &vec![0u8; 32 * rows * 4]).unwrap();

        let p_ref = pipe_id_misc_m_tab_strided(
            &gpu, MISC_Q4_K, 4, true, 0, 0, false,
            &b_codes_packed, &b_params_packed, &b_q8, &b_sa, &b_dd_ref, &b_rw, &b_out_ref, &b_tab,
        ).unwrap();
        let p_str = pipe_id_misc_m_tab_strided(
            &gpu, MISC_Q4_K, 4, true, bundle_stride as u32, bundle_stride as u32, false,
            &b_pool_c, &b_pool_p, &b_q8, &b_sa, &b_dd_str, &b_rw, &b_out_str, &b_tab,
        ).unwrap();
        let pc = PcIdMisc {
            n_rows: rows as u32,
            n_blocks: 1,
            act_stride_u32: (k / 4) as u32,
            sa_stride: (k / 32) as u32,
            apply_rw: 0,
        };
        let gx = (rows as u32).div_ceil(if cfg!(target_os = "macos") { 16 } else { 8 });
        gpu.run_items(&[Item::Dispatch2(&p_ref, bytemuck::bytes_of(&pc), gx, 2, true)], 1).unwrap();
        gpu.run_items(&[Item::Dispatch2(&p_str, bytemuck::bytes_of(&pc), gx, 2, true)], 1).unwrap();

        let mut y_ref = vec![0.0f32; 32 * rows];
        let mut y_str = vec![0.0f32; 32 * rows];
        gpu.read_buf(&b_out_ref, bytemuck::cast_slice_mut(&mut y_ref)).unwrap();
        gpu.read_buf(&b_out_str, bytemuck::cast_slice_mut(&mut y_str)).unwrap();
        assert_eq!(y_ref, y_str, "Q4_K M=4 dedup strided must be bit-identical to packed");

        // Grouped prefill `qwen4_moe_mm` (`MODE=0`, `BN=32`) parity check (requires hardware CoopMat on Vulkan)
        let cm = &gpu.coopmat;
        let wave32 = gpu.has_ssc && gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32 && gpu.coop_mat_f16;
        if !cfg!(target_os = "macos") && !(cm.supported && (cm.f16_m == 8 || wave32)) {
            eprintln!("skipping grouped prefill: no XMX or Wave32 WMMA");
            return;
        }
        eprintln!("grouped prefill: {} F16 {}x{}x{}", gpu.info().lines().next().unwrap_or("GPU"), cm.f16_m, cm.f16_n, cm.f16_k);
        let x_f16: Vec<u16> = (0..(4 * k))
            .map(|i| half::f16::from_f32(((i % 19) as f32 - 9.0) * 0.05).to_bits())
            .collect();
        let b_xf16 = gpu.alloc((x_f16.len() * 2) as u64).unwrap();
        gpu.write_buf(&b_xf16, bytemuck::cast_slice(&x_f16)).unwrap();
        let sorted_slots: [u32; 3] = [0, 2, 1]; // k_exp = 1 -> token indices 0, 2, 1
        let b_sslots = gpu.alloc(12).unwrap();
        gpu.write_buf(&b_sslots, bytemuck::cast_slice(&sorted_slots)).unwrap();

        let ttab_ref: [u32; 1 + 2 * 3] = [2, active_eids[1], 0, 2, active_eids[3], 2, 1];
        let ttab_str: [u32; 1 + 2 * 3] = [2, 1, 0, 2, 3, 2, 1];
        let b_tt_ref = gpu.alloc(28).unwrap();
        gpu.write_buf(&b_tt_ref, bytemuck::cast_slice(&ttab_ref)).unwrap();
        let b_tt_str = gpu.alloc(28).unwrap();
        gpu.write_buf(&b_tt_str, bytemuck::cast_slice(&ttab_str)).unwrap();
        let b_dummy = gpu.alloc(16).unwrap();

        let b_mm_ref = gpu.alloc((3 * rows * 2) as u64).unwrap();
        let b_mm_str = gpu.alloc((3 * rows * 2) as u64).unwrap();
        let pm_ref = pipe_q4_moe_mm_strided(
            &gpu, 0, Q4_MOE_Q4K, 32, true, false, 0, 0, false,
            &b_codes_packed, &b_params_packed, &b_xf16, &b_sslots, &b_tt_ref, &b_dummy, &b_mm_ref, &b_tab,
        ).unwrap();
        let pm_str = pipe_q4_moe_mm_strided(
            &gpu, 0, Q4_MOE_Q4K, 32, true, false, bundle_stride as u32, bundle_stride as u32, false,
            &b_pool_c, &b_pool_p, &b_xf16, &b_sslots, &b_tt_str, &b_dummy, &b_mm_str, &b_tab,
        ).unwrap();
        let pc_mm = PcQ4MoeMm { m: rows as u32, k: k as u32, k_exp: 1 };
        gpu.run_items(&[Item::Dispatch2(&pm_ref, bytemuck::bytes_of(&pc_mm), 1, 2, true)], 1).unwrap();
        gpu.run_items(&[Item::Dispatch2(&pm_str, bytemuck::bytes_of(&pc_mm), 1, 2, true)], 1).unwrap();

        let mut mm_ref = vec![0u16; 3 * rows];
        let mut mm_str = vec![0u16; 3 * rows];
        gpu.read_buf(&b_mm_ref, bytemuck::cast_slice_mut(&mut mm_ref)).unwrap();
        gpu.read_buf(&b_mm_str, bytemuck::cast_slice_mut(&mut mm_str)).unwrap();
        assert_eq!(mm_ref, mm_str, "qwen4_moe_mm strided must be bit-identical to packed");
    }
}
