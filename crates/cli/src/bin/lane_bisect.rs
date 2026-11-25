//! Row-level bisect of the CPU lane split: one step, truncated after
//! block 0's xn wave; dump qkv row stats on both sides of the split.
//! Modes come from the same envs as the lane (QWEN_CPU_*).
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let model = Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let g = Gguf::open(model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    let gpu = vk::Gpu::new()?;
    let mut graph = GpuDecode::new(&g, &cfg, &sc, &gpu, 512)?;
    // block 0's xn wave: rms, [sig], qkv, gate, beta, alpha, [wait] —
    // steps: 1 rms + 1 sig + 4 matvecs + 1 wait = 7 (part mode)
    graph.debug_max_steps = Some(std::env::var("LANE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(7));
    let _ = graph.step(&gpu, &g, 760, 0)?;
    let qkv = graph.read_role(&gpu, "qkv")?;
    let n = qkv.len();
    let share: f32 = std::env::var("QWEN_CPU_SHARE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let split = ((10240f32) * (1.0 - share)) as usize & !7;
    let norm = |v: f32| (v.abs() * 1000.0).round() / 1000.0;
    let show = |lo: usize, hi: usize| -> String {
        qkv[lo.min(n)..hi.min(n)]
            .iter()
            .map(|v| format!("{:.3}", v))
            .collect::<Vec<_>>()
            .join(", ")
    };
    println!("mode: share={share} split={split} rows={n}");
    println!("qkv[{}..{}]:      {}", split.saturating_sub(4), split, show(split.saturating_sub(4), split));
    println!("qkv[{}..{}]:      {}", split, split + 8, show(split, split + 8));
    let abs = |r: std::ops::Range<usize>| {
        r.map(|i| qkv[i].abs()).fold(0f32, f32::max)
    };
    println!("max|qkv[0..split)| = {:.4}", abs(0..split.min(n)));
    println!("max|qkv[split..]|  = {:.4}", abs(split..n));

    // GPU's view of the plane (debug roles), as raw u32
    let pv: Vec<f32> = graph.read_role(&gpu, "q8_xn_dbg")?;
    let sv: Vec<f32> = graph.read_role(&gpu, "sa_xn_dbg")?;
    let pw: Vec<u32> = pv.iter().map(|f| f.to_bits()).collect();
    let sw: Vec<u32> = sv.iter().map(|f| f.to_bits()).collect();
    println!("GPU plane[0..8]: {:08x?}", &pw[..8]);
    println!("GPU sa[0..4]:    {:08x?}", &sw[..4]);
    let mut h = 2166136261u32;
    for i in 0..(pw.len() / 16) { h = h.wrapping_mul(16777619) ^ pw[i * 16]; }
    for i in 0..sw.len() { h = h.wrapping_mul(16777619) ^ sw[i]; }
    println!("host hash of GPU-read plane = {h:08x}");

    // shader's-eye view of the CPU's alpha/beta rows: the ALPHA_BETA
    // consumer (8th step) writes gb; compare vs the GPU-computed double
    for k in graph.step_kinds(14) {
        println!("{k}");
    }
    let stg: Vec<f32> = graph.read_staging_for_role(&gpu, "qkv")?;
    println!("staging qkv[7008..7016]: {:?}", &stg[7008.min(stg.len())..(7016).min(stg.len())]);
    let gv = graph.gpu_view_of_role(&gpu, "qkv", 7008, 7016)?;
    println!("GPU-view  qkv[7008..7016]: {gv:?}");
    let cv: Vec<f32> = graph.read_role(&gpu, "conv")?;
    println!("conv[7008..7016]: {:?}", &cv[7008.min(cv.len())..(7016).min(cv.len())]);
    // post-consume out rows: which CPU rows differ between modes
    println!("qkv rows 7008..7040: {:?}", &qkv[7008..7040]);
    println!("qkv rows 7196..7212: {:?}", &qkv[7196..7212]);
    println!("qkv rows 7408..7416: {:?}", &qkv[7408..7416]);
    println!("qkv rows 10232..10240: {:?}", &qkv[10232..10240]);

    // ground truth: host-side recompute of row 7008 from the graph's OWN
    // f32 xn, using the bench-gated scalar kernel path
    let xn = graph.read_role(&gpu, "xn")?;
    let (q8, sa) = quant::quantize_acts(&xn);
    let entry = sc.tensor("blk.0.attn_qkv.weight").ok_or_else(|| anyhow::anyhow!("no tensor"))?;
    for row in [7008usize, 7009usize, 7010usize] {
    let bpr = (entry.n_blocks / entry.rows) as usize;
    let codes = sc.codes(entry);
    let params = sc.params(entry);
    let mut acc = 0f32;
    for b in 0..bpr {
        let u0 = u32::from_le_bytes(params[row * bpr * 8 + b * 8..row * bpr * 8 + b * 8 + 4].try_into().unwrap());
        let u1 = u32::from_le_bytes(params[row * bpr * 8 + b * 8 + 4..row * bpr * 8 + b * 8 + 8].try_into().unwrap());
        let d = half::f16::from_bits((u0 & 0xFFFF) as u16).to_f32();
        for ib in 0..8 {
            let ls = ((u1 >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF) | (((u0 >> 16) >> (2 * ib)) & 3) << 4;
            let dl = d * (ls as f32 - 32.0);
            let qs = &codes[row * bpr * 128 + b * 128 + ib * 16..row * bpr * 128 + b * 128 + ib * 16 + 16];
            let acts = &q8[b * 256 + ib * 32..b * 256 + ib * 32 + 32];
            let mut dot = 0i32;
            for j in 0..16 {
                dot += quant::ggml_tables::KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as i32 * acts[j] as i32
                    + quant::ggml_tables::KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32 * acts[j + 16] as i32;
            }
            acc += dl * sa[b * 8 + ib] * dot as f32;
        }
    }
    println!("host recompute of qkv[{row}] from the graph's xn = {acc:.4}");
    println!("graph qkv[{row}]                                 = {:.4}", qkv[row]);
    }
    Ok(())
}


