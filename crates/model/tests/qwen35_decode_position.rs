#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! Decode cost against context position for the dense Qwen3.5 Metal decode graph, and the
//! fused decode attention that stages its loads against the plain one.
//!
//! For each position two graphs of the same weights are prefilled from scratch to that many
//! tokens: one with the plain fused attention (one position per load,
//! `LUNATIC_ATTN_STAGE=0`) and one that stages `QWEN35_TEST_STAGE` positions' K and V per lane
//! ahead of the online-softmax updates. The recorded
//! step of the plain graph is timed at the real position and at position 100 (everything but
//! the attention over the context is the same work), a step of each graph is timed whole and
//! with only the weight matvecs, and both graphs then take greedy steps from the same state:
//! the logits after each step must be identical and the tokens the same.
//!
//! ```sh
//! QWEN35_TEST_MODEL=models/Qwen3.5-4B-Q4_K_M.gguf QWEN35_TEST_POSITIONS=2048,8192,16384 QWEN35_TEST_STAGE=4 \
//! cargo test --release --locked --features metal -p model --test qwen35_decode_position -- --ignored --nocapture
//! ```
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use model::Config;
use std::path::PathBuf;
use std::time::Instant;

const CHUNK: usize = 512;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Prefill `graph` from scratch to `n` synthetic tokens; returns (wall seconds, GPU seconds).
fn prefill(graph: &mut GpuDecode, pf: &GpuPrefill, gpu: &vk::Gpu, g: &Gguf, ids: &[u32]) -> anyhow::Result<(f64, f64)> {
    graph.reset_state(gpu)?;
    let t = Instant::now();
    let mut pos = 0u32;
    let mut gpu_secs = 0.0;
    for chunk in ids.chunks(CHUNK) {
        let (_, gs) = pf.run(graph, gpu, g, chunk, pos)?;
        gpu_secs += gs;
        pos += chunk.len() as u32;
    }
    Ok((t.elapsed().as_secs_f64(), gpu_secs))
}

fn time_steps(graph: &mut GpuDecode, gpu: &vk::Gpu, g: &Gguf, token: u32, pos: u32, steps: usize, only_matvecs: bool) -> anyhow::Result<(f64, f64)> {
    graph.debug_only_matvecs = only_matvecs;
    let _ = graph.step(gpu, g, token, pos)?;
    let t = Instant::now();
    let mut gpu_secs = 0.0;
    for _ in 0..steps {
        let (_, gs) = graph.step(gpu, g, token, pos)?;
        gpu_secs += gs;
    }
    let wall = t.elapsed().as_secs_f64() / steps as f64;
    Ok((wall, gpu_secs / steps as f64))
}

#[test]
#[ignore = "needs QWEN35_TEST_MODEL and a Metal GPU"]
fn decode_cost_against_position() -> anyhow::Result<()> {
    let Some(model) = std::env::var_os("QWEN35_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("skipping: set QWEN35_TEST_MODEL");
        return Ok(());
    };
    let positions: Vec<usize> = std::env::var("QWEN35_TEST_POSITIONS")
        .unwrap_or_else(|_| "2048,8192,16384".into())
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    let steps = env_usize("QWEN35_TEST_STEPS", 12);
    let stage = env_usize("QWEN35_TEST_STAGE", 4);
    let check_steps = env_usize("QWEN35_TEST_CHECK_STEPS", 16);
    let ctx = (positions.iter().copied().max().unwrap_or(1024) + 1024 + check_steps).max(4096) as u32;

    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;

    // Plain: one position per load. Staged: `stage` positions' K and V per lane ahead of the
    // online-softmax updates. Single-threaded here: nothing else reads the environment while
    // the graphs are built.
    unsafe { std::env::set_var("LUNATIC_ATTN_STAGE", "0") };
    let t0 = Instant::now();
    let mut plain = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
    println!("plain graph built in {:?} ({} dispatches per token), ctx {ctx}", t0.elapsed(), plain.steps());
    unsafe { std::env::set_var("LUNATIC_ATTN_STAGE", stage.to_string()) };
    let t0 = Instant::now();
    let mut staged = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
    println!("staged graph (batch {stage}) built in {:?}", t0.elapsed());
    let pf_plain = GpuPrefill::new(&plain, &g, &sc, &gpu, CHUNK)?;
    let pf_staged = GpuPrefill::new(&staged, &g, &sc, &gpu, CHUNK)?;
    unsafe { std::env::remove_var("LUNATIC_ATTN_STAGE") };

    for &n in &positions {
        let ids: Vec<u32> = (0..n).map(|i| ((i as u64 * 7919 + 13) % 150_000) as u32).collect();
        let (pw, pg) = prefill(&mut plain, &pf_plain, &gpu, &g, &ids)?;
        let (sw, sg) = prefill(&mut staged, &pf_staged, &gpu, &g, &ids)?;
        println!("position {n}: prefill {pw:.2} s wall ({pg:.2} s GPU) for the plain graph, {sw:.2} s ({sg:.2} s GPU) for the staged graph");
        let pos = n as u32;

        // The recorded step of the plain graph with the position register at the real position
        // and at 100: everything but the attention over the context is the same work.
        for p in [pos, 100, pos, 100] {
            let (t, tg) = time_steps(&mut plain, &gpu, &g, 7, p, steps, false)?;
            println!("position {n}: plain recorded step at position {p}: {:.3} ms (GPU {:.3})", t * 1e3, tg * 1e3);
        }

        let (p_full, p_full_gpu) = time_steps(&mut plain, &gpu, &g, 7, pos, steps, false)?;
        let (s_full, s_full_gpu) = time_steps(&mut staged, &gpu, &g, 7, pos, steps, false)?;
        let (p_mv, _) = time_steps(&mut plain, &gpu, &g, 7, pos, steps, true)?;
        let (s_mv, _) = time_steps(&mut staged, &gpu, &g, 7, pos, steps, true)?;
        let (p_full2, _) = time_steps(&mut plain, &gpu, &g, 7, pos, steps, false)?;
        let (s_full2, _) = time_steps(&mut staged, &gpu, &g, 7, pos, steps, false)?;
        let p_full = 0.5 * (p_full + p_full2);
        let s_full = 0.5 * (s_full + s_full2);
        println!(
            "position {n}: step plain {:.3} ms (GPU {:.3}), staged {:.3} ms (GPU {:.3}); matvecs only plain {:.3} ms, staged {:.3} ms; not a weight read: plain {:.3} ms, staged {:.3} ms; ratio {:.2}x",
            p_full * 1e3,
            p_full_gpu * 1e3,
            s_full * 1e3,
            s_full_gpu * 1e3,
            p_mv * 1e3,
            s_mv * 1e3,
            (p_full - p_mv) * 1e3,
            (s_full - s_mv) * 1e3,
            p_full / s_full,
        );

        // Matched cut: both graphs restart from the same prefill, take greedy steps with the
        // same tokens and must hold the same logits after every step.
        prefill(&mut plain, &pf_plain, &gpu, &g, &ids)?;
        prefill(&mut staged, &pf_staged, &gpu, &g, &ids)?;
        plain.debug_only_matvecs = false;
        staged.debug_only_matvecs = false;
        let mut tok = 7u32;
        let mut trace = Vec::new();
        for k in 0..check_steps as u32 {
            let (a, _) = plain.step(&gpu, &g, tok, pos + k)?;
            let (b, _) = staged.step(&gpu, &g, tok, pos + k)?;
            let la = plain.read_role(&gpu, "logits")?;
            let lb = staged.read_role(&gpu, "logits")?;
            let mut worst = 0.0f32;
            let mut differing = 0usize;
            for (x, y) in la.iter().zip(&lb) {
                if x.to_bits() != y.to_bits() {
                    differing += 1;
                    worst = worst.max((x - y).abs());
                }
            }
            if a != b || differing > 0 {
                println!("position {n}, step {k}: plain token {a}, staged token {b}, {differing} logits differ, largest difference {worst}");
                anyhow::bail!("staged decode attention changed the output at position {n}, step {k}");
            }
            trace.push(a);
            tok = a;
        }
        println!("position {n}: {check_steps} greedy steps from token 7, logits identical after every step; tokens {trace:?}");
    }
    Ok(())
}
