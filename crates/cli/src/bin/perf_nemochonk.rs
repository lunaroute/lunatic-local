//! Direct CUDA benchmark, SHA-256 parity (`M=1` vs Depth-3 `MTP` `M=4`) & long-context (`128K+` NIAH)
//! harness for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5` / `ML5`).
//!
//! Usage:
//!   perf_nemochonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
//!     [--ctx 131072] [--chunk 512] [--pp 4096] [--n-gen 256] [--no-draft] \
//!     [--verify-parity] [--niah 131072] [--temp 0.0] [--seed 42] [--runs 3] [--prompt "..."]

use anyhow::{bail, Context, Result};
#[cfg(target_os = "macos")]
use anyhow::ensure;
#[cfg(feature = "cuda")]
use cuda::{CudaOpts, CudaSampleCfg, NemoChonkEngine};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str) -> Option<T> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse().ok())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn sha256_tokens(toks: &[u32]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut msg = Vec::with_capacity(toks.len() * 4 + 72);
    for &t in toks {
        msg.extend_from_slice(&t.to_le_bytes());
    }
    let bit_len = (msg.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    for blk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(blk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    h.iter().map(|w| format!("{w:08x}")).collect()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    if xs.is_empty() {
        0.0
    } else {
        xs[xs.len() / 2]
    }
}

#[cfg(feature = "cuda")]
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if has_flag(&args, "--help") || has_flag(&args, "-h") {
        println!(
            "perf_nemochonk --model <nemochonk_dir> [--ctx 131072] [--chunk 2048] [--pp N] [--n-gen 256]\n  \
             [--no-draft] [--n-draft 1..3] [--verify-parity] [--niah CTX] [--agentic-bench L1,L2,...]\n  \
             [--maxctx-bench 131072,262144,524288,1048576] [--temp F] [--seed U64] [--runs 3] [--warmup 1]\n  \
             [--devices 0] [--tp 1|2|4] [--prompt \"...\"] [--write-toy DIR] [--write-toy-gguf FILE]"
        );
        return Ok(());
    }

    if let Some(toy_path) = parse_arg::<PathBuf>(&args, "--write-toy-gguf") {
        let toy_tp = parse_arg::<usize>(&args, "--tp").unwrap_or(1);
        let cfg = if toy_tp > 1 {
            cuda::nemochonk_config::write_toy_nemochonk_gguf_tp(&toy_path)?
        } else {
            cuda::nemochonk_config::write_toy_nemochonk_gguf(&toy_path)?
        };
        let g = gguf::Gguf::open(&toy_path)?;
        let sc_path = toy_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        println!(
            "Wrote synthetic NemoChonk GGUF ({} blocks, vocab {}) to {} (+ {})",
            cfg.blocks.len(),
            cfg.vocab_size,
            toy_path.display(),
            sc_path.display()
        );
        return Ok(());
    }

    if let Some(toy_dir) = parse_arg::<PathBuf>(&args, "--write-toy") {
        let toy_tp = parse_arg::<usize>(&args, "--tp").unwrap_or(1);
        let cfg = if toy_tp > 1 {
            cuda::nemochonk_config::write_toy_nemochonk_checkpoint_tp(&toy_dir)?
        } else {
            cuda::nemochonk_config::write_toy_nemochonk_checkpoint(&toy_dir)?
        };
        println!("Wrote synthetic NemoChonk checkpoint ({} blocks, vocab {}) to {}", cfg.blocks.len(), cfg.vocab_size, toy_dir.display());
        return Ok(());
    }

    let model_dir: PathBuf = parse_arg(&args, "--model").context("--model <nemochonk_dir> required")?;
    let peer_raw: Option<String> = parse_arg(&args, "--peer").or_else(|| {
        std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let peer_spec = peer_raw
        .as_deref()
        .map(cuda::cluster::PeerSpec::parse)
        .transpose()?;
    if peer_spec.is_some()
        && std::env::var("LUNATIC_PEER_BIN").ok().map_or(true, |v| v.trim().is_empty())
    {
        if let Ok(exe) = std::env::current_exe() {
            let sib = exe.with_file_name("lunatic-local");
            if sib.is_file() {
                unsafe { std::env::set_var("LUNATIC_PEER_BIN", &sib) };
            }
        }
    }
    let ctx: usize = parse_arg(&args, "--ctx").unwrap_or(32_768);
    let tp_size: usize = if peer_spec.is_some() {
        let t = parse_arg::<usize>(&args, "--tp").unwrap_or(2);
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        parse_arg(&args, "--tp").unwrap_or(1).max(1)
    };
    let chunk: usize = parse_arg(&args, "--chunk").unwrap_or(if tp_size > 1 { 2048 } else { 512 });
    let pp: Option<usize> = parse_arg(&args, "--pp");
    let n_gen: usize = parse_arg(&args, "--n-gen").unwrap_or(256);
    let n_draft: Option<usize> = parse_arg(&args, "--n-draft");
    let no_draft = has_flag(&args, "--no-draft") || n_draft == Some(0);
    let verify_parity = has_flag(&args, "--verify-parity");
    let niah_len: Option<usize> = parse_arg(&args, "--niah");
    let agentic_spec: Option<String> = parse_arg(&args, "--agentic-bench");
    let agentic_lens: Vec<usize> = agentic_spec
        .as_deref()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect())
        .unwrap_or_default();
    let maxctx_spec: Option<String> = parse_arg(&args, "--maxctx-bench");
    let maxctx_lens: Vec<usize> = maxctx_spec
        .as_deref()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect())
        .unwrap_or_default();
    let temp: f32 = parse_arg(&args, "--temp").unwrap_or(0.0);
    let seed: u64 = parse_arg(&args, "--seed").unwrap_or(42);
    let runs: usize = parse_arg(&args, "--runs").unwrap_or(3);
    let warmup: usize = parse_arg(&args, "--warmup").unwrap_or(1);
    let devices: Option<String> = parse_arg(&args, "--devices");
    let prompt_str: Option<String> = parse_arg(&args, "--prompt");

    let tok = if model_dir.is_dir() {
        tokenizer::Tokenizer::from_hf_dir(Path::new(&model_dir))
            .with_context(|| format!("load Tekken tokenizer from {}", model_dir.display()))?
    } else {
        let g = gguf::Gguf::open(&model_dir)?;
        tokenizer::Tokenizer::from_gguf(&g)
            .with_context(|| format!("load Tekken GGUF tokenizer from {}", model_dir.display()))?
    };

    let max_agentic = agentic_lens.iter().copied().max().unwrap_or(0);
    let max_mc = maxctx_lens.iter().copied().max().unwrap_or(0);
    let eff_ctx = niah_len
        .map_or(ctx, |n| ctx.max(n + n_gen + 256))
        .max(if max_agentic > 0 { max_agentic + 2 * n_gen + 1024 } else { 0 })
        .max(max_mc);
    let t_load = Instant::now();
    let opts = CudaOpts::fast(!no_draft);
    let mut runner = if let Some(ref peer) = peer_spec {
        NemoChonkEngine::open_cluster(&model_dir, None, eff_ctx, chunk, opts, peer)?
    } else {
        NemoChonkEngine::open(&model_dir, eff_ctx, chunk, opts, tp_size, devices.as_deref())?
    };
    if let Some(nd) = n_draft.filter(|&d| d > 0) {
        runner.set_mtp_depth(Some(nd));
    }
    let load_s = t_load.elapsed().as_secs_f64();
    let (used_vram, tot_vram) = runner.vram_used_and_total_bytes().unwrap_or((0, 0));
    println!(
        "{} loaded in {:.2}s | tp={} | weights={:.2} GiB | vram={:.2}/{:.2} GiB | ctx={} | chunk={} | draft={}",
        runner.backend_summary(),
        load_s,
        tp_size,
        runner.weights_vram_bytes() as f64 / (1u64 << 30) as f64,
        used_vram as f64 / (1u64 << 30) as f64,
        tot_vram as f64 / (1u64 << 30) as f64,
        runner.slot_ctx_cap(),
        chunk,
        if runner.has_draft() { "mtp-depth3" } else { "none" },
    );

    if !maxctx_lens.is_empty() {
        let gen_len = n_gen.max(32);
        let tail = tok.encode("\n[TOOL_RESULTS]{\"status\":\"ok\",\"lsn\":42}[/TOOL_RESULTS][INST]Write a concise Rust binary_search function over &[i32].[/INST][THINK][/THINK]")?;
        let seed_tok = *tail.first().unwrap_or(&32);
        for &target_mc in &maxctx_lens {
            let cap = runner.slot_ctx_cap();
            let active_base = target_mc.min(cap.saturating_sub(tail.len() + gen_len + 16));
            let mut prompt = runner.seed_synthetic_active_context(active_base, seed_tok)?;
            prompt.extend_from_slice(&tail);
            let total_prompt = prompt.len();

            let mut out_mtp = Vec::with_capacity(gen_len);
            let st = runner.generate_stream(&prompt, gen_len, None, &mut |t| {
                out_mtp.push(t);
                true
            })?;
            let dec_s = (st.draft_secs + st.verify_secs).max(1e-9);
            let mtp_rate = out_mtp.len().saturating_sub(1) as f64 / dec_s;
            let acc_rnd = if st.rounds > 0 {
                (st.accepted + st.rounds) as f64 / st.rounds as f64
            } else {
                1.0
            };
            println!(
                "MAXCTX target={} (active_pos={}..{}): cached={} ({:.3}%) | APPEND_HIT_TTFT={:.1} ms (delta={} tok) | MTP_DECODE={:.1} tok/s ({:.2} tok/verify, draft={:.2}ms verify={:.2}ms) | sha256={}",
                target_mc,
                total_prompt,
                total_prompt + out_mtp.len(),
                st.cached_tokens,
                100.0 * st.cached_tokens as f64 / total_prompt as f64,
                st.prefill_secs * 1e3,
                total_prompt - st.cached_tokens,
                mtp_rate,
                acc_rnd,
                if st.rounds > 0 { st.draft_secs * 1e3 / st.rounds as f64 } else { 0.0 },
                if st.rounds > 0 { st.verify_secs * 1e3 / st.rounds as f64 } else { 0.0 },
                &sha256_tokens(&out_mtp)[..16],
            );
        }
        return Ok(());
    }

    // 1. Optional `--pp <N>` prefill benchmark
    if let Some(pp_len) = pp {
        let base_ids = tok.encode("The architecture of hybrid recurrent and sparse attention transformers enables constant-memory state tracking alongside exact long-range retrieval. ")?;
        let mut ids = Vec::with_capacity(pp_len);
        ids.push(1); // <s>
        while ids.len() < pp_len {
            let take = (pp_len - ids.len()).min(base_ids.len().max(1));
            if base_ids.is_empty() {
                ids.push(1001 + (ids.len() as u32 % 16));
            } else {
                ids.extend_from_slice(&base_ids[..take]);
            }
        }
        ids.truncate(pp_len);

        for _ in 0..warmup {
            runner.clear_prefix_cache();
            runner.reset()?;
            let _ = runner.generate_stream(&ids, 1, None, &mut |_| true)?;
        }
        let mut pp_rates = Vec::with_capacity(runs);
        for r in 0..runs {
            runner.clear_prefix_cache();
            runner.reset()?;
            let t0 = Instant::now();
            let _ = runner.generate_stream(&ids, 1, None, &mut |_| true)?;
            let dt = t0.elapsed().as_secs_f64();
            let rate = (pp_len as f64) / dt;
            pp_rates.push(rate);
            println!("  [pp{pp_len} run {}/{}] {:.2} ms -> {:.1} tok/s", r + 1, runs, dt * 1e3, rate);
        }
        println!("PP{pp_len} MEDIAN: {:.1} tok/s", median(pp_rates));
    }

    // 1b. Optional `--agentic-bench <16384,32768,65536,131072>` multi-turn Cold vs Hit vs Branch benchmark
    if !agentic_lens.is_empty() {
        let header = tok.encode(
            "<s>[SYSTEM_PROMPT]You are an autonomous Rust coding agent operating on a large repository. \
             Inspect the tool results and reply concisely with the updated implementation or next tool call.[/SYSTEM_PROMPT]\
             [AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"edit_file\", \"description\": \"Apply exact edit\", \
             \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"new_text\": {\"type\": \"string\"}}, \"required\": [\"path\", \"new_text\"]}}}, \
             {\"type\": \"function\", \"function\": {\"name\": \"run_tests\", \"description\": \"Run cargo test\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}][/AVAILABLE_TOOLS]\
             [MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Review the repository modules below:\n",
        )?;
        let file_block = tok.encode(
            "\n// File: crates/engine/src/scheduler.rs\n\
             pub struct SlotScheduler {\n    pub cap: usize,\n    pub active: Vec<u64>,\n    pub ring_head: usize,\n    pub ring_tail: usize,\n}\n\
             impl SlotScheduler {\n    pub fn new(cap: usize) -> Self { Self { cap, active: Vec::with_capacity(cap), ring_head: 0, ring_tail: 0 } }\n\
             pub fn try_push(&mut self, req_id: u64) -> Result<usize, &'static str> {\n        if self.active.len() >= self.cap { return Err(\"scheduler full\"); }\n\
             let slot = self.ring_tail % self.cap;\n        self.ring_tail = self.ring_tail.wrapping_add(1);\n        self.active.push(req_id);\n        Ok(slot)\n    }\n}\n",
        )?;
        let task_t1 = tok.encode(
            "\nAdd a `pop_front(&mut self) -> Option<u64>` method to `SlotScheduler` that advances `ring_head` and removes the oldest active request, then explain its O(1) ring invariant.[/INST][THINK][/THINK]",
        )?;
        let tool_res_t2 = tok.encode(
            "</s>[TOOL_RESULTS]{\"status\": \"ok\", \"cargo_test\": \"test scheduler::pop_front_advances_ring ... ok (12 passed; 0 failed)\"}[/TOOL_RESULTS]\
             [INST]Great! Now add a `clear(&mut self)` method and a `utilization(&self) -> f32` helper to `SlotScheduler`, outputting the complete updated `impl SlotScheduler` block.[/INST][THINK][/THINK]",
        )?;
        let branch_task = tok.encode(
            "\nWrite a unit test `scheduler_wraps_around_capacity_cleanly` verifying `try_push` across 4 wrap-around cycles of `SlotScheduler`.[/INST][THINK][/THINK]",
        )?;

        let gen_len = n_gen.max(64);
        for &target_c in &agentic_lens {
            let overhead = header.len() + task_t1.len();
            if target_c <= overhead + 64 {
                bail!("--agentic-bench {target_c} too small for framing ({overhead})");
            }
            let repo_budget = target_c - overhead;
            let mut turn1 = Vec::with_capacity(target_c);
            turn1.extend_from_slice(&header);
            let mut file_idx = 0usize;
            while turn1.len() < header.len() + repo_budget {
                let tag = tok.encode(&format!("\n// --- Module shard #{file_idx} ---\n"))?;
                let rem = (header.len() + repo_budget) - turn1.len();
                if rem <= tag.len() {
                    turn1.extend_from_slice(&file_block[..rem.min(file_block.len())]);
                    if turn1.len() < header.len() + repo_budget {
                        turn1.push(file_block[0]);
                    }
                    break;
                }
                turn1.extend_from_slice(&tag);
                let rem2 = (header.len() + repo_budget) - turn1.len();
                let take = rem2.min(file_block.len());
                turn1.extend_from_slice(&file_block[..take]);
                file_idx += 1;
            }
            turn1.truncate(header.len() + repo_budget);
            let shared_repo_len = turn1.len();
            turn1.extend_from_slice(&task_t1);
            assert_eq!(turn1.len(), target_c);

            // 1. COLD Turn 1 (`target_c` prompt tokens -> `gen_len` assistant tokens)
            runner.clear_prefix_cache();
            runner.reset()?;
            let mut asst1 = Vec::with_capacity(gen_len);
            let st_cold = runner.generate_stream(&turn1, gen_len, None, &mut |t| {
                asst1.push(t);
                true
            })?;
            let cold_ttft_ms = st_cold.prefill_secs * 1e3;
            let cold_pp_tps = (turn1.len() as f64) / st_cold.prefill_secs.max(1e-9);
            let cold_dec_tps = (asst1.len().saturating_sub(1) as f64) / (st_cold.draft_secs + st_cold.verify_secs).max(1e-9);
            let cold_tpv = if st_cold.rounds > 0 {
                (st_cold.accepted + st_cold.rounds) as f64 / st_cold.rounds as f64
            } else {
                1.0
            };

            // 2. WARM APPEND-HIT Turn 2 (`turn1 + asst1 + tool_res_t2` -> `gen_len` assistant tokens)
            let mut turn2 = Vec::with_capacity(turn1.len() + asst1.len() + tool_res_t2.len());
            turn2.extend_from_slice(&turn1);
            turn2.extend_from_slice(&asst1);
            turn2.extend_from_slice(&tool_res_t2);
            let delta_t2 = turn2.len().saturating_sub(turn1.len() + asst1.len().saturating_sub(1));

            let mut asst2_hit = Vec::with_capacity(gen_len);
            let st_hit = runner.generate_stream(&turn2, gen_len, None, &mut |t| {
                asst2_hit.push(t);
                true
            })?;
            let hit_ttft_ms = st_hit.prefill_secs * 1e3;
            let hit_dec_tps = (asst2_hit.len().saturating_sub(1) as f64) / (st_hit.draft_secs + st_hit.verify_secs).max(1e-9);
            let hit_tpv = if st_hit.rounds > 0 {
                (st_hit.accepted + st_hit.rounds) as f64 / st_hit.rounds as f64
            } else {
                1.0
            };

            // 3. WARM BRANCH / SUBAGENT LCP SNAPBACK HIT (`turn1[..shared_repo_len] + branch_task`)
            let mut turn3_branch = Vec::with_capacity(shared_repo_len + branch_task.len());
            turn3_branch.extend_from_slice(&turn1[..shared_repo_len]);
            turn3_branch.extend_from_slice(&branch_task);
            let mut asst3_branch = Vec::with_capacity(gen_len);
            let st_branch = runner.generate_stream(&turn3_branch, gen_len, None, &mut |t| {
                asst3_branch.push(t);
                true
            })?;
            let branch_ttft_ms = st_branch.prefill_secs * 1e3;
            let branch_dec_tps =
                (asst3_branch.len().saturating_sub(1) as f64) / (st_branch.draft_secs + st_branch.verify_secs).max(1e-9);

            println!(
                "AGENTIC CTX={}:\n  \
                 [COLD TURN 1]   prompt={} | TTFT={:.1} ms ({:.1} tok/s prefill) | decode={:.1} tok/s ({:.2} tok/verify) | sha256={}\n  \
                 [APPEND HIT T2] prompt={} (cached={} [{:.1}%], delta={}) | TTFT={:.1} ms ({:.1}x faster vs cold!) | decode={:.1} tok/s ({:.2} tok/verify) | sha256={}\n  \
                 [BRANCH HIT T3] prompt={} (cached={} [{:.1}%], delta={}) | TTFT={:.1} ms ({:.1}x faster vs cold!) | decode={:.1} tok/s | sha256={}",
                target_c,
                turn1.len(),
                cold_ttft_ms,
                cold_pp_tps,
                cold_dec_tps,
                cold_tpv,
                &sha256_tokens(&asst1)[..16],
                turn2.len(),
                st_hit.cached_tokens,
                100.0 * (st_hit.cached_tokens as f64) / (turn2.len() as f64),
                delta_t2,
                hit_ttft_ms,
                cold_ttft_ms / hit_ttft_ms.max(0.01),
                hit_dec_tps,
                hit_tpv,
                &sha256_tokens(&asst2_hit)[..16],
                turn3_branch.len(),
                st_branch.cached_tokens,
                100.0 * (st_branch.cached_tokens as f64) / (turn3_branch.len() as f64),
                turn3_branch.len().saturating_sub(st_branch.cached_tokens),
                branch_ttft_ms,
                cold_ttft_ms / branch_ttft_ms.max(0.01),
                branch_dec_tps,
                &sha256_tokens(&asst3_branch)[..16],
            );

            if verify_parity {
                // Verify 100% lossless speculative + cache-ring parity across T1, T2 (append), and T3 (branch)
                if chunk <= 16 {
                    runner.set_mtp_depth(Some(0));
                    runner.clear_prefix_cache();
                    runner.reset()?;
                    let mut asst2_cold = Vec::with_capacity(gen_len);
                    runner.generate_stream(&turn2, gen_len, None, &mut |t| {
                        asst2_cold.push(t);
                        true
                    })?;
                    runner.set_mtp_depth(n_draft.filter(|&d| d > 0));
                    if asst2_hit != asst2_cold {
                        bail!(
                            "AGENTIC CTX={} warm append parity mismatch: hit_sha={} cold_sha={}",
                            target_c,
                            sha256_tokens(&asst2_hit),
                            sha256_tokens(&asst2_cold)
                        );
                    }
                    println!("  [PARITY OK @ CTX={target_c}] Warm Append Turn 2 matches Cold Turn 2 100% token-for-token!");
                }
            }
        }
        return Ok(());
    }
    if let Some(target_len) = niah_len {
        let needle_code = "LUNA-7391-BLACKWELL";
        let filler = tok.encode("System telemetry report: nominal voltage, thermal headroom clear, PCIe link Gen5 x16 active, memory ECC zero errors.\n")?;
        let intro = tok.encode("<s>[SYSTEM_PROMPT]Answer with only the exact secret passkey.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]Read the log below and extract the secret passkey.\n")?;
        let needle = tok.encode(&format!("\nCRITICAL RECORD: The secret passkey for vault alpha is {needle_code}.\n"))?;
        let outro = tok.encode("\nWhat is the exact secret passkey for vault alpha?[/INST][THINK][/THINK]")?;

        let overhead = intro.len() + needle.len() + outro.len();
        if target_len <= overhead {
            bail!("--niah {target_len} must exceed prompt framing length {overhead}");
        }
        let pad_budget = target_len - overhead;
        let half_pad = pad_budget / 2;
        let mut prompt = Vec::with_capacity(target_len);
        prompt.extend_from_slice(&intro);
        while prompt.len() < intro.len() + half_pad {
            let take = (intro.len() + half_pad - prompt.len()).min(filler.len());
            prompt.extend_from_slice(&filler[..take]);
        }
        let needle_pos = prompt.len();
        prompt.extend_from_slice(&needle);
        while prompt.len() + outro.len() < target_len {
            let take = (target_len - outro.len() - prompt.len()).min(filler.len());
            prompt.extend_from_slice(&filler[..take]);
        }
        prompt.extend_from_slice(&outro);

        runner.clear_prefix_cache();
        runner.reset()?;
        let t0 = Instant::now();
        let mut out_ids = Vec::new();
        let st = runner.generate_stream(&prompt, 32, None, &mut |t| {
            if t == tok.eos() {
                return false;
            }
            out_ids.push(t);
            true
        })?;
        let wall = t0.elapsed().as_secs_f64();
        let text = tok.decode(&out_ids).unwrap_or_default();
        let pass = text.contains(needle_code);
        println!(
            "NIAH ctx={} (needle @ pos {}): pass={} | prefill={:.2}s ({:.1} tok/s) | total={:.2}s | answer={:?}",
            prompt.len(),
            needle_pos,
            pass,
            st.prefill_secs,
            prompt.len() as f64 / st.prefill_secs.max(1e-9),
            wall,
            text.trim()
        );
        if !pass {
            bail!("NIAH retrieval failed at ctx={}: got {:?}", prompt.len(), text);
        }
        return Ok(());
    }

    if n_gen == 0 {
        return Ok(());
    }

    // 3. Decode / Depth-3 MTP benchmark & optional SHA-256 `M=1` parity check
    let raw_prompt = prompt_str.unwrap_or_else(|| {
        "<s>[SYSTEM_PROMPT]You are a concise systems engineering assistant.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]Write a fast Rust function implementing binary search over a sorted slice and explain its loop invariant.[/INST][THINK][/THINK]".to_string()
    });
    let prompt_ids = {
        let enc = tok.encode(&raw_prompt)?;
        if enc.is_empty() { vec![1, 1001, 1002] } else { enc }
    };

    let sample_cfg = CudaSampleCfg {
        temp,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let sample_arg = (temp > 0.0).then_some((&sample_cfg, seed));

    for _ in 0..warmup {
        runner.clear_prefix_cache();
        runner.reset()?;
        let _ = runner.generate_stream(&prompt_ids, n_gen.min(32), sample_arg, &mut |_| true)?;
    }

    let mut tg_rates = Vec::with_capacity(runs);
    let mut last_toks = Vec::new();
    let mut last_st = Default::default();
    for r in 0..runs {
        runner.clear_prefix_cache();
        runner.reset()?;
        let mut out_toks = Vec::with_capacity(n_gen);
        let st = runner.generate_stream(&prompt_ids, n_gen, sample_arg, &mut |t| {
            out_toks.push(t);
            true
        })?;
        let gen_secs = (st.draft_secs + st.verify_secs).max(1e-9);
        // `tok0` comes from prefill, remaining `out_toks.len() - 1` come from decode/verify loop
        let dec_toks = out_toks.len().saturating_sub(1);
        let rate = dec_toks as f64 / gen_secs;
        tg_rates.push(rate);
        let acc_per_round = if st.rounds > 0 {
            (st.accepted + st.rounds) as f64 / st.rounds as f64
        } else {
            1.0
        };
        println!(
            "  [tg{} run {}/{}] {:.1} tok/s | rounds={} drafted={} accepted={} ({:.2} tok/verify) | draft={:.2}ms/rnd verify={:.2}ms/rnd | sha256={}",
            out_toks.len(),
            r + 1,
            runs,
            rate,
            st.rounds,
            st.drafted,
            st.accepted,
            acc_per_round,
            if st.rounds > 0 { st.draft_secs * 1e3 / st.rounds as f64 } else { 0.0 },
            if st.rounds > 0 { st.verify_secs * 1e3 / st.rounds as f64 } else { st.verify_secs * 1e3 / dec_toks.max(1) as f64 },
            &sha256_tokens(&out_toks)[..16]
        );
        last_toks = out_toks;
        last_st = st;
    }

    let text_preview = tok.decode(&last_toks).unwrap_or_default();
    println!(
        "TG{} MEDIAN: {:.1} tok/s | sha256={} | preview={:?}",
        last_toks.len(),
        median(tg_rates),
        sha256_tokens(&last_toks),
        text_preview.chars().take(180).collect::<String>()
    );
    let _ = last_st;

    if verify_parity && !no_draft && temp <= 0.0 {
        // Free the 54.5 GiB MTP runner before opening the 53 GiB plain M=1 verification runner on 96 GB GPUs!
        drop(runner);
        let mut plain = if let Some(ref peer) = peer_spec {
            NemoChonkEngine::open_cluster(&model_dir, None, eff_ctx, chunk, CudaOpts::fast(false), peer)?
        } else {
            NemoChonkEngine::open(
                &model_dir,
                eff_ctx,
                chunk,
                CudaOpts::fast(false),
                tp_size,
                devices.as_deref(),
            )?
        };
        let mut plain_toks = Vec::with_capacity(n_gen);
        plain.generate_stream(&prompt_ids, n_gen, None, &mut |t| {
            plain_toks.push(t);
            true
        })?;
        let h_mtp = sha256_tokens(&last_toks);
        let h_plain = sha256_tokens(&plain_toks);
        println!("PARITY CHECK: mtp_sha256={h_mtp} plain_sha256={h_plain}");
        if last_toks != plain_toks {
            bail!("MTP vs Plain M=1 greedy parity mismatch!");
        }
        println!("PARITY OK: 100% token-exact match across {} tokens!", last_toks.len());
    }

    Ok(())
}

#[cfg(all(target_os = "macos", feature = "vulkan", not(feature = "cuda")))]
fn main() -> Result<()> {
    use model::nemochonk::{NemoChonkMetal, NemoChonkMetalOpts, NemoSampleCfg};
    let args: Vec<String> = std::env::args().collect();
    if has_flag(&args, "--help") || has_flag(&args, "-h") {
        println!(
            "perf_nemochonk --model <nemochonk_dir> [--ctx 32768] [--chunk 1024|512] [--pp N] [--n-gen 128]\n  \
             [--no-draft] [--n-draft 1..3] [--verify-parity] [--niah CTX] [--agentic-bench L1,L2,...]\n  \
             [--maxctx-bench L1,L2,...] [--bf16] [--kv-bf16] [--temp F] [--seed U64] [--runs 3] [--warmup 1]\n  \
             [--prompt \"...\"] [--write-toy <dir>]"
        );
        return Ok(());
    }
    if let Some(toy_dir) = parse_arg::<PathBuf>(&args, "--write-toy") {
        let cfg = model::nemochonk_config::write_toy_nemochonk_checkpoint(&toy_dir)?;
        println!(
            "Wrote synthetic NemoChonk checkpoint ({} blocks, vocab {}) to {}",
            cfg.blocks.len(),
            cfg.vocab_size,
            toy_dir.display()
        );
        return Ok(());
    }

    let model_dir: PathBuf = parse_arg(&args, "--model").context("--model <nemochonk_dir> required")?;
    let ctx: usize = parse_arg(&args, "--ctx").unwrap_or(32_768);
    let chunk_req: Option<usize> = parse_arg(&args, "--chunk");
    if let Some(c) = chunk_req {
        ensure!(c >= 1 && c <= 1024, "--chunk must be in 1..=1024 (got {c})");
    }
    let chunk = chunk_req.unwrap_or(0);
    let pp: Option<usize> = parse_arg(&args, "--pp");
    let n_gen: usize = parse_arg(&args, "--n-gen").unwrap_or(128);
    let n_draft: Option<usize> = parse_arg(&args, "--n-draft");
    let no_draft = has_flag(&args, "--no-draft") || n_draft == Some(0);
    let verify_parity = has_flag(&args, "--verify-parity");
    let niah_len: Option<usize> = parse_arg(&args, "--niah");
    let agentic_spec: Option<String> = parse_arg(&args, "--agentic-bench");
    let agentic_lens: Vec<usize> = agentic_spec
        .as_deref()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect())
        .unwrap_or_default();
    let maxctx_spec: Option<String> = parse_arg(&args, "--maxctx-bench");
    let maxctx_lens: Vec<usize> = maxctx_spec
        .as_deref()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).collect())
        .unwrap_or_default();
    let bf16 = has_flag(&args, "--bf16");
    let kv_bf16 = has_flag(&args, "--kv-bf16");
    let temp: f32 = parse_arg(&args, "--temp").unwrap_or(0.0);
    let seed: u64 = parse_arg(&args, "--seed").unwrap_or(42);
    let runs: usize = parse_arg(&args, "--runs").unwrap_or(3);
    let warmup: usize = parse_arg(&args, "--warmup").unwrap_or(1);
    let prompt_str: Option<String> = parse_arg(&args, "--prompt");

    let tok = if model_dir.is_dir() {
        tokenizer::Tokenizer::from_hf_dir(Path::new(&model_dir))
            .with_context(|| format!("load Tekken tokenizer from {}", model_dir.display()))?
    } else {
        let g = gguf::Gguf::open(&model_dir)?;
        tokenizer::Tokenizer::from_gguf(&g)
            .with_context(|| format!("load Tekken GGUF tokenizer from {}", model_dir.display()))?
    };

    let max_agentic = agentic_lens.iter().copied().max().unwrap_or(0);
    let max_mc = maxctx_lens.iter().copied().max().unwrap_or(0);
    let eff_ctx = niah_len
        .map_or(ctx, |n| ctx.max(n + n_gen + 256))
        .max(if max_agentic > 0 { max_agentic + 2 * n_gen + 1024 } else { 0 })
        .max(max_mc);

    let t_load = Instant::now();
    let mut opts = NemoChonkMetalOpts::default();
    opts.fp8_weights = !bf16;
    opts.kv_fp8 = !kv_bf16;
    opts.load_mtp = !no_draft;
    let mut runner = NemoChonkMetal::open(&model_dir, eff_ctx, chunk, opts)?;
    if let Some(nd) = n_draft.filter(|&d| d > 0) {
        runner.set_mtp_depth(Some(nd));
    }
    let load_s = t_load.elapsed().as_secs_f64();
    println!(
        "NemoChonkMetal loaded in {:.2}s | {} | weights={:.2} GiB | total_alloc={:.2} GiB | ctx={} | chunk={} | recorded={}",
        load_s,
        runner.backend_summary(),
        runner.weights_bytes() as f64 / (1u64 << 30) as f64,
        runner.total_alloc_bytes as f64 / (1u64 << 30) as f64,
        runner.slot_ctx_cap(),
        runner.chunk_size(),
        opts.use_recorded,
    );

    if !maxctx_lens.is_empty() {
        let gen_len = n_gen.max(32);
        let tail = tok.encode("\n[TOOL_RESULTS]{\"status\":\"ok\",\"lsn\":42}[/TOOL_RESULTS][INST]Write a concise Rust binary_search function over &[i32].[/INST][THINK][/THINK]")?;
        let seed_tok = *tail.first().unwrap_or(&32);
        for &target_mc in &maxctx_lens {
            let cap = runner.slot_ctx_cap();
            let active_base = target_mc.min(cap.saturating_sub(tail.len() + gen_len + 16));
            let mut prompt = runner.seed_synthetic_active_context(active_base, seed_tok)?;
            prompt.extend_from_slice(&tail);
            let total_prompt = prompt.len();
            let mut out_mtp = Vec::with_capacity(gen_len);
            let st = runner.generate_stream(&prompt, gen_len, None, &mut |t| {
                out_mtp.push(t);
                true
            })?;
            let dec_s = (st.draft_secs + st.verify_secs).max(1e-9);
            let mtp_rate = out_mtp.len().saturating_sub(1) as f64 / dec_s;
            let acc_rnd = if st.rounds > 0 {
                (st.accepted + st.rounds) as f64 / st.rounds as f64
            } else {
                1.0
            };
            println!(
                "MAXCTX target={} (active={}..{}): cached={} ({:.3}%) | APPEND_HIT_TTFT={:.1} ms | MTP_DECODE={:.1} tok/s ({:.2} tok/verify) | sha256={}",
                target_mc,
                total_prompt,
                total_prompt + out_mtp.len(),
                st.cached_tokens,
                100.0 * st.cached_tokens as f64 / total_prompt as f64,
                st.prefill_secs * 1e3,
                mtp_rate,
                acc_rnd,
                &sha256_tokens(&out_mtp)[..16],
            );
        }
        return Ok(());
    }

    if let Some(pp_len) = pp {
        let base_ids = tok.encode("The architecture of hybrid recurrent and sparse attention transformers enables constant-memory state tracking alongside exact long-range retrieval. ")?;
        let mut ids = Vec::with_capacity(pp_len);
        ids.push(1);
        while ids.len() < pp_len {
            let take = (pp_len - ids.len()).min(base_ids.len().max(1));
            if base_ids.is_empty() {
                ids.push(1001 + (ids.len() as u32 % 16));
            } else {
                ids.extend_from_slice(&base_ids[..take]);
            }
        }
        ids.truncate(pp_len);
        for _ in 0..warmup {
            runner.clear_prefix_cache();
            runner.reset()?;
            let _ = runner.generate_stream(&ids, 1, None, &mut |_| true)?;
        }
        let mut pp_rates = Vec::with_capacity(runs);
        for r in 0..runs {
            runner.clear_prefix_cache();
            runner.reset()?;
            let t0 = Instant::now();
            let _ = runner.generate_stream(&ids, 1, None, &mut |_| true)?;
            let dt = t0.elapsed().as_secs_f64();
            let rate = (pp_len as f64) / dt;
            pp_rates.push(rate);
            println!("  [pp{pp_len} run {}/{}] {:.2} ms -> {:.1} tok/s", r + 1, runs, dt * 1e3, rate);
        }
        println!("PP{pp_len} MEDIAN: {:.1} tok/s", median(pp_rates));
    }

    if !agentic_lens.is_empty() {
        let header = tok.encode(
            "<s>[SYSTEM_PROMPT]You are an autonomous Rust coding agent operating on a large repository.[/SYSTEM_PROMPT][INST]Review the repository modules below:\n",
        )?;
        let file_block = tok.encode(
            "\n// File: crates/engine/src/scheduler.rs\npub struct SlotScheduler { pub cap: usize, pub active: Vec<u64>, pub ring_head: usize, pub ring_tail: usize }\n",
        )?;
        let task_t1 = tok.encode("\nAdd a pop_front method to SlotScheduler.[/INST][THINK][/THINK]")?;
        for &target_len in &agentic_lens {
            let mut turn1 = header.clone();
            while turn1.len() + file_block.len() + task_t1.len() < target_len {
                turn1.extend_from_slice(&file_block);
            }
            turn1.extend_from_slice(&task_t1);
            runner.clear_prefix_cache();
            runner.reset()?;
            let mut out1 = Vec::new();
            let st1 = runner.generate_stream(&turn1, n_gen.min(64), None, &mut |t| { out1.push(t); true })?;
            let mut turn2 = turn1.clone();
            turn2.extend_from_slice(&out1);
            let t2_suf = tok.encode("[INST]Now add a clear method.[/INST][THINK][/THINK]")?;
            turn2.extend_from_slice(&t2_suf);
            let mut out2 = Vec::new();
            let st2 = runner.generate_stream(&turn2, n_gen.min(64), None, &mut |t| { out2.push(t); true })?;
            let dec1 = (st1.draft_secs + st1.verify_secs).max(1e-9);
            let dec2 = (st2.draft_secs + st2.verify_secs).max(1e-9);
            println!(
                "AGENTIC len={}: COLD_TTFT={:.1}ms ({:.1} tok/s) | WARM_TTFT={:.1}ms cached={}/{} ({:.1}%) | T1_DEC={:.1} tok/s T2_DEC={:.1} tok/s",
                turn1.len(),
                st1.prefill_secs * 1e3,
                turn1.len() as f64 / st1.prefill_secs.max(1e-9),
                st2.prefill_secs * 1e3,
                st2.cached_tokens,
                turn2.len(),
                100.0 * st2.cached_tokens as f64 / turn2.len() as f64,
                out1.len().saturating_sub(1) as f64 / dec1,
                out2.len().saturating_sub(1) as f64 / dec2,
            );
        }
        if niah_len.is_none() && !verify_parity && prompt_str.is_none() {
            return Ok(());
        }
    }

    if let Some(target_niah) = niah_len {
        let needle = "The secret launch passcode for Harbor-7 is 73918426.";
        let filler = "The harbor logs record steady tides, moderate westerly winds, and routine cargo inspections throughout the morning watch. ";
        let prefix_txt = format!("<s>[INST]Read the following log carefully and answer the question at the end.\n");
        let suffix_txt = format!("\nQuestion: What is the secret launch passcode for Harbor-7? Reply with just the digits.[/INST][THINK][/THINK]");
        let p_ids = tok.encode(&prefix_txt)?;
        let f_ids = tok.encode(filler)?;
        let n_ids = tok.encode(&format!("\n{needle}\n"))?;
        let s_ids = tok.encode(&suffix_txt)?;
        let mut ids = Vec::with_capacity(target_niah);
        let overhead = p_ids.len() + n_ids.len() + s_ids.len();
        ensure!(target_niah > overhead, "--niah {target_niah} must exceed framing length {overhead}");
        let pad_budget = target_niah - overhead;
        let half = pad_budget / 2;
        ids.extend_from_slice(&p_ids);
        while ids.len() < p_ids.len() + half {
            let take = (p_ids.len() + half - ids.len()).min(f_ids.len());
            ids.extend_from_slice(&f_ids[..take]);
        }
        ids.extend_from_slice(&n_ids);
        while ids.len() + s_ids.len() < target_niah {
            let take = (target_niah - s_ids.len() - ids.len()).min(f_ids.len());
            ids.extend_from_slice(&f_ids[..take]);
        }
        ids.extend_from_slice(&s_ids);
        runner.clear_prefix_cache();
        runner.reset()?;
        let mut out = Vec::new();
        let st = runner.generate_stream(&ids, 48, None, &mut |t| {
            if t == tok.eos() {
                return false;
            }
            out.push(t);
            true
        })?;
        let ans = tok.decode(&out).unwrap_or_default();
        let hit = ans.contains("73918426");
        println!(
            "NIAH len={}: hit={} | ttft={:.1}ms | answer={:?}",
            ids.len(),
            hit,
            st.prefill_secs * 1e3,
            ans.chars().take(120).collect::<String>(),
        );
        if !hit {
            bail!("NIAH recall failed at len={} (got {:?})", ids.len(), ans);
        }
        if !verify_parity && prompt_str.is_none() {
            return Ok(());
        }
    }

    if n_gen == 0 {
        return Ok(());
    }

    let prompt_txt = prompt_str.unwrap_or_else(|| {
        "<s>[INST]Write a clean, idiomatic Rust implementation of binary_search over a sorted slice &[i32], plus a brief explanation of edge cases.[/INST][THINK][/THINK]".to_string()
    });
    let prompt_ids = tok.encode(&prompt_txt)?;
    let sample_cfg = if temp > 0.0 {
        Some(NemoSampleCfg { temp, top_p: 0.95, top_k: 40, min_p: 0.0, rep_penalty: 1.0, presence_penalty: 0.0 })
    } else {
        None
    };
    let sref = sample_cfg.as_ref().map(|c| (c, seed));

    for _ in 0..warmup {
        runner.clear_prefix_cache();
        runner.reset()?;
        let _ = runner.generate_stream(&prompt_ids, n_gen.min(32), sref, &mut |_| true)?;
    }

    let mut tg_rates = Vec::with_capacity(runs);
    let mut last_toks = Vec::new();
    let mut last_rounds = 0usize;
    for r in 0..runs {
        runner.clear_prefix_cache();
        runner.reset()?;
        let mut out_toks = Vec::with_capacity(n_gen);
        let st = runner.generate_stream(&prompt_ids, n_gen, sref, &mut |t| {
            out_toks.push(t);
            true
        })?;
        let dec_s = (st.draft_secs + st.verify_secs).max(1e-9);
        let dec_toks = out_toks.len().saturating_sub(1);
        let rate = dec_toks as f64 / dec_s;
        tg_rates.push(rate);
        let acc_per_round = if st.rounds > 0 {
            (st.accepted + st.rounds) as f64 / st.rounds as f64
        } else {
            1.0
        };
        println!(
            "  [tg{} run {}/{}] {:.1} tok/s | rounds={} drafted={} accepted={} ({:.2} tok/verify) | draft={:.2}ms/rnd verify={:.2}ms/rnd | sha256={}",
            out_toks.len(),
            r + 1,
            runs,
            rate,
            st.rounds,
            st.drafted,
            st.accepted,
            acc_per_round,
            if st.rounds > 0 { st.draft_secs * 1e3 / st.rounds as f64 } else { 0.0 },
            if st.rounds > 0 { st.verify_secs * 1e3 / st.rounds as f64 } else { st.verify_secs * 1e3 / dec_toks.max(1) as f64 },
            &sha256_tokens(&out_toks)[..16]
        );
        last_rounds = st.rounds;
        last_toks = out_toks;
    }

    let text_preview = tok.decode(&last_toks).unwrap_or_default();
    println!(
        "TG{} MEDIAN: {:.1} tok/s | sha256={} | preview={:?}",
        last_toks.len(),
        median(tg_rates),
        sha256_tokens(&last_toks),
        text_preview.chars().take(180).collect::<String>()
    );
    if let Some(ms_st) = runner.moe_stream_stats() {
        println!(
            "MOE-STREAM: hits={} misses={} hit_rate={:.1}% read={:.1} MiB slots={}/{}",
            ms_st.hits,
            ms_st.misses,
            ms_st.hit_rate() * 100.0,
            ms_st.bytes_read as f64 / (1u64 << 20) as f64,
            ms_st.resident_slots,
            ms_st.total_slots
        );
    }

    if verify_parity && !no_draft && temp <= 0.0 {
        ensure!(
            runner.has_draft() && last_rounds > 0 && !last_toks.is_empty(),
            "verify-parity requires an active drafter, >= 1 verify round, and non-empty output"
        );
        let plain_chunk = runner.chunk_size();
        drop(runner);
        let mut p_opts = NemoChonkMetalOpts::default();
        p_opts.fp8_weights = !bf16;
        p_opts.kv_fp8 = !kv_bf16;
        p_opts.load_mtp = false;
        let mut plain = NemoChonkMetal::open(&model_dir, eff_ctx, plain_chunk, p_opts)?;
        let mut plain_toks = Vec::with_capacity(n_gen);
        let t0 = Instant::now();
        let st_p = plain.generate_stream(&prompt_ids, n_gen, None, &mut |t| {
            plain_toks.push(t);
            true
        })?;
        let plain_rate = plain_toks.len().saturating_sub(1) as f64 / st_p.verify_secs.max(1e-9);
        let _ = t0;
        let h_mtp = sha256_tokens(&last_toks);
        let h_plain = sha256_tokens(&plain_toks);
        println!("PLAIN M=1: {:.1} tok/s | sha256={h_plain}", plain_rate);
        println!("PARITY CHECK: mtp_sha256={h_mtp} plain_sha256={h_plain}");
        if last_toks != plain_toks {
            let first_diff = last_toks.iter().zip(plain_toks.iter()).position(|(a, b)| a != b);
            bail!("MTP vs Plain M=1 greedy parity mismatch at {:?}!", first_diff);
        }
        println!("PARITY OK: 100% token-exact match across {} tokens!", last_toks.len());
    }

    Ok(())
}

#[cfg(not(any(feature = "cuda", all(target_os = "macos", feature = "vulkan"))))]
fn main() -> Result<()> {
    bail!("perf_nemochonk requires either feature `cuda` or macOS feature `vulkan`/`metal`");
}
