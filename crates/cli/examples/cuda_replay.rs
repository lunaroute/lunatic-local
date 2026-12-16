//! Replay greedy and seeded single-stream text with full token traces.
//! For GGUF run `lunatic-local sidecar build MODEL` first.
use anyhow::{Context, Result};
use cuda::{CudaEngine, CudaOpts, CudaSampleCfg};
use std::{path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let model = PathBuf::from(args.next().context("usage: cuda_replay MODEL [DRAFT]")?);
    let draft = args.next().map(PathBuf::from);
    let tok = if model.is_dir() {
        tokenizer::Tokenizer::from_hf_dir(&model)?
    } else {
        tokenizer::Tokenizer::from_gguf(&gguf::Gguf::open(&model)?)?
    };
    let mut engine = CudaEngine::open_auto(
        &model, draft.as_deref(), 8192, 1024, CudaOpts::fast(draft.is_some()), 1, 1, None,
    )?;
    println!("ENGINE {} ctx={} mtp={} bytes={}", engine.backend_summary(),
        engine.slot_ctx_cap(), engine.has_mtp(), engine.vram_used_bytes());
    let cfg = CudaSampleCfg {
        temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0,
    };
    let mut tasks = vec![
        ("warm", "Explain the purpose of a queue."),
        ("prose", "Write a clear technical explanation of how transformer attention works, covering queries, keys, values, and multi-head attention."),
        ("code", "Implement a thread-safe LRU cache in Python. Include unit tests and explain the time complexity of each operation."),
    ];
    let mut modes = vec![("greedy", None), ("seeded", Some((&cfg, 42)))];
    if std::env::var_os("LUNATIC_REPLAY_EXTENDED").is_some() {
        tasks.extend([
            ("edit", "Rewrite this Python code with descriptive names. Keep all arithmetic unchanged.\ndef area(w, h):\n    return w * h\ndef perimeter(w, h):\n    return 2 * (w + h)\nInclude tests for both functions."),
            ("structured", "Return a JSON array with objects for Monday through Sunday. Each object must have fields day, weekday, opening_hour and closing_hour. Use 9 to 17 on weekdays and 10 to 14 on weekends."),
        ]);
        // Repeat the seed used in the HTTP qualification alongside the direct probe.
        modes.push(("httpseed", Some((&cfg, 7632647173703958409))));
    }
    for (name, text) in tasks {
        let ids = tok.encode(&format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"))?;
        for &(mode, sample) in &modes {
            engine.reset()?;
            let limit = if name == "warm" { 32 } else { 128 };
            let mut trace = Vec::with_capacity(limit);
            let start = Instant::now();
            let mut first = None;
            let mut last = start;
            let (_, st) = engine.generate_stream(&ids, limit, sample, &mut |t| {
                last = Instant::now();
                first.get_or_insert(last);
                trace.push(t);
                true
            })?;
            let first = first.context("empty callback trace")?;
            let elapsed = last.duration_since(first).as_secs_f64();
            println!("CASE {name} {mode} {} {} {:.9} {:.9} {} {} {} {} {trace:?}",
                ids.len(), trace.len(), first.duration_since(start).as_secs_f64(), elapsed,
                st.rounds, st.drafted, st.accepted, st.cached_tokens);
        }
    }
    Ok(())
}
