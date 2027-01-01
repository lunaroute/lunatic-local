#![cfg(target_os = "macos")]
//! `Gpu::submit_runs`: parts of several recordings in one command buffer.
use vk::{Item, Run};

const WORDS: usize = 1 << 18;
const BYTES: u64 = WORDS as u64 * 4;

#[test]
fn runs_execute_the_chosen_steps_in_order() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [a, b, c] = [gpu.alloc(BYTES)?, gpu.alloc(BYTES)?, gpu.alloc(BYTES)?];
    // Values whose bytes differ make a fill a compute dispatch, which only its barrier orders.
    let fills = gpu.record_items(&[
        Item::Fill(&a, 0, BYTES, 0x0102_0304, true),
        Item::Fill(&a, 0, BYTES, 0x0506_0708, true),
        Item::Fill(&b, 0, BYTES, 0x1112_1314, true),
    ])?;
    let copies = gpu.record_items(&[Item::Copy(&a, 0, &c, 0, BYTES), Item::Copy(&b, 0, &c, 0, BYTES / 2)])?;
    assert_eq!((fills.n_steps(), copies.n_steps()), (3, 2));
    let read = |buf: &vk::Buf| -> anyhow::Result<Vec<u32>> {
        let mut v = vec![0u32; WORDS];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };
    let run = |cmd, first, count| Run { cmd, first, count, barrier: true };

    for _ in 0..20 {
        // The second fill first, then the first one, whose recording says it needs no barrier.
        gpu.submit_runs(&[run(&fills, 1, 1), run(&fills, 0, 1), run(&copies, 0, 1)])?;
        assert!(read(&c)?.iter().all(|&v| v == 0x0102_0304));

        let ticket = gpu.submit_runs_async(&[run(&copies, 1, 0), run(&fills, 1, 2), Run::whole(&copies)])?;
        gpu.wait_cmd(ticket)?;
        let got = read(&c)?;
        assert!(got[..WORDS / 2].iter().all(|&v| v == 0x1112_1314));
        assert!(got[WORDS / 2..].iter().all(|&v| v == 0x0506_0708));
    }

    gpu.submit_runs(&[])?;
    assert!(gpu.submit_runs(&[run(&fills, 2, 2)]).is_err());
    assert!(gpu.submit_runs(&[run(&fills, 4, 1)]).is_err());
    assert!(gpu.submit_runs(&[run(&fills, 4, 0)]).is_err());
    // A barrier on an empty run must carry to the following non-empty run.
    for _ in 0..20 {
        gpu.submit_runs(&[
            Run { cmd: &fills, first: 1, count: 1, barrier: true },
            Run { cmd: &fills, first: 0, count: 0, barrier: true },
            Run { cmd: &fills, first: 0, count: 1, barrier: false },
            run(&copies, 0, 1),
        ])?;
        assert!(read(&c)?.iter().all(|&v| v == 0x0102_0304));
    }
    // A recording still runs whole after parts of it did.
    gpu.submit_recorded(&fills)?;
    assert!(read(&a)?.iter().all(|&v| v == 0x0506_0708));
    Ok(())
}

#[test]
fn submit_runs_gated_makes_between_writes_visible_and_handles_errors() -> anyhow::Result<()> {
    // Runs concurrently with `runs_execute_the_chosen_steps_in_order` on the shared singleton `Gpu`
    // with NO external mutex, proving `gate_mu` prevents cross-thread stealing or AB-BA deadlock.
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [pre_buf, cpu_buf, dst_pre, dst_cpu] = [
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
    ];
    let pre_cmd = gpu.record_items(&[
        Item::Fill(&pre_buf, 0, BYTES, 0x0102_0304, true),
        Item::Fill(&pre_buf, 0, BYTES, 0x0506_0708, true),
    ])?;
    // `post_cmd` consumes BOTH `pre_buf` (GPU->GPU visibility across cb1->cb2) and `cpu_buf` (CPU->GPU visibility).
    let post_cmd = gpu.record_items(&[
        Item::Copy(&pre_buf, 0, &dst_pre, 0, BYTES),
        Item::Copy(&cpu_buf, 0, &dst_cpu, 0, BYTES),
    ])?;

    let read = |buf: &vk::Buf| -> anyhow::Result<Vec<u32>> {
        let mut v = vec![0u32; WORDS];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };

    // 1. Verify `post_cmd` waits on the shared event until `between` finishes writing `cpu_buf`,
    //    observes both `pre_cmd`'s GPU output and `between`'s CPU writes, and reports positive elapsed time.
    let zero = vec![0u32; WORDS];
    for round in 0u32..16 {
        let sentinel = 0xDEAD_0000u32 | round;
        let payload = vec![sentinel; WORDS];
        gpu.write_buf(&pre_buf, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&dst_pre, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&dst_cpu, bytemuck::cast_slice(&zero))?;
        let secs = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
            if round % 4 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(400));
            }
            gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload))?;
            // Allocating and dropping a buffer inside `between` must not AB-BA deadlock with concurrent submitters.
            let _tmp = gpu.alloc(4096)?;
            Ok(())
        })?;
        assert!(secs > 0.0, "round {round}: submit_runs_gated must report positive elapsed seconds, got secs={secs} (metal4={})", gpu.has_metal4());
        assert!(read(&dst_pre)?.iter().all(|&v| v == 0x0506_0708), "round {round}: post_cmd missed pre_cmd GPU output");
        assert!(read(&dst_cpu)?.iter().all(|&v| v == sentinel), "round {round}: post_cmd missed CPU write");
    }

    // 2. Verify empty-pre and empty-post edge cases work cleanly.
    let payload_empty = vec![0xCAFE_BABEu32; WORDS];
    gpu.submit_runs_gated(&[], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload_empty))
    })?;
    assert!(read(&dst_cpu)?.iter().all(|&v| v == 0xCAFE_BABE));

    gpu.write_buf(&pre_buf, bytemuck::cast_slice(&zero))?;
    let mut ran_between = false;
    let s_pre_only = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[], || -> anyhow::Result<()> {
        ran_between = true;
        Ok(())
    })?;
    assert!(ran_between && s_pre_only > 0.0);
    assert!(read(&pre_buf)?.iter().all(|&v| v == 0x0506_0708));

    // 3. Verify returning `Err` from `between` signals, drains cleanly, and leaves the queue healthy.
    let err_res = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        anyhow::bail!("simulated PLE I/O error")
    });
    assert!(err_res.is_err());

    // 4. Verify re-entrant GPU submission inside `between` returns `Err` cleanly instead of self-deadlocking.
    let reentrant = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
        let inner = gpu.submit_runs(&[Run::whole(&pre_cmd)]);
        assert!(inner.is_err(), "re-entrant submit_runs inside between must fail fast");
        Ok(())
    });
    assert!(reentrant.is_ok());

    // 5. Verify panic unwind inside `between` still signals and drains without hanging the queue.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = gpu.submit_runs_gated(&[Run::whole(&pre_cmd)], &[Run::whole(&post_cmd)], || -> anyhow::Result<()> {
            panic!("simulated between panic")
        });
    }));
    assert!(panicked.is_err());

    // Queue remains healthy after error, re-entrancy rejection, and panic unwind.
    let after = vec![0x1357_9BDFu32; WORDS];
    gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&after))?;
    gpu.submit_runs(&[Run::whole(&post_cmd)])?;
    assert!(read(&dst_cpu)?.iter().all(|&v| v == 0x1357_9BDF));
    Ok(())
}

#[test]
fn submit_runs_gated_async_chains_tail_and_preserves_allocators() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [pre_buf, cpu_buf, dst_pre, dst_cpu, tail_out] = [
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
        gpu.alloc(BYTES)?,
    ];
    let pre_cmd = gpu.record_items(&[
        Item::Fill(&pre_buf, 0, BYTES, 0x0A0B_0C0D, true),
    ])?;
    let post_cmd = gpu.record_items(&[
        Item::Copy(&pre_buf, 0, &dst_pre, 0, BYTES),
        Item::Copy(&cpu_buf, 0, &dst_cpu, 0, BYTES),
    ])?;
    // Slow tail: repeated copies + final copy of `dst_cpu` -> `tail_out` so `wait_cmd(main_tk)`
    // returns while `tail_tk` is still executing on GPU, AND Metal 4 allocator slot 1 is never clobbered.
    let mut tail_items = Vec::new();
    for _ in 0..32 {
        tail_items.push(Item::Copy(&dst_pre, 0, &tail_out, 0, BYTES));
    }
    tail_items.push(Item::Copy(&dst_cpu, 0, &tail_out, 0, BYTES));
    let tail_cmd = gpu.record_items(&tail_items)?;

    let read = |buf: &vk::Buf| -> anyhow::Result<Vec<u32>> {
        let mut v = vec![0u32; WORDS];
        gpu.read_buf(buf, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    };
    let zero = vec![0u32; WORDS];
    for round in 0u32..8 {
        let sentinel = 0x55AA_0000u32 | round;
        let payload = vec![sentinel; WORDS];
        gpu.write_buf(&pre_buf, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&dst_pre, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&dst_cpu, bytemuck::cast_slice(&zero))?;
        gpu.write_buf(&tail_out, bytemuck::cast_slice(&zero))?;

        let main_tk = gpu.submit_runs_gated_async(
            &[Run::whole(&pre_cmd)],
            &[Run::whole(&post_cmd)],
            || -> anyhow::Result<()> {
                gpu.write_buf(&cpu_buf, bytemuck::cast_slice(&payload))
            },
        )?;
        let tail_tk = gpu.submit_runs_async(&[Run::whole(&tail_cmd)])?;
        let main_secs = gpu.wait_cmd(main_tk)?;
        assert!(main_secs > 0.0, "round {round}: main_secs={main_secs}");
        assert!(read(&dst_pre)?.iter().all(|&v| v == 0x0A0B_0C0D));
        assert!(read(&dst_cpu)?.iter().all(|&v| v == sentinel));
        let tail_secs = gpu.wait_cmd(tail_tk)?;
        assert!(tail_secs > 0.0, "round {round}: tail_secs={tail_secs}");
        assert!(read(&tail_out)?.iter().all(|&v| v == sentinel));
    }

    // Error inside `between` drains cleanly and leaves the queue healthy.
    let err = gpu.submit_runs_gated_async(
        &[Run::whole(&pre_cmd)],
        &[Run::whole(&post_cmd)],
        || -> anyhow::Result<()> { anyhow::bail!("injected error") },
    );
    assert!(err.is_err());
    gpu.settle_async()?;
    Ok(())
}

/// macOS drops `MTLResidencySet::requestResidency` after ~2 seconds if not renewed; when the
/// residency set is kept detached from `MTL4CommandQueue`, the 500 ms keep-alive heartbeat must
/// keep buffers resident past the 2-second boundary without GPU page faults, and device teardown
/// must cancel the timer cleanly.
#[test]
fn metal4_residency_survives_past_two_seconds() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else {
        eprintln!("skipping: no Metal GPU");
        return Ok(());
    };
    let [src, mid, dst] = [gpu.alloc(BYTES)?, gpu.alloc(BYTES)?, gpu.alloc(BYTES)?];
    let cmd = gpu.record_items(&[
        Item::Fill(&src, 0, BYTES, 0x1357_9BDF, true),
        Item::Copy(&src, 0, &mid, 0, BYTES),
        Item::Copy(&mid, 0, &dst, 0, BYTES),
    ])?;
    let mut got = vec![0u32; WORDS];

    gpu.submit_recorded(&cmd)?;
    gpu.read_buf(&dst, bytemuck::cast_slice_mut(&mut got))?;
    assert!(got.iter().all(|&v| v == 0x1357_9BDF), "initial pass mismatch");

    // Sleep past macOS's ~2 s requestResidency expiry window so the 500 ms heartbeat is exercised.
    std::thread::sleep(std::time::Duration::from_millis(2600));

    let zero = vec![0u32; WORDS];
    gpu.write_buf(&src, bytemuck::cast_slice(&zero))?;
    gpu.write_buf(&mid, bytemuck::cast_slice(&zero))?;
    gpu.write_buf(&dst, bytemuck::cast_slice(&zero))?;

    gpu.submit_recorded(&cmd)?;
    gpu.read_buf(&dst, bytemuck::cast_slice_mut(&mut got))?;
    assert!(got.iter().all(|&v| v == 0x1357_9BDF), "post-2.6s pass mismatch (residency lapsed)");

    drop(cmd);
    drop(dst);
    drop(mid);
    drop(src);
    drop(gpu);
    Ok(())
}
