//! deltarule.comp parity vs model::cpu::deltarule (the frozen oracle).
//! Run: cargo test --release -p kernels --test deltarule -- --ignored --nocapture
use kernels::{delta_pipe, DeltaPush};
use model::cpu::deltarule as cpu_deltarule;
use vk::Gpu;

fn rnd(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32) / 16777216.0 - 0.5
}

#[test]
#[ignore = "needs the GPU"]
fn deltarule_matches_the_cpu_oracle_across_heads_and_blocks() {
    let gpu = Gpu::new().unwrap();
    let s = 128usize;
    let n_k = 16usize;
    let hv = 48usize;
    let n_blocks = 4usize;

    let state_bytes = (n_blocks * hv * s * s * 4) as u64;
    let q = gpu.alloc((n_k * s * 4) as u64).unwrap();
    let k = gpu.alloc((n_k * s * 4) as u64).unwrap();
    let v = gpu.alloc((hv * s * 4) as u64).unwrap();
    let gb = gpu.alloc((2 * hv * 4) as u64).unwrap();
    let state = gpu.alloc(state_bytes).unwrap();
    let out = gpu.alloc((hv * s * 4) as u64).unwrap();
    let pipe = delta_pipe(&gpu, &q, &k, &v, &gb, &state, &out).unwrap();

    let mut seed = 0xDEADBEEFu32;
    let mut want_state: Vec<f32> = (0..n_blocks * hv * s * s).map(|_| rnd(&mut seed) * 0.5).collect();
    let start_state = want_state.clone();
    // both sides start from the same initial state and evolve in lockstep
    gpu.write_buf(&state, bytemuck::cast_slice(&start_state)).unwrap();

    for block in 0..n_blocks {
        // fresh random inputs per block
        let qi: Vec<f32> = (0..n_k * s).map(|_| rnd(&mut seed)).collect();
        let ki: Vec<f32> = (0..n_k * s).map(|_| rnd(&mut seed)).collect();
        let vi: Vec<f32> = (0..hv * s).map(|_| rnd(&mut seed) * 2.0).collect();
        let g: Vec<f32> = (0..hv).map(|_| -rnd(&mut seed).abs() * 2.0).collect();
        let beta: Vec<f32> = (0..hv).map(|_| rnd(&mut seed).abs()).collect();
        let mut gb_buf = g.clone();
        gb_buf.extend_from_slice(&beta);

        gpu.write_buf(&q, bytemuck::cast_slice(&qi)).unwrap();
        gpu.write_buf(&k, bytemuck::cast_slice(&ki)).unwrap();
        gpu.write_buf(&v, bytemuck::cast_slice(&vi)).unwrap();
        gpu.write_buf(&gb, bytemuck::cast_slice(&gb_buf)).unwrap();

        // CPU oracle over the same inputs, mutating the expected state
        let mut want_out = vec![0f32; hv * s];
        for h in 0..hv {
            let qh = &qi[(h % n_k) * s..(h % n_k) * s + s];
            let kh = &ki[(h % n_k) * s..(h % n_k) * s + s];
            let vh = &vi[h * s..h * s + s];
            let slice = &mut want_state[block * hv * s * s + h * s * s..][..s * s];
            let o = cpu_deltarule(qh, kh, vh, g[h], beta[h], slice);
            want_out[h * s..(h + 1) * s].copy_from_slice(&o);
        }

        let push = bytemuck::bytes_of(&DeltaPush {
            block: block as u32,
            s_v: s as u32,
            n_k_heads: n_k as u32,
            q_base: 0,
            k_base: 0,
            v_base: 0,
        })
        .to_vec();
        gpu.run(&pipe, &push, hv as u32, 1).unwrap();

        let mut got_out = vec![0f32; hv * s];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got_out)).unwrap();
        let mut got_state = vec![0f32; n_blocks * hv * s * s];
        gpu.read_buf(&state, bytemuck::cast_slice_mut(&mut got_state)).unwrap();

        let worst_out = got_out
            .iter()
            .zip(&want_out)
            .map(|(a, b)| ((a - b) / (b.abs() + 1.0)).abs())
            .fold(0f32, f32::max);
        assert!(worst_out < 1e-4, "block {block}: out worst rel {worst_out}");
        let worst_st = got_state
            .iter()
            .zip(&want_state)
            .map(|(a, b)| ((a - b) / (b.abs() + 1.0)).abs())
            .fold(0f32, f32::max);
        assert!(worst_st < 1e-4, "block {block}: state worst rel {worst_st}");
        println!("block {block}: out rel {worst_out:.2e}, state rel {worst_st:.2e}");
    }
    let _ = start_state;
}
