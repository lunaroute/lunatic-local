//! GDN block math on CPU: hand-checkable deltarule, conv window, and the
//! full tiny block against the synthetic qwen35 GGUF.
use gguf::Gguf;
use model::cpu::{deltarule, l2_norm, matvec, rms_norm, silu, softplus, GdnState, GdnWeights};
use model::Config;
use std::path::Path;

#[test]
fn deltarule_hand_check() {
    // S = I, g = 0, beta = 1, k = [1,0], v = [2,3], q = [0,1]
    // S1 = exp(0)*I = I; delta = 1*(v - k^T S1) = [1, 3]
    // S2 = I + k (x) delta = [[2,3],[0,1]]
    // o = (S2^T q)/sqrt(2) = ([2,0;3,1] [0,1])/sqrt(2) = [0,1]/sqrt(2)
    let q = [0.0f32, 1.0];
    let k = [1.0f32, 0.0];
    let v = [2.0f32, 3.0];
    // transposed state layout: s[j*S+i] = S[i][j]
    let mut state = vec![1.0f32, 0.0, 0.0, 1.0];
    let out = deltarule(&q, &k, &v, 0.0, 1.0, &mut state);
    assert!((out[0] - 0.0).abs() < 1e-6, "out[0] {}", out[0]);
    assert!((out[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6, "out[1] {}", out[1]);
    // S2 in transposed layout: S2 = [[2,3],[0,1]] -> s = [2,0, 3,1]
    let want = [2.0f32, 0.0, 3.0, 1.0];
    for (a, b) in state.iter().zip(want) {
        assert!((a - b).abs() < 1e-6, "state {state:?}");
    }
}

#[test]
fn deltarule_matches_independent_implementation() {
    // Double entry: a differently-structured (untransposed) reference.
    let ref_step = |s: &mut Vec<Vec<f32>>, q: &[f32], k: &[f32], v: &[f32], g: f32, b: f32| -> Vec<f32> {
        let n = q.len();
        for row in s.iter_mut() {
            for t in row.iter_mut() {
                *t *= g.exp();
            }
        }
        // delta_j = beta * (v_j - sum_i k_i * S[i][j])
        let delta: Vec<f32> = (0..n)
            .map(|j| b * (v[j] - (0..n).map(|i| k[i] * s[i][j]).sum::<f32>()))
            .collect();
        for i in 0..n {
            for j in 0..n {
                s[i][j] += k[i] * delta[j];
            }
        }
        let scale = 1.0 / (n as f32).sqrt();
        (0..n).map(|j| scale * (0..n).map(|i| s[i][j] * q[i]).sum::<f32>()).collect()
    };

    let mut rng_state = 0x12345678u32;
    let mut rnd = move || {
        rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng_state >> 8) as f32 / 16777216.0 - 0.5
    };
    for case in 0..8 {
        let n = 2 + case % 3;
        let q: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let g = rnd();
        let b = rnd().abs();
        // same start state in both layouts
        let mut s_untransposed: Vec<Vec<f32>> = (0..n).map(|_| (0..n).map(|_| rnd()).collect()).collect();
        let mut s_transposed = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                s_transposed[j * n + i] = s_untransposed[i][j];
            }
        }
        let out_ref = ref_step(&mut s_untransposed, &q, &k, &v, g, b);
        let out = deltarule(&q, &k, &v, g, b, &mut s_transposed);
        for (a, b2) in out.iter().zip(&out_ref) {
            assert!((a - b2).abs() < 1e-5, "case {case}: {out:?} vs {out_ref:?}");
        }
        for i in 0..n {
            for j in 0..n {
                let t = s_transposed[j * n + i];
                let r = s_untransposed[i][j];
                assert!((t - r).abs() < 1e-5, "case {case} state");
            }
        }
    }
}

#[test]
fn beta_zero_only_decays() {
    // beta = 0: no outer update; output = exp(g)*(S^T q)/sqrt(S)
    let q = [0.5f32, -0.25];
    let k = [9.0f32, 9.0]; // must not matter
    let v = [123.0f32, 456.0]; // must not matter
    let g = -0.3f32;
    let orig = [1.0f32, 2.0, 3.0, 4.0];
    let mut state = orig.to_vec();
    let out = deltarule(&q, &k, &v, g, 0.0, &mut state);
    let decay = g.exp();
    let want = [
        (orig[0] * q[0] + orig[1] * q[1]) * decay / 2f32.sqrt(),
        (orig[2] * q[0] + orig[3] * q[1]) * decay / 2f32.sqrt(),
    ];
    for (a, b) in out.iter().zip(want) {
        assert!((a - b).abs() < 1e-6, "{out:?} vs {want:?}");
    }
    let want_state: Vec<f32> = orig.iter().map(|t| t * decay).collect();
    assert_eq!(state, want_state);
}

#[test]
fn softplus_silu_and_norms_match_ggml() {
    assert!((softplus(0.0) - 0.6931472).abs() < 1e-6);
    assert_eq!(softplus(25.0), 25.0);
    assert!((silu(0.0)).abs() < 1e-9);
    assert!((silu(1.0) - 0.7310586).abs() < 1e-6);
    // rms_norm on a constant vector
    let x = [3.0f32; 4];
    let w = [1.0f32; 4];
    let n = rms_norm(&x, &w, 1e-6);
    // sum = 36, mean = 9, scale = 1/3 -> all ones
    for v in n {
        assert!((v - 1.0).abs() < 1e-5);
    }
    // l2_norm: unit length
    let y = [3.0f32, 4.0];
    let l = l2_norm(&y, 1e-6);
    let norm: f32 = l.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-6);
    // matvec row-major
    let m = [1.0f32, 2.0, 3.0f32, 4.0];
    let got = matvec(&m, 2, &[1.0, 1.0]);
    assert_eq!(got, vec![3.0, 7.0]);
}

#[path = "tiny.rs"]
mod tiny;
use tiny::Tiny;

#[test]
fn tiny_gdn_block_zero_weights_yield_zero_output_and_stable_state() {
    let tmp = tempfile::tempdir().unwrap();
    let t = Tiny::new();
    let path = tmp.path().join("tiny.gguf");
    t.write_zero(&path);
    let g = Gguf::open(&path).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let w = GdnWeights::load(&g, &cfg, 0).unwrap();
    let mut st = GdnState::zeros(&cfg);
    let x = vec![0.7f32; cfg.n_embd as usize];
    let y = model::cpu::gdn_forward(&cfg, &w, &mut st, &x).unwrap();
    assert_eq!(y.len(), cfg.n_embd as usize);
    for v in y {
        assert!(v.abs() < 1e-6, "zero weights must give zero output, got {v}");
    }
    assert!(st.ssm.iter().all(|v| v.abs() < 1e-12));
    // conv state absorbed the (zero) qkv; still zero
    assert!(st.conv.iter().all(|v| v.abs() < 1e-12));
}

#[test]
fn tiny_gdn_block_state_and_output_track_hand_math() {
    // Structured weights on the tiny config, one token of ones:
    //   qkv row 0  -> q head 0 impulse; row kd+0 -> k head 0 impulse;
    //   row 2kd+2 -> v head 0 component 2 = 0.5; everything else zero.
    //   conv1d selects the new-token row; beta = sigmoid(10); a = 0 so g = 0;
    //   ssm_norm = ones; ssm_out rows = e_r; z (attn_gate) = ones.
    // Expected chain: q=k=e0 (l2-normed), v = silu(0.5)*e2,
    //   delta = sigmoid(10)*silu(0.5) =: D, state S2 = e0 (x) delta,
    //   o = delta/2, gated = rmsnorm(o)*silu(1) -> y[2] = 2*silu(1) (approx),
    //   everything else zero.
    let t = Tiny::new();
    let e = t.n_embd as usize;
    let kd = t.key_dim() as usize;
    let vd = t.value_dim() as usize;
    let cd = t.conv_dim() as usize;
    let dc = t.conv as usize;
    let hv = t.dt_rank as usize;

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("structured.gguf");
    let zeros = |n: usize| vec![0f32; n];
    t.write_raw(&path, &t.kvs(), &t.tensors(), &|name, ne0, ne1| {
        let n = if ne1 == 0 { ne0 } else { ne0 * ne1 };
        let mut w = zeros(n as usize);
        let f32s = |v: Vec<f32>| {
            v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()
        };
        match name {
            "blk.0.attn_norm.weight" => {
                return f32s(vec![1.0; n as usize]);
            }
            "blk.0.attn_qkv.weight" => {
                // file layout [row=out][col=in]: row r, col c at r*ne0 + c
                w[0] = 1.0;                  // q head 0 (out 0) <- e0
                w[kd * e] = 1.0;             // k head 0 (out kd) <- e0
                w[(2 * kd + 2) * e] = 0.5;   // v head 0[2] (out 2kd+2) <- 0.5
                return f32s(w);
            }
            "blk.0.attn_gate.weight" => {
                return f32s(vec![1.0; n as usize]);
            }
            "blk.0.ssm_conv1d.weight" => {
                // [channel][tap]: select the new-token tap (last of 4)
                for c in 0..cd {
                    w[c * dc + (dc - 1)] = 1.0;
                }
                return f32s(w);
            }
            "blk.0.ssm_beta.weight" => {
                for r in 0..hv {
                    for i in 0..e {
                        w[r * e + i] = 10.0;
                    }
                }
                return f32s(w);
            }
            "blk.0.ssm_norm.weight" => {
                return f32s(vec![1.0; n as usize]);
            }
            "blk.0.ssm_out.weight" => {
                for r in 0..e {
                    w[r * vd + r] = 1.0;
                }
                return f32s(w);
            }
            _ => {}
        }
        f32s(w)
    });

    let g = Gguf::open(&path).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let w = GdnWeights::load(&g, &cfg, 0).unwrap();
    let mut st = GdnState::zeros(&cfg);

    let x = vec![1.0f32; e];
    let y = model::cpu::gdn_forward(&cfg, &w, &mut st, &x).unwrap();

    let s1 = silu(1.0);
    let s05 = silu(0.5);
    let beta = 1.0 / (1.0 + (-160.0f32).exp()); // rows of 10s dot ones = 160 -> sigmoid ~ 1.0
    let d = beta * s05;
    let sk = t.state as usize;

    // expected output: rmsnorm(o) = [0,0,2,0] exactly (scale = 2/c by
    // construction, eps only perturbs), gated by silu(z) where the gate
    // rows are ones over e=16 inputs of ones -> z = 16 -> silu(z) ~ 16.
    let z = 16.0f32;
    let want_y2 = 2.0 * silu(z);
    assert!(
        (y[2] - want_y2).abs() < 5e-3,
        "y[2] = {} want ~{want_y2}",
        y[2]
    );
    let _ = s1;
    for (i, v) in y.iter().enumerate() {
        if i != 2 {
            assert!(v.abs() < 1e-5, "y[{i}] = {v}, expected 0");
        }
    }
    // state head 0: S2 = e0 (x) delta -> transposed s[j*sk + i]: s[2*sk + 0] = D
    let s0 = &st.ssm[0..sk * sk];
    assert!((s0[2 * sk] - d).abs() < 1e-5, "s0 {s0:?} want D={d} at [2*sk]");
    for (i, v) in s0.iter().enumerate() {
        if i != 2 * sk {
            assert!(v.abs() < 1e-5, "s0[{i}] = {v}");
        }
    }
    // other heads untouched
    assert!(st.ssm[sk * sk..].iter().all(|v| v.abs() < 1e-12));
    // conv state = [old1, old2, new]: the new qkv row sits in the last slot
    let last_row = &st.conv[(dc - 2) * cd..(dc - 1) * cd];
    assert!((last_row[0] - 1.0).abs() < 1e-5, "conv last row {last_row:?}");
    assert!((last_row[2 * kd + 2] - 0.5).abs() < 1e-5);
}
