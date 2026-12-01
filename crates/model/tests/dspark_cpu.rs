//! CPU reference tests for DSpark (Inkling 2 Mini 3-layer block-diffusion drafter).
use model::dspark::{
    apply_rope_neox, dspark_draft_cpu, dspark_inject_cpu, markov_rnn_step, DsparkConfig,
    DsparkCpuState,
};
use model::inkling::{forward_token_cpu_with_taps, InklingConfig, InklingCpuState};
use std::path::Path;

#[test]
fn dspark_rope_and_markov_rnn_math() {
    // 1. NeoX RoPE at pos=0 is identity; at pos=1 rotates (i, i + half) by freq_base^(-2i/d)
    let mut v0 = vec![1.0f32, 2.0, 3.0, 4.0];
    apply_rope_neox(&mut v0, 1, 4, 0, 1_000_000.0);
    assert!((v0[0] - 1.0).abs() < 1e-6 && (v0[2] - 3.0).abs() < 1e-6);

    let mut v1 = vec![1.0f32, 0.0, 0.0, 1.0];
    apply_rope_neox(&mut v1, 1, 4, 1, 100.0);
    // pair 0: theta = 1.0 rad -> (cos 1, sin 1); pair 1: theta = 100^(-0.5) = 0.1 -> (-sin 0.1, cos 0.1)
    assert!((v1[0] - 1.0f32.cos()).abs() < 1e-6);
    assert!((v1[2] - 1.0f32.sin()).abs() < 1e-6);
    assert!((v1[1] - (-0.1f32.sin())).abs() < 1e-6);
    assert!((v1[3] - 0.1f32.cos()).abs() < 1e-6);

    // 2. Markov RNN step: state' = gate*state + (1-gate)*cand; markov = tanh(chunk2)
    let r = 2usize;
    let e = 2usize;
    let state = [0.5f32, -0.5];
    let w1_prev = [1.0f32, 0.0];
    let hidden = [0.25f32, -0.25];
    let f_rnn = [0.1f32, 0.2];
    // joint_in = [state(2), w1(2), hidden(2), f_rnn(2)] = 8 elems; joint_w = [3*r, 8]
    let mut jw = vec![0.0f32; (3 * r) * (2 * r + 2 * e)];
    jw[0] = 1.0; // gate[0] = sigmoid(state[0] + b[0])
    jw[(r) * 8 + 2] = 1.0; // cand[0] = tanh(w1_prev[0] + b[r])
    jw[(2 * r) * 8 + 4] = 2.0; // markov[0] = tanh(2*hidden[0] + b[2r])
    let jb = vec![0.0f32; 3 * r];
    let (new_st, markov) = markov_rnn_step(&state, &w1_prev, &hidden, &f_rnn, &jw, &jb, r);
    let g0 = 1.0 / (1.0 + (-0.5f32).exp());
    let c0 = 1.0f32.tanh();
    assert!((new_st[0] - (g0 * 0.5 + (1.0 - g0) * c0)).abs() < 1e-6);
    assert!((markov[0] - 0.5f32.tanh()).abs() < 1e-6);

    // 3. markov_w1_row_f32 bounds guard: in-range reads BF16, out-of-range returns Err (never panics)
    let w1_bytes = [0x80u8, 0x3F, 0x00, 0x40]; // [1.0, 2.0] in BF16 (1 row of rank=2)
    let mut row = [0.0f32; 2];
    model::dspark::read_markov_w1_row(&w1_bytes, 2, 1, 0, &mut row).unwrap();
    assert!((row[0] - 1.0).abs() < 1e-6 && (row[1] - 2.0).abs() < 1e-6);
    assert!(model::dspark::read_markov_w1_row(&w1_bytes, 2, 1, 1, &mut row).is_err());
    assert!(model::dspark::read_markov_w1_row(&w1_bytes, 2, 1, 200_063, &mut row).is_err());
}

#[test]
#[ignore = "requires Inkling-2-Mini + dspark-Inkling-2-Mini-Q8_0 GGUFs (~45s on CPU)"]
fn dspark_cpu_accepts_on_inkling_fixture() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tgt_path = root.join("models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let dft_path = root.join("models/dspark-Inkling-2-Mini-Q8_0.gguf");
    let g_tgt = gguf::Gguf::open(&tgt_path).expect("open target GGUF");
    let g_dft = gguf::Gguf::open(&dft_path).expect("open draft GGUF");
    let cfg_tgt = InklingConfig::from_gguf(&g_tgt).unwrap();
    let cfg_dft = DsparkConfig::from_gguf(&g_dft).unwrap();
    assert_eq!(cfg_dft.n_layer, 3);
    assert_eq!(cfg_dft.target_layers, vec![5, 23, 41, 48]);
    assert_eq!(cfg_dft.markov_rank, 256);
    assert_eq!(cfg_dft.n_swa, 1025);
    assert_eq!(cfg_dft.is_swa, vec![true, false, true]);

    // Fixture 2: "def fibonacci(n):" from inkling_dspark_parity.json (llama.cpp accepted 4/5!)
    let prompt_toks = [1719u32, 220, 46389, 7, 77, 8, 25];
    let golden_gen = [198u32, 149862, 150003, 149934, 197012, 220, 16, 25];

    let mut st_tgt = InklingCpuState::new(&cfg_tgt);
    let mut st_dft = DsparkCpuState::new(&cfg_dft);

    let mut last_tok = 0u32;
    for (pos, &tok) in prompt_toks.iter().enumerate() {
        let (taps, logits) = forward_token_cpu_with_taps(&g_tgt, &cfg_tgt, &mut st_tgt, tok, pos).unwrap();
        let tap_refs = [&taps[0][..], &taps[1][..], &taps[2][..], &taps[3][..]];
        dspark_inject_cpu(&g_dft, &cfg_dft, &mut st_dft, pos, &tap_refs).unwrap();
        last_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
    }
    assert_eq!(last_tok, golden_gen[0], "target first token must match golden");

    // Draft 3 tokens after anchor = golden_gen[0] at pos = prompt_toks.len()
    let drafts = dspark_draft_cpu(&g_tgt, &g_dft, &cfg_dft, &st_dft, last_tok, prompt_toks.len(), 3).unwrap();
    println!("DsparkCpu drafts after {:?}: {:?} (golden: {:?})", last_tok, drafts, &golden_gen[1..4]);
    let mut matched = 0usize;
    for (&d, &g) in drafts.iter().zip(&golden_gen[1..4]) {
        if d == g {
            matched += 1;
        } else {
            break;
        }
    }
    assert!(matched >= 2, "expected >=2/3 draft prefix match on fibonacci, got {matched}/3 ({drafts:?} vs {:?})", &golden_gen[1..4]);
}
