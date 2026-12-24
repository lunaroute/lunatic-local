//! Dory 2.0 CPU reference forward on the synthetic toy checkpoint
//! (`write_toy_dory2_gguf`). No GPU, no real model.

use gguf::{Gguf, GgufType};
use half::bf16;
use model::dory2::{
    cpu_gdp_step, write_toy_dory2_gguf, Dory2CondTables, Dory2Config, Dory2Cpu, Dory2CpuOpts,
    Dory2ToyOpts, GdpWeightsF32,
};
use std::path::{Path, PathBuf};

fn toy(dir: &Path, name: &str, opts: &Dory2ToyOpts) -> (PathBuf, Dory2Config) {
    let path = dir.join(name);
    let cfg = write_toy_dory2_gguf(&path, opts).unwrap();
    (path, cfg)
}

fn eval(path: &Path, loops: usize, ids: &[u32], half: bool) -> Vec<Vec<f32>> {
    let g = Gguf::open(path).unwrap();
    let cpu = Dory2Cpu::open(&g, Dory2CpuOpts { half_operands_in_batches: half }).unwrap();
    let mut st = cpu.new_state(loops);
    cpu.eval(&mut st, ids).unwrap()
}

fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0f32;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len());
        for (&p, &q) in x.iter().zip(y) {
            assert!(p.is_finite() && q.is_finite(), "non-finite logit {p} {q}");
            m = m.max((p - q).abs());
        }
    }
    m
}

/// Twenty byte-token ids (ids 18..274 are the 256 byte tokens).
fn prompt() -> Vec<u32> {
    b"The quick brown fox!".iter().map(|&b| 18 + b as u32).collect()
}

/// Copy `src` to `dst` with one tensor rewritten by `f` (F32 or BF16 tensors).
fn patch_tensor(src: &Path, dst: &Path, name: &str, f: impl FnOnce(&mut [f32])) {
    let g = Gguf::open(src).unwrap();
    let info = g.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no {name}"));
    let ty = info.ty.unwrap();
    let (_, off, nbytes) = g.tensor_file_location(name).unwrap();
    drop(g);
    let mut bytes = std::fs::read(src).unwrap();
    let raw = &mut bytes[off as usize..(off + nbytes) as usize];
    let mut vals: Vec<f32> = match ty {
        GgufType::F32 => raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        GgufType::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect(),
        other => panic!("cannot patch {other:?}"),
    };
    f(&mut vals);
    match ty {
        GgufType::F32 => {
            for (c, v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(&vals) {
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => {
            for (c, v) in raw.as_chunks_mut::<2>().0.iter_mut().zip(&vals) {
                c.copy_from_slice(&bf16::from_f32(*v).to_bits().to_le_bytes());
            }
        }
    }
    std::fs::write(dst, bytes).unwrap();
}

/// Read a whole tensor widened to f32.
fn read_f32(g: &Gguf, name: &str) -> Vec<f32> {
    let info = g.tensors.iter().find(|t| t.name == name).unwrap();
    let raw = g.tensor_bytes(name).unwrap();
    match info.ty.unwrap() {
        GgufType::F32 => raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        GgufType::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect(),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn batch_equals_token_by_token() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 1, logit_bias: None });
    let g = Gguf::open(&path).unwrap();
    let cpu = Dory2Cpu::open(&g, Dory2CpuOpts { half_operands_in_batches: false }).unwrap();
    let ids = prompt();
    for loops in 1..=4 {
        let mut st = cpu.new_state(loops);
        let batch = cpu.eval(&mut st, &ids).unwrap();
        let mut st = cpu.new_state(loops);
        let single: Vec<Vec<f32>> =
            ids.iter().map(|&id| cpu.eval(&mut st, &[id]).unwrap().remove(0)).collect();
        let d = max_abs_diff(&batch, &single);
        println!("K={loops}: batch vs token-by-token max abs diff {d:e}");
        assert!(d <= 1e-4, "K={loops}: diff {d}");
        // Not vacuous: the logits move from token to token.
        assert!(max_abs_diff(&batch[..1], &batch[19..]) > 1e-2);
    }
}

#[test]
fn loops_change_output() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 2, logit_bias: None });
    let ids = prompt();
    let l1 = eval(&path, 1, &ids, false);
    let l2 = eval(&path, 2, &ids, false);
    let l4 = eval(&path, 4, &ids, false);
    let d12 = max_abs_diff(&l1, &l2);
    let d24 = max_abs_diff(&l2, &l4);
    println!("K1 vs K2 {d12:e}, K2 vs K4 {d24:e}");
    assert!(d12 > 1e-3 && d24 > 1e-3, "loops are no-ops: {d12} {d24}");
    for row in l4 {
        assert!(row.iter().all(|v| v.is_finite()));
    }
}

/// The DeltaProduct layer written out step by step from the design doc,
/// sharing nothing with the library code but the weights.
struct NaiveGdp {
    hist: Vec<Vec<f32>>,
    /// `s[h][i][c]`: value head, key index, value index.
    s: Vec<Vec<Vec<f32>>>,
}

// Index loops on purpose: this reads like the design doc's formulas.
#[allow(clippy::needless_range_loop)]
impl NaiveGdp {
    fn new(cfg: &Dory2Config) -> Self {
        let cd = cfg.conv_dim();
        NaiveGdp {
            hist: vec![vec![0.0; cd]; cfg.gdp_conv_kernel - 1],
            s: vec![vec![vec![0.0; cfg.gdp_val_dim]; cfg.gdp_key_dim]; cfg.gdp_val_heads],
        }
    }

    fn step(&mut self, cfg: &Dory2Config, w: &GdpWeightsF32, y: &[f32]) -> Vec<f32> {
        let m = cfg.gdp_householder;
        let (hk, dk, hv, dv) = (cfg.gdp_key_heads, cfg.gdp_key_dim, cfg.gdp_val_heads, cfg.gdp_val_dim);
        let (kd, vd) = (hk * dk, hv * dv);
        let lin = |wt: &[f32], n_out: usize, x: &[f32]| -> Vec<f32> {
            (0..n_out).map(|o| (0..x.len()).map(|i| wt[o * x.len() + i] * x[i]).sum()).collect()
        };
        let silu = |x: f32| x / (1.0 + (-x).exp());
        // 1. projections
        let q = lin(&w.wq, kd, y);
        let k = lin(&w.wk, m * kd, y);
        let v = lin(&w.wv, m * vd, y);
        let z = lin(&w.wz, vd, y);
        let a = lin(&w.wa, hv, y);
        let b = lin(&w.wb, m * hv, y);
        // 2. v | k | q
        let mut mixed = v.clone();
        mixed.extend_from_slice(&k);
        mixed.extend_from_slice(&q);
        // 3. causal conv over [t-3, t-2, t-1, t], last tap on t, then SiLU
        let ker = cfg.gdp_conv_kernel;
        let mut window = self.hist.clone();
        window.push(mixed);
        let conv: Vec<f32> = (0..cfg.conv_dim())
            .map(|c| silu((0..ker).map(|i| w.conv[c * ker + i] * window[i][c]).sum()))
            .collect();
        self.hist = window[1..].to_vec();
        // 4. split and L2-normalise keys and queries
        let l2 = |x: &[f32]| -> Vec<f32> {
            let n = (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            x.iter().map(|v| v / n).collect()
        };
        let vj = |j: usize, h: usize, c: usize| conv[j * vd + h * dv + c];
        let kj: Vec<Vec<Vec<f32>>> = (0..m)
            .map(|j| (0..hk).map(|g| l2(&conv[m * vd + j * kd + g * dk..][..dk])).collect())
            .collect();
        let qn: Vec<Vec<f32>> = (0..hk).map(|g| l2(&conv[m * vd + m * kd + g * dk..][..dk])).collect();
        // 5-7. per value head
        let mut o = vec![0f32; vd];
        for h in 0..hv {
            let kh = h / (hv / hk);
            let g = w.ssm_a[h] * (1.0 + (a[h] + w.dt_bias[h]).exp()).ln();
            let decay = g.exp();
            for i in 0..dk {
                for c in 0..dv {
                    self.s[h][i][c] *= decay;
                }
            }
            for (j, kjj) in kj.iter().enumerate() {
                let beta = 1.0 / (1.0 + (-b[j * hv + h]).exp());
                let u: Vec<f32> = (0..dv).map(|c| (0..dk).map(|i| self.s[h][i][c] * kjj[kh][i]).sum()).collect();
                for i in 0..dk {
                    for c in 0..dv {
                        self.s[h][i][c] += kjj[kh][i] * beta * (vj(j, h, c) - u[c]);
                    }
                }
            }
            for c in 0..dv {
                o[h * dv + c] = (0..dk).map(|i| self.s[h][i][c] * qn[kh][i]).sum::<f32>() / (dk as f32).sqrt();
            }
        }
        // 8. gate, grouped RMSNorm, weight
        let gated: Vec<f32> = (0..vd).map(|i| o[i] * silu(z[i])).collect();
        let gsz = vd / hk;
        let mut normed = vec![0f32; vd];
        for g in 0..hk {
            let ms = gated[g * gsz..(g + 1) * gsz].iter().map(|v| v * v).sum::<f32>() / gsz as f32;
            let r = 1.0 / (ms + cfg.rms_eps).sqrt();
            for i in g * gsz..(g + 1) * gsz {
                normed[i] = gated[i] * r * w.norm[i];
            }
        }
        // 9. output projection
        lin(&w.wout, cfg.n_embd, &normed)
    }
}

#[test]
fn gdp_step_matches_naive() {
    let dir = tempfile::tempdir().unwrap();
    let (path, cfg) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 3, logit_bias: None });
    let g = Gguf::open(&path).unwrap();
    let w = GdpWeightsF32::from_gguf(&g, &cfg, 0).unwrap();
    let mut naive = NaiveGdp::new(&cfg);
    let mut tail = vec![0f32; (cfg.gdp_conv_kernel - 1) * cfg.conv_dim()];
    let mut state = vec![0f32; cfg.gdp_val_heads * cfg.gdp_key_dim * cfg.gdp_val_dim];
    let mut out = vec![0f32; cfg.n_embd];
    let mut worst = 0f32;
    let mut s = 0x1234_5678_9abc_def1u64;
    for t in 0..8 {
        let y: Vec<f32> = (0..cfg.n_embd)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        cpu_gdp_step(&cfg, &w, &y, &mut tail, &mut state, &mut out);
        let want = naive.step(&cfg, &w, &y);
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        assert!(rms > 1e-2, "token {t}: output rms {rms} is too small to test anything");
        for (a, b) in out.iter().zip(&want) {
            worst = worst.max((a - b).abs());
        }
    }
    println!("cpu_gdp_step vs naive over 8 tokens: max abs diff {worst:e}");
    assert!(worst <= 1e-5, "max abs diff {worst}");
}

#[test]
fn loop0_has_no_entry_norm() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 4, logit_bias: None });
    let zeroed = dir.path().join("zeroed.gguf");
    patch_tensor(&path, &zeroed, "loop_entry_norm.weight", |w| w.fill(0.0));
    let ids = prompt();
    let d1 = max_abs_diff(&eval(&path, 1, &ids, false), &eval(&zeroed, 1, &ids, false));
    let d2 = max_abs_diff(&eval(&path, 2, &ids, false), &eval(&zeroed, 2, &ids, false));
    println!("zeroed entry norm: K=1 diff {d1:e}, K=2 diff {d2:e}");
    assert_eq!(d1, 0.0, "loop 0 must not apply the entry norm");
    assert!(d2 > 1e-3, "loop 1 must apply the entry norm: {d2}");
}

#[test]
fn exit_gate_is_one_plus_linear_at_loop0() {
    let dir = tempfile::tempdir().unwrap();
    let (path, cfg) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 5, logit_bias: None });
    // Layer 15 is the first MLP of the recurrent block.
    assert_eq!(cfg.layers[15], model::dory2::Dory2LayerKind::Mlp);
    let ids = prompt();
    for (bias, gate_one) in [(-1.0f32, false), (0.0, true)] {
        let gated = dir.path().join(format!("gate{bias}.gguf"));
        let w0 = dir.path().join("w0.gguf");
        patch_tensor(&path, &w0, "loop_exit_gate.weight", |w| w.fill(0.0));
        patch_tensor(&w0, &gated, "loop_exit_gate.bias", |w| w.fill(bias));
        let perturbed = dir.path().join(format!("perturbed{bias}.gguf"));
        patch_tensor(&gated, &perturbed, "blk.15.ffn_up.weight", |w| {
            for (i, v) in w.iter_mut().enumerate() {
                *v += if i % 2 == 0 { 0.25 } else { -0.25 };
            }
        });
        let d = max_abs_diff(&eval(&gated, 1, &ids, false), &eval(&perturbed, 1, &ids, false));
        println!("exit gate bias {bias}: K=1 diff after perturbing blk.15 {d:e}");
        if gate_one {
            assert!(d > 1e-3, "gate 1 must pass the recurrent block through: {d}");
        } else {
            assert_eq!(d, 0.0, "gate 0 must discard the recurrent block at K=1");
        }
    }
}

#[test]
fn output_block_uses_progress_one() {
    let dir = tempfile::tempdir().unwrap();
    let (path, cfg) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 6, logit_bias: None });
    let g = Gguf::open(&path).unwrap();
    let t = Dory2CondTables::build(&g, &cfg).unwrap();
    let first_out = cfg.n_input + cfg.n_recurrent;
    let wg = read_f32(&g, &format!("blk.{first_out}.loop_gamma.weight"));
    let bg = read_f32(&g, &format!("blk.{first_out}.loop_gamma.bias"));
    for k in 1..=cfg.max_loops {
        let tk = t.for_loops(k);
        assert_eq!(tk.loops.len(), k);
        assert_eq!(tk.output_cond, tk.loops[k - 1].cond, "K={k}");
        if k > 1 {
            assert_ne!(tk.output_cond, tk.loops[0].cond, "K={k}: progress must move");
        }
        // The output layers' tables are their heads applied to that vector.
        let c = &tk.output_cond;
        for o in 0..cfg.n_embd {
            let want: f32 = (0..cfg.cond_dim).map(|i| wg[o * cfg.cond_dim + i] * c[i]).sum::<f32>() + bg[o];
            let got = tk.output[0].gamma[o];
            assert!((want - got).abs() <= 1e-5, "K={k} gamma[{o}] {got} vs {want}");
        }
    }
    // The budget term separates loop counts.
    assert_ne!(t.for_loops(1).output_cond, t.for_loops(2).output_cond);
}

#[test]
fn toy_tokenizer_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let (path, cfg) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 7, logit_bias: None });
    assert_eq!(cfg.n_vocab, 288);
    assert_eq!(cfg.eos_ids, vec![2, 11]);
    let g = Gguf::open(&path).unwrap();
    // Same tensor set as the shipped file.
    assert_eq!(g.tensors.len(), 774);
    let tok = tokenizer::Tokenizer::from_gguf(&g).unwrap();
    assert!(tok.is_dory2());
    let text = "Hello <think>x</think>";
    let ids = tok.encode(text).unwrap();
    assert!(ids.contains(&12) && ids.contains(&13), "think markers must be single tokens: {ids:?}");
    assert_eq!(tok.decode(&ids).unwrap(), text);
    assert_eq!(tok.special_id("<|im_end|>"), Some(11));
}

#[test]
fn logit_bias_makes_token_argmax() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 8, logit_bias: Some((11, 30.0)) });
    let ids = prompt();
    for loops in 1..=4 {
        for (t, row) in eval(&path, loops, &ids, false).iter().enumerate() {
            let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(best, 11, "K={loops} token {t}");
        }
    }
    // Without the bias, 11 is not the answer everywhere.
    let (plain, _) = toy(dir.path(), "plain.gguf", &Dory2ToyOpts { seed: 8, logit_bias: None });
    let rows = eval(&plain, 2, &ids, false);
    assert!(rows.iter().any(|r| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 != 11));
}

#[test]
fn half_operands_touch_batches_only() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = toy(dir.path(), "toy.gguf", &Dory2ToyOpts { seed: 9, logit_bias: None });
    let ids = prompt();
    for loops in [1, 4] {
        let exact = eval(&path, loops, &ids, false);
        let half = eval(&path, loops, &ids, true);
        let d = max_abs_diff(&exact, &half);
        println!("K={loops}: half-operand batch vs exact {d:e}");
        assert!(d > 0.0 && d < 0.1, "K={loops}: half-operand batch diff {d}");
        // A single-token call stays exact f32.
        let one_exact = eval(&path, loops, &ids[..1], false);
        let one_half = eval(&path, loops, &ids[..1], true);
        assert_eq!(max_abs_diff(&one_exact, &one_half), 0.0);
    }
}
