//! Attention block (gated QK) + FFN + RoPE on CPU.
#[path = "tiny.rs"]
mod tiny;
use gguf::Gguf;
use model::cpu::{
    attn_forward, ffn_forward, matvec, rms_norm, rope_head, silu, AttnWeights, FfnWeights, KvCache,
};
use model::Config;
use tiny::Tiny;

#[test]
fn rope_rotates_neox_pairs_and_leaves_the_tail_alone() {
    // head dim 256, rope dims 64: pairs (x[j], x[j+32]) rotate by
    // p * base^(-2j/64); dims 64.. are untouched.
    let mut x = vec![0f32; 256];
    for i in 0..256 {
        x[i] = i as f32 * 0.25 - 8.0;
    }
    let orig = x.clone();
    rope_head(&mut x, 7, 64, 1e7);

    let base = 1e7f32;
    for j in 0..32 {
        let theta = 7.0 * base.powf(-2.0 * j as f32 / 64.0);
        let (c, s) = (theta.cos(), theta.sin());
        let want0 = orig[j] * c - orig[j + 32] * s;
        let want1 = orig[j] * s + orig[j + 32] * c;
        assert!((x[j] - want0).abs() < 1e-4, "pair {j}: {} vs {want0}", x[j]);
        assert!((x[j + 32] - want1).abs() < 1e-4, "pair {j}+h: {} vs {want1}", x[j + 32]);
    }
    for i in 64..256 {
        assert_eq!(x[i], orig[i], "dim {i} must not rotate");
    }
}

#[test]
fn rope_zero_position_is_identity() {
    let mut x = vec![1.0f32, -2.0, 3.0, -4.0];
    let orig = x.clone();
    rope_head(&mut x, 0, 4, 10000.0);
    for i in 0..4 {
        assert!((x[i] - orig[i]).abs() < 1e-6);
    }
}

#[test]
fn kv_cache_appends_in_position_order() {
    let mut kv = KvCache::new(8, 2, 4);
    kv.append(&[1.0; 8], &[2.0; 8], 2, 4);
    kv.append(&[3.0; 8], &[4.0; 8], 2, 4);
    assert_eq!(kv.len, 2);
    assert_eq!(kv.k[0], 1.0);
    assert_eq!(kv.k[8], 3.0);
    assert_eq!(kv.v[8], 4.0);
}

/// Tiny model, block 3 (attention). Structured weights:
///   attn_norm = 1s; q/k/v identity-ish impulses; q_norm/k_norm = 1s;
///   wo rows = e_r; post_norm = 1s; ffn zero.
/// With heads=2, kv=1, head_dim=8, rope 4 (pairs (j, j+2) on dims 0..4).
#[test]
fn tiny_attn_block_tracks_hand_math() {
    let t = Tiny::new();
    let e = t.n_embd as usize;   // 16
    let hd = t.head_dim as usize; // 8
    let nh = t.heads as usize;    // 2
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("attn.gguf");
    t.write_raw(&path, &t.kvs(), &t.tensors(), &|name, ne0, ne1| {
        let n = if ne1 == 0 { ne0 } else { ne0 * ne1 };
        let mut w = vec![0f32; n as usize];
        let f32s = |v: Vec<f32>| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        match name {
            "blk.3.attn_norm.weight" => return f32s(vec![1.0; n as usize]),
            "blk.3.attn_q_norm.weight" | "blk.3.attn_k_norm.weight" => {
                return f32s(vec![1.0; n as usize]);
            }
            "blk.3.attn_q.weight" => {
                // layout: head h -> rows [h*2hd .. h*2hd+hd) = q,
                //         [h*2hd+hd .. (h+1)*2hd) = gate
                w[0] = 1.0;          // row 0: q head0 <- e0
                w[2 * hd * e] = 1.0; // row 2hd (=16): q head1 <- e0
                return f32s(w);      // gate rows (8, 24) stay zero
            }
            "blk.3.attn_k.weight" => {
                w[0] = 1.0; // k head 0 <- e0
                return f32s(w);
            }
            "blk.3.attn_v.weight" => {
                w[0] = 1.0; // v head 0 <- e0
                return f32s(w);
            }
            "blk.3.attn_output.weight" => {
                // rows e_r over [nh*hd = 16] cols
                for r in 0..e {
                    w[r * (nh * hd) + r] = 1.0;
                }
                return f32s(w);
            }
            "blk.3.post_attention_norm.weight" => return f32s(vec![1.0; n as usize]),
            _ => {}
        }
        f32s(w)
    });

    let g = Gguf::open(&path).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let w = AttnWeights::load(&g, 3).unwrap();
    let ffn_w = FfnWeights::load(&g, 3).unwrap();
    let mut kv = KvCache::new(64, t.kv as usize, hd);

    let x = vec![1.0f32; e];
    // token 0: q/k = e0, v = e0; single position -> softmax = 1 -> out = e0
    // per head. Zero gate rows mean sigmoid(0) = 0.5, so the gated output is
    // e0 * 0.5: y[0] = 0.5 (head 0) and y[8] = 0.5 (head 1), rest zero.
    let y0 = attn_forward(&cfg, &w, &mut kv, &x, 0);
    assert!((y0[0] - 0.5).abs() < 1e-5, "y0[0] = {}", y0[0]);
    assert!((y0[8] - 0.5).abs() < 1e-5, "y0[8] = {}", y0[8]);
    for (i, v) in y0.iter().enumerate() {
        if i != 0 && i != 8 {
            assert!(v.abs() < 1e-6, "y0[{i}] = {v}");
        }
    }

    // token 1 with gate rows now nonzero (second write): make a fresh model
    // where head 0 gate = e0 row so gate = sigmoid(1) everywhere.
    let path2 = tmp.path().join("attn2.gguf");
    t.write_raw(&path2, &t.kvs(), &t.tensors(), &|name, ne0, ne1| {
        let n = if ne1 == 0 { ne0 } else { ne0 * ne1 };
        let mut w = vec![0f32; n as usize];
        let f32s = |v: Vec<f32>| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        match name {
            "blk.3.attn_norm.weight" => return f32s(vec![1.0; n as usize]),
            "blk.3.attn_q_norm.weight" | "blk.3.attn_k_norm.weight" => {
                return f32s(vec![1.0; n as usize]);
            }
            "blk.3.attn_q.weight" => {
                w[0] = 1.0;           // row 0: q head0 <- e0
                w[2 * hd * e] = 1.0;  // row 16: q head1 <- e0
                w[hd * e] = 1000.0;   // row 8: gate head0 -> sigmoid ~ 1
                w[(2 * hd + hd) * e] = 1000.0; // row 24: gate head1
                return f32s(w);
            }
            "blk.3.attn_k.weight" => {
                w[0] = 1.0;
                return f32s(w);
            }
            "blk.3.attn_v.weight" => {
                w[0] = 1.0;
                return f32s(w);
            }
            "blk.3.attn_output.weight" => {
                for r in 0..e {
                    w[r * (nh * hd) + r] = 1.0;
                }
                return f32s(w);
            }
            _ => {}
        }
        f32s(w)
    });
    let g2 = Gguf::open(&path2).unwrap();
    let w2 = AttnWeights::load(&g2, 3).unwrap();
    let mut kv2 = KvCache::new(64, t.kv as usize, hd);
    let _ = ffn_w;

    let y = attn_forward(&cfg, &w2, &mut kv2, &x, 0);
    // both heads attend the single position (softmax = 1) -> out = v = e0
    // per head; gates ~ 1; wo rows e_r -> y[0] = 1 and y[8] = 1 (head 1's
    // out[8] = v[0]), rest zero.
    assert!((y[0] - 1.0).abs() < 1e-4, "y[0] = {}", y[0]);
    assert!((y[8] - 1.0).abs() < 1e-4, "y[8] = {}", y[8]);
    for (i, v) in y.iter().enumerate() {
        if i != 0 && i != 8 {
            assert!(v.abs() < 1e-5, "y[{i}] = {v}");
        }
    }
}

#[test]
fn ffn_matches_hand_math() {
    // post_norm = 1s, gate rows = 1s, up rows = 2s, down = identity-ish:
    // xn = x (const 1s), silu(gate=1)*up=2 -> 2*0.731..., down picks [0..e)
    let t = Tiny::new();
    let e = t.n_embd as usize;
    let ff = t.n_ff as usize;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("ffn.gguf");
    t.write_raw(&path, &t.kvs(), &t.tensors(), &|name, ne0, ne1| {
        let n = if ne1 == 0 { ne0 } else { ne0 * ne1 };
        let mut w = vec![0f32; n as usize];
        let f32s = |v: Vec<f32>| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        match name {
            "blk.0.post_attention_norm.weight" => return f32s(vec![1.0; n as usize]),
            "blk.0.ffn_gate.weight" => return f32s(vec![1.0; n as usize]),
            "blk.0.ffn_up.weight" => return f32s(vec![2.0; n as usize]),
            "blk.0.ffn_down.weight" => {
                // rows = e (16), cols = ff (32): e_r rows
                for r in 0..e {
                    w[r * ff + r] = 1.0;
                }
                return f32s(w);
            }
            _ => {}
        }
        f32s(w)
    });
    let g = Gguf::open(&path).unwrap();
    let cfg = Config::from_gguf(&g).unwrap();
    let w = FfnWeights::load(&g, 0).unwrap();
    let x = vec![1.0f32; e];
    let y = ffn_forward(&cfg, &w, &x);
    // gate rows of ones dot ones = 16 -> silu(16) ~ 16; up rows of 2s -> 32
    let want = silu(16.0) * 32.0;
    for (i, v) in y.iter().enumerate() {
        if i < e {
            assert!((v - want).abs() < 1e-3, "y[{i}] = {v} want {want}");
        }
    }
    let _ = matvec(&[1.0, 0.0, 0.0, 2.0], 2, &[3.0, 4.0]);
    let _ = rms_norm(&[1.0, 1.0], &[1.0, 1.0], 1e-6);
}
