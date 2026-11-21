//! One-hot probe for gemv_kq: x = e_w means out[0] must equal the
//! dequantized weight y[w] exactly (act quant reconstructs 1.0 in the
//! hot group, 0 elsewhere). Run: --ignored --nocapture
use quant::Canonical;
use std::path::Path;
const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";

fn row0_oracle(e: &sidecar::Entry, sc: &sidecar::Sidecar, k: usize) -> Vec<f32> {
    let c = e.canonical;
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    let codes = sc.codes(e);
    let params = sc.params(e);
    let cpb: usize = quant::segments(c)
        .iter()
        .filter(|(s, _, _)| *s == quant::STREAM_CODES)
        .map(|(_, _, l)| *l as usize)
        .sum();
    let ppb: usize = quant::segments(c)
        .iter()
        .filter(|(s, _, _)| *s == quant::STREAM_PARAMS)
        .map(|(_, _, l)| *l as usize)
        .sum();
    let mut v = vec![0f32; k];
    let mut block = vec![0u8; bb];
    let mut deq = vec![0f32; be];
    for b in 0..k / be {
        let (mut co, mut po) = (0usize, 0usize);
        for (stream, start, len) in quant::segments(c) {
            let len = *len as usize;
            let start = *start as usize;
            let stream = *stream;
            let (src, base) = if stream == quant::STREAM_CODES {
                (codes, b * cpb + co)
            } else {
                (params, b * ppb + po)
            };
            block[start..start + len].copy_from_slice(&src[base..base + len]);
            if stream == quant::STREAM_CODES {
                co += len
            } else {
                po += len
            }
        }
        quant::dequant_block(c, &block, &mut deq);
        v[b * be..b * be + be].copy_from_slice(&deq);
    }
    v
}

#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn kq_onehot_probe() {
    let model = Path::new(MODEL);
    let gpu = vk::Gpu::new().unwrap();
    let g = gguf::Gguf::open(model).unwrap();
    let sc_path = model.with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();
    let _ = g;
    for name in ["blk.23.attn_v.weight", "blk.1.attn_gate.weight"] {
        let Some(e0) = sc.tensor(name) else { continue };
        let e = e0.clone();
        let k = (e.n_blocks * e.canonical.block_elems() / e.rows) as usize;
        let y = row0_oracle(&e, &sc, k);
        println!("{name}: k={k} rows={} canon={:?}", e.rows, e.canonical);
        println!("  oracle y[0..6] = {:?}", &y[0..6]);
        if e.canonical != Canonical::Q4K && e.canonical != Canonical::Q6K {
            continue;
        }
        let mut got = vec![0f32; 64.min(k)];
        for w in 0..got.len() {
            let mut x = vec![0f32; k];
            x[w] = 1.0;
            got[w] = kernels::gemv(&gpu, &sc, name, &x).unwrap()[0];
        }
        // where does each got value come from in the oracle?
        for w in 0..got.len() {
            let src = (0..k).find(|&i| (y[i] - got[w]).abs() < 1e-4);
            println!("  w={} got {:+.5}  want {:+.5}  src={}", w, got[w], y[w], src.map(|v| v.to_string()).unwrap_or_else(|| "-".into()));
        }
    }
}
