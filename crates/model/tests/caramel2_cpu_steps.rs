//! CPU model stages against the MLX reference fixtures (prefill, one flow step, one AR step).

use anyhow::Result;
use model::caramel::{fixtures::read_npy, model::CaramelModel, weights::CaramelWeights};

fn fx(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/caramel2").join(name)
}

fn rel_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let n: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    d / n.max(1e-12)
}

fn dir() -> std::path::PathBuf {
    std::env::var_os("CARAMEL_DIR").expect("CARAMEL_DIR").into()
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn prefill_matches_reference() -> Result<()> {
    let w = CaramelWeights::open(&dir())?;
    let m = CaramelModel::new(std::sync::Arc::new(w));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("prefill.json"))?)?;
    for (vi, voice) in ["caramel-2-female", "caramel-2-male"].iter().enumerate() {
        let info = &meta["voices"][voice];
        let mut ids: Vec<u32> = info["text_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        ids.push(101);
        let st = m.prefill(&ids, vi)?;
        assert_eq!(st.prefix_len, info["prefix_len"].as_u64().unwrap() as usize);
        assert_eq!(st.cache_len, info["cache_len"].as_u64().unwrap() as usize);
        let (_, lm) = read_npy(&fx(&format!("prefill_{vi}_lm_h.npy")))?;
        let (_, res) = read_npy(&fx(&format!("prefill_{vi}_res_h.npy")))?;
        let e1 = rel_rms(&st.lm_h, &lm);
        let e2 = rel_rms(&st.res_h, &res);
        eprintln!("voice {voice}: lm_h rel-rms {e1:e}, res_h rel-rms {e2:e}");
        assert!(e1 < 1e-2 && e2 < 1e-2, "voice {voice}: lm_h {e1:e}, res_h {e2:e}");
    }
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn velocity_matches_reference() -> Result<()> {
    let w = CaramelWeights::open(&dir())?;
    let m = CaramelModel::new(std::sync::Arc::new(w));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("prefill.json"))?)?;
    let voice = &meta["voices"]["caramel-2-female"];
    let mut ids: Vec<u32> = voice["text_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    ids.push(101);
    let st = m.prefill(&ids, 0)?;
    let (_, noise) = read_npy(&fx("step_noise.npy"))?;
    let (_, mu_want) = read_npy(&fx("step_mu.npy"))?;
    let (_, cond) = read_npy(&fx("step_cond.npy"))?;
    let (_, t_emb) = read_npy(&fx("step_t_emb.npy"))?;
    let (_, vel_want) = read_npy(&fx("step_velocity.npy"))?;
    let mu = m.mu(&st.lm_h, &st.res_h)?;
    let e_mu = rel_rms(&mu, &mu_want);
    let tt = m.time_table(16, "cosine125_180")?;
    let zero = model::caramel::tables::guidance_schedule(16, "cosine125_180")?.zero;
    let vel = m.velocity(&noise, &mu, &tt[zero], &cond)?;
    let e = rel_rms(&vel[..256], &vel_want[..256]);
    eprintln!("mu rel-rms {e_mu:e}, velocity(pos) rel-rms {e:e}");
    assert!(e_mu < 1e-2 && e < 1e-2, "mu {e_mu:e}, velocity {e:e}");
    Ok(())
}

#[test]
#[ignore = "needs CARAMEL_DIR"]
fn ar_step_matches_reference() -> Result<()> {
    let w = CaramelWeights::open(&dir())?;
    let m = CaramelModel::new(std::sync::Arc::new(w));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("prefill.json"))?)?;
    let voice = &meta["voices"]["caramel-2-female"];
    let mut ids: Vec<u32> = voice["text_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    ids.push(101);
    let mut st = m.prefill(&ids, 0)?;
    let (_, pred) = read_npy(&fx("step_pred.npy"))?;
    let (_, emb_want) = read_npy(&fx("step_emb.npy"))?;
    let (_, nlmq_want) = read_npy(&fx("step_nlmq.npy"))?;
    let (_, res_want) = read_npy(&fx("step_resh.npy"))?;
    let (_, stop_want) = read_npy(&fx("step_stoplogits.npy"))?;
    let pos = st.prefix_len;
    let out = m.ar_step(&mut st, &pred, pos)?;
    let e_emb = rel_rms(&out.emb, &emb_want);
    let e_q = rel_rms(&out.nlm_q, &nlmq_want);
    let e_res = rel_rms(&out.res_h, &res_want);
    let eq = out.nlm_q.iter().zip(&nlmq_want).filter(|(a, b)| a == b).count();
    eprintln!("emb {e_emb:e}, nlm_q {e_q:e} (equal {eq}/{}), res_h {e_res:e}, stop {:?} vs {:?}",
              out.nlm_q.len(), out.stop_logits, &stop_want[..2]);
    assert!(e_emb < 1e-2 && e_q < 3e-2 && e_res < 1e-2, "emb {e_emb:e} nlm_q {e_q:e} res {e_res:e}");
    assert_eq!(out.stop_logits.len(), 2);
    assert_eq!(usize::from(out.stop_logits[1] > out.stop_logits[0]), (stop_want[1] > stop_want[0]) as usize);
    Ok(())
}













