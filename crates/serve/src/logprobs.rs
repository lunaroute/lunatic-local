//! Raw target probabilities. Never condition the denominator on top-k or the sampler.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tokenizer::Tokenizer;

struct Row {
    id: u32,
    logprob: f64,
    top: Vec<(u32, f64)>,
}

fn score(id: u32, logits: &[f32], k: usize) -> Result<Row> {
    let chosen = *logits
        .get(id as usize)
        .ok_or_else(|| anyhow::anyhow!("invalid generated ID"))?;
    ensure!(chosen.is_finite(), "nonfinite chosen logit");
    let mut peak = chosen;
    let mut top: Vec<(u32, f64)> = Vec::with_capacity(k);
    for (i, &x) in logits.iter().enumerate() {
        if x == f32::NEG_INFINITY {
            continue;
        }
        ensure!(x.is_finite(), "invalid target logits");
        peak = peak.max(x);
        let x = f64::from(x);
        if k == 0 || (top.len() == k && x <= top[k - 1].1) {
            continue;
        }
        // Visit IDs in ascending order so equal scores keep the smaller ID first.
        if top.len() == k {
            top.pop();
        }
        let at = top.partition_point(|r| r.1 >= x);
        top.insert(at, (i as u32, x));
    }
    let peak = f64::from(peak);
    let log_z = logits
        .iter()
        .map(|&x| (f64::from(x) - peak).exp())
        .sum::<f64>()
        .ln();
    for (_, value) in &mut top {
        *value = (*value - peak) - log_z;
    }
    Ok(Row {
        id,
        logprob: (f64::from(chosen) - peak) - log_z,
        top,
    })
}

pub(crate) fn options(
    v: &Value,
    native: bool,
    images: bool,
    stops: bool,
) -> Result<Option<usize>, &'static str> {
    let enabled = match &v["logprobs"] {
        Value::Null => false,
        Value::Bool(on) => *on,
        _ => return Err("logprobs must be a boolean"),
    };
    if !enabled {
        return if v["top_logprobs"].is_null() {
            Ok(None)
        } else {
            Err("top_logprobs requires logprobs: true")
        };
    }
    if !native || images || stops || v["stream"] == true {
        return Err(
            "logprobs requires non-streaming Qwen4 Metal/Vulkan text chat without custom stops",
        );
    }
    let k = match &v["top_logprobs"] {
        Value::Null => 0,
        n => n
            .as_u64()
            .filter(|&n| n <= 20)
            .ok_or("top_logprobs must be an integer from 0 to 20")?,
    };
    Ok(Some(k as usize))
}

// The queue item survives reader/writer yields. The HTTP handle never owns a sender.
#[derive(Clone)]
pub struct Capture {
    k: usize,
    rows: Arc<Mutex<Vec<Row>>>,
}

impl Capture {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            rows: Arc::default(),
        }
    }

    pub(crate) fn record(&self, id: u32, logits: &[f32], stops: &[u32]) -> Result<()> {
        if !stops.contains(&id) {
            let row = score(id, logits, self.k)?;
            self.rows.lock().unwrap().push(row);
        }
        Ok(())
    }

    pub(crate) fn render(
        &self,
        tok: &Tokenizer,
        ids: &[u32],
        span: std::ops::Range<usize>,
    ) -> Result<Value> {
        let rows = self.rows.lock().unwrap();
        ensure!(
            rows.iter().map(|r| r.id).eq(ids.iter().copied()),
            "token score alignment failed"
        );
        let piece = |id, logprob: f64| -> Result<Value> {
            let bytes = tok
                .token_bytes_slice(id)
                .ok_or_else(|| anyhow::anyhow!("unknown scored token"))?;
            Ok(json!({"token": String::from_utf8_lossy(bytes), "bytes": bytes, "logprob": logprob}))
        };
        let mut content = Vec::with_capacity(span.len());
        for row in &rows[span] {
            let mut token = piece(row.id, row.logprob)?;
            token["top_logprobs"] = Value::Array(
                row.top
                    .iter()
                    .map(|&(i, p)| piece(i, p))
                    .collect::<Result<_>>()?,
            );
            content.push(token);
        }
        let mut scores = json!({});
        scores["content"] = Value::Array(content);
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_distribution_not_top_k_and_chosen_need_not_win() {
        let row = score(2, &[1000., 1000., 999.], 1).unwrap();
        let z = 2.0 + (-1.0f64).exp();
        assert_eq!(row.id, 2);
        assert_eq!(row.top.len(), 1);
        assert_eq!(row.top[0].0, 0);
        assert!((row.top[0].1 + z.ln()).abs() < 1e-12);
        assert!((row.logprob + 1.0 + z.ln()).abs() < 1e-12);
        let all = score(2, &[-1000., -1000., -1001.], 3).unwrap();
        assert_eq!(row.logprob, all.logprob);
        assert!((all.top.iter().map(|i| i.1.exp()).sum::<f64>() - 1.).abs() < 1e-12);
    }

    #[test]
    fn zero_alternatives_and_extreme_or_invalid_logits() {
        let row = score(0, &[-10000., 10000.], 0).unwrap();
        assert_eq!(row.logprob, -20000.);
        assert!(row.top.is_empty());
        assert!(score(0, &[], 1).is_err());
        assert!(score(1, &[0.], 1).is_err());
        assert!(score(0, &[0., f32::NAN], 1).is_err());
        assert!(score(0, &[f32::INFINITY], 1).is_err());
        assert!(score(0, &[f32::NEG_INFINITY], 1).is_err());
        let masked = score(0, &[0., f32::NEG_INFINITY], 2).unwrap();
        assert_eq!(masked.top, [(0, 0.)]);
    }
}

#[cfg(test)]
mod contract {
    use super::*;
    use crate::http::tests::test_tokenizer;
    use serde_json::json;

    #[test]
    fn opt_in_only_and_unsupported_shapes_fail_explicitly() {
        for v in [
            json!({}),
            json!({"logprobs":false}),
            json!({"logprobs":null,"top_logprobs":null}),
        ] {
            assert_eq!(options(&v, false, true, true).unwrap(), None);
        }
        let yes = json!({"logprobs":true});
        assert_eq!(options(&yes, true, false, false).unwrap(), Some(0));
        assert_eq!(
            options(
                &json!({"logprobs":true,"top_logprobs":20}),
                true,
                false,
                false
            )
            .unwrap(),
            Some(20)
        );
        for v in [
            json!({"top_logprobs":1}),
            json!({"logprobs":1}),
            json!({"logprobs":true,"stream":true}),
            json!({"logprobs":true,"top_logprobs":-1}),
            json!({"logprobs":true,"top_logprobs":21}),
            json!({"logprobs":true,"top_logprobs":0.5}),
        ] {
            assert!(options(&v, true, false, false).is_err());
        }
        assert!(options(&yes, false, false, false).is_err());
        assert!(options(&yes, true, true, false).is_err());
        assert!(options(&yes, true, false, true).is_err());
    }

    #[test]
    fn two_slices_byte_split_hidden_reasoning_tool_and_stop() {
        let tok = test_tokenizer("qwen4");
        let ids = [88, 260, 195, 169, 261, 89, 262];
        let (msg, span) = crate::qwen4_chat::parse_with_content_range(&tok, &ids, true);
        assert_eq!(msg.content.as_deref(), Some("é"));
        assert_eq!(span, 2..4);
        let capture = Capture::new(1);
        for slice in [&ids[..3], &ids[3..], &[257][..]] {
            let resumed = capture.clone();
            for &id in slice {
                let mut logits = vec![0.; 265];
                logits[id as usize] = 2.;
                resumed.record(id, &logits, &[257]).unwrap();
            }
        }
        let result = capture.render(&tok, &ids, span).unwrap();
        let rows = result["content"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["bytes"], json!([195]));
        assert_eq!(rows[1]["bytes"], json!([169]));
        assert_eq!(rows[0]["top_logprobs"][0]["bytes"], json!([195]));
        assert_eq!(rows[0]["top_logprobs"][0]["logprob"], rows[0]["logprob"]);
        assert!(rows[0]["logprob"].as_f64().unwrap() < 0.);
        assert!(capture.render(&tok, &ids[..3], 0..1).is_err());
        let mut wrong = ids;
        wrong[2] = 1;
        assert!(capture.render(&tok, &wrong, 2..4).is_err());
    }
}

#[test]
#[ignore = "requires QWEN_TEST_GGUF; real vocabulary, synthetic logits, no GPU"]
fn logprobs_real_vocabulary_round_trip() -> Result<()> {
    let path = std::env::var("QWEN_TEST_GGUF")?;
    let tok = Tokenizer::from_gguf(&gguf::Gguf::open(path.as_ref())?)?;
    ensure!(tok.is_qwen4(), "requires Qwen4");
    let answer = " A♭ → B / 東京 🥁\n";
    let ids = tok.encode_ordinary(answer)?;
    let scores = Capture::new(5);
    let logits = vec![0.; tok.vocab_size()];
    for &id in &ids {
        scores.record(id, &logits, &[])?;
    }
    let body = scores.render(&tok, &ids, 0..ids.len())?;
    let mut decoded = Vec::<u8>::new();
    for row in body["content"].as_array().unwrap() {
        decoded.extend(serde_json::from_value::<Vec<u8>>(row["bytes"].clone())?);
        let p = row["logprob"].as_f64().unwrap().exp();
        assert!((p * logits.len() as f64 - 1.).abs() < 1e-10);
        assert_eq!(row["top_logprobs"].as_array().unwrap().len(), 5);
    }
    assert_eq!(decoded, answer.as_bytes());
    println!("vocabulary={} answer_tokens={}", logits.len(), ids.len());
    Ok(())
}
