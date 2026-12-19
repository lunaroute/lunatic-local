//! Opt-in Glimmer DFlash-2. Both networks use the target's frame, embedding
//! table and vocabulary projection. Only the target can commit a token.
use super::*;
use std::path::Path;

pub(super) const TAPS: [usize; 5] = [2, 14, 26, 38, 50];
const H: u32 = 6656;
const V: u32 = 202048;
const MASK: u32 = 201818;
const RANK: usize = 256;
const EPS: f32 = 1e-5;

pub(super) struct Draft {
    encode: Vec<Step>,
    layers: Vec<Vec<Step>>,
    output: Vec<Step>,
    verify: Vec<Step>,
    gate: usize,
    winners: usize,
    mapping: Arc<memmap2::Mmap>,
    prev: usize,
    next: usize,
    width: usize,
    rounds: usize,
    accepted: usize,
    proposed: usize,
}

fn execute(gpu: &Gpu, steps: &[Step], n: u32) -> Result<()> {
    let items: Vec<_> = steps.iter().map(|s| s.item(n)).collect();
    gpu.run_items(&items, 1)?;
    Ok(())
}

impl Draft {
    pub(super) fn build(
        p: &mut Plan<'_>,
        ctx: u32,
        width: usize,
        taps: usize,
        norm: usize,
        head: usize,
        head_params: [u32; 8],
    ) -> Result<Self> {
        let g = p.g;
        let m = &g.meta;
        ensure!(
            m.get_str("general.architecture") == Some("dflash")
                && m.get_u32_array("dflash.target_layers").as_deref() == Some(&[2, 14, 26, 38, 50])
                && m.get_u32("tokenizer.ggml.mask_token_id") == Some(MASK)
                && m.get_bool("dflash.attention.causal") == Some(false),
            "expected the Glimmer 1.5 DFlash-2 assistant"
        );
        for (name, expected) in [
            ("block_count", 5),
            ("embedding_length", H),
            ("feed_forward_length", 19968),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("block_size", 16),
            ("conv_kernel_size", 2),
            ("conv_group_size", 16),
            ("selector_rank", 256),
            ("selector_top_k", 16),
            ("attention.sliding_window", WINDOW),
        ] {
            ensure!(
                m.get_u32(&format!("dflash.{name}")) == Some(expected),
                "incompatible DFlash {name}"
            );
        }
        let (prev, _) = check_tensor(g, "selector_predecessor.weight", &[256, V as u64])?;
        let (next, _) = check_tensor(g, "selector_successor.weight", &[256, V as u64])?;
        let ring = ctx.min(WINDOW + CHUNK);
        let x = 1;
        let mixed = p.alloc(H * CHUNK)?;
        let dynbuf = p.alloc(1664 * CHUNK)?;
        let proj = p.alloc(H * CHUNK)?;
        let q = p.alloc(4096 * CHUNK)?;
        let k = p.alloc(1024 * CHUNK)?;
        let v = p.alloc(1024 * CHUNK)?;
        let att = p.alloc(4096 * CHUNK)?;
        let a = p.alloc(19968 * CHUNK)?;
        let b = p.alloc(19968 * CHUNK)?;
        let gate = p.alloc(256 * CHUNK)?;
        p.linear("fc.weight", taps, proj, H * 5, H, true)?;
        p.norm("enc.output_norm.weight", proj, norm, H, EPS, false)?;
        let mut encode = std::mem::take(&mut p.steps);
        let mut layers = Vec::new();
        for i in 0..5 {
            let name = |s: &str| format!("blk.{i}.{s}.weight");
            let cache = p.alloc(ring * 1024)?;
            let (qw, _) = p.weight(&name("attn_q_norm"), &[128])?;
            let (kw, _) = p.weight(&name("attn_k_norm"), &[128])?;
            let params = [
                32,
                8,
                ring,
                WINDOW,
                EPS.to_bits(),
                500000f32.to_bits(),
                1f32.to_bits(),
                0,
            ];
            let mut inject = params;
            inject[0] = 0;
            // The same K/V matrices project both committed features and noise.
            let (wk, t) = p.weight(&name("attn_k"), &[H as u64, 1024])?;
            let (wv, _) = p.weight(&name("attn_v"), &[H as u64, 1024])?;
            let kv = |p: &mut Plan<'_>, input, params| -> Result<()> {
                p.add(0, &[wk, input, k], [H, 1024, 0, t, 0, 0, 0, 0], true)?;
                p.add(0, &[wv, input, v], [H, 1024, 0, t, 0, 0, 0, 0], false)?;
                p.add(9, &[q, k, v, qw, kw, cache], params, true)
            };
            kv(p, norm, inject)?;
            encode.append(&mut p.steps);
            for side in ["attn", "ffn"] {
                p.norm(&name(&format!("{side}_norm")), x, norm, H, EPS, false)?;
                p.linear(
                    &name(&format!("{side}_conv_proj")),
                    norm,
                    dynbuf,
                    H,
                    1664,
                    true,
                )?;
                let (base, _) =
                    p.weight(&format!("blk.{i}.{side}_conv_base"), &[H as u64, 2, 2])?;
                p.add(
                    8,
                    &[norm, dynbuf, base, mixed],
                    [H, 0, 0, 0, 0, 0, 0, 0],
                    true,
                )?;
                if side == "attn" {
                    p.linear(&name("attn_q"), mixed, q, H, 4096, true)?;
                    kv(p, mixed, params)?;
                    p.add(3, &[q, cache, q, att], params, true)?;
                    p.linear(&name("attn_output"), att, proj, 4096, H, true)?;
                } else {
                    p.linear(&name("ffn_gate"), mixed, a, H, 19968, true)?;
                    p.linear(&name("ffn_up"), mixed, b, H, 19968, false)?;
                    p.add(4, &[a, b], [19968, 0, 0, 0, 0, 0, 0, 0], true)?;
                    p.linear(&name("ffn_down"), a, proj, 19968, H, true)?;
                }
                p.add(8, &[proj, dynbuf, base, x], [H, 1, 0, 0, 0, 0, 0, 0], true)?;
            }
            layers.push(std::mem::take(&mut p.steps));
        }
        p.norm("output_norm.weight", x, norm, H, EPS, false)?;
        p.linear("selector_hidden.weight", norm, gate, H, 256, true)?;
        let logits = 2;
        let output = std::mem::take(&mut p.steps);
        p.add(
            0,
            &[head, norm, logits],
            [H, V, 0, head_params[3], 0, 0, 0, 0],
            true,
        )?;
        let winners = p.alloc(CHUNK)?;
        p.add(
            11,
            &[logits, winners],
            [V, 0, 0, 0, 0, 0, head_params[6], head_params[7]],
            true,
        )?;
        let verify = std::mem::take(&mut p.steps);
        Ok(Self {
            encode,
            layers,
            output,
            verify,
            gate,
            winners,
            mapping: g.primary_mapping().0,
            prev,
            next,
            width,
            rounds: 0,
            accepted: 0,
            proposed: 0,
        })
    }
    pub(super) fn inject(&self, gpu: &Gpu, n: u32, verify: bool) -> Result<()> {
        if verify {
            execute(gpu, &self.verify, n)?;
        }
        execute(gpu, &self.encode, n)
    }
    fn row(&self, base: usize, id: u32) -> impl Iterator<Item = f32> + '_ {
        let off = base + id as usize * RANK * 2;
        self.mapping[off..off + RANK * 2]
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
    }
    // Greedy Markov walk. Only the previous winner's row of the 16x16
    // transition lattice is needed; the two large BF16 tables stay mapped.
    fn select(&self, prev: u32, gate: &[f32], scores: &[f32]) -> u32 {
        let indices = top16(scores);
        let mut cond = [0f32; RANK];
        for ((dst, w), x) in cond.iter_mut().zip(self.row(self.prev, prev)).zip(gate) {
            *dst = w * x;
        }
        let mut best = (f32::NEG_INFINITY, 0);
        for id in indices {
            let pair = self
                .row(self.next, id)
                .zip(&cond)
                .map(|(w, x)| w * x)
                .sum::<f32>();
            let score = scores[id as usize] + pair;
            if score > best.0 {
                best = (score, id);
            }
        }
        best.1
    }
}

// One sequential scan instead of partitioning 202k indirectly indexed scores
// for each mask. Only candidates above the current cutoff move any data.
fn top16(scores: &[f32]) -> [u32; 16] {
    let mut ids = [0; 16];
    let mut values = [f32::NEG_INFINITY; 16];
    for (id, &score) in scores.iter().enumerate() {
        if !score.is_finite() || score <= values[15] {
            continue;
        }
        let mut j = 15;
        while j > 0 && score > values[j - 1] {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
            j -= 1;
        }
        values[j] = score;
        ids[j] = id as u32;
    }
    ids
}

#[test]
fn shortlist_matches_stable_sort() {
    let scores: Vec<_> = (0..202048).map(|i| ((i * 73) % 997) as f32).collect();
    let mut ids: Vec<_> = (0..scores.len() as u32).collect();
    ids.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
    assert_eq!(&top16(&scores), &ids[..16]);
}

// The target's row i predicts the token *after* block[i]. A mismatch emits
// the target correction; a completely accepted block emits one bonus token.
fn verify_prefix(
    block: &[u32],
    mut target: impl FnMut(usize) -> Result<u32>,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize, u32, bool)> {
    for i in 0..block.len() {
        let token = target(i)?;
        let matched = block.get(i + 1) == Some(&token);
        let stop = !sink(token);
        if !matched || stop {
            return Ok((i + 1, i + usize::from(matched), token, stop));
        }
    }
    anyhow::bail!("empty verification block")
}

#[test]
fn verifies_only_the_matching_prefix() -> Result<()> {
    for (target, limit, expected, accepted) in [
        (vec![9], 3, vec![9], 0),
        (vec![2, 9], 3, vec![2, 9], 1),
        (vec![2, 3, 4], 3, vec![2, 3, 4], 2),
        (vec![2], 1, vec![2], 1),
    ] {
        let mut seen = Vec::new();
        let result = verify_prefix(&[1, 2, 3], |i| Ok(target[i]), &mut |id| {
            seen.push(id);
            seen.len() < limit
        })?;
        assert_eq!(
            result,
            (
                expected.len(),
                accepted,
                *expected.last().unwrap(),
                limit == expected.len()
            )
        );
        assert_eq!(seen, expected);
    }
    Ok(())
}

// On the M4 a wide verification pass costs several single-token steps.
// Detect repeated structure in committed output only. Three successive
// records may vary at one position (e.g. the number in a comma-separated list).
fn repetitive(output: &[u32]) -> bool {
    (2..=12.min(output.len() / 3)).any(|period| {
        let rows = &output[output.len() - 3 * period..];
        (0..period)
            .filter(|&i| rows[i] != rows[i + period] || rows[i] != rows[i + 2 * period])
            .take(2)
            .count()
            <= 1
    })
}

#[test]
fn draft_trigger_requires_repeated_structure() {
    assert!(!repetitive(&[]));
    assert!(!repetitive(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
    assert!(!repetitive(&[1, 2, 3, 4, 2, 3]));
    assert!(repetitive(&[99, 1, 2, 3, 4, 2, 3, 5, 2, 3]));
    assert!(repetitive(&[1, 9, 2, 9, 3, 9]));
}

// Include short tail blocks: the generation budget can be below draft width.
fn low_acceptance(previous: Option<(usize, usize)>, accepted: usize, proposed: usize) -> bool {
    previous.is_some_and(|(hits, total)| 3 * (hits + accepted) < total + proposed)
}

#[test]
fn fallback_requires_two_low_yield_rounds() {
    assert!(!low_acceptance(None, 0, 7));
    assert!(!low_acceptance(Some((7, 7)), 0, 7));
    assert!(!low_acceptance(Some((2, 6)), 2, 6));
    assert!(low_acceptance(Some((0, 7)), 4, 7));
    assert!(low_acceptance(Some((0, 5)), 1, 4));
}

impl Glimmer {
    pub fn open(g: &Gguf, ctx: u32, path: Option<&Path>, n: usize) -> Result<(Gpu, Self)> {
        let Some(path) = path.filter(|_| n != 0) else {
            ensure!(
                n == 0 || n == usize::MAX,
                "Glimmer --n-draft requires --draft <assistant.gguf>"
            );
            let gpu = device(g, ctx)?;
            let model = Self::new(g, &gpu, ctx)?;
            return Ok((gpu, model));
        };
        let auto = n == usize::MAX;
        ensure!(
            auto || (1..=15).contains(&n),
            "Glimmer --n-draft must be 1..15"
        );
        let dg = Gguf::open(path)?;
        let bytes = dg.primary_mapping().0.len() as u64;
        let scratch_mib = if auto { 136 } else { 96 };
        let gpu = device_for(g, ctx, bytes + (scratch_mib << 20))?;
        if g.primary_mapping().0.len() as u64 + bytes > gpu.device_local_heap_bytes() {
            eprintln!("warning: Glimmer + DFlash exceed Metal working set; paging may make --no-draft faster");
        }
        let model = Self::build(g, &gpu, ctx, Some((&dg, n)))?;
        let width = if auto {
            "adaptive 7/15".to_owned()
        } else {
            n.to_string()
        };
        eprintln!(
            "Glimmer DFlash-2: {width} proposals, {} MiB assistant, greedy only",
            bytes >> 20
        );
        Ok((gpu, model))
    }
    pub fn draft_stats(&self) -> Option<(usize, usize, usize)> {
        self.draft
            .as_ref()
            .map(|d| (d.rounds, d.accepted, d.proposed))
    }
    fn propose(&self, gpu: &Gpu, anchor: u32, n: usize) -> Result<Vec<u32>> {
        let d = self.draft.as_ref().unwrap();
        let mut block = vec![MASK; n];
        block[0] = anchor;
        let mut inputs = vec![0.; self.hidden * n];
        let bytes = self.hidden / 256 * self.emb_type.block_bytes() as usize;
        for (&id, row) in block.iter().zip(inputs.chunks_exact_mut(self.hidden)) {
            let start = self.emb + id as usize * bytes;
            quant::dequant_row(self.emb_type, &self.mapping[start..start + bytes], row);
        }
        gpu.write_buf(
            &self.buffers[0],
            bytemuck::cast_slice(&[self.history.len() as u32, n as u32]),
        )?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        for layer in &d.layers {
            execute(gpu, layer, n as u32)?;
        }
        // Assistant shares the raw target head, without its scale/softcap.
        let items: Vec<_> = d
            .output
            .iter()
            .chain(&d.verify[..1])
            .map(|s| s.item(n as u32))
            .collect();
        gpu.run_items(&items, 1)?;
        let mut gates = vec![0f32; n * RANK];
        gpu.read_buf(&self.buffers[d.gate], bytemuck::cast_slice_mut(&mut gates))?;
        let mut scores = vec![0f32; V as usize];
        for i in 1..n {
            gpu.read_buf_at(
                &self.buffers[2],
                (i * V as usize * 4) as u64,
                bytemuck::cast_slice_mut(&mut scores),
            )?;
            block[i] = d.select(block[i - 1], &gates[i * RANK..][..RANK], &scores);
        }
        Ok(block)
    }
    pub(super) fn speculate(
        &mut self,
        gpu: &Gpu,
        count: usize,
        prediction: Option<&[u32]>,
        views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<()> {
        let mut anchor = sample::argmax(&self.logits);
        let mut left = count - 1;
        if !sink(anchor) {
            return Ok(());
        }
        let mut previous = None;
        let mut fallback = false;
        let limit = self.draft.as_ref().unwrap().width;
        let adaptive = limit == usize::MAX;
        let output_start = self.history.len();
        let mut width = if adaptive { 7 } else { limit };
        let mut lookup = (adaptive && left >= 8 && crate::suffix::suffix_enabled()).then(|| {
            crate::suffix::SuffixDrafter::new(&self.history)
                .with_prediction(prediction)
                .with_shadow_views(views)
        });
        let mut copy_width = 16;
        let mut cooldown: usize = 0;
        while left > 0 {
            let start = self.history.len();
            let begin = std::time::Instant::now();
            let copy = lookup.as_mut().filter(|_| cooldown == 0).and_then(|sam| {
                // A 33–48 token tail is cheaper as 32 + one short verifier.
                let cap = if (33..=48).contains(&left) { 32 } else { left };
                let (ids, confident) = sam.propose(anchor, cap.min(copy_width));
                confident.then_some(ids)
            });
            let copying = copy.is_some();
            // Start adaptive requests with target decode. Once triggered,
            // acceptance controls subsequent rounds. Lookup stays independent.
            let wait = adaptive && previous.is_none() && !repetitive(&self.history[output_start..]);
            if !copying && (fallback || wait || left == 1) {
                if let Some(sam) = &mut lookup {
                    sam.push(anchor);
                }
                cooldown = cooldown.saturating_sub(1);
                self.run(gpu, &[anchor], true)?;
                anchor = sample::argmax(&self.logits);
                left -= 1;
                if !sink(anchor) {
                    break;
                }
                continue;
            }
            let block = match copy {
                Some(ids) => ids,
                None => self.propose(gpu, anchor, left.min(width + 1))?,
            };
            let n = block.len();
            let draft_time = begin.elapsed();
            self.run_inner(gpu, &block, true, true)?;
            let d = self.draft.as_mut().unwrap();
            d.rounds += 1;
            d.proposed += n - 1;
            let mut winners = [0u32; CHUNK as usize];
            gpu.read_buf(
                &self.buffers[d.winners],
                bytemuck::cast_slice_mut(&mut winners[..n]),
            )?;
            let (emitted, accepted, last, stop) = verify_prefix(&block, |i| Ok(winners[i]), sink)?;
            // The last emitted token is the next anchor, not cached yet.
            // Tentative KV above this cursor is invisible to both graphs.
            self.history.truncate(start + emitted);
            d.accepted += accepted;
            if let Some(sam) = &mut lookup {
                // The new anchor has not entered history yet.
                if copying {
                    sam.on_verified(accepted, last);
                }
                for &id in &block[..emitted] {
                    sam.push(id);
                }
            }
            cooldown = cooldown.saturating_sub(emitted);
            if copying {
                // Widen only after the target confirms a long exact copy.
                copy_width = if accepted == n - 1 {
                    CHUNK as usize
                } else {
                    16
                };
                if accepted < 4 {
                    cooldown = 16;
                }
            } else {
                fallback = low_acceptance(previous, accepted, n - 1);
                previous = Some((accepted, n - 1));
                if adaptive {
                    width = if accepted == n - 1 { 15 } else { 7 };
                }
            }
            left -= emitted;
            anchor = last;
            if std::env::var_os("LUNATIC_DFLASH_PROFILE").is_some() {
                eprintln!(
                    "{}: draft {:.3}s verify {:.3}s accepted {accepted}/{}",
                    if copying {
                        "Glimmer lookup"
                    } else {
                        "DFlash-2"
                    },
                    draft_time.as_secs_f64(),
                    (begin.elapsed() - draft_time).as_secs_f64(),
                    n - 1
                );
            }
            if stop {
                break;
            }
        }
        Ok(())
    }
}
