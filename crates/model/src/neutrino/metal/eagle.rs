//! Optional linear EAGLE3 proposals. Only a target prediction may reach the sink.
use super::*;
pub(super) const HIST: usize = 48 * (2 * D + 2048) * 3;
pub(super) const WIDTH: usize = 10;
pub(super) const WIDTHS: [usize; 3] = [3, 5, WIDTH];
const PICKS: usize = 129 * 8;

pub(super) struct Draft {
    propose: RecordedCmd,
    verify: Vec<RecordedCmd>,
    restore: RecordedCmd,
    _ops: Vec<Dispatch>,
}

fn record(gpu: &Gpu, ops: &[Dispatch]) -> Result<RecordedCmd> {
    gpu.record_items(&ops.iter().map(Dispatch::item).collect::<Vec<_>>())
}

impl Builder<'_> {
    fn proj(&mut self, key: &str, x: &str, y: &str, n: usize, k: usize) -> Result<()> {
        let pay = format!("{key}.pay");
        let sc = format!("{key}.sc");
        self.weight(&pay, n * k / 2)?;
        self.weight(&sc, n * k / 64)?;
        self.op(
            DraftNf,
            &[&pay, &sc, x, y],
            if k == D { 192 } else { 256 },
            n as u32 / 32,
            [k as u32 / 128, 0, 0, 0],
        )
    }
    fn draft_norm(&mut self, x: &str, nw: &str, ch: u32) -> Result<()> {
        self.op(
            DraftNorm,
            &[x, nw, "dx", "base", "pos"],
            256,
            1,
            [ch, 0, 0, 0],
        )
    }
    pub(super) fn build_draft(&mut self, path: &Path) -> Result<Vec<Dispatch>> {
        self.weight("head.t0_w", 58 * D * 2)?;
        let file = File::open(path)?;
        let index = super::super::parse(&file, file.metadata()?.len(), true)?;
        // Only the three draft layers and tap weights come from this file.
        // Embeddings and the frequent and control token heads are shared.
        let mut target = std::mem::replace(&mut self.loader, Loader { file, index });
        for key in [
            "fused", "dx", "dk", "dv", "dq", "query", "hidden", "tmp", "dgate", "dup", "demb",
        ] {
            self.alloc(
                key,
                if matches!(key, "fused" | "dx" | "dk" | "dv") {
                    4 * D * BATCH
                } else {
                    4 * D
                },
            )?;
        }
        self.alloc("base", (1024 + BATCH) * D)?;
        self.alloc("step", 2)?;
        self.alloc("draft_out", 32826)?;
        self.alloc("picks", PICKS * 2)?;
        let ids = self.loader.bytes("vocab_ids", 32826 * 4)?;
        let perm = target.bytes("head.inv_perm", VOCAB * 4)?;
        for (i, id) in ids.chunks_exact(4).enumerate() {
            let tok = u32::from_le_bytes(id.try_into()?) as usize;
            ensure!(
                tok < VOCAB
                    && u32::from_le_bytes(perm[tok * 4..tok * 4 + 4].try_into()?) as usize
                        == if i < 32768 { i } else { i + 200000 - 32768 },
                "draft vocabulary mismatch"
            );
        }
        self.put("sub", &ids)?;
        let mut norms = Vec::new();
        for j in 0..4 {
            norms.extend(self.loader.bytes(&format!("tap_norm.{j}"), 4 * D)?);
        }
        self.put("tap_norms", &norms)?;
        self.weight("fuse_ch_weight", 16 * D * 4)?;
        self.op(
            Fuse,
            &["taps", "tap_norms", "fuse_ch_weight", "fused"],
            256,
            4,
            [0; 4],
        )?;
        for key in [
            "input_dflare_norm",
            "step_bias",
            "gate_tgt",
            "gate_rec",
            "rec_norm",
            "norm.weight",
        ] {
            self.weight(key, 4 * D)?;
        }
        self.draft_norm("fused", "input_dflare_norm", 3)?;
        for (l, win) in [1024, 8192, 1024].into_iter().enumerate() {
            let ctx = format!("context.{l}");
            self.alloc(&ctx, (win + BATCH) * 1024)?;
            self.alloc(&format!("self.{l}"), WIDTH * 1024)?;
            let e = format!("E{l}");
            for key in ["dflare_norm", "in_norm", "post_norm"] {
                self.weight(&format!("{e}.{key}"), D * 4)?;
            }
            for key in ["k_norm_ctx", "q_norm", "k_norm"] {
                self.weight(&format!("{e}.{key}"), 128 * 4)?;
            }
            self.draft_norm("fused", &format!("{e}.dflare_norm"), l as u32)?;
            self.proj(&format!("{e}.attn.k_proj_ctx"), "dx", "dk", 1024, D)?;
            self.proj(&format!("{e}.attn.v_proj_ctx"), "dx", "dv", 1024, D)?;
            self.op(
                DraftKv,
                &[
                    "dk",
                    "dv",
                    &format!("{e}.k_norm_ctx"),
                    &ctx,
                    "pos",
                    "dq",
                    &format!("{e}.q_norm"),
                    "query",
                ],
                128,
                8,
                [(win + BATCH) as u32, 0, 0, 0],
            )?;
        }
        let start = self.ops.len();
        self.op(
            DraftInput,
            &[
                "demb",
                "base",
                "step_bias",
                "gate_tgt",
                "gate_rec",
                "rec_norm",
                "hidden",
                "step",
            ],
            256,
            1,
            [0; 4],
        )?;
        for (l, win) in [1024, 8192, 1024].into_iter().enumerate() {
            let e = format!("E{l}");
            self.draft_norm("hidden", &format!("{e}.in_norm"), 0)?;
            for (name, rows, y) in [("q", 3072, "dq"), ("k", 1024, "dk"), ("v", 1024, "dv")] {
                self.proj(&format!("{e}.attn.{name}_proj"), "dx", y, rows, D)?;
            }
            let chain = format!("self.{l}");
            self.op(
                DraftKv,
                &[
                    "dk",
                    "dv",
                    &format!("{e}.k_norm"),
                    &chain,
                    "step",
                    "dq",
                    &format!("{e}.q_norm"),
                    "query",
                ],
                128,
                32,
                [WIDTH as u32, 1, 0, 0],
            )?;
            self.op(
                DraftAttention,
                &["query", &format!("context.{l}"), &chain, "step", "dx"],
                128,
                24,
                [win, 0, 0, 0],
            )?;
            self.proj(&format!("{e}.attn.o_proj"), "dx", "tmp", D, 3072)?;
            self.op(DraftAdd, &["tmp", "hidden"], 256, 9, [0; 4])?;
            self.draft_norm("hidden", &format!("{e}.post_norm"), 0)?;
            self.proj(&format!("{e}.mlp.gate_proj"), "dx", "dgate", 9216, D)?;
            self.proj(&format!("{e}.mlp.up_proj"), "dx", "dup", 9216, D)?;
            self.op(DraftSilu, &["dgate", "dup", "dx"], 256, 36, [0; 4])?;
            self.proj(&format!("{e}.mlp.down_proj"), "dx", "tmp", D, 9216)?;
            self.op(DraftAdd, &["tmp", "hidden"], 256, 9, [0; 4])?;
        }
        self.loader = target;
        self.op(
            Rotate,
            &["hidden", "norm.weight", "head.sg", "head.Q", "dx", "tmp"],
            256,
            9,
            [256, 0, 0, 0],
        )?;
        self.op(
            DraftNf,
            &["head.t1_pay", "head.t1_sc", "dx", "draft_out"],
            192,
            1024,
            [18, 0, 0, 0],
        )?;
        self.matrix("head.t0_w", "tmp", "draft_out", 58, 2304, 0, 32768, false)?;
        self.op(DraftPick, &["draft_out", "sub", "picks"], 256, 129, [0; 4])?;
        Ok(self.ops.split_off(start))
    }
    pub(super) fn verifier(&mut self, mut ops: Vec<Dispatch>) -> Result<Draft> {
        let propose = record(self.gpu, &ops)?;
        let mut verify = Vec::new();
        for (index, width) in WIDTHS.into_iter().enumerate() {
            let n = width as u32;
            let mut items = Vec::new();
            // p.w carries either the serial row count with a snapshot interval
            // or the vocabulary stride selector in the output projections.
            let mut in_head = false;
            for d in &mut self.ops {
                if d.op == Gather {
                    continue;
                }
                if d.op == Tap && d.push[0] == 3 {
                    in_head = true;
                }
                if in_head && matches!(d.op, Nf3 | Nf4 | Dense) {
                    d.push[3] = 1;
                }
                if d.op == LinkRoutes {
                    d.push = [small_route_groups(n), 0, 0, n];
                    let pipe = &d.wide[0];
                    items.push(Item::Dispatch2(
                        pipe,
                        bytemuck::bytes_of(&d.push),
                        1,
                        1,
                        d.barrier,
                    ));
                    continue;
                }
                if d.op == Expert {
                    let pipe = &d.wide[0];
                    items.push(Item::Dispatch2(
                        pipe,
                        bytemuck::bytes_of(&d.push),
                        72,
                        small_route_groups(n),
                        d.barrier,
                    ));
                    continue;
                }
                if d.op == Unpermute {
                    items.push(Item::Dispatch2(
                        &d.wide[0],
                        bytemuck::bytes_of(&d.push),
                        d.groups,
                        n,
                        d.barrier,
                    ));
                    continue;
                }
                d.set_rows(n, 1);
                let pipe = d.wide.get(index).unwrap_or(&d.pipe);
                items.push(Item::Dispatch2(
                    pipe,
                    bytemuck::bytes_of(&d.push),
                    d.groups,
                    if d.wide.is_empty() { d.rows(n) } else { 1 },
                    d.barrier,
                ));
            }
            verify.push(self.gpu.record_items(&items)?);
        }
        self.op(
            Restore,
            &["history", "step"],
            256,
            (HIST / 1024) as u32,
            [0; 4],
        )?;
        let op = self.ops.pop().unwrap();
        let restore = record(self.gpu, std::slice::from_ref(&op))?;
        ops.push(op);
        Ok(Draft {
            propose,
            verify,
            restore,
            _ops: ops,
        })
    }
}

pub(super) fn best(values: &[[u32; 2]]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut token = 0;
    for &[bits, id] in values {
        let score = f32::from_bits(bits);
        if score > best || score == best && id < token {
            best = score;
            token = id;
        }
    }
    token
}
impl Engine {
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }
    // Estimate confidence from SIMD winners. This may omit a runner-up
    // within the winning SIMD group, which only affects the batch size.
    fn propose(&self, gpu: &Gpu, anchor: u32, step: usize) -> Result<(u32, f32)> {
        let emb = self.embed.get(anchor)?;
        gpu.write_buf_at(
            &self.bufs["cur"],
            (step * 4 * D * 4) as u64,
            bytemuck::cast_slice(&emb),
        )?;
        gpu.write_buf(&self.bufs["demb"], bytemuck::cast_slice(&emb))?;
        gpu.write_buf(
            &self.bufs["step"],
            bytemuck::bytes_of(&[self.pos as u32, step as u32]),
        )?;
        gpu.submit_recorded(&self.draft.as_ref().unwrap().propose)?;
        let mut values = [[0u32; 2]; PICKS];
        gpu.read_buf(&self.bufs["picks"], bytemuck::cast_slice_mut(&mut values))?;
        let mut top = f32::NEG_INFINITY;
        let mut second = top;
        let mut id = 0;
        for [bits, tok] in values {
            let v = f32::from_bits(bits);
            if v > top {
                second = top;
                top = v;
                id = tok;
            } else if v > second {
                second = v;
            }
        }
        let margin = 30. * ((top / 30.).tanh() - (second / 30.).tanh());
        Ok((id, margin))
    }
    pub(super) fn speculate(
        &mut self,
        gpu: &Gpu,
        limit: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<()> {
        if limit == 0 {
            return Ok(());
        }
        let mut scores = vec![[0u32; 2]; WINNERS * WIDTH];
        gpu.read_buf(
            &self.bufs["candidates"],
            bytemuck::cast_slice_mut(&mut scores[..WINNERS]),
        )?;
        let mut anchor = best(&scores[..WINNERS]);
        let mut generated = 1;
        if !sink(anchor) {
            return Ok(());
        }
        let mut streak = 0;
        let mut avg = 0.5;
        // Prefer short batches when the top two draft logits are close.
        // Graduate to the largest batch only after a fully accepted medium
        // batch. This policy changes scheduling, never the target decision.
        let threshold = 0.65;
        let long = 2.0;
        while generated < limit && self.pos < self.ctx {
            if self.pos + WIDTHS[0] > self.ctx || generated + 2 >= limit {
                self.forward(gpu, anchor)?;
                gpu.read_buf(
                    &self.bufs["candidates"],
                    bytemuck::cast_slice_mut(&mut scores[..WINNERS]),
                )?;
                anchor = best(&scores[..WINNERS]);
                generated += 1;
                if !sink(anchor) {
                    break;
                }
                continue;
            }
            let mut ids = [anchor; WIDTH];
            let remaining = (limit - generated).min(self.ctx - self.pos);
            let mut choice = 0;
            let mut margin = f32::INFINITY;
            for j in 1..WIDTH {
                if j == WIDTHS[choice] {
                    if self.ctx - self.pos < WIDTHS[choice + 1]
                        || remaining <= WIDTHS[choice]
                        || choice == 0 && margin < threshold && avg < 0.7
                        || choice == 1 && (streak == 0 || margin < long && streak < 2)
                    {
                        break;
                    }
                    choice += 1;
                }
                let (id, gap) = self.propose(gpu, ids[j - 1], j - 1)?;
                ids[j] = id;
                margin = margin.min(gap);
            }
            let width = WIDTHS[choice];
            let ids = &ids[..width];
            gpu.write_buf_at(
                &self.bufs["cur"],
                ((width - 1) * 4 * D * 4) as u64,
                bytemuck::cast_slice(&self.embed.get(ids[width - 1])?),
            )?;
            gpu.write_buf(&self.bufs["pos"], &(self.pos as u32).to_le_bytes())?;
            self.before_write(self.pos + width);
            let d = self.draft.as_ref().unwrap();
            gpu.submit_recorded(&d.verify[choice])?;
            gpu.read_buf(
                &self.bufs["candidates"],
                bytemuck::cast_slice_mut(&mut scores[..WINNERS * width]),
            )?;
            let mut used = 0;
            let mut stop = false;
            // The input at row zero was already emitted. For each row,
            // emit the target argmax, including the first mismatch. Its input
            // remains valid, while all later cache entries are speculative.
            for (j, row) in scores[..width * WINNERS].chunks_exact(WINNERS).enumerate() {
                anchor = best(row);
                used += 1;
                generated += 1;
                stop = !sink(anchor) || generated == limit;
                if stop || j + 1 == width || anchor != ids[j + 1] {
                    break;
                }
            }
            avg = 0.75 * avg + 0.25 * (used - 1) as f32 / (width - 1) as f32;
            if used == width && width >= 5 {
                streak += 1;
            } else {
                streak = 0;
            }
            // KV rows past the cursor are invisible. Convolutions run in
            // place, so restore the snapshot after the last valid input.
            if used != width {
                gpu.write_buf(&self.bufs["step"], &(used as u32).to_le_bytes())?;
                gpu.submit_recorded(&d.restore)?;
            }
            self.pos += used;
            self.processed.extend_from_slice(&ids[..used]);
            if stop {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::argmax;

    #[test]
    fn stable_argmax_across_simd_groups() {
        let winners = [
            [(-1.0f32).to_bits(), 1],
            [3.0f32.to_bits(), 67],
            [3.0f32.to_bits(), 34],
            [f32::NEG_INFINITY.to_bits(), u32::MAX],
        ];
        assert_eq!(best(&winners), 34);
    }

    #[test]
    #[ignore = "requires NEUTRINO_MODEL_DIR with Mac target and v4 draft weights"]
    fn rejection_stop_and_context_limit_preserve_target_state() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("NEUTRINO_MODEL_DIR")?);
        let gpu = Gpu::new()?;
        let mut engine = Engine::open(
            &gpu,
            &dir.join("neutrino-2-mac.weights"),
            1120,
            Some(&dir.join(crate::neutrino::DRAFT_FILE)),
        )?;
        let ids = (0..1080).map(|i| (i * 193) % 199998).collect::<Vec<_>>();
        let mut expected = Vec::new();
        let (mut scores, _) = engine.eval_logits(&gpu, &ids)?;
        for _ in 0..40 {
            let id = argmax(&scores);
            expected.push(id);
            scores = engine.step_logits(&gpu, id)?;
        }
        expected.push(argmax(&scores));
        engine.reset(&gpu)?;
        let mut actual = Vec::new();
        // Stop while some of the rows of the first batch are still speculative.
        engine.generate(&gpu, &ids, 50, None, &mut |id| {
            actual.push(id);
            actual.len() < 2
        })?;
        assert_eq!(actual, expected[..2]);
        let mut resume = ids.clone();
        resume.extend(&actual);
        assert_eq!(engine.reusable_prefix(&resume), ids.len() + 1);
        // Roll the local ring and reach the exact context boundary.
        engine.generate(&gpu, &resume, 50, None, &mut |id| {
            actual.push(id);
            true
        })?;
        assert_eq!(actual, expected);
        assert_eq!(engine.pos, engine.ctx);
        assert!(engine.step_logits(&gpu, 0).is_err());
        Ok(())
    }
}
