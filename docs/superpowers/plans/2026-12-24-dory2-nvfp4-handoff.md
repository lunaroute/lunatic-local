# Dory 2.0 NVFP4 — handoff state

Branch `dory2-nvfp4` (from `main` @ `946800f`). Plan:
`docs/superpowers/plans/2026-12-24-dory2-nvfp4.md`. Spec:
`docs/superpowers/specs/2026-12-24-dory2-nvfp4-design.md`.

## Done (5 of 8 tasks, each reviewed clean on Linux, `--no-default-features`)

| Task | Commit | What landed |
|---|---|---|
| 1 | `e148b24` | `crates/model/src/dory2_hf.rs`: `is_dory2_hf_dir`, header scan, `hf_metadata` (Appendix B keys), `derive_layer_pattern` |
| 2 | `6d51e94` | `dory2.rs`: `write_toy_dory2_hf_dir` + `toy_hf_dequant` (ModelOpt NVFP4 / MXFP8 / BF16) |
| 3 | `166279f` | `--bf16` cache pair: header-only GGUF + `.qsc`, fingerprint, `conv1d` transpose, `weight_scale_2` scalar forms |
| 4 | `a82bd3c` | `estimate_dory2_hf_budget`, `info <dir>`, catalog `NVFP4 (mixed)` row, `dory2_weight_bytes` extraction |
| 6 | `e5d4276` | native cache pair: `Canonical::Nvfp4` + `<stem>.scale` F32, MXFP8 → `Canonical::Q8`, `% 64` width guard; fixed a sidecar `params_off` bug from Task 3 |

Docs commits on the branch: `2a6b65c` (restore sidecar tensor list), `827cd4f` (budget
signature).

## Remaining (macOS only — not compiled or tested anywhere yet)

- **Task 5** — `crates/serve/src/lib.rs`: early-return branch in `if model.is_dir()` for
  `dory2_hf::is_dory2_hf_dir`, `--bf16` only in this task (error otherwise),
  `Tokenizer::from_hf_dir`, `Engine::open_with_all_opts(.., bf16 = true, ..)`; test
  `crates/serve/tests/dory2_hf_serve.rs`.
- **Task 7** — `dory2_gpu.rs` + `dory2.metal`: `Wfmt::Nvfp4 = 3`, `MatW.scale`,
  `MmPush.{scales, y_off}`, `#elif WFMT == 3u` in `d2_unpack_w8_f32` (copy
  `gemv_nvfp4_id.metal`'s `dp16_nvfp4`/`ue4m3` decode), `Dory2Quant::Native` (per-tensor
  `wfmt` from the sidecar entry), contiguous-run `Proj` sets, `sparse_mlp = false` for
  non-BF16 `ffn_down`; GPU parity test `native_quant_runs_a_mixed_toy_checkpoint`.
- **Task 8** — serve quant table (`dory2_hf_quant`: unset → `Native`, `--bf16`/`--quant bf16`
  → `Bf16`, `--quant native` → `Native`, `q8_0|q4_1` → error naming `--bf16` and `native`),
  `AGENTS.md` + `recipes/dory2-4b/` updates, `#[ignore]` real-checkpoint test reading
  `DORY2_NVFP4_DIR` and `DORY2_GGUF`.

## Carried review notes for Tasks 5 / 7 / 8

- Task 7: `companion_scales` (`dory2.rs`) resolves `<stem>.scale` for non-`blk.` names too
  — `output.weight` → `output.scale`, `state_update.weight` → `state_update.scale`; the
  native cache writes those, so verify both names load.
- Task 7: `Dory2Quant::Native` must reject `bf16`/`q8_0`/`q4_1` on a sidecar that holds any
  `Canonical::Nvfp4` entry, naming `--bf16` and `native`.
- Task 8: `info <dir> --quant q8_0` currently prints a BF16-cache figure instead of
  erroring (Task 4 carry); apply the same quant table as serve.
- Task 4/6 minors left open: `info` scans shard headers twice; `config_from_parts` skips
  `from_gguf` validation (`serve` is the gate); default `probe` still lists BF16 first on
  Apple Silicon (decide whether the NVFP4 row should sort first); no reuse/rebuild test for
  the native pair; MXFP8 tolerance floor `1e-3` in `native_mxfp8_q8_is_within_tolerance`.

## Commands on macOS

```bash
cargo test --locked -p model --test dory2_hf_cache          # importer (no GPU needed)
cargo test --locked -p model --test dory2_cpu dory2_config  # CPU reference + config
cargo test --locked --features metal -p model --test dory2_gpu
cargo test --locked --features metal -p serve --test dory2_hf_serve
```

## Continuing with subagents

The subagent-driven-development ledger lives in this repo's git-ignored
`.superpowers/sdd/2026-12-24-dory2-nvfp4/progress.md`, so it does not travel with the
branch; the state above is the summary. On the Mac, create the workspace again
(`scripts/sdd-workspace <plan>`) and start at Task 5.
