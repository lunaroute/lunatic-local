# Recipe: Meta Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2`) on `1× NVIDIA RTX 5090` (`32 GB`)

Run Meta Muse Glimmer 1.5 30B (`muse-glimmer`, 52 layers: 39 SWA-2048 + 13 Global NoPE + Gated 16:1 GQA) with its non-causal block-16 `DFlash-2` drafter in native Blackwell `NVFP4` on a single **NVIDIA RTX 5090 (`sm_120a`, 32 GB GDDR7, 170 SMs)** — **`13.2k tok/s`** prefill (`2K`), **`10.6k tok/s`** `32K` prefill, **`6.7k tok/s`** `128K` prefill, **`522 tok/s`** DFlash-2 **tree-verified** code decode (`n=512`, `7.41 tok/rnd`), **`499 / 260 / 727 tok/s`** end-to-end HTTP (`code`/`prose`/`copy`), **`41 ms`** warm `32K` multi-turn TTFT, and full **`1,048,576` (`1M`)** context allocation (`27.94 GiB` VRAM with automatic `Q8_0` Global KV).

Verified on `600 W` and `550 W` Vast.ai RTX 5090s against `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`). Temperature zero uses DFlash-2 **tree verification** when FP16 KV is active and `n-draft = 15` (`LUNATIC_GLIMMER_TREE=0` falls back to linear; `LUNATIC_GLIMMER_TREE_TEMP` defaults to `0.5`). Full tables, A/Bs and artifacts: [`../../docs/superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md`](../../docs/superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md).

## 1. Build (CUDA 13.1, portable Linux)

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  -p lunatic-local --bin lunatic-local --bin perf_glimmer
```

## 2. Download Checkpoints (~18.2 GB)

```bash
mkdir -p models/glimmer-nvfp4/dflash
curl -sSL -o models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-NVFP4.gguf
curl -sSL -o models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf
```

The first run builds sibling `.qsc` caches (`~40 s` each; subsequent startups ~20 s).

## 3. Serve (`128K` or full `1M` Context)

`lunatic-local` auto-selects `chunk = 4096`, `4` SWA `PrefixSlot`s and **uncompressed FP16 Global KV** on 32 GB cards up to ~512K context (`23.25 GiB` VRAM @ `128K`), falling back to `Q8_0` Global KV only when FP16 does not fit (`27.94 GiB` VRAM @ full `1M` context):

```bash
# 128K context (auto FP16 SWA+Global KV, auto-discovered DFlash-2)
./target/release/lunatic-local serve models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072

# Full 1M (1,048,576) context (auto Q8_0 Global KV -> 27.94 GiB VRAM)
./target/release/lunatic-local serve models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 --port 8080 --ctx 1048576
```

- Direct answers (`reasoning_effort: "none"`), recipient reasoning (`low`/`medium`/`high`) and `"prediction"` `BurstEdit` work as on RTX PRO 6000. Force `Q8_0` with `--kv-q8` / `LUNATIC_GLIMMER_KV_Q8=1`.

## 4. Direct Benchmarks & Verification (`perf_glimmer`)

Run on an idle card with the normal build from step 1. The **521.7 tok/s** result is the median of three `Gen` rates on the default LRU code task (68 prompt tokens, 512 output tokens). Each process does its own 18-token warmup. The context sweep repeats its input and can trigger suffix lookup; use it for prefill, not representative decode.

```bash
perf=./target/release/perf_glimmer
model=models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf
draft=models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf
"$perf" --model "$model" --dflash "$draft" --ctx 8192 --n-gen 0 --gpu-parity
for i in 1 2 3; do
  "$perf" --model "$model" --dflash "$draft" --n-draft 15 --ctx 8192 --n-gen 512
done
"$perf" --model "$model" --dflash "$draft" --n-draft 15 --ctx 135168 --n-gen 128 \
  --context-sweep 128,512,2048,8192,32768,131072
```

Verified on the rented RTX 5090: `--gpu-parity` `max_abs = 0.00000` prefill vs decode and `16/16` verify argmax matches; `glimmer_cuda_parity` `5/5`; `scripts/glimmer_quality.py` `24/24` identical short replies vs `--no-draft`. Longer replies can differ.

## 5. 32-node experiment

**Not in the normal build.** On the 600 W card, the [research patch](rtx5090-tree32/experiment.patch) reached **713.43 tok/s** on the default LRU task with 512 output tokens. That configuration was tuned on this prompt and did **not** reproduce plain greedy output. Ordered attention reached **582.64 tok/s** and matched the tested plain outputs. See the [measurements and limitations](../../docs/superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md#7-32-node-experiment) and [trial data](rtx5090-tree32/results.json).

Use a separate build: the patch also changes shared GEMMs when the tree switches are unset. From the repository root after step 2, run this in Bash on an idle card with CUDA 13.1 and no other tuning overrides. The pinned revision has the same CUDA and benchmark sources as the experiment base.

```bash
set -euo pipefail
artifacts="$PWD/recipes/muse-glimmer-1.5/rtx5090-tree32"
model="$PWD/models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf"
work=$(mktemp -d)
git archive e14d936c6e49cd0be4775e76dd49c4f65415d6d8 | tar -x -C "$work"
(
  cd "$work"
  git apply --whitespace=error "$artifacts/experiment.patch"
  CUDA_ARCHS=sm_120a,sm_86 CARGO_TARGET_DIR="$work/target" cargo build --release --locked \
    --no-default-features --features cuda -p lunatic-local --bin perf_glimmer --bin lunatic-local
)
perf="$work/target/release/perf_glimmer"
# Same 16-node algorithm, patched kernels. This is not the stock baseline from step 4.
"$perf" --model "$model" --n-draft 15 --ctx 8192 --n-gen 512 >"$work/tree16.txt"
run_tree() {
  local mode=$1 scale=$2
  shift 2
  LUNATIC_GLIMMER_TREE_TEMP=0.75 LUNATIC_GLIMMER_TREE_32="$mode" \
    LUNATIC_GLIMMER_TREE_PRED_SCALE="$scale" "$perf" --model "$model" --n-draft 15 "$@"
}
for i in 1 2 3; do
  run_tree fast 1.00 --ctx 8192 --n-gen 512 >"$work/control$i.txt"
  run_tree fast 1.02 --ctx 8192 --n-gen 512 >"$work/fast$i.txt"
  run_tree fast 1.02 --ctx 8192 --n-gen 1024 >"$work/long$i.txt"
done
for i in 1 2 3; do
  run_tree ordered 1.00 --ctx 8192 --n-gen 512 >"$work/ordered$i.txt"
done
LUNATIC_SUFFIX=0 "$perf" --model "$model" --ctx 8192 --no-draft --n-gen 512 >"$work/plain.txt"
run_tree fast 1.02 --ctx 135168 --n-gen 16 --context-sweep 512,2048,8192,32768,131072
sha256sum "$work"/{control,fast,long,ordered}*.txt "$work"/{tree16,plain}.txt
```

Check that the load log reports `dflash2(w=16)+burst` and FP16 KV for the draft runs. Each invocation starts a fresh process: resetting the engine alone preserves the dynamic shortlist. Take the median of the three `Gen` rates for each mode and length separately. The stdout hashes include the trailing newline printed by `perf_glimmer`.

For the HTTP comparison, start one server at a time using the 128K configuration in step 3. Use the stock binary for the default tree. For the experimental runs use `"$work/target/release/lunatic-local"` with the three environment variables from `run_tree` set **on the server**. For the plain reference use that same binary with `LUNATIC_SUFFIX=0`, no tree variables and `--no-draft`. Run the quality suite before recording each set of five trials, as in the benchmark:

```bash
# Change the label after each restart: plain, stock, control, fast, ordered.
label=plain
python3 scripts/glimmer_quality.py "$work/quality-$label.json" --port 8080
python3 scripts/compare_glimmer.py record "$work/http-$label.json" --port 8080 --tokens 512 --trials 5
```

After recording plain and ordered, check whether the answers, counts and finish reasons match before interpreting the paired speedups:

```bash
python3 scripts/compare_glimmer.py compare "$work/http-plain.json" "$work/http-ordered.json"
```

Optional [kernel comparison](rtx5090-tree32/cross.cpp) on `sm_120a`, using the same shell and the just-built cubins (no checkpoint needed):

```bash
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$artifacts/cross.cpp" -lcuda -o "$work/cross"
for dir in "$work"/target/release/build/cuda-*/out/cubins-sm_120a; do
  (cd "$dir" && "$work/cross")
done
```
