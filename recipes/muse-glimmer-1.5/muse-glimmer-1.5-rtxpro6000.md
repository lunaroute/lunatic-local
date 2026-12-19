# Recipe: Meta Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2`) on `1× NVIDIA RTX PRO 6000` (`96 GB`)

Run **Meta Muse Glimmer 1.5 30B (`muse-glimmer`, `52` layers: `39` SWA-2048 + `13` Global NoPE + Gated `16:1` GQA)** with its non-causal block-16 **`DFlash-2`** speculative drafter in native Blackwell **`NVFP4`** on a single **NVIDIA RTX PRO 6000 (`sm_120a`, 96 GB GDDR7)** at **`453.8 tok/s`** end-to-end HTTP code (**`771.9 tok/s`** structured copy, **`184.0 tok/s`** prose, **`1,595–1,624 tok/s`** `BurstEdit` `"prediction"`, **`9,976–11,964 tok/s`** prefill, **`37.0 ms`** warm `32K` multi-turn TTFT + **`524.2 tok/s`** warm decode) and up to the full **`1,048,576` (`1M`)** context window (`29.54–35.63 GiB` VRAM).

---

## 1. Build `lunatic-local` for Blackwell `sm_120a`

Requires CUDA `12.8+` / `13.x` `nvcc` at build time; the compiled binary links **zero** `cuBLAS`/`NCCL`/`libcudart` libraries and `dlopen`s `libcuda.so.1` at runtime:

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  -p lunatic-local --bin lunatic-local --bin perf_glimmer
```

---

## 2. Download `NVFP4` Target & `DFlash-2` Checkpoints (`~18.2 GB`)

Download the `NVFP4` target GGUF and place the `NVFP4` `DFlash-2` drafter in `./` or `./dflash/` so `lunatic-local` auto-discovers it:

```bash
mkdir -p models/glimmer-nvfp4/dflash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-NVFP4.gguf \
  dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --local-dir models/glimmer-nvfp4
```

> **Universal `.qsc` Quantization Coverage:** In addition to `NVFP4`, `GlimmerCuda` and `GlimmerDFlash2Cuda` load any of the 23 canonical GGUF quantizations (such as Meta's official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `IQ4_XS`, `Q8_0`, or `BF16`). On first run, `lunatic-local` writes a lossless `.qsc` sibling cache for instant subsequent startups.

Inspect exact VRAM budgets at `128K` (`131,072`) or `1M` (`1,048,576`) context before serving:

```bash
./target/release/lunatic-local info models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf --ctx 131072
./target/release/lunatic-local info models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf --ctx 1048576
```

---

## 3. Start the HTTP Server (`128K` or `1M` Context)

```bash
# 128K context (auto-discovers dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf, ~26.8 GiB VRAM)
./target/release/lunatic-local serve models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 131072

# Full 1M (1,048,576) context (35.63 GiB default FP16 Global KV, or 29.54 GiB with LUNATIC_GLIMMER_KV_Q8=1)
LUNATIC_GLIMMER_KV_Q8=1 ./target/release/lunatic-local serve \
  models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 1048576
```

- **Direct fast replies (`453.8 tok/s` code, `771.9 tok/s` copy, `184.0 tok/s` prose)**: pass `"reasoning_effort": "none"` (or `"low"`).
- **Glimmer 1.5 recipient reasoning (`to=self` / `to=commentary` / `to=user`)**: pass `"reasoning_effort": "low" | "medium" | "high"`; internal `to=self` reasoning streams cleanly into `reasoning_content` while `to=user` / `to=commentary` emit visible `content` without leaking header tokens.
- **Code / file edits (`1,595–1,624 tok/s` HTTP `BurstEdit`)**: pass `"prediction": {"type": "content", "content": "<existing file text>"}`.
- **Calibrated decisions (`/v1/systemone` & `/v1/decisions`)**: supported on the same loaded server instance, sharing the 8-slot GPU prefix cache (`37.0 ms` warm `32K` TTFT).

---

## 4. Direct Silicon Benchmark, Parity & Quality Verification (`perf_glimmer`)

```bash
# 1. Verify 16/16 GPU verify(M=16) == sequential M=1 logit & greedy token parity
./target/release/perf_glimmer \
  --model models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --gpu-parity

# 2. Context sweep (128 .. 131,072 tokens: prefill tok/s, plain M=1 tok/s, DFlash-2 + Burst tok/s)
./target/release/perf_glimmer \
  --model models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --dflash models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --n-draft 15 \
  --ctx 135168 \
  --n-gen 128 \
  --context-sweep 128,512,2048,8192,32768,131072

# 3. 24-prompt lossless plain-vs-DFlash-2 quality check & paired compare_glimmer.py benchmark
python3 scripts/glimmer_quality.py --port 8080 /tmp/glimmer_dflash2_quality.json
python3 scripts/compare_glimmer.py record /tmp/lunatic_glimmer.json --port 8080 --tokens 512 --trials 5
```
