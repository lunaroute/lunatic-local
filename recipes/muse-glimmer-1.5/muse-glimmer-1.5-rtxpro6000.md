# Recipe: Meta Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2`) on `1× NVIDIA RTX PRO 6000` (`96 GB`)

Run **Meta Muse Glimmer 1.5 30B (`muse-glimmer`, `52` layers: `39` SWA-2048 + `13` Global NoPE + Gated `16:1` GQA)** with its non-causal block-16 **`DFlash-2`** speculative drafter in native Blackwell **`NVFP4`** on a single **NVIDIA RTX PRO 6000 (`sm_120a`, 96 GB GDDR7)** at **`408.4–453.8 tok/s`** end-to-end HTTP code (`+23.5%` over `muse-inference` on `600 W` Server Edition), **`713.5–771.9 tok/s`** structured copy (`+37%..+43%`), **`175.5–184.0 tok/s`** prose (`+6.4%`), **`1,572–1,624 tok/s`** `BurstEdit` `"prediction"`, **`12,258–12,968 tok/s`** prefill (**`2.85 s`** `32K` & **`14.83 s`** `128K` cold HTTP TTFT — `1.50 s` faster than Helion), **`37.0–43.0 ms`** warm `32K` multi-turn TTFT (`4.28×` faster than `muse-inference`) + **`475–524 tok/s`** warm decode, and up to the full **`1,048,576` (`1M`)** context window (`29.54–38.14 GiB` VRAM, `274.1 tok/s` decode).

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

# Full 1M (1,048,576) context (35.6–38.1 GiB default FP16 Global KV, or 29.54 GiB with --kv-q8)
./target/release/lunatic-local serve \
  models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 1048576 \
  --kv-q8
```

- **Direct fast replies (`408.4–453.8 tok/s` code, `713.5–771.9 tok/s` copy, `175.5–184.0 tok/s` prose)**: pass `"reasoning_effort": "none"` (or `"low"`).
- **Glimmer 1.5 recipient reasoning (`to=self` / `to=commentary` / `to=user`)**: pass `"reasoning_effort": "low" | "medium" | "high"`; internal `to=self` reasoning streams cleanly into `reasoning_content` while `to=user` / `to=commentary` emit visible `content` without leaking header tokens.
- **Code / file edits (`1,572–1,624 tok/s` HTTP `BurstEdit`)**: pass `"prediction": {"type": "content", "content": "<existing file text>"}`.
- **Calibrated decisions (`/v1/systemone` & `/v1/decisions`)**: supported on the same loaded server instance, sharing the 8-slot GPU prefix cache (`37.0–43.0 ms` warm `32K` TTFT, `4.28×` faster than `muse-inference`).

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

---

## 5. Verified Reference Throughput vs Meta `muse-inference` (`0.1.0rc7`, Same `RTX PRO 6000`)

5-trial warmed median head-to-head on `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`600 W`, `--ctx 131072`, `temperature = 0`, `concurrency = 1`; full methodology, `450 W` Workstation Edition tables, and saved per-trial JSON in [`../../docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md`](../../docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md) and [`./muse-glimmer-1.5-rtxpro6000-2026-12-19.json`](./muse-glimmer-1.5-rtxpro6000-2026-12-19.json)):

| Workload | **`lunatic-local` CUDA (`NVFP4` + `DFlash-2`)** | Meta `muse-inference` (`cuda-nvfp4-text` + Helion + `DFlash-2`) | Advantage |
|---|---:|---:|---|
| **`compare_glimmer.py` — `code` (`512` tok)** | **`402.3–408.4 tok/s`** *(Workstation: **`453.8`**)* | `327.3–330.6 tok/s` *(Workstation: `439.3–440.0`)* | **`+22.9%..+23.5%` faster** |
| **`compare_glimmer.py` — `prose` (`512` tok)** | **`173.1–175.5 tok/s`** *(Workstation: **`184.0`**)* | `163.4–164.9 tok/s` *(Workstation: `179.3–179.7`)* | **`+5.9%..+6.4%` faster** |
| **`compare_glimmer.py` — `copy` (`512` tok)** | **`707.2–713.5 tok/s`** *(Workstation: **`771.9`**)* | `517.5–520.5 tok/s` *(Workstation: `538.4–538.7`)* | **`+36.7%..+43.4%` faster** |
| **Cold HTTP TTFT (`512` / `2K` / `8K`)** | **`75.9 ms` / `187.7 ms` / `681.2 ms`** *(up to **`12,285 tok/s`**)* | `96.5 ms` / `206.3 ms` / `737.1 ms` | **`+8.2%..+27.1%` faster prefill** |
| **Cold HTTP TTFT (`32K` / `128K`)** | **`2.85 s` (`11,861 tok/s`) / `14.83 s` (`8,566 tok/s`)** | `3.20 s` (`10,570 tok/s`) / `16.33 s` (`7,781 tok/s`) | **`-348 ms` @ `32K` · `-1.50 s` @ `128K`** |
| **Cold `128K` Long-Context Decode** | **`162.9 tok/s`** *(best `194.5`)* | `123.0 tok/s` | **`+32.4%` faster decode** |
| **Warm `32K` Multi-Turn (`33,448` cached)** | **`43.0 ms` TTFT** · **`475.2 tok/s` decode** *(WS: `37.0 ms` / `524.2`)* | `184.1 ms` TTFT · `382.4 tok/s` decode | **`4.28×` lower TTFT · `+24.3%` decode** |
| **`BurstEdit` (`"prediction"`, `1,600` tok)** | **`1,571.8–1,624.3 tok/s`** | *Unsupported* | Dual-view `SuffixDrafter` |
| **`Full 1M` (`1,048,576`) Active Context** | **`29.54 GiB` (`--kv-q8`) / `38.14 GiB` (`FP16`) · `274.1 tok/s`** | Hard-capped at `876,544` | **Full `1M` context on 1 GPU** |

*(With the default 16-node `DFlash-2` tree enabled on a `600 W` `RTX PRO 6000 Workstation Edition`, `compare_glimmer.py` 5-trial median reaches **`506.34 tok/s` `code` [best `529.09`], `255.83 tok/s` `prose` [best `262.27`], and `763.38 tok/s` `copy` [best `900.61`]**, and direct `perf_glimmer --n-gen 512` reaches **`484.90 tok/s`**; set `LUNATIC_GLIMMER_TREE=0` for the linear chain above.)*
