# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on `1× NVIDIA RTX PRO 6000` (`96 GB`)

Run **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total / `6.7B` active)** directly from Mistral's native consolidated checkpoint (`consolidated-00001..00004.safetensors` + `params.json` + `tekken.json`, zero conversion step) on a single **NVIDIA RTX PRO 6000 (`sm_120a`, 96 GB GDDR7)** at **`228.7 tok/s`** speculative MTP decode (**`247.5 tok/s`** reasoning, **`407.5 tok/s`** `BurstEdit` `"prediction"`, **`4,221 tok/s`** `pp4096`) and up to the full **`1,048,576` (`1M`)** context window.

> **Multi-GPU TP=2 / TP=4:** `NemoChonkCuda` also supports tensor parallelism (`--tp 2` or `--tp 4` on CUDA, including Ampere `sm_86`; see the [multi-GPU RTX 3090 recipe](nemochonk-95b-a7b-rtx3090.md)). On 4× RTX 3090 use `--tp 4` (~15–17 GiB/card at 32K); on 2× A6000 or 2× RTX 5090 use `--tp 2`. `--verify-parity` checks greedy depth-3 MTP against plain `M=1` on the same TP group.

---

## 1. Build `lunatic-local` for Blackwell `sm_120a`

Requires CUDA `12.8+` / `13.x` `nvcc` at build time; the resulting binary has **zero** `cuBLAS`/`NCCL`/`libcudart` dependencies and `dlopen`s `libcuda.so.1` at runtime:

```bash
CUDA_ARCHS=sm_120a cargo build --release --locked --no-default-features --features cuda \
  -p lunatic-local --bin lunatic-local --bin perf_nemochonk
```

---

## 2. Download Checkpoint (`~58.9 GiB`)

Ensure the checkpoint directory contains Mistral's 7 consolidated files:

```text
NemoChonk-Nano-95B-A7B-Preview/
├── consolidated-00001-of-00004.safetensors
├── consolidated-00002-of-00004.safetensors
├── consolidated-00003-of-00004.safetensors
├── consolidated-00004-of-00004.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json
```

Inspect VRAM budget at `128K` (`131,072`) or `1M` (`1,048,576`) context before serving:

```bash
./target/release/lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 131072
./target/release/lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 1048576
```

---

## 3. Start the HTTP Server (`128K` or `1M` Context)

```bash
./target/release/lunatic-local serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 131072 \
  --chunk 2048
```

- **Direct non-thinking responses (`218+ tok/s` HTTP)**: pass `"reasoning_effort": "none"`.
- **Mistral v15 `[THINK]...[/THINK]` reasoning (`247+ tok/s` HTTP)**: pass `"reasoning_effort": "low" | "high" | "max"` (recommended sampling when `temperature > 0`: `"temperature": 1.0, "top_p": 1.0, "min_p": 0.005`).
- **Code / file edits (`407+ tok/s` HTTP `BurstEdit`)**: pass `"prediction": {"type": "content", "content": "<existing file text>"}`.
- **Native tool calling**: pass standard OpenAI `"tools": [{"type": "function", "function": {...}}]`.

---

## 4. Direct Silicon Benchmark & `128K` NIAH Verification (`perf_nemochonk`)

```bash
# 4096-token prefill + 256-token MTP decode + 100% SHA-256 parity check vs plain M=1
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 32768 \
  --chunk 2048 \
  --pp 4096 \
  --n-gen 256 \
  --verify-parity

# 128K (131,072-token) Needle-in-a-Haystack retrieval test (3,348 tok/s cold prefill)
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 135168 \
  --chunk 2048 \
  --niah 131072

# Multi-turn Cold vs Warm Append-Hit (47-53 ms TTFT, up to 632x faster!) vs Branch-Hit Agentic Sweep (16K..128K)
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 135168 \
  --chunk 2048 \
  --n-gen 128 \
  --agentic-bench 16384,32768,65536,131072

# Maximum Active Context Sweep up to 1,048,576 (1M) tokens (60.9 GiB VRAM, <50 ms hit TTFT, 167 tok/s @ 1M!)
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --chunk 2048 \
  --n-gen 128 \
  --maxctx-bench 131072,262144,524288,1048576
```
