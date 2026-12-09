# Qwen 3.5 & Qwen 3.6 (Dense + MoE + Vision) on Intel Arc B390 (`Xe3`, 32 GB UMA)

Unified Vulkan + Intel Xe2/Xe3 `8×16×16` XMX Cooperative Matrix support for **Qwen 3.5**
(`0.8B / 2B / 4B / 9B / 27B` dense `qwen35`; `35B-A3B` MoE `qwen35moe`), **Qwen 3.6**
(`27B` dense `qwen35`; `35B-A3B` MoE `qwen35moe`), and **Qwen 3.8-27B** (`qwen35`) — serving
text, `qwen3vl` vision (`mmproj-F16.gguf`), `/v1/decisions`, and `/v1/systemone` (including `box`
bounding-box grounding) from one binary with automatic `.qsc` sidecar relayout and 128K `Q8_0` KV
context on 32 GB laptops.

## Verified Live Intel Arc B390 Benchmarks

Measured on Intel Core Ultra X7 358H / Arc B390 iGPU (35 W PL1 laptop, 30 GiB RAM,
`ttm.pages_limit=5997757` → 23.16 GiB Vulkan heap, Mesa 26.2.5 ANV Vulkan 1.4) using
`llama.cpp/tools/mtmd/test-1.jpeg` (`640×488` JPEG → `300` vision tokens) for multimodal tests:

| Model (`arch`, GGUF) | Context Loaded | `pp512` / `pp2048` | `tg128` e2e | Text `/v1/decisions` (3 Qs, 66% cached) | Vision Chat (`test-1.jpeg`) | Vision `/v1/decisions` (2 Qs) | Vision `/v1/systemone` (`noul`+`choice`+`box`) |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** (`qwen35moe`, `UD-IQ4_XS` + `mmproj`) | `131,072` (128K) | **1,021.3 / 1,206.4 t/s** | **31.6 t/s** *(plain M=1)* | **687 ms** *(229 ms/q)* | **1.18 s** *(exact OCR)* | **1.20 s** (`0.998`, NYT) | **2.61 s** (`noul=0.989`, `moon_landing`, `box=[0.50..0.91]`) |
| **Qwen3.5-35B-A3B-MTP** (`qwen35moe`, `UD-IQ4_XS` + `mmproj`) | `131,072` (128K) | **1,055.6 / 1,186.1 t/s** | **36.9–38.1 t/s** *(MTP M=2, 96/96 exact vs 30.4 plain)* | **697 ms** *(232 ms/q)* | **1.41 s** *(exact OCR)* | **1.17 s** (`0.998`, NYT) | **2.60 s** (`noul=0.996`, `moon_landing`, `box=[0.49..0.88]`) |
| **Qwen3.5-4B** (`qwen35`, `Q4_K_M` + `mmproj`, tied embd, `nextn=0`) | `4,096`–`131,072` | XMX | XMX | **577 ms** *(192 ms/q)* | **1.54 s** *(exact OCR)* | **947 ms** (`0.997`, NYT) | **2.29 s** (`noul=0.974`, `moon_landing`, `box=[0.58..0.75]`) |
| **Qwen3.6-27B** (`qwen35`, `IQ4_XS` + `mmproj`, 64L, `nextn=0`) | `4,096`–`32,768` | XMX *(7.8× vs legacy)* | **5.7 t/s** *(plain M=1)* | **3.52 s** *(1.17 s/q)* | **5.57 s** *(exact OCR)* | **7.95 s** (`0.999`, NYT) | **16.43 s** (`noul=1.000`, `moon_landing`, `box=[0.53..0.96]`) |
| **Qwen3.8-27B** (`qwen35`, `UD-IQ4_XS` + `mmproj`, 64L, 13 UD quants) | `4,096`–`32,768` | XMX *(3.4× vs legacy)* | **6.89 t/s** *(24/24 exact vs `GpuDecode`)* | **8.04 s** *(was 27.55 s)* | exact | **28.13 s** *(was 50.37 s)* | **34.46 s** *(was 62.55 s, `box=[0.465..0.952]`)* |

*Note on `Qwen3.8-Flash-Next` (`qwen4exp`, 512 experts): its non-PLE GPU weights are 64.9 GB in `UD-IQ4_XS` (plus 28.8 GB Engram), which exceeds a 32 GB UMA laptop's 23.16 GiB Vulkan heap.*

## Quick Start

### 1. Build (Vulkan)

```bash
cargo build --release --bin lunatic-local
```

### 2. Serve Dense or MoE with Auto-Detected Vision (`mmproj`)

Place `mmproj-F16.gguf` alongside the model GGUF (or pass `--mmproj <path>`; disable with
`--no-mmproj`). The first launch builds the `.qsc` sidecar once automatically (`mmproj` loads
directly from GGUF with no sidecar).

```bash
# Qwen3.6-35B-A3B or Qwen3.5-35B-A3B-MTP @ 128K context + Vision on 32 GB UMA
./target/release/lunatic-local serve models/Qwen3.5-35B-A3B-MTP/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf \
  --ctx 131072 --port 8080

# Qwen3.6-27B or Qwen3.5-4B dense + Vision
./target/release/lunatic-local serve models/Qwen3.6-27B/Qwen3.6-27B-IQ4_XS.gguf \
  --ctx 8192 --port 8080

# Disable MTP or Vision explicitly if desired
./target/release/lunatic-local serve --no-mmproj --no-draft models/Qwen3.5-35B-A3B-MTP/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf \
  --ctx 32768 --port 8080
```

Verify loaded capabilities (`"vision": true` when `mmproj` is active):

```bash
curl -s http://127.0.0.1:8080/v1/models
```

### 3. Query Regular Chat & Vision Endpoints

```bash
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)

# OpenAI /v1/chat/completions (image + text; works with "stream": true too)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMG_B64\"}},{\"type\":\"text\",\"text\":\"/no_think What newspaper and headline appear in this photo?\"}]}],\"max_tokens\":96,\"temperature\":0.0}"

# Anthropic /v1/messages (base64 image block)
curl -s http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d "{\"max_tokens\":96,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/jpeg\",\"data\":\"$IMG_B64\"}},{\"type\":\"text\",\"text\":\"What is the main headline?\"}]}]}"
```

### 4. Query Decision Endpoints (`/v1/decisions` & `/v1/systemone`) on Text or Images

Both decision endpoints reuse the already-loaded model (0 extra weight GiB, 66% shared-state KV
prefix cache hit across multi-question text requests) and automatically run vision decisions when
`mmproj` is loaded:

```bash
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)

# OpenAI Decisions /v1/decisions on an image
curl -s http://127.0.0.1:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"data:image/jpeg;base64,$IMG_B64\"},{\"type\":\"input_text\",\"text\":\"Inspect this image.\"}]}],\"questions\":[{\"type\":\"predicate\",\"name\":\"mentions_moon\",\"instructions\":\"Does the headline mention the moon?\"},{\"type\":\"choice\",\"name\":\"paper\",\"instructions\":\"Which newspaper?\",\"choices\":[{\"value\":\"The New York Times\"},{\"value\":\"USA Today\"}]}]}"

# TypeSafe Jev / System One /v1/systemone on an image (noul + choice + bounding box)
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -d "{\"state\":\"Inspect photo1.\",\"assets\":{\"photo1\":{\"data_base64\":\"$IMG_B64\"}},\"questions\":{\"is_newspaper\":{\"type\":\"noul\",\"instructions\":\"Is this a newspaper front page?\"},\"topic\":{\"type\":\"choice\",\"instructions\":\"Historic event?\",\"criteria\":{\"moon_landing\":\"Apollo 11 moon landing\",\"world_cup\":\"FIFA World Cup\"}},\"astronaut_box\":{\"type\":\"box\",\"instructions\":\"the photograph of the astronaut on the moon\"}}}"
```

## Architecture Highlights

- **Unified `Qwen35Gpu` (`crates/model/src/{qwen35,qwen35_gpu,qwen35_prefill}.rs`):** Single engine
  covering `qwen35` dense and `qwen35moe` MoE across GQA ratios `4:1 / 6:1 / 8:1 / 16:1`, GDN head
  counts `16/16 .. 16/64`, tied embeddings (`0.8B–4B`), optional MTP (`nextn_layers ∈ {0, 1}`),
  both split (`ffn_gate_exps`/`ffn_up_exps`) and fused (`ffn_gate_up_exps`) MoE layouts, and full
  Unsloth Dynamic quant coverage (`IQ4_XS`, `IQ3_S`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, plus
  zero-VRAM `gemv.comp` fallback for exotic dense UD tensors).
- **XMX Vision (`crates/model/src/vision.rs`, `vit_fa_xmx.comp`, `vit_ops.comp`):** `8×16×16` XMX
  Cooperative Matrix patch conv, projections, and bidirectional FlashAttention-2 (`~180–222 ms` per
  image) with 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`) and offset-adjusted decode.
- **UMA Stability:** Auto-enables `Q8_0` KV cache (`ctx > 8192`, MoE, or `n_embd >= 4096`) and caps
  27B dense prefill chunks to `128` tokens so every Vulkan submit stays safely below Linux `xe` DRM
  job timeouts.
