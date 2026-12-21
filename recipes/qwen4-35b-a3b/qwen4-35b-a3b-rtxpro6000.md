# Qwen4-35B-A3B on `1× NVIDIA RTX PRO 6000` (`96 GB`, `sm_120a`)

Verified on `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB`,
`188` SMs, `600 W`, driver `595.112.13`, CUDA `13.2`) with `lunatic-local`
0.5.11 CUDA-only binaries. Full all-model sweep:
[`docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md`](../../docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md).

## Build

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_qwen4 --bin perf_qwen4_cuda
```

## Option A — Native HF `NVFP4` + `DFlash2` (recommended)

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/Qwen4-35B-A3B-Dflash2

./target/release/perf_qwen4_cuda \
  --model ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --verify-parity

./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 --ctx 32768 --port 8080
```

Measured (`22.73 GiB` VRAM @32K, greedy parity `3/3 exact`):

| Metric | Result |
|---|---:|
| Decode (`perf_qwen4_cuda`, 128 tok) | **469.8** code · **738.6** JSON · **248.9** prose tok/s |
| Prefill (`perf_qwen4_cuda`) | `pp512` 8,301.9 · `pp4096` 13,584.6 · `pp32768` 11,626.2 · `pp131072` 9,325.5 tok/s |
| NIAH | 64K **PASS** (10,315 tok/s) · 128K **PASS** (9,138 tok/s) |
| HTTP SSE (`--ctx 32768`, 512 tok, 3 trials) | **433–505** code · **521–583** JSON · **248–259** prose E2E tok/s |
| Surfaces | `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone` verified |

## Option B — GGUF `UD-IQ4_XS` + `DFlash-2`

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./models/Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" --local-dir ./models/Qwen4-35B-A3B-GGUF

./target/release/perf_qwen4 \
  --model ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash ./models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tp 1 --ctx 32768 --gen 128

./target/release/lunatic-local serve \
  ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft ./models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --ctx 32768 --port 8080
```

Measured (`32.17 GiB` @32K with `kv=f16`; `32.23 GiB` default `kv=q8_0`):
plain `M=1` **260.4 tok/s**; `DFlash-2` **510.0** math · **651.3** Python ·
**742.2** JSON tok/s (`pp4096` 14,492.6, `pp16384` 14,680.5 tok/s);
125K NIAH **PASS** (`13,180.9 tok/s` prefill, Turn-2 prefix 100.0% hit,
`20.7 ms` cached TTFT); HTTP E2E **435–443 / 518–581 / 195–197 tok/s**
(code/JSON/prose), `BurstEdit` **569.3 tok/s**.

Note: default `Q8_0` KV (`ctx > 8192`) on GGUF differs slightly from F16 on the
hardcoded 24-token llama.cpp greedy fixture (`6/24` vs `24/24`), while README
PPL matches (`3.0530` vs `3.0622`) and chat/NIAH pass. Set `QWEN4_KV_Q8=0` to
force F16 KV when bit-matching the llama.cpp greedy fixture.
