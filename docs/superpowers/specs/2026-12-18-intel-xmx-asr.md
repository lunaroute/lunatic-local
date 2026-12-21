# Intel Xe Vulkan ASR

Use the existing CLI, HTTP, quantization and ASR caches unchanged on Arc B390. Share the Qwen4 XMX projection backend across Whisper Large v3 Turbo and Large v3, Cohere Transcribe 2.0 Nano and Full, and Nemotron 3.5 ASR Streaming. Add SIMD16 XMX bidirectional encoder attention for Whisper/Cohere while retaining SIMD32 elementwise and Nemotron relative attention. Keep AMD Wave32, CUDA and Metal paths intact and reject unsupported devices consistently in probe and runtime. No CPU model fallback or new dependencies.

Verify GPU results against CPU references before timing the official checkpoints on reference speech. Run sequentially, record cold and warm costs and real-time factors separately. No checkpoints, audio or generated caches in git.