# Intel Nemotron-3-Diarization

Match the existing Mac whole-recording feature on Intel Arc B390: standalone segments, Cohere/Nemotron word labels and HTTP, discovery and perf_diar. Keep Whisper unsupported. No new API or live streaming.

## Approaches

Reuse the Mac Rust graph, cache and formats with Vulkan shader equivalents and existing Intel matrix kernels. This avoids duplicating model logic or introducing a separate Python runtime. Check shader results against CPU oracles and run checkpoint parity where available.
