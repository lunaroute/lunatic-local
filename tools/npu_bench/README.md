# NPU benchmarks (Panther Lake Series 3 NPU, X7 358H)

No root needed:
1. python3 -m venv /tmp/ovenv && /tmp/ovenv/bin/pip install openvino
2. Download intel/linux-npu-driver v1.39.1 (ubuntu2604 tarball), extract
   the .debs, copy libopenvino_intel_npu_compiler{,_loader}.so and
   libze_intel_npu.so* into the venv's openvino/libs/, plus libze_loader.so*
   from oneapi-src/level-zero releases.
3. export LD_LIBRARY_PATH=<venv>/lib/python3.14/site-packages/openvino/libs
4. Run the scripts in this dir.

## Measured 2026-11-25 (f16, NPU at 2050 MHz)
- batch-1 GEMV [1,K]x[K,M] (the decode shape):
  8192^2: 48.4 GB/s weight stream; 16384^2: 43.2 GB/s
  -> our iGPU engine streams the same shape at 102 GB/s (2.2x the NPU)
- GEMM ceiling (N=1024): ~6.8 TOPS f16
  -> ALU cannot be fed: weights arrive at <50 GB/s from the shared
     LPDDR5X bus; the iGPU already saturates that bus
- CPU reference: GEMV ~30-37 GB/s, GEMM 0.23 TOPS

Verdict for the 27B decode engine: no win available. Decode is
bandwidth-bound and the NPU shares the bus at half the iGPU's effective
rate; prefill is expressible only as OpenVINO graphs (GDN delta-rule
ops do not exist there), and its TOPS are bandwidth-starved anyway.
The NPU's real role on this box: small resident models (embeddings,
rerankers) at low power, off the GPU.

Note: the v1.39.1 in-plugin compiler's platform AUTO_DETECT is flaky on
Panther Lake — a compile can fail with "Unsupported platform
'AUTO_DETECT'" while the same graph compiles seconds later.

## Concurrency matrix (2026-11-25, AC power, PL1=35W Framework)
perf_graph plain decode (GPU streams ~102 GB/s) with a concurrent
second load (run cpustream/cpudot standalone first for reference):
- alone A1/A2: 6.83 / 6.93 tok/s
- + NPU gemv loop (~45 GB/s): 6.91 tok/s  -> NPU bandwidth is FREE
- + cpudot 16t int8-dot (~47 GB/s): 6.63 tok/s (about -4%)
- + cpustream 16t pure read (~77 GB/s): 6.69 tok/s (within noise)
Aggregate ~150 GB/s while the iGPU alone harvests 102: the bus is NOT
the wall, the iGPU's request path is. ~45-50 GB/s sit idle every token.

CAUTION: sustained heavy CPU+GPU eras pushed the package into a
throttled state (4.3-4.9 tok/s alone afterwards, recovering after
idle minutes) — the 35 W sustained cap bites. Any GPU+CPU split needs
a long-run soak test, and the win will be smaller under sustained load.
