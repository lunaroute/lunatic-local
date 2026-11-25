import numpy as np, time
import openvino as ov
core = ov.Core()

def bench(dev, K, M, iters=200):
    W = (np.random.randn(K, M) * 0.1).astype(np.float16)
    p = ov.opset13.parameter(ov.PartialShape([1, K]), ov.Type.f32)
    w = ov.opset13.constant(W)
    x = ov.opset13.convert(p, ov.Type.f16)
    mm = ov.opset13.matmul(x, w, transpose_a=False, transpose_b=True)
    model = ov.Model([mm], [p], "gemv")
    t0 = time.perf_counter()
    compiled = core.compile_model(model, dev)
    ct = time.perf_counter() - t0
    inp = (np.random.randn(1, K) * 0.1).astype(np.float32)
    req = compiled.create_infer_request()
    for _ in range(20): req.infer({0: inp})
    t0 = time.perf_counter()
    for _ in range(iters): req.infer({0: inp})
    dt = (time.perf_counter() - t0) / iters
    gbps = K * M * 2 / dt / 1e9
    print(f"{dev:4} K={K:6} M={M:6}: {dt*1e6:9.1f} us/call  ~{gbps:7.1f} GB/s weight stream  (compile {ct:.2f}s)")
    return gbps

for (K, M) in [(2048, 2048), (8192, 8192), (16384, 16384), (32768, 16384)]:
    try:
        bench("NPU", K, M)
    except Exception as e:
        print(f"NPU K={K} M={M} FAILED: {str(e)[:200]}")
        break
for (K, M) in [(8192, 8192)]:
    bench("CPU", K, M)
