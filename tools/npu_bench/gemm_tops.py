import numpy as np, time
import openvino as ov
core = ov.Core()

def bench(dev, N, K, M, iters=50):
    W = (np.random.randn(K, M) * 0.1).astype(np.float16)
    p = ov.opset13.parameter(ov.PartialShape([N, K]), ov.Type.f32)
    w = ov.opset13.constant(W)
    x = ov.opset13.convert(p, ov.Type.f16)
    mm = ov.opset13.matmul(x, w, transpose_a=False, transpose_b=True)
    model = ov.Model([mm], [p], "gemm")
    compiled = core.compile_model(model, dev)
    inp = (np.random.randn(N, K) * 0.1).astype(np.float32)
    req = compiled.create_infer_request()
    for _ in range(5): req.infer({0: inp})
    t0 = time.perf_counter()
    for _ in range(iters): req.infer({0: inp})
    dt = (time.perf_counter() - t0) / iters
    tops = 2 * N * K * M / dt / 1e12
    print(f"{dev:4} N={N:4} K={K:6} M={M:6}: {dt*1e3:8.2f} ms  ~{tops:6.2f} TOPS (f16)")

for dev in ["NPU", "CPU"]:
    for (N, K, M) in [(64, 8192, 8192), (256, 8192, 8192), (1024, 8192, 8192)]:
        try: bench(dev, N, K, M)
        except Exception as e: print(dev, "FAILED:", str(e)[:120]); break
