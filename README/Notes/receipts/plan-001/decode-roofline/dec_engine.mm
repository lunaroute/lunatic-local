// Drives the decision model's attention shader (nemotron_decision_attn.metal, main0) on synthetic
// packed rows: Q = half rows [pos][n_head * HD], K and V = half rows [pos][n_kv * HD] (as uint),
// one segment covering [0, n) as queries and both key spans, so every query attends n keys.
// Usage: dec_engine nemotron_decision_attn.metal [n=8192] [n_head=32] [reps=3] [check=0]
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

struct Pc { uint32_t n_head, n_kv, n_segs, pad; float scale; };
static uint16_t f2h(float x) { _Float16 h = (_Float16)x; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

int main(int argc, char** argv) {
  @autoreleasepool {
    uint32_t n = argc > 2 ? atoi(argv[2]) : 8192;
    uint32_t n_head = argc > 3 ? atoi(argv[3]) : 32;
    int reps = argc > 4 ? atoi(argv[4]) : 3;
    int check = argc > 5 ? atoi(argv[5]) : 0;
    int longctx = argc > 6 ? atoi(argv[6]) : 0;
    int variant = argc > 7 ? atoi(argv[7]) : 0;
    const uint32_t n_kv = n_head / 8, HD = 128;
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithFormat:@"%s", argv[1]] encoding:NSUTF8StringEncoding error:&err];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    NSMutableDictionary* macros = [NSMutableDictionary dictionary];
    macros[@"LUNATIC_HAS_NAX"] = @1; macros[@"SPEC_0"] = @128; macros[@"SPEC_1"] = @32;
    if (longctx) macros[@"SPEC_2"] = @1;
    if (variant) macros[@"SPEC_3"] = @(variant);
    opts.preprocessorMacros = macros;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.description.UTF8String); return 1; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main0"] error:&err];
    if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }

    std::vector<float> q((size_t)n * n_head * HD), k((size_t)n * n_kv * HD), v((size_t)n * n_kv * HD);
    srand(7);
    auto frand = []() { return (rand() / (float)RAND_MAX - 0.5f); };
    for (auto& x : q) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    float scale = 1.0f / sqrtf((float)HD);
    auto pack = [&](const std::vector<float>& f) {
      id<MTLBuffer> b = [dev newBufferWithLength:f.size() * 2 + 16 options:MTLResourceStorageModeShared];
      uint16_t* h = (uint16_t*)b.contents; for (size_t i = 0; i < f.size(); ++i) h[i] = f2h(f[i]); return b;
    };
    id<MTLBuffer> bq = pack(q), bk = pack(k), bv = pack(v);
    id<MTLBuffer> bo = [dev newBufferWithLength:(q.size() + (size_t)128 * n_head * HD) * 2 + 16 options:MTLResourceStorageModeShared]; memset(bo.contents, 0, (q.size() + (size_t)128 * n_head * HD) * 2 + 16);
    uint32_t seg[8] = {0u, n, 0u, n * 7 / 10, n * 4 / 5, n, 0u, 0u};   // two key spans with a gap
    id<MTLBuffer> bs = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared]; memcpy(bs.contents, seg, sizeof(seg));
    Pc pc = {n_head, n_kv, 1u, n, scale};
    id<MTLBuffer> bp = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared]; memcpy(bp.contents, &pc, sizeof(pc));
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    auto run = [&](id<MTLCommandBuffer> cmd) {
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:p];
      [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bk offset:0 atIndex:1]; [enc setBuffer:bv offset:0 atIndex:2]; [enc setBuffer:bo offset:0 atIndex:3]; [enc setBuffer:bs offset:0 atIndex:4];
      [enc setBuffer:bp offset:0 atIndex:30];
      [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, n_head, 1) threadsPerThreadgroup:MTLSizeMake(longctx ? 128 : 256, 1, 1)];
      [enc endEncoding];
    };
    id<MTLCommandBuffer> c0 = [cq commandBuffer]; run(c0); [c0 commit]; [c0 waitUntilCompleted];
    if (c0.error) { fprintf(stderr, "run: %s\n", c0.error.description.UTF8String); return 1; }
    if (check) {
      const uint16_t* ho = (const uint16_t*)bo.contents, *hk = (const uint16_t*)bk.contents, *hv = (const uint16_t*)bv.contents;
      const uint16_t* hq = (const uint16_t*)bq.contents;
      double max_err = 0; int bad = 0;
      for (uint32_t tq = 0; tq < n; ++tq) for (uint32_t h = 0; h < n_head; h += 7) {
        uint32_t kvh = h / (n_head / n_kv);
        std::vector<double> s(n);
        for (uint32_t kp = 0; kp < n; ++kp) {
          if (kp >= n * 7 / 10 && kp < n * 4 / 5) { s[kp] = -1e30; continue; }
          double acc = 0;
          for (uint32_t d = 0; d < HD; ++d) acc += (double)h2f(hq[((size_t)tq * n_head + h) * HD + d]) * h2f(hk[((size_t)kp * n_kv + kvh) * HD + d]);
          s[kp] = acc * scale;
        }
        double mx = -1e30; for (uint32_t kp = 0; kp < n; ++kp) if (!(kp >= n * 7 / 10 && kp < n * 4 / 5)) mx = std::max(mx, s[kp]);
        double l = 0; std::vector<double> pw(n);
        for (uint32_t kp = 0; kp < n; ++kp) { pw[kp] = (kp >= n * 7 / 10 && kp < n * 4 / 5) ? 0.0 : exp(s[kp] - mx); l += pw[kp]; }
        for (uint32_t d = 0; d < HD; ++d) {
          double o = 0;
          for (uint32_t kp = 0; kp < n; ++kp) o += pw[kp] * h2f(hv[((size_t)kp * n_kv + kvh) * HD + d]);
          o /= l;
          double e = fabs(h2f(ho[((size_t)tq * n_head + h) * HD + d]) - o);
          if (h == 0 && d == 0 && (tq == 0 || tq == 32 || tq == 63)) printf("  row %u: got %g want %g\n", tq, h2f(ho[((size_t)tq * n_head + h) * HD + d]), o); if (e > 1e-2 && h == 0 && d == 0) printf("  badrow %u\n", tq);
          if (e > max_err) max_err = e;
        }
      }
      { const uint16_t* sd = (const uint16_t*)bo.contents + (size_t)n * n_head * HD;   // head 0 rows at pad..: l at col 0, m at col 1
      for (uint32_t row = 0; row < 40; ++row) printf("  rl[%u]=%.5f rm=%.4f", row, h2f(sd[row * n_head * HD]), h2f(sd[row * n_head * HD + 1]));
      printf("\n"); }
    printf("check n %u: max abs error %.3e\n", n, max_err);
    }
    double best = 1e9;
    for (int r = 0; r < reps; ++r) { id<MTLCommandBuffer> cmd = [cq commandBuffer]; run(cmd); [cmd commit]; [cmd waitUntilCompleted]; best = std::min(best, (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3); }
    double flops = 4.0 * HD * n_head * (double)n * (double)n;
    printf("n %u heads %u: best %.3f ms = %.1f TFLOPS (one layer's worth of attention)\n", n, n_head, best, flops / (best * 1e-3) / 1e12);
  }
  return 0;
}
