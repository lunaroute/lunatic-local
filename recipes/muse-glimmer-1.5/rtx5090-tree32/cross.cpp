// Compare the patched sm_120a cubins on the GPU without loading a GGUF.
// Build and run as in section 5 of the RTX 5090 recipe, with assertions enabled.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace std;
#define CK(op) do {                                      \
    auto err = op;                                       \
    if (err != CUDA_SUCCESS) {                           \
        const char* s;                                   \
        cuGetErrorString(err, &s);                       \
        cerr << #op << ": " << s << "\n";               \
        exit(1);                                         \
    }                                                    \
} while (0)

// Match QscLinearArgs and GlimmerDf2Args passed by value to the CUDA kernels.
using P = CUdeviceptr;
struct Linear {
    P codes, sc, x, xs, ts, out;
    int m, n, k, fmt, mode;
    float cap;
    int v, pad;
};
struct Draft { P p[10]; int i[6]; float f[2]; };
static_assert(sizeof(Draft) == 112 && sizeof(Linear) == 80);
mt19937 rng(901);

P alloc(size_t n) {
    P p;
    CK(cuMemAlloc(&p, n));
    return p;
}

template<class T> P upload(const vector<T>& x) {
    P p = alloc(x.size() * sizeof(T));
    CK(cuMemcpyHtoD(p, x.data(), x.size() * sizeof(T)));
    return p;
}

vector<unsigned char> bytes(P ptr, size_t count) {
    vector<unsigned char> out(count);
    CK(cuMemcpyDtoH(out.data(), ptr, count));
    return out;
}

void call(CUmodule mod, const char* name, void* a, int threads, int x, int y = 1, int z = 1) {
    CUfunction f;
    CK(cuModuleGetFunction(&f, mod, name));
    void* args[] = {a};
    CK(cuLaunchKernel(f, x, y, z, threads, 1, 1, 0, nullptr, args, nullptr));
}

P bf(int count) {
    normal_distribution<float> dist(0, .25);
    vector<uint16_t> v(count);
    for (auto& w : v) {
        float f = dist(rng);
        uint32_t u;
        memcpy(&u, &f, 4);
        w = u >> 16;
    }
    return upload(v);
}

int main() {
    CK(cuInit(0));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, 0));
    CK(cuCtxSetCurrent(ctx));
    CUmodule mm, df;
    CK(cuModuleLoad(&mm, "qsc_gemm_imma.cubin"));
    CK(cuModuleLoad(&df, "glimmer_ops.cubin"));

    // Compare all partial sums before reduction. Fill with different sentinels to catch missed stores.
    P x = bf(32 * 6656);
    P codes, sc;
    for (auto shape : vector<array<int, 4>>{
        {16, 6144, 6656, 8}, {16, 6656, 4096, 7}, {16, 2048, 6656, 8}, {16, 272, 2048, 4},
        {32, 6656, 4096, 7}, {32, 8704, 6656, 5}, {32, 336, 2048, 2}}) {
        auto [m, n, k, sk] = shape;
        vector<unsigned char> ww(n * k / 2), ss(n * k / 16);
        for (auto& b : ww) b = rng();
        for (auto& b : ss) b = 40 + (rng() % 32);
        codes = upload(ww);
        sc = upload(ss);
        int size = sk * m * n * 4;
        P out = alloc(size);
        Linear a{codes, sc, x, 0, 0, out, m, n, k, 0, 1 | (sk << 8), 0, n, 0};
        CK(cuMemsetD8(out, 0xaa, size));
        call(mm, "qsc_gemm_nvfp4_w4a16_rep_smallm_sm120", &a, 256, (n + 127) / 128, 1, sk);
        auto gold = bytes(out, size);
        CK(cuMemsetD8(out, 0x55, size));
        bool wide = m == 32 && sk == 7;
        int cols = wide ? 144 : 128;
        auto kernel = wide ? "qsc_gemm_nvfp4_w4a16_rep_m32_o_sm120" :
            (m == 32 ? "qsc_gemm_nvfp4_w4a16_rep_m32_sm120" : "qsc_gemm_nvfp4_w4a16_rep_m16_sm120");
        call(mm, kernel, &a, cols * 2, (n + cols - 1) / cols, 1, sk);
        assert(gold == bytes(out, size));
        cout << "All planes identical M" << m << " N" << n << " K" << k << " sk" << sk << endl;
        CK(cuMemFree(out));
        CK(cuMemFree(codes));
        CK(cuMemFree(sc));
    }

    // Include ties, remapped IDs, softcapping, and a shortlist with a partial last chunk.
    int n = 81920;
    vector<int> map(n);
    iota(map.begin(), map.end(), 0);
    shuffle(map.begin(), map.end(), rng);
    P ids = upload(map), raw = alloc(15 * n * 4);
    P v1 = alloc(15 * 32 * 16 * 4), i1 = alloc(15 * 32 * 16 * 4);
    P v2 = alloc(15 * 16 * 4), i2 = alloc(15 * 16 * 4);
    P frame = alloc(16), h = alloc(15 * 256 * 4), pred = bf(n * 256), succ = bf(n * 256);
    P toks = alloc(32 * 4), parents = alloc(31 * 4), tmp = alloc(16 * 1024);
    normal_distribution<float> randn(0, 1);
    for (int test = 0; test < 12; test++) {
        int cols = test < 8 ? n : (test % 2 == 0 ? 4096 : 17313);
        vector<float> logits(cols * 15), proj(15 * 256);
        for (auto& p : proj) p = randn(rng);
        for (auto& v : logits) v = test % 3 == 0 ? float(int(rng() % 7) - 3) : randn(rng) * 5;
        CK(cuMemcpyHtoD(raw, logits.data(), logits.size() * 4));
        CK(cuMemcpyHtoD(h, proj.data(), proj.size() * 4));
        Draft one{{raw, test % 2 ? ids : 0, v1, i1}, {15, cols, 32, 16}, {1.f, test % 4 == 0 ? 20.f : 0.f}};
        Draft two{{v1, i1, v2, i2}, {15, 0, 32, 16}, {}};
        call(df, "gl_df2_topk16_stage1", &one, 256, 32, 15);
        call(df, "gl_df2_topk16_stage2", &two, 256, 15);
        auto goldid = bytes(i2, 15 * 16 * 4), goldval = bytes(v2, 15 * 16 * 4);
        CK(cuMemsetD8(i2, 0x6a, 15 * 16 * 4));
        CK(cuMemsetD8(v2, 0x6a, 15 * 16 * 4));
        call(df, "gl_df2_top16", &one, 256, 32, 15);
        call(df, "gl_df2_merge16", &two, 32, 15);
        assert(goldid == bytes(i2, 15 * 16 * 4));
        assert(goldval == bytes(v2, 15 * 16 * 4));
        for (int width : {16, 32}) {
            int f[4] = {100, int(rng() % cols), width, 0};
            CK(cuMemcpyHtoD(frame, f, sizeof(f)));
            Draft pick{{frame, h, pred, succ, v2, i2, toks, parents, tmp},
                       {15, 256, 16}, {width == 16 ? .5f : .75f, test % 2 ? 1.02f : 1.f}};
            call(df, "gl_df2_selector_tree", &pick, 256, 1);
            auto goldpath = bytes(toks, width * 4), goldparents = bytes(parents, (width - 1) * 4);
            CK(cuMemsetD8(toks, 0xff, width * 4));
            CK(cuMemsetD8(parents, 0xff, (width - 1) * 4));
            call(df, "gl_df2_transitions", &pick, 256, 16, 15);
            call(df, "gl_df2_tree_walk", &pick, 256, 1);
            assert(goldpath == bytes(toks, width * 4));
            assert(goldparents == bytes(parents, (width - 1) * 4));
        }
        cout << "Selector " << test << " K=16 cols=" << cols << " values/IDs and 16/32-node trees identical" << endl;
    }
}
