// LMTL_SLOTS: 0, 1, 2
// LMTL_PUSH: 30
// Native Apple Silicon port of `gemm_f32.comp` (lean occupancy-tuned F32 tiled GEMM for Inkling prefill).
// Tile: BN=32 rows x BM=64 tokens, BK=16 (4 vec4s).
// 128 threads (8 x 16): 4 rows x 4 tokens = 16 FMA accumulators/thread, software-pipelined vec4 prefetch,
// bank-conflict-free sh_c[32][33] threadgroup transpose epilogue for 100% coalesced 128B row writes!
// Dispatch: (ceil(n_rows / 32), ceil(n_tok / 64), 1), local_size_x = 128.
#include <metal_stdlib>
using namespace metal;

struct Pc {
    uint n_rows;
    uint k;
    uint x_off;
    uint n_tok;
    uint x_stride;
};

kernel void main0(
    device const float4* wb [[buffer(0)]],
    device const float4* xb [[buffer(1)]],
    device float* outv [[buffer(2)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_w[32][17]; // 2.2 KB
    threadgroup float sh_x[64][17]; // 4.4 KB
    threadgroup float sh_c[32][33]; // 4.2 KB (Total = 10.8 KB)

    uint gx = tg_per_grid.x;
    uint gy = tg_per_grid.y;
    uint lin = wg_id.y * gx + wg_id.x;
    const uint GRP = 4u;
    uint tpg = GRP * gy;
    uint gid = lin / tpg;
    uint first_r = gid * GRP;
    uint gsz = min(gx - first_r, GRP);
    uint in_g = lin - gid * tpg;
    uint row0 = (first_r + (in_g % gsz)) * 32u;
    uint tok0 = (in_g / gsz) * 64u;

    uint n_rows = pc.n_rows;
    uint n_tok = pc.n_tok;
    uint k4 = pc.k >> 2u;
    uint x_stride4 = ((pc.x_stride != 0u) ? pc.x_stride : pc.k) >> 2u;
    uint xbase0 = pc.x_off >> 2u;

    uint lr = t >> 2u;   // 0..31
    uint lc4 = t & 3u;   // 0..3
    uint r_load = row0 + lr;
    uint m_load0 = tok0 + lr;
    uint m_load1 = m_load0 + 32u;
    bool r_ok = (r_load < n_rows);
    bool m0_ok = (m_load0 < n_tok);
    bool m1_ok = (m_load1 < n_tok);

    uint tx = t & 7u;    // 0..7  -> 4 rows (tx, tx+8, tx+16, tx+24)
    uint ty = t >> 3u;   // 0..15 -> 4 tokens (ty, ty+16, ty+32, ty+48)

    float c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
    float c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
    float c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
    float c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;

    float4 pw = float4(0.0), px0 = float4(0.0), px1 = float4(0.0);
    if (lc4 < k4) {
        if (r_ok)  { pw  = wb[r_load * k4 + lc4]; }
        if (m0_ok) { px0 = xb[m_load0 * x_stride4 + xbase0 + lc4]; }
        if (m1_ok) { px1 = xb[m_load1 * x_stride4 + xbase0 + lc4]; }
    }

    for (uint kb4 = 0u; kb4 < k4; kb4 += 4u) {
        uint cbase = lc4 * 4u;
        sh_w[lr][cbase]      = pw.x;  sh_w[lr][cbase + 1u] = pw.y;
        sh_w[lr][cbase + 2u] = pw.z;  sh_w[lr][cbase + 3u] = pw.w;
        sh_x[lr][cbase]      = px0.x; sh_x[lr][cbase + 1u] = px0.y;
        sh_x[lr][cbase + 2u] = px0.z; sh_x[lr][cbase + 3u] = px0.w;
        sh_x[lr + 32u][cbase]      = px1.x; sh_x[lr + 32u][cbase + 1u] = px1.y;
        sh_x[lr + 32u][cbase + 2u] = px1.z; sh_x[lr + 32u][cbase + 3u] = px1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nkb4 = kb4 + 4u;
        if (nkb4 < k4) {
            bool k_ok = (nkb4 + lc4 < k4);
            pw  = (r_ok  && k_ok) ? wb[r_load * k4 + nkb4 + lc4] : float4(0.0);
            px0 = (m0_ok && k_ok) ? xb[m_load0 * x_stride4 + xbase0 + nkb4 + lc4] : float4(0.0);
            px1 = (m1_ok && k_ok) ? xb[m_load1 * x_stride4 + xbase0 + nkb4 + lc4] : float4(0.0);
        }

        for (uint kk = 0u; kk < 16u; ++kk) {
            float w0 = sh_w[tx][kk],       w1 = sh_w[tx + 8u][kk];
            float w2 = sh_w[tx + 16u][kk], w3 = sh_w[tx + 24u][kk];
            float x0 = sh_x[ty][kk],       x1 = sh_x[ty + 16u][kk];
            float x2 = sh_x[ty + 32u][kk], x3 = sh_x[ty + 48u][kk];
            c00 = fma(w0, x0, c00); c01 = fma(w0, x1, c01); c02 = fma(w0, x2, c02); c03 = fma(w0, x3, c03);
            c10 = fma(w1, x0, c10); c11 = fma(w1, x1, c11); c12 = fma(w1, x2, c12); c13 = fma(w1, x3, c13);
            c20 = fma(w2, x0, c20); c21 = fma(w2, x1, c21); c22 = fma(w2, x2, c22); c23 = fma(w2, x3, c23);
            c30 = fma(w3, x0, c30); c31 = fma(w3, x1, c31); c32 = fma(w3, x2, c32); c33 = fma(w3, x3, c33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced 32-row threadgroup transpose epilogue (2 halves of 32 tokens)
    uint r_out = t & 31u;
    uint m_lane = t >> 5u; // 0..3
    bool r_out_ok = (row0 + r_out < n_rows);

    sh_c[ty][tx]       = c00; sh_c[ty][tx + 8u]       = c10;
    sh_c[ty][tx + 16u] = c20; sh_c[ty][tx + 24u]      = c30;
    sh_c[ty + 16u][tx]       = c01; sh_c[ty + 16u][tx + 8u]  = c11;
    sh_c[ty + 16u][tx + 16u] = c21; sh_c[ty + 16u][tx + 24u] = c31;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint m_lim0 = (tok0 < n_tok) ? min(32u, n_tok - tok0) : 0u;
    if (r_out_ok) {
        for (uint m = m_lane; m < m_lim0; m += 4u) {
            outv[(tok0 + m) * n_rows + row0 + r_out] = sh_c[m][r_out];
        }
    }

    if (tok0 + 32u < n_tok) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_c[ty][tx]       = c02; sh_c[ty][tx + 8u]       = c12;
        sh_c[ty][tx + 16u] = c22; sh_c[ty][tx + 24u]      = c32;
        sh_c[ty + 16u][tx]       = c03; sh_c[ty + 16u][tx + 8u]  = c13;
        sh_c[ty + 16u][tx + 16u] = c23; sh_c[ty + 16u][tx + 24u] = c33;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint m_lim1 = min(32u, n_tok - (tok0 + 32u));
        if (r_out_ok) {
            for (uint m = m_lane; m < m_lim1; m += 4u) {
                outv[(tok0 + 32u + m) * n_rows + row0 + r_out] = sh_c[m][r_out];
            }
        }
    }
}
