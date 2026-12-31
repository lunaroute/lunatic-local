// @lunatic:math=safe
#include <metal_stdlib>
using namespace metal;

constant uint SPEC_MAX_TREE_NODES = 32u;
constant uint SPEC_TOP_K = 64u;
constant uint SPEC_MAX_STOPS = 8u;
constant uint SPEC_INPUT_WINNERS = 1u;

struct TopPair {
    float val;
    uint id;
};

struct SpecLaneIn {
    uint row_offset;
    uint active_len;
    uint max_retained;
    uint input_mode;

    float temp;
    uint top_k;
    float top_p;
    float min_p;

    uint n_stops;
    uint pad0;
    uint pad1;
    uint pad2;

    uint stop_tokens[SPEC_MAX_STOPS];
    uint tokens[SPEC_MAX_TREE_NODES];
    int parents[SPEC_MAX_TREE_NODES];
    uint rng_keys_lo[SPEC_MAX_TREE_NODES];
    uint rng_keys_hi[SPEC_MAX_TREE_NODES];
};

struct SpecLaneOut {
    uint retained_count;
    uint accepted_count;
    uint next_anchor;
    uint stopped;
    uint retained_rows[SPEC_MAX_TREE_NODES];
    uint output_tokens[SPEC_MAX_TREE_NODES];
};

struct SpecPush {
    uint n_lanes;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Bit-level finiteness check immune to fast-math assumptions.
inline bool is_finite_f32(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

// Deterministic IEEE-754 f32 natural log for normal x > 0.0, bit-identical to `sample::ln_pos_f32`.
inline float ln_pos_f32(float x) {
    const float SQRT2 = 1.41421356f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.428606765330187e-6f;
    uint bits = as_type<uint>(x);
    int e = int(bits >> 23) - 127;
    float m = as_type<float>((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m >= SQRT2) {
        m *= 0.5f;
        e += 1;
    }
    float r = precise::divide(m - 1.0f, m + 1.0f);
    float r2 = r * r;
    float poly = fma(r2, 0.14285715f, 0.2f);
    poly = fma(r2, poly, 0.33333334f);
    poly = fma(r2, poly, 1.0f);
    float ln_m = (2.0f * r) * poly;
    float ef = float(e);
    return fma(ef, LN2_HI, fma(ef, LN2_LO, ln_m));
}

// Deterministic IEEE-754 f32 exp(x) for x <= 0.0, bit-identical to `sample::exp_neg_f32`.
inline float exp_neg_f32(float x) {
    const float INV_LN2 = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.428606765330187e-6f;
    if (!is_finite_f32(x)) {
        return (isnan(x) || x < 0.0f) ? 0.0f : 1.0f;
    }
    if (x >= 0.0f) {
        return 1.0f;
    }
    if (x <= -87.33654f) {
        return 0.0f;
    }
    float kf = trunc(fma(x, INV_LN2, -0.5f));
    int k = int(kf);
    float r = fma(kf, -LN2_HI, x);
    r = fma(kf, -LN2_LO, r);
    float p = fma(r, 1.3888889e-3f, 8.333334e-3f);
    p = fma(r, p, 4.1666668e-2f);
    p = fma(r, p, 1.6666667e-1f);
    p = fma(r, p, 0.5f);
    p = fma(r, p, 1.0f);
    p = fma(r, p, 1.0f);
    float scale = as_type<float>(uint(k + 127) << 23);
    return scale * p;
}

// Deterministic SplitMix64 Exp(1) draw in f32, bit-identical to `sample::gumbel_exp_f32`.
inline float gumbel_exp_f32(ulong key, uint token) {
    ulong z = key ^ (ulong(token) * 0x9E3779B97F4A7C15ul);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= z >> 31;
    uint bits = uint(z >> 32);
    float u = (float(bits) + 0.5f) * 0x1p-32f;
    if (u < 9.765625e-4f) {
        float u2 = u * u;
        return fma(u2, u * 0.33333334f, fma(u2, 0.5f, u));
    }
    float v = max(1.0f - u, 2.9802322e-8f);
    return -ln_pos_f32(v);
}

kernel void main0(
    device const TopPair* top64_buf [[buffer(0)]],
    device const uint* winners_buf [[buffer(1)]],
    device const SpecLaneIn* lanes_in [[buffer(2)]],
    device SpecLaneOut* lanes_out [[buffer(3)]],
    constant SpecPush& pc [[buffer(4)]],
    uint lane [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (lane >= pc.n_lanes) {
        return;
    }

    device const SpecLaneIn& in = lanes_in[lane];
    device SpecLaneOut& out = lanes_out[lane];

    const uint active_len = min(in.active_len, SPEC_MAX_TREE_NODES);
    const uint loop_limit = min(in.max_retained, active_len);
    if (active_len == 0u || loop_limit == 0u) {
        // Only thread 0 writes `out` so there are never cross-thread device-memory races.
        if (tid == 0u) {
            out.retained_count = 0u;
            out.accepted_count = 0u;
            out.next_anchor = 0u;
            out.stopped = 0u;
            for (uint i = 0u; i < SPEC_MAX_TREE_NODES; ++i) {
                out.retained_rows[i] = 0u;
                out.output_tokens[i] = 0u;
            }
        }
        return;
    }

    const bool use_winners = (in.input_mode == SPEC_INPUT_WINNERS);
    const bool temp_normal = (in.temp >= 1.17549435e-38f) && is_finite_f32(in.temp);
    const float inv_t = (!use_winners && temp_normal) ? precise::divide(1.0f, in.temp) : 0.0f;
    const bool is_sampled = (!use_winners) && temp_normal && is_finite_f32(inv_t) && (inv_t >= 1.17549435e-38f);
    const uint k_cap = (in.top_k == 0u) ? SPEC_TOP_K : min(in.top_k, SPEC_TOP_K);
    const uint n_stops = min(in.n_stops, SPEC_MAX_STOPS);

    threadgroup uint tg_cur;
    threadgroup uint tg_done;
    threadgroup uint tg_retained;
    threadgroup uint tg_accepted;
    threadgroup uint tg_last_tok;
    threadgroup uint tg_stopped;

    threadgroup uint tg_valid[SPEC_TOP_K];
    threadgroup uint tg_id[SPEC_TOP_K];
    threadgroup float tg_w[SPEC_TOP_K];
    threadgroup float tg_score[SPEC_TOP_K];

    if (tid == 0u) {
        tg_cur = 0u;
        tg_done = 0u;
        tg_retained = 0u;
        tg_accepted = 0u;
        tg_last_tok = 0u;
        tg_stopped = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < loop_limit; ++step) {
        const uint cur = tg_cur;
        const uint row = in.row_offset + cur;

        if (is_sampled) {
            const ulong row_base = ulong(row) * ulong(SPEC_TOP_K);
            const TopPair p0 = top64_buf[row_base];
            const TopPair pi = top64_buf[row_base + tid];
            const bool ok = (tid < k_cap) && is_finite_f32(pi.val) && (pi.id != 0xFFFFFFFFu);
            tg_valid[tid] = ok ? 1u : 0u;
            tg_id[tid] = pi.id;
            if (ok && is_finite_f32(p0.val)) {
                const float wi = exp_neg_f32((pi.val - p0.val) * inv_t);
                tg_w[tid] = wi;
                if (wi > 0.0f) {
                    const ulong key = ulong(in.rng_keys_lo[step]) | (ulong(in.rng_keys_hi[step]) << 32);
                    const float e = gumbel_exp_f32(key, pi.id);
                    tg_score[tid] = precise::divide(wi, e);
                } else {
                    tg_score[tid] = -INFINITY;
                }
            } else {
                tg_w[tid] = 0.0f;
                tg_score[tid] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            out.retained_rows[step] = cur;
            const uint retained = step + 1u;
            tg_retained = retained;

            uint token = 0u;
            if (use_winners) {
                token = winners_buf[row];
            } else if (!is_sampled) {
                const TopPair p0 = top64_buf[ulong(row) * ulong(SPEC_TOP_K)];
                if (is_finite_f32(p0.val) && p0.id != 0xFFFFFFFFu) {
                    token = p0.id;
                }
            } else {
                uint n = 0u;
                while (n < k_cap && tg_valid[n] != 0u) {
                    ++n;
                }
                if (n > 0u) {
                    if (in.min_p > 0.0f) {
                        const float floor_w = tg_w[0] * in.min_p;
                        uint keep = 1u;
                        while (keep < n && tg_w[keep] >= floor_w) {
                            ++keep;
                        }
                        n = keep;
                    }
                    float sum = 0.0f;
                    for (uint i = 0u; i < n; ++i) {
                        sum += tg_w[i];
                    }
                    if (in.top_p < 1.0f && sum > 0.0f) {
                        const float thresh = in.top_p * sum;
                        float cum = 0.0f;
                        uint keep = n;
                        for (uint j = 0u; j < n; ++j) {
                            cum += tg_w[j];
                            if (cum >= thresh) {
                                keep = j + 1u;
                                break;
                            }
                        }
                        n = max(1u, min(keep, n));
                    }
                    float best_score = -INFINITY;
                    uint best_id = tg_id[0];
                    for (uint i = 0u; i < n; ++i) {
                        if (!(tg_w[i] > 0.0f)) {
                            continue;
                        }
                        const float sc = tg_score[i];
                        const uint cid = tg_id[i];
                        if (sc > best_score || (sc == best_score && cid < best_id)) {
                            best_score = sc;
                            best_id = cid;
                        }
                    }
                    token = best_id;
                }
            }

            out.output_tokens[step] = token;
            tg_last_tok = token;

            uint found_child = SPEC_MAX_TREE_NODES;
            const int cur_i = int(cur);
            for (uint c = 1u; c < active_len; ++c) {
                if (in.parents[c] == cur_i && in.tokens[c] == token) {
                    found_child = c;
                    break;
                }
            }

            bool is_stop_tok = false;
            for (uint s = 0u; s < n_stops; ++s) {
                if (in.stop_tokens[s] == token) {
                    is_stop_tok = true;
                    break;
                }
            }
            // Compare against unclamped `in.max_retained` so a 1-node tree or 100%-accepted
            // linear chain with remaining generation budget does NOT spuriously mark `stopped = 1`.
            const bool stop_now = is_stop_tok || (retained >= in.max_retained);

            if (found_child < SPEC_MAX_TREE_NODES) {
                tg_accepted += 1u;
                if (stop_now) {
                    tg_stopped = 1u;
                    tg_done = 1u;
                } else {
                    tg_cur = found_child;
                }
            } else {
                tg_stopped = stop_now ? 1u : 0u;
                tg_done = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) {
            break;
        }
    }

    if (tid == 0u) {
        for (uint i = tg_retained; i < SPEC_MAX_TREE_NODES; ++i) {
            out.retained_rows[i] = 0u;
            out.output_tokens[i] = 0u;
        }
        out.retained_count = tg_retained;
        out.accepted_count = tg_accepted;
        out.next_anchor = tg_last_tok;
        out.stopped = tg_stopped;
    }
}
