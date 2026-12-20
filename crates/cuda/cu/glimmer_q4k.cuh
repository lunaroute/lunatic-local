#pragma once

// Inverse of compact_q4k_headers. For these matrices all eight subgroups
// have sc=1 and the same odd minimum. Recover both FP16 bit patterns
// before the usual FP32 multiplication; no new weight rounding.
LF_DEV float2 gl_compact_dm(uint32_t word, int base) {
    uint16_t d = (word & 8191u) + base - 1;
    uint16_t m = (word >> 13) & 16383u;
    float min = (float)(2 * (word >> 27) + 1);
    return make_float2(__half2float(__ushort_as_half(d)), __half2float(__ushort_as_half(m)) * min);
}
