// Golden fixtures for the Rust decoders: quantize with ggml, dequantize with
// ggml, dump both. The Rust side must reproduce ggml's floats bit for bit.
// usage: ggml_fixtures <out-dir>
// file layout: "QGFIX" | u8 type_id | u32 n_blocks | raw blocks | f32 values
#include "ggml.h"
#include "ggml-quants.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_BLOCKS 4

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static float frand(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (float)((double)(rng_state >> 11) / (double)(1ull << 53)) * 2.0f - 1.0f;
}

typedef void (*dequant_fn_t)(const void *, float *, int64_t);

static dequant_fn_t dequant_fn(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0:    return (dequant_fn_t)dequantize_row_q8_0;
        case GGML_TYPE_Q2_K:    return (dequant_fn_t)dequantize_row_q2_K;
        case GGML_TYPE_Q3_K:    return (dequant_fn_t)dequantize_row_q3_K;
        case GGML_TYPE_Q4_K:    return (dequant_fn_t)dequantize_row_q4_K;
        case GGML_TYPE_Q5_K:    return (dequant_fn_t)dequantize_row_q5_K;
        case GGML_TYPE_Q6_K:    return (dequant_fn_t)dequantize_row_q6_K;
        case GGML_TYPE_IQ2_XXS: return (dequant_fn_t)dequantize_row_iq2_xxs;
        case GGML_TYPE_IQ2_XS:  return (dequant_fn_t)dequantize_row_iq2_xs;
        case GGML_TYPE_IQ2_S:   return (dequant_fn_t)dequantize_row_iq2_s;
        case GGML_TYPE_IQ3_XXS: return (dequant_fn_t)dequantize_row_iq3_xxs;
        case GGML_TYPE_IQ3_S:   return (dequant_fn_t)dequantize_row_iq3_s;
        case GGML_TYPE_IQ4_NL:  return (dequant_fn_t)dequantize_row_iq4_nl;
        case GGML_TYPE_IQ4_XS:  return (dequant_fn_t)dequantize_row_iq4_xs;
        default:                return NULL;
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <out-dir>\n", argv[0]); return 2; }
    struct ggml_init_params ip = { .mem_size = 32u << 20, .mem_buffer = NULL, .no_alloc = false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return 1; }

    // every non-scalar type this build decodes
    enum ggml_type types[] = {
        GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
    };
    const int n_types = (int)(sizeof(types) / sizeof(types[0]));

    for (int i = 0; i < n_types; ++i) {
        enum ggml_type t = types[i];
        int64_t bs = ggml_blck_size(t);
        int64_t n = N_BLOCKS * bs;
        float * src = malloc(sizeof(float) * n);
        float * imatrix = malloc(sizeof(float) * bs);
        for (int64_t j = 0; j < n; ++j) src[j] = frand() * 1.7f;
        for (int64_t j = 0; j < bs; ++j) imatrix[j] = 1.0f;

        size_t raw_len = ggml_row_size(t, bs) * N_BLOCKS;
        void * raw = malloc(raw_len);
        size_t wrote = ggml_quantize_chunk(t, src, raw, 0, N_BLOCKS, bs, imatrix);
        if (wrote == 0 || wrote > raw_len) {
            fprintf(stderr, "quantize failed for %s (wrote %zu of %zu)\n",
                    ggml_type_name(t), wrote, raw_len);
            return 1;
        }

        float * out = malloc(sizeof(float) * n);
        dequant_fn_t fn = dequant_fn(t);
        if (!fn) {
            // scalar formats have no dequantizer: widen directly
            for (int64_t j = 0; j < n; ++j) out[j] = src[j];
        } else {
            fn(raw, out, n);
        }

        char path[512];
        snprintf(path, sizeof(path), "%s/%s.bin", argv[1], ggml_type_name(t));
        FILE * f = fopen(path, "wb");
        if (!f) { perror(path); return 1; }
        fwrite("QGFIX", 1, 5, f);
        unsigned char id = (unsigned char)t;
        fwrite(&id, 1, 1, f);
        uint32_t nb = N_BLOCKS;
        fwrite(&nb, sizeof(nb), 1, f);
        fwrite(raw, 1, raw_len, f);
        fwrite(out, sizeof(float), n, f);
        fclose(f);
        printf("%-9s %2d blocks  raw %4zu B  -> %s\n", ggml_type_name(t), N_BLOCKS, raw_len, path);
        free(src); free(imatrix); free(raw); free(out);
    }
    ggml_free(ctx);
    return 0;
}
