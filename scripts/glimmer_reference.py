"""Create a synthetic mixed-format Glimmer graph and independent NumPy reference.

Requires numpy and gguf only for this test, not for the Rust server. No weights
or tokenizer are downloaded. Run with an empty output directory.
"""
import argparse
from pathlib import Path

import gguf
import numpy as np


def fixture(path, mixed, iq2=False, extended=False):
    rng = np.random.default_rng(56)
    writer = gguf.GGUFWriter(path, 'muse-glimmer')
    for key, value in {
        'block_count': 52, 'embedding_length': 256, 'feed_forward_length': 512,
        'attention.head_count': 4, 'attention.head_count_kv': 2,
        'attention.key_length': 128, 'attention.value_length': 128,
        'attention.sliding_window': 2048, 'rope.dimension_count': 128,
        'context_length': 4096, 'vocab_size': 512,
    }.items():
        if mixed and key == 'rope.dimension_count':
            continue  # AtomicChat defaults to the full head width
        if mixed and key == 'vocab_size':
            writer.add_array('tokenizer.ggml.tokens', [str(i) for i in range(value)])
        else:
            writer.add_uint32('muse-glimmer.' + key, value)
    writer.add_array('muse-glimmer.attention.sliding_window_pattern', [True, True, True, False] * 13)
    writer.add_float32('muse-glimmer.attention.layer_norm_rms_epsilon', 1e-5)
    writer.add_float32('muse-glimmer.rope.freq_base', 500000.)
    writer.add_float32('muse-glimmer.logit_scale', 0.1961161345)
    writer.add_float32('muse-glimmer.final_logit_softcapping', 20.)

    def matrix(name, rows, cols):
        q = gguf.GGMLQuantizationType
        fmt = q.Q4_K
        kind = name.split('.')[-1]
        if extended:
            formats = [q.IQ2_XXS, q.IQ2_S, q.IQ3_XXS, q.IQ3_S, q.IQ4_XS, q.IQ4_NL,
                       q.Q4_0, q.Q4_1, q.Q5_0, q.Q5_1, q.Q8_0, q.F16, q.BF16, q.F32]
            if kind == 'token_embd':
                fmt = q.Q8_0  # exercise the 32-element embedding stride
            elif kind == 'output':
                fmt = q.IQ4_XS
            else:
                fmt = formats[int(name.split('.')[1]) % len(formats)]
            if fmt in (q.F16, q.F32, q.BF16):
                values = rng.normal(0., .01, (rows, cols)).astype('f')
                writer.add_tensor(name + '.weight', gguf.quantize(values, fmt), raw_dtype=fmt)
                return
        elif iq2:
            if kind == 'output':
                fmt = q.Q5_K
            elif kind == 'token_embd' or (kind == 'ffn_down' and int(name.split('.')[1]) < 6):
                fmt = q.Q2_K
            elif kind != 'attn_v':
                fmt = q.IQ2_XS
        elif mixed:
            if kind == 'output':
                fmt = q.Q6_K
            elif kind in ('attn_v', 'ffn_down') and name.startswith('blk.0.'):
                fmt = q.Q5_K
            elif kind not in ('attn_output', 'ffn_down', 'attn_v'):
                fmt = q.Q3_K
        elems, size = gguf.GGML_QUANT_SIZES[fmt]
        blocks = rng.integers(0, 256, (rows * cols // elems, size), dtype=np.uint8)
        if extended:
            scale = {q.Q4_0: .002, q.Q4_1: .002, q.Q5_0: .001, q.Q5_1: .001,
                     q.IQ4_XS: .000008}.get(fmt, .00015)
            blocks[:, :2] = np.array([scale], dtype='<f2').view(np.uint8)
            if fmt in (q.Q4_1, q.Q5_1):
                blocks[:, 2:4] = np.array([-.015], dtype='<f2').view(np.uint8)
        elif fmt == q.IQ2_XS:
            blocks[:, :2] = np.array([.0004], dtype='<f2').view(np.uint8)
        elif fmt == q.Q2_K:
            blocks[:, -4:] = np.array([.003, .0045], dtype='<f2').view(np.uint8)
        elif fmt in (q.Q3_K, q.Q6_K):
            scale = .001 if fmt == q.Q3_K else .00003
            blocks[:, -2:] = np.array([scale], dtype='<f2').view(np.uint8)
        else:
            blocks[:, :4] = np.array([0.01, 0.075 if fmt == q.Q4_K else .155], dtype='<f2').view(np.uint8)
            blocks[:, 4:12] = 1
            blocks[:, 12:16] = 17
        shape = (1, 1, rows, -1) if mixed else (rows, -1)
        writer.add_tensor(name + '.weight', blocks.reshape(shape), raw_dtype=fmt)

    matrix('token_embd', 512, 256)
    matrix('output', 512, 256)
    writer.add_tensor('output_norm.weight', rng.uniform(.92, 1.08, 256).astype('f'))
    for i in range(52):
        prefix = f'blk.{i}.'
        for name in ['attn_q', 'attn_gate', 'ffn_up', 'ffn_gate']:
            matrix(prefix + name, 512, 256)
        for name in ['attn_k', 'attn_v']:
            matrix(prefix + name, 256, 256)
        for name in ['attn_output', 'ffn_down']:
            matrix(prefix + name, 256, 512)
        for name in ['attn_norm', 'ffn_norm', 'attn_q_norm', 'attn_k_norm',
                     'post_attention_norm', 'post_ffw_norm']:
            width = 128 if name in ('attn_q_norm', 'attn_k_norm') else 256
            w = rng.uniform(.92, 1.08, width).astype('f')
            if name.startswith('post_'):
                w *= .1
            writer.add_tensor(prefix + name + '.weight', w)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def reference(path):
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def weight(name):
        t = tensors[name + '.weight']
        return gguf.dequantize(t.data, t.tensor_type).squeeze()

    def norm(x, eps=1e-5):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    tokens = np.arange(1, 34)
    n = len(tokens)
    angles = np.outer(np.arange(n), 500000. ** (-np.arange(64) / 64)).astype('f')[:, None, :]

    def rope(x):
        a, b = x[..., ::2].copy(), x[..., 1::2].copy()
        x[..., ::2] = a * np.cos(angles) - b * np.sin(angles)
        x[..., 1::2] = a * np.sin(angles) + b * np.cos(angles)

    x = norm(weight('token_embd')[tokens])
    for i in range(52):
        def layer(key):
            return weight(f'blk.{i}.{key}')

        y = norm(x) * layer('attn_norm')
        q = norm((y @ layer('attn_q').T).reshape(n, 4, 128)) * layer('attn_q_norm')
        k = norm((y @ layer('attn_k').T).reshape(n, 2, 128)) * layer('attn_k_norm')
        v = (y @ layer('attn_v').T).reshape(n, 2, 128)
        if i % 4 != 3:
            rope(q)
            rope(k)
        k, v = (np.repeat(t.astype('e').astype('f'), 2, axis=1) for t in (k, v))
        scores = np.einsum('nhd,mhd->nhm', q, k) / np.float32(128 ** .5)
        scores += np.triu(np.full((n, n), -np.inf, 'f'), 1)[:, None, :]
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        att = np.einsum('nhm,mhd->nhd', probs, v).reshape(n, -1)
        att /= 1 + np.exp(-(y @ layer('attn_gate').T))
        x += norm(att @ layer('attn_output').T, 1e-8) * layer('post_attention_norm')
        y = norm(x) * layer('ffn_norm')
        a = y @ layer('ffn_gate').T
        hidden = a / (1 + np.exp(-a)) * (y @ layer('ffn_up').T)
        x += norm(hidden @ layer('ffn_down').T, 1e-8) * layer('post_ffw_norm')
    logits = weight('output') @ (norm(x[-1]) * weight('output_norm'))
    return 20 * np.tanh(logits * np.float32(.1961161345 / 20))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument('--extended', action='store_true', help='rotate IQ2–4, classic GGML and floating-point layers')
    layout.add_argument('--mixed', action='store_true', help='exercise AtomicChat mixed K-quants')
    layout.add_argument('--iq2', action='store_true', help='exercise AtomicChat IQ2_XS/Q2_K/Q4_K/Q5_K')
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / 'fixture.gguf'
    logits = directory / 'logits.f32'
    if model.exists() or logits.exists():
        parser.error('use an empty output directory')
    fixture(model, args.mixed or args.iq2, args.iq2, args.extended)
    reference(model).tofile(logits)
