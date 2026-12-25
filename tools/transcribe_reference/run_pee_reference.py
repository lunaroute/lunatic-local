#!/usr/bin/env python3
"""CPU PyTorch reference for the Nemotron 3.5 Transcribe Parallel Expert Encoder (PEE).

Implements the NeMo mel frontend and the 63-layer PEE audio encoder (32L ASR transformer +
31L diarizer transformer + sub-pixel speaker head + fusion + modality projector) from the
`Encoder-F16.gguf` file, emulating the F16 storage points of the CUDA/Vulkan engines:
GEMM outputs, QKV projections, attention outputs, LayerNorm outputs, GELU outputs, head
activations and fusion outputs are rounded to F16 (round-to-nearest-even) and expanded back
to F32 for the next op, while GEMM/LayerNorm/softmax/fusion arithmetic accumulates in F32.

This is a reference generator / parity checker, not an inference runtime (the LLM is not run).

Examples:
  run_pee_reference.py --model-dir /path/to/model --wav clip.wav --out clip.pee.f32
  run_pee_reference.py --encoder Encoder-F16.gguf --wav clip.wav --compare clip.pee.f32
"""

import argparse
import glob
import math
import sys
import wave

import numpy as np
import torch


def load_audio_16k_mono(path: str) -> np.ndarray:
    try:
        import soundfile as sf

        info = sf.info(path)
        if info.samplerate != 16000:
            sys.exit(f"{path}: sample rate {info.samplerate}, expected 16000 (convert with ffmpeg -ar 16000 -ac 1)")
        audio, _ = sf.read(path, dtype="float32", always_2d=True)
        return audio.mean(axis=1).astype(np.float32)
    except ImportError:
        pass
    with wave.open(path, "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit(f"{path}: need 16 kHz mono 16-bit PCM (or install soundfile)")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def mel_extract(pcm: np.ndarray, fb: np.ndarray, n_fft: int = 512, win_length: int = 400, hop_length: int = 160):
    """NeMo AudioToMelSpectrogramPreprocessor, matching `Nemotron35MelFrontend::extract`."""
    n = len(pcm)
    pre = pcm.astype(np.float32).copy()
    if n >= 2:
        pre[1:] = pcm[1:] - np.float32(0.97) * pcm[:-1]
    half = n_fft // 2
    padded = np.zeros(n + n_fft, dtype=np.float32)
    padded[half : half + n] = pre
    n_frames = (len(padded) - n_fft) // hop_length + 1
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length, dtype=np.float64) / win_length)
    fb64 = fb.astype(np.float64)
    raw = np.empty((n_frames, fb.shape[0]), dtype=np.float32)
    for f in range(n_frames):
        seg = padded[f * hop_length : f * hop_length + win_length].astype(np.float64) * window
        sp = np.fft.rfft(seg, n=n_fft)
        power = sp.real * sp.real + sp.imag * sp.imag
        mel = fb64 @ power
        raw[f] = np.log(mel + 2.0**-24).astype(np.float32)
    norm = np.empty_like(raw)
    for m in range(fb.shape[0]):
        col = raw[:, m].astype(np.float64)
        mean = col.mean()
        ss = ((col - mean) ** 2).sum()
        std = np.float32(np.float32(np.sqrt(ss / (n_frames - 1))) + np.float32(1e-5)) if n_frames > 1 else np.float32(1e-5)
        norm[:, m] = ((col - mean).astype(np.float32)) / std
    return raw, norm, n_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", help="PEE encoder GGUF (architecture 'pee')")
    ap.add_argument("--model-dir", help="model directory; auto-discovers *Encoder*.gguf")
    ap.add_argument("--wav", required=True, help="16 kHz mono WAV")
    ap.add_argument("--out", help="write F32 [t_enc, proj_dim] embeddings to this file")
    ap.add_argument("--compare", help="engine embeddings .f32 file to compare against")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (default: all)")
    args = ap.parse_args()

    enc = args.encoder
    if not enc and args.model_dir:
        cands = sorted(glob.glob(f"{args.model_dir}/*Encoder*.gguf")) or sorted(glob.glob(f"{args.model_dir}/*encoder*.gguf"))
        if len(cands) != 1:
            sys.exit(f"expected one *Encoder*.gguf in {args.model_dir}, found {cands}")
        enc = cands[0]
    if not enc:
        sys.exit("pass --encoder FILE.gguf or --model-dir DIR")

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    try:
        import gguf
    except ImportError:
        sys.exit("install dependencies: uv pip install torch numpy soundfile gguf")

    r = gguf.GGUFReader(enc)
    tens = {t.name: torch.from_numpy(np.asarray(t.data).astype(np.float32)) for t in r.tensors}
    fb = np.asarray(next(t for t in r.tensors if t.name == "preprocessor.fb").data).astype(np.float32)

    pcm = load_audio_16k_mono(args.wav)
    raw_mel, norm_mel, n_mel = mel_extract(pcm, fb)
    t_enc = (n_mel + 7) // 8
    print(f"audio {len(pcm) / 16000:.2f}s  n_mel={n_mel}  t_enc={t_enc}")

    def q16(x: torch.Tensor) -> torch.Tensor:
        return x.half().float()

    def ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        mu = x.mean(-1, keepdim=True)
        var = ((x - mu) ** 2).mean(-1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + eps) * w + b

    def gelu(x: torch.Tensor) -> torch.Tensor:
        # Same Abramowitz-Stegun 7.1.26 approximation as the Vulkan shaders (erf formula).
        z = x * 0.7071067811865475
        t = 1.0 / (1.0 + 0.3275911 * z.abs())
        p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        return 0.5 * x * (1.0 + torch.sign(z) * (1.0 - p * torch.exp(-z * z)))

    def rope(x: torch.Tensor, rot: int = 64) -> torch.Tensor:
        # x: [T, H, Dh], NeoX half-split partial RoPE (theta = 10000).
        T, _, _ = x.shape
        half = rot // 2
        j = torch.arange(half, dtype=torch.float32)
        inv = 10000.0 ** (-2.0 * j / rot)
        ang = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]
        c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
        out = x.clone()
        x0, x1 = x[..., :half], x[..., half:rot]
        out[..., :half] = x0 * c - x1 * s
        out[..., half:rot] = x0 * s + x1 * c
        return out

    def branch(prefix: str, d: int, h: int, n_layers: int, ff: int, mel: np.ndarray, is_asr: bool) -> torch.Tensor:
        dh = d // h
        # Pack the mel as T_enc rows of 8 frames x 128 mels (zero-padded tail), then encode to F16.
        xin = torch.zeros(t_enc * 8, 128)
        n = min(n_mel, t_enc * 8)
        xin[:n] = q16(torch.from_numpy(mel[:n]))
        pre = q16(xin.reshape(t_enc, 8 * 128) @ tens[f"{prefix}.pre_encode.proj.weight"].T)
        hstate = q16(ln(pre, tens[f"{prefix}.embed_norm.weight"], tens[f"{prefix}.embed_norm.bias"]))
        for l in range(n_layers):
            p = f"{prefix}.layers.{l}"
            nm = q16(ln(hstate, tens[f"{p}.norm1.weight"], tens[f"{p}.norm1.bias"]))
            qkv = q16(nm @ tens[f"{p}.attn.w_qkv.weight"].T)
            q, k, v = qkv[:, :d], qkv[:, d : 2 * d], qkv[:, 2 * d :]
            q = q.reshape(t_enc, h, dh)
            k = k.reshape(t_enc, h, dh)
            v = v.reshape(t_enc, h, dh)
            if is_asr:
                q = ln(q, tens[f"{p}.attn.q_norm.weight"], tens[f"{p}.attn.q_norm.bias"])
                k = ln(k, tens[f"{p}.attn.k_norm.weight"], tens[f"{p}.attn.k_norm.bias"])
            q, k, v = q16(rope(q)), q16(rope(k)), q16(v)
            qt, kt, vt = q.permute(1, 0, 2), k.permute(1, 0, 2), v.permute(1, 0, 2)  # [H, T, Dh]
            scores = qt @ kt.transpose(1, 2) * (1.0 / math.sqrt(dh))
            w = torch.exp(scores - scores.max(-1, keepdim=True).values)
            # The WMMA attention shaders store unnormalized softmax weights in F16 before P @ V.
            o = (q16(w) @ vt) / w.sum(-1, keepdim=True)
            o = q16(o).permute(1, 0, 2).reshape(t_enc, d)
            ao = q16(o @ tens[f"{p}.attn.out_proj.weight"].T)
            hstate = hstate + ao + tens[f"{p}.attn.out_proj.bias"]
            nm = q16(ln(hstate, tens[f"{p}.norm2.weight"], tens[f"{p}.norm2.bias"]))
            ff_h = q16(nm @ tens[f"{p}.ffn.net.0.weight"].T)
            ff_h = q16(gelu(ff_h + tens[f"{p}.ffn.net.0.bias"]))
            fo = q16(ff_h @ tens[f"{p}.ffn.net.3.weight"].T)
            hstate = hstate + fo + tens[f"{p}.ffn.net.3.bias"]
        return q16(ln(hstate, tens[f"{prefix}.final_norm.weight"], tens[f"{prefix}.final_norm.bias"]))

    asr = branch("asr", 1280, 10, 32, 5120, norm_mel, True)
    diar = branch("diar", 512, 8, 31, 2048, raw_mel, False)

    # Diarizer head: encoder_proj -> bias -> im2col k=3 -> subpixel_upsample + bias + ReLU.
    x = q16(diar @ tens["diar.head.encoder_proj.weight"].T)
    x = q16(x + tens["diar.head.encoder_proj.bias"])
    w = tens["diar.head.subpixel_upsample.weight"]  # [c_out, c_in, k]
    xp = torch.zeros(t_enc + 2, 192)
    xp[1:-1] = x
    conv = torch.zeros(t_enc, 1536)
    for kk in range(3):
        conv += xp[kk : kk + t_enc] @ w[:, :, kk].T
    conv = q16(torch.relu(conv + tens["diar.head.subpixel_upsample.bias"]))
    t8 = t_enc * 8
    h1 = q16(conv.reshape(t8, 192) @ tens["diar.head.first_hidden_to_hidden.weight"].T)
    h1 = q16(torch.relu(h1 + tens["diar.head.first_hidden_to_hidden.bias"]))
    spks = q16(h1 @ tens["diar.head.single_hidden_to_spks.weight"].T)

    # Speaker fusion: 8-frame sigmoid pool -> threshold -> LN(8) -> LN(D) + diar_kernel -> fusion.proj.
    p = torch.sigmoid(spks + tens["diar.head.single_hidden_to_spks.bias"])
    p80 = torch.zeros(t_enc, 8)
    for t in range(t_enc):
        s = t * 8
        valid = min(8, n_mel - s)
        p80[t] = p[s : s + valid].mean(0)
    binary = (p80 > 0.5).float()
    ln8 = ln(binary, tens["fusion.diar_norm.weight"], tens["fusion.diar_norm.bias"])
    v = ln(asr, tens["fusion.asr_norm.weight"], tens["fusion.asr_norm.bias"])
    fused = q16(v + ln8 @ tens["fusion.diar_kernel"])
    proj = q16(fused @ tens["fusion.proj.weight"].T)
    emb = proj + tens["fusion.proj.bias"]

    print(f"PEE embeddings: {tuple(emb.shape)}  speakers detected: {binary.sum(0).tolist()}")
    if args.out:
        emb.numpy().astype("<f4").tofile(args.out)
        print(f"wrote {args.out}")
    if args.compare:
        ref = torch.from_numpy(np.fromfile(args.compare, dtype=np.float32)).reshape(-1, emb.shape[1])
        if ref.shape[0] != emb.shape[0]:
            print(f"compare shape mismatch: got {tuple(ref.shape)}, expected {tuple(emb.shape)}", file=sys.stderr)
            sys.exit(1)
        diff = (emb - ref).abs()
        cos = torch.nn.functional.cosine_similarity(emb.flatten(), ref.flatten(), dim=0).item()
        row_min = torch.nn.functional.cosine_similarity(emb, ref, dim=1).min().item()
        print(f"compare: cosine={cos:.7f} row_min={row_min:.6f} max_abs={diff.max().item():.4e} mean_abs={diff.mean().item():.4e}")


if __name__ == "__main__":
    main()
