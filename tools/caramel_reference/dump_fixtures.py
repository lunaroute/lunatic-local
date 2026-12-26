#!/usr/bin/env python3
"""Dump golden fixtures for the Rust Caramel-2 engine from the MLX reference (`caramel.py`).

Runs the reference with injected noise (numpy seeds 697 + k instead of MLX's RNG) and
writes small `.npy` / `.json` files under `--out` that `crates/model/tests/caramel2_*.rs`
compare against. Output audio never lands in the fixtures beyond what the tests need.

Usage (weights from `hf download naklecha/caramel-2 ... --local-dir models/caramel-2`):

    python3 tools/caramel_reference/dump_fixtures.py --caramel-dir /tmp/caramel \
        --weights models/caramel-2 --out crates/model/tests/fixtures/caramel2

`--caramel-dir` holds `caramel.py` from https://huggingface.co/naklecha/caramel-2.
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

TOKEN_CASES = [
    ("Hey, um... I'm Caramel. This is actually my voice.", "normal"),
    ("I did. <p:500> I, um... I still can't believe it.", "normal"),
    ("Wait, hold on... you actually got the apartment?", "normal"),
    ("I can't believe you remembered.", "happy"),
    ("The meeting is at 3:30 pm on May 5th, 2026.", "serious"),
    ("Call me at 555-0199, extension 42.", "shout"),
    ("Let's see: a, b, c; one, two, three!", "excited"),
    ("Hmm, maybe. <p:200> Or maybe not.", "thinking"),
    ("She said \"hello\" and I said <p:900> nothing at all.", "normal"),
    ("It's 100% fine — naïve café, résumé, 10km.", "normal"),
]
MAIN_TEXT = "Wait, hold on... you actually got the apartment?"
MAIN_TONE = "normal"
STEPS = 16
SCHEDULE = "cosine125_180"
SEED = 697


def load_caramel(caramel_dir: Path):
    spec = importlib.util.spec_from_file_location("caramel", caramel_dir / "caramel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caramel-dir", type=Path, default=Path("/tmp/caramel"))
    ap.add_argument("--weights", type=Path, default=Path("models/caramel-2"))
    ap.add_argument("--out", type=Path, default=Path("crates/model/tests/fixtures/caramel2"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    import mlx.core as mx
    import mlx.nn as nn

    caramel = load_caramel(args.caramel_dir)
    manifest: dict = {"revision": "c9d3330b16626cbbf49339387c67386326aed792", "files": {}}

    def save(name: str, arr, dtype=None):
        arr = np.asarray(arr, dtype=dtype)
        np.save(out / f"{name}.npy", arr)
        manifest["files"][f"{name}.npy"] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        return arr

    def save_json(name: str, obj):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=1))
        manifest["files"][f"{name}.json"] = obj

    # Injected noise: numpy default_rng(seed) standard normal, cast like the reference.
    noise_log: dict[int, np.ndarray] = {}
    cur_seed = [None]
    mx_random_seed = mx.random.seed
    mx_random_normal = mx.random.normal

    def fake_seed(seed):
        cur_seed[0] = int(seed)
        return mx_random_seed(seed)

    def fake_normal(shape, dtype=mx.float32, **kw):
        if cur_seed[0] is None or dtype != mx.bfloat16:  # module initialisers and anything else
            return mx_random_normal(shape, dtype=dtype, **kw)
        rng = np.random.default_rng(cur_seed[0])
        a = rng.standard_normal(tuple(shape))
        noise_log[cur_seed[0]] = a.copy()
        return mx.array(a).astype(mx.bfloat16)

    mx.random.seed = fake_seed
    mx.random.normal = fake_normal

    engine = caramel.CaramelEngine(weights_dir=args.weights)
    m = engine.model
    f32 = lambda a: np.array(a.astype(mx.float32), dtype=np.float32)  # noqa: E731

    # 1. Token ids.
    save_json("tokens", {
        "cases": [
            {"text": text, "tone": tone,
             "prompt": f"({caramel.STYLES[tone]}){text}" if caramel.STYLES[tone] else text,
             "ids": engine.tokenizer.encode(f"({caramel.STYLES[tone]}){text}" if caramel.STYLES[tone] else text)}
            for text, tone in TOKEN_CASES
        ],
        "bos": caramel.BOS_ID, "audio_start": caramel.AUDIO_START_ID,
        "pauses": caramel.PAUSE_TOKENS,
    })

    # 2. Guidance schedules.
    sched = []
    for n in (7, 16):
        for name in caramel.SCHEDULES:
            t, w, zero = caramel._guidance_schedule(n, name)
            sched.append({"steps": n, "name": name, "t": save(f"sched_{n}_{name}_t", t).tolist(),
                          "dt": save(f"sched_{n}_{name}_dt", t[:-1] - t[1:]).tolist(),
                          "w": save(f"sched_{n}_{name}_w", w).tolist(), "zero": int(zero)})
    save_json("sched", {"schedules": sched})

    # 3. RoPE tables and the time embedding.
    lm_rope, local_rope = m.base_lm._rope, m.estimator.decoder._rope
    lm_rows = [0, 1, 2, 3, 61, 64]
    save("rope_lm_cos", f32(lm_rope.cos[lm_rows]))
    save("rope_lm_sin", f32(lm_rope.sin[lm_rows]))
    save("rope_local_cos", f32(local_rope.cos[0:11]))
    save("rope_local_sin", f32(local_rope.sin[0:11]))
    save_json("rope", {"lm_rows": lm_rows, "local_rows": list(range(11)),
                       "theta": engine.cfg["backbone"]["rope_theta"],
                       "short_factor": engine.cfg["backbone"]["rope_short_factor"],
                       "head_dim": engine.cfg["backbone"]["head_dim"],
                       "factor": float(math.sqrt(1.0))})
    save("time_emb", f32(mx.stack([m.estimator._sin_emb(0.0), m.estimator._sin_emb(1.0)])))

    # 4. Prefill for both voices, the first flow/autoregressive step and the full take.
    prefill_info = {}
    step_info = {}
    for vi, voice in enumerate(caramel.VOICES):
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = engine._prepare_prefix(
            MAIN_TEXT, voice, MAIN_TONE, SCHEDULE)
        ids = engine.tokenizer.encode(MAIN_TEXT)
        tag = f"prefill_{vi}"
        save(f"{tag}_lm_h", f32(lm_h[0]))
        save(f"{tag}_res_h", f32(res_h[0]))
        ref_len = int(engine.voices[voice]["bk"].shape[3])
        prefill_info[voice] = {"ref_len": ref_len, "prefix_len": int(prefix_len), "cap": int(cap),
                               "cache_len": int(cache_len), "text_ids": ids}
        if vi == 0:
            # Taps for localising residual-LM differences: prefill internals.
            m_ = engine.model
            v = engine.voices[voice]
            tok_mx = mx.array(np.array(ids + [caramel.AUDIO_START_ID], dtype=np.int32)[None, :], dtype=mx.int32)
            text_emb = m_.base_lm.embed_tokens(tok_mx)
            enc_out, _ = m_.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_len)
            res_in = m_.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
            res_blocks, _ = m_.residual_lm.layers[0](res_in, None, True, (v["rk"][0], v["rv"][0]))
            res_raw, _ = m_.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_len, )
            save("tap_enc_out", f32(enc_out[0]))
            save("tap_res_in", f32(res_in[0]))
            save("tap_res_layer0", f32(res_blocks[0]))
            save("tap_res_raw_last", f32(res_raw[0][-1]))
        if vi != 0:
            continue
        # First iteration of `_patches` with the injected noise, keeping intermediates.
        mx.eval(lm_h, res_h, prefix_cond, *caches)
        dts, ws, t_embs, zero = engine._get_schedule(STEPS, SCHEDULE)
        cur_seed[0] = SEED
        noise = fake_normal((cap, 1, engine.patch_size, engine.feat_dim), dtype=mx.bfloat16)
        mx.eval(noise, dts, ws, t_embs)
        step_info["cap"] = int(cap)
        save("step_noise", f32(noise[0][0]))
        mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
        both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
        cp = m.estimator.cond_proj(prefix_cond)
        both_cond = mx.concatenate([cp, cp], axis=0)
        x = noise[0]
        vel = m.estimator.velocity(x, both_mu, t_embs[zero], both_cond)
        save("step_velocity", f32(vel))
        save("step_mu", f32(mu[0]))
        save("step_cond", f32(cp[0]))
        save("step_t_emb", f32(t_embs[zero][0, 0]))
        flow_step = engine._get_flow_step(1)
        for j in range(zero, STEPS):
            x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
        pred = x
        mx.eval(pred)
        save("step_pred", f32(pred[0]))
        emb = m.enc_to_lm_proj(m.feat_encoder(pred[:, None, :, :]))
        # Taps: the LM step output and its FSQ codes, for parity diagnostics.
        import mlx.nn as nn
        pos0 = mx.array(prefix_len, dtype=mx.int32)
        nb = len(m.base_lm.layers)
        idx = mx.arange(cache_len, dtype=mx.int32)
        mask_tap = mx.where(idx <= pos0, mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16))[None, None, None, :]
        nlm_tap, _, _ = m.base_lm.step(emb, list(caches[:nb]), list(caches[nb:2 * nb]), pos0, mask_tap)
        codes_tap = mx.round(mx.tanh(m.fsq_layer.in_proj(nlm_tap)) * 9.0) / 9.0
        save("step_nlm", f32(nlm_tap[0]))
        save("step_codes", f32(codes_tap[0]))
        stop_logits = m.stop_head(nn.silu(m.stop_proj(lm_h)))[0].astype(mx.float32)
        ar_step = engine._get_ar_step(cache_len, 1)
        ar_out = ar_step(lm_h, pred, mx.array(prefix_len, dtype=mx.int32), *caches)
        stop, nlm_q, nres = ar_out[0], ar_out[1], ar_out[2]
        mx.eval(emb, stop, nlm_q, nres, stop_logits)
        save("step_emb", f32(emb[0]))
        save("step_nlmq", f32(nlm_q[0]))
        save("step_resh", f32(nres[0]))
        save("step_stoplogits", f32(stop_logits))
        step_info["stop_argmax"] = int(stop[0].item())
    save_json("prefill", {"text": MAIN_TEXT, "tone": MAIN_TONE, "voices": prefill_info, "step": step_info})

    # 5. Full take with injected noise (take 0, seed 697) and a second take (seed 698).
    takes = []
    wavs = []
    for k, seed in enumerate((SEED, SEED + 1)):
        seq = list(engine._patches(MAIN_TEXT, caramel.VOICES[0], seed, STEPS, MAIN_TONE, SCHEDULE))
        arr = mx.concatenate(seq, axis=1)
        stopped = len(seq) < prefill_info[caramel.VOICES[0]]["cap"]
        takes.append((f32(arr[0]), stopped))
        save(f"take{k}_noise", noise_log[seed][:, 0].astype(np.float32))
        save(f"take{k}_patches", takes[-1][0])
        wav = np.array(engine.vocoder.decode(arr), dtype=np.float32)
        wavs.append(wav)
        save(f"take{k}_wav", wav)
    save_json("takes", {"steps": STEPS, "schedule": SCHEDULE, "seeds": [SEED, SEED + 1],
                        "frames_per_patch": int(engine.patch_size),
                        "patches": [int(t[0].shape[0] // engine.patch_size) for t in takes],
                        "stopped": [t[1] for t in takes]})

    # 5b. Per-step stop logits and lm_h norms for take 0 (eager loop, injected noise), to trace
    #     the autoregressive feedback against the Rust engine.
    lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = engine._prepare_prefix(MAIN_TEXT, caramel.VOICES[0], MAIN_TONE, SCHEDULE)
    dts, ws, t_embs, zero = engine._get_schedule(STEPS, SCHEDULE)
    fs = engine._get_flow_step(1); ar = engine._get_ar_step(cache_len, 1)
    noise = mx.array(noise_log[SEED]).astype(mx.bfloat16)
    mx.eval(lm_h, res_h, prefix_cond, noise, dts, ws, t_embs, *caches)
    logits_trace, norms = [], []
    for i in range(cap):
        logits_trace.append(f32(m.stop_head(nn.silu(m.stop_proj(lm_h)))[0]).tolist())
        mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
        both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
        cp = m.estimator.cond_proj(prefix_cond); both_cond = mx.concatenate([cp, cp], axis=0)
        x = noise[i]
        for j in range(zero, STEPS): x = fs(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
        ar_out = ar(lm_h, x, mx.array(prefix_len + i, dtype=mx.int32), *caches)
        stop, lm_h, res_h, caches = ar_out[0], ar_out[1], ar_out[2], ar_out[3:]
        prefix_cond = x
        mx.eval(stop, lm_h, res_h, *caches)
        norms.append(float(mx.sqrt(mx.sum(lm_h.astype(mx.float32) ** 2))))
        if i > 2 and int(stop[0].item()) == 1: break
    save("take0_stoplogits", np.array(logits_trace, dtype=np.float32))
    save("take0_lmh_norms", np.array(norms, dtype=np.float32))
    save(f"take0_lmh", f32(lm_h[0]))

    # 6. Streaming vocoder path over take 0: two chunks (2 patches, then the rest).
    arr = mx.array(takes[0][0])[None]
    split_frames = min(2, takes[0][0].shape[0] // engine.patch_size) * engine.patch_size
    state = {}
    c1 = engine.vocoder.decode(arr[:, :split_frames], state)
    c2 = engine.vocoder.decode(arr[:, split_frames:], state) if split_frames < takes[0][0].shape[0] else np.zeros(0, np.float32)
    save("voc_stream1", c1)
    save("voc_stream2", c2)
    save_json("vocoder", {"split_patches": int(split_frames // engine.patch_size), "total_patches": int(takes[0][0].shape[0] // engine.patch_size),
                          "rate": caramel.SAMPLE_RATE})

    # 7. Reference scorer components on the two takes.
    cands = [(takes[k][0], wavs[k], takes[k][1]) for k in range(2)]
    ref_vec = np.array(engine.voices[caramel.VOICES[0]]["vec"], dtype=np.float32)
    save_json("score", {"components": score_components(caramel, cands, ref_vec),
                        "best": int(caramel._score_candidates(cands, ref_vec, caramel.SAMPLE_RATE)),
                        "ref_vec": ref_vec.tolist()})

    # 8. Mastering chain and scipy filter fixtures.
    master_in = wavs[0].astype(np.float64)
    master_out = caramel._master_audio(wavs[0], caramel.SAMPLE_RATE)
    save("master_in", master_in, dtype=np.float64)
    save("master_out", master_out.astype(np.float64), dtype=np.float64)
    save_json("master_filters", filter_fixtures(master_in))

    save_json("manifest", manifest)
    print(f"wrote {len(manifest['files'])} files to {out}")
    return 0


def score_components(caramel, candidates, ref_vec):
    """The per-candidate components of `caramel._score_candidates`, verbatim, for the fixture."""
    import scipy.signal as signal
    sr = caramel.SAMPLE_RATE
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)
    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, lag_lo, lag_hi, fry_lag = int(0.030 * sr), int(0.010 * sr), int(sr / 400), int(sr / 65), int(sr / 79)
    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))
    out = []
    for patches_np, wav, stopped in candidates:
        dur = len(wav) / sr
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=(band.strides[0] * hop, band.strides[0]))
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=4096, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=4096, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5
        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        out.append({"hnr": hnr, "fry_frac": fry_frac, "bleed": bleed, "bleed_pen": bleed_pen, "sim": sim,
                    "dur_dev": dur_dev, "stop_pen": stop_pen, "score": score, "dur": dur, "n_frames": int(n_f),
                    "voiced_frames": int(len(voiced))})
    return out


def filter_fixtures(x64):
    import scipy.ndimage as ndimage
    import scipy.signal as signal
    import pyloudnorm as pyln
    sr = 48000
    out = {"sos_voice": signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos").tolist(),
           "sos_mid": signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos").tolist(),
           "sos_highpass": signal.butter(2, 72, btype="highpass", fs=sr, output="sos").tolist()}
    w = 2.0 * math.pi * 2700.0 / sr
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    out["presence_b"] = [1.0 + alpha * a, mid, 1.0 - alpha * a]
    out["presence_a"] = [1.0 + alpha / a, mid, 1.0 - alpha / a]
    imp = np.zeros(8)
    imp[0] = 1.0
    out["sosfilt_impulse"] = {k: signal.sosfilt(np.array(v), imp).tolist() for k, v in
                              out.items() if k.startswith("sos_")}
    out["presence_impulse"] = signal.lfilter(out["presence_b"], out["presence_a"], imp).tolist()
    padded = np.pad(x64, (0, max(0, round(sr * 0.4) - len(x64))))
    out["master_in_lufs"] = float(pyln.Meter(sr).integrated_loudness(padded))
    t = np.arange(sr * 10) / sr
    sine = (np.sin(2 * np.pi * 997.0 * t) * 10 ** (-23.0 / 20.0)).astype(np.float64)
    out["sine_23dbfs_lufs"] = float(pyln.Meter(sr).integrated_loudness(sine))
    rng = np.random.default_rng(0)
    r = rng.standard_normal(200)
    out["minfilt_in"] = r.tolist()
    out["minfilt_out"] = ndimage.minimum_filter1d(r, 45, origin=10, mode="nearest").tolist()
    r2 = np.abs(rng.standard_normal(200)) - 0.5
    out["gauss_in"] = r2.tolist()
    out["gauss_out"] = ndimage.gaussian_filter1d(r2, 4, truncate=2.5, mode="nearest").tolist()
    return out


if __name__ == "__main__":
    sys.exit(main())
