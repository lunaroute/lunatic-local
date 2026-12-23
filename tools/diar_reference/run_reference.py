#!/usr/bin/env python3
"""Run nvidia/Nemotron-3-Diarization through Hugging Face Transformers, offline, on one WAV file.

The model runs through its own `forward` (offline mode: chunks of 340 encoder frames, look-ahead 40, FIFO 40,
speaker cache 264, update period 300). To record or replay the speaker cache, the speaker-cache class the forward
instantiates is swapped for a subclass for the duration of the call; the model code itself is not copied.

Outputs:
  --out FILE.npz          probs [T, 8] (sigmoid, one row per 10 ms), frame_s, offset_s, and run metadata.
  --dump-steps FILE.npz   per offline step: what the step attended to (the source encoder frame of every
                          speaker-cache and FIFO row, -1 for the silence embedding), the frames the compression
                          kept, the step's 10 ms logits and its 80 ms pooled probabilities. A port can be
                          teacher-forced from it (see --teacher-force).
  --teacher-force FILE.npz  replay a --dump-steps file: every step attends to the dumped cache and FIFO rows,
                          gathered from this run's own embeddings, instead of this run's own cache.

Examples:
  run_reference.py --model-dir ~/Models/asr/nemotron-3-diarization talk.wav --out talk.f32.npz
  run_reference.py --model-dir DIR talk.wav --device mps --dtype f16 --q8-weights --out talk.q8.npz
  run_reference.py --model-dir DIR clip.wav --dump-steps clip.steps.npz --out clip.npz
  run_reference.py --model-dir DIR clip.wav --dtype f16 --device mps --teacher-force clip.steps.npz \
      --dump-steps clip.f16tf.steps.npz
"""

import argparse
import contextlib
import json
import os
import resource
import sys
import time

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from transformers.models.nemotron3_diarization import modeling_nemotron3_diarization as modeling

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
SAMPLE_RATE = 16000


def load_audio(path, start_s=0.0, duration_s=None):
    info = sf.info(path)
    if info.samplerate != SAMPLE_RATE:
        sys.exit(f"{path}: sample rate {info.samplerate}, expected {SAMPLE_RATE} (convert with ffmpeg -ar 16000 -ac 1)")
    start = int(round(start_s * SAMPLE_RATE))
    stop = None if duration_s is None else start + int(round(duration_s * SAMPLE_RATE))
    audio, _ = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=True)
    return audio.mean(axis=1)


def q8_0_roundtrip(weight):
    """Quantize to GGML q8_0 and back: blocks of 32 along the input dimension, one f16 scale max|x|/127 per block,
    int8 codes round(x / scale). Mirrors `quantize_row_q8_0_ref`."""
    x = weight.detach().float().reshape(-1, 32)
    scale = x.abs().amax(dim=1, keepdim=True) / 127.0
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    codes = (x * inv).round().clamp(-127, 127)
    return (codes * scale.half().float()).reshape(weight.shape).to(weight.dtype)


def apply_q8_weights(model):
    names = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 2:
                if param.shape[1] % 32:
                    sys.exit(f"{name}: input dimension {param.shape[1]} is not a multiple of 32")
                param.copy_(q8_0_roundtrip(param))
                names.append(name)
    return names


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


class _StepRecorder:
    """Per-step record shared by the tracing and replaying caches."""

    def __init__(self):
        self.steps = []

    def record(self, **fields):
        self.steps.append({k: (v.detach().float().cpu().numpy() if torch.is_tensor(v) else v) for k, v in fields.items()})

    def save(self, path, extra=None):
        arrays = {"num_steps": np.array(len(self.steps))}
        for i, step in enumerate(self.steps):
            for key, value in step.items():
                arrays[f"step{i:05d}_{key}"] = np.asarray(value)
        for key, value in (extra or {}).items():
            arrays[key] = np.asarray(value)
        np.savez_compressed(path, **arrays)


def make_tracing_cache(recorder, inputs_embeds, silence_embeds, check_provenance):
    """Speaker cache that behaves exactly like the reference one and records, per step, the source encoder frame of
    every cache and FIFO row."""

    class TracingSpeakerCache(modeling.Nemotron3DiarizationSpeakerCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cache_src = torch.empty(0, dtype=torch.long)
            self.fifo_src = torch.empty(0, dtype=torch.long)
            self.next_chunk_start = 0
            self.last_kept = None

        def get_embeds(self, chunk_embeds):
            embeds = super().get_embeds(chunk_embeds)
            if check_provenance:
                expected = gather_rows(inputs_embeds, silence_embeds, torch.cat([self.cache_src, self.fifo_src]))
                if not torch.equal(expected.to(embeds.device), embeds[0]):
                    raise RuntimeError("speaker-cache provenance tracking disagrees with the cache contents")
            return embeds

        def _compress(self, embeds, probs, silence_embeds_arg):
            # Let the reference compression also carry each row's index, in two extra channels small enough to be
            # exact in f16 and bf16 (hi = index // 128, lo = index % 128; -1 marks the silence row).
            num_frames = embeds.shape[1]
            index = torch.arange(num_frames, device=embeds.device)
            tagged = torch.cat([embeds, torch.stack([index // 128, index % 128], dim=-1)[None].to(embeds)], dim=-1)
            tagged_silence = torch.cat([silence_embeds_arg.to(embeds), embeds.new_tensor([-1.0, -1.0])])
            kept_embeds, kept_probs = super()._compress(tagged, probs, tagged_silence)
            hi, lo = kept_embeds[0, :, -2].round().long(), kept_embeds[0, :, -1].round().long()
            self.last_kept = torch.where(hi < 0, num_frames, hi * 128 + lo).cpu()
            return kept_embeds[..., :-2], kept_probs

        def update(self, chunk_input_embeds, chunk_logits, silence_embeds_arg, num_chunk_frames, mask=None,
                   num_lookback_frames=0):
            if num_lookback_frames:
                raise RuntimeError("offline mode with look-back frames is not supported by the tracer")
            n_cache, n_fifo = self.num_cache_frames, self.num_fifo_frames
            cache_src_before, fifo_src_before = self.cache_src, self.fifo_src
            chunk_src = torch.arange(self.next_chunk_start, self.next_chunk_start + num_chunk_frames)
            fifo_src = torch.cat([self.fifo_src, chunk_src])
            num_popped = self._num_popped_frames(len(fifo_src))
            self.last_kept = None
            super().update(chunk_input_embeds, chunk_logits, silence_embeds_arg, num_chunk_frames, mask,
                           num_lookback_frames)
            if num_popped:
                candidates = torch.cat([self.cache_src, fifo_src[:num_popped]])
                fifo_src = fifo_src[num_popped:]
                if self.last_kept is not None:
                    candidates = torch.cat([candidates, torch.tensor([-1])])[self.last_kept]
                self.cache_src = candidates
            self.fifo_src = fifo_src
            if len(self.cache_src) != self.num_cache_frames or len(self.fifo_src) != self.num_fifo_frames:
                raise RuntimeError("speaker-cache provenance tracking lost count of the cache")
            recorder.record(
                chunk_start=self.next_chunk_start,
                num_chunk_frames=num_chunk_frames,
                num_input_frames=chunk_input_embeds.shape[1],
                num_cache_frames=n_cache,
                num_fifo_frames=n_fifo,
                cache_src=cache_src_before.numpy().astype(np.int32),
                fifo_src=fifo_src_before.numpy().astype(np.int32),
                compressed=self.last_kept is not None,
                kept=(self.last_kept.numpy().astype(np.int32) if self.last_kept is not None else np.zeros(0, np.int32)),
                cache_src_after=self.cache_src.numpy().astype(np.int32),
                logits10=chunk_logits[0],
                probs80=self._pool_probs(chunk_logits, mask)[0],
            )
            self.next_chunk_start += num_chunk_frames

    return TracingSpeakerCache


def gather_rows(inputs_embeds, silence_embeds, src):
    """Rows of `inputs_embeds[0]` by source encoder frame; -1 selects the silence embedding."""
    rows = inputs_embeds[0].index_select(0, src.clamp(min=0).to(inputs_embeds.device))
    is_silence = (src < 0).to(inputs_embeds.device)[:, None]
    return torch.where(is_silence, silence_embeds.to(rows)[None, :], rows)


def make_replaying_cache(recorder, dump, inputs_embeds, silence_embeds):
    """Speaker cache that ignores its own state and returns, at step i, the cache and FIFO rows of step i of a
    --dump-steps file, gathered from this run's embeddings (teacher forcing)."""

    class ReplayingSpeakerCache(modeling.Nemotron3DiarizationSpeakerCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.step = 0

        def get_embeds(self, chunk_embeds):
            src = np.concatenate([dump[f"step{self.step:05d}_cache_src"], dump[f"step{self.step:05d}_fifo_src"]])
            return gather_rows(inputs_embeds, silence_embeds, torch.from_numpy(src).long())[None]

        def update(self, chunk_input_embeds, chunk_logits, silence_embeds_arg, num_chunk_frames, mask=None,
                   num_lookback_frames=0):
            prefix = f"step{self.step:05d}_"
            recorder.record(
                chunk_start=int(dump[prefix + "chunk_start"]),
                num_chunk_frames=num_chunk_frames,
                num_input_frames=chunk_input_embeds.shape[1],
                num_cache_frames=len(dump[prefix + "cache_src"]),
                num_fifo_frames=len(dump[prefix + "fifo_src"]),
                cache_src=dump[prefix + "cache_src"],
                fifo_src=dump[prefix + "fifo_src"],
                logits10=chunk_logits[0],
                probs80=self._pool_probs(chunk_logits, mask)[0],
            )
            self.step += 1

    return ReplayingSpeakerCache


@contextlib.contextmanager
def speaker_cache_class(cls):
    original = modeling.Nemotron3DiarizationSpeakerCache
    modeling.Nemotron3DiarizationSpeakerCache = cls
    try:
        yield
    finally:
        modeling.Nemotron3DiarizationSpeakerCache = original


def install_activation_stats(model):
    """Max |value| per layer of the residual stream and of every projection output, to judge f16 overflow risk
    (f16 max 65504). Also an upper bound on the attention logits, max ||q|| * max ||k|| / sqrt(head_dim) per head."""
    stats = {}

    def keep_max(key, value):
        stats[key] = max(stats.get(key, 0.0), float(value))

    def hook(key):
        def fn(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            keep_max(key, out.detach().abs().max())
            if key.endswith(".q_proj") or key.endswith(".k_proj"):
                norms = out.detach().float().view(*out.shape[:-1], -1, 64).norm(dim=-1).max()
                keep_max(key + ".head_norm", norms)
        return fn

    tower = model.model.audio_tower
    tower.embedder.register_forward_hook(hook("embedder"))
    tower.input_layer_norm.register_forward_hook(hook("input_layer_norm"))
    for i, layer in enumerate(tower.layers):
        layer.register_forward_hook(hook(f"layer{i:02d}.out"))
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(layer.self_attn, name).register_forward_hook(hook(f"layer{i:02d}.{name}"))
        layer.mlp.fc1.register_forward_hook(hook(f"layer{i:02d}.fc1"))
        layer.mlp.fc2.register_forward_hook(hook(f"layer{i:02d}.fc2"))
    tower.layer_norm.register_forward_hook(hook("final_layer_norm"))
    model.model.proj.register_forward_hook(hook("proj"))
    model.model.upsampler.register_forward_hook(hook("upsampler"))
    model.classifier.dense.register_forward_hook(hook("classifier.dense"))
    model.classifier.out_proj.register_forward_hook(hook("classifier.out_proj"))
    return stats


def finish_activation_stats(stats):
    for i in range(31):
        q, k = stats.get(f"layer{i:02d}.q_proj.head_norm"), stats.get(f"layer{i:02d}.k_proj.head_norm")
        if q is not None and k is not None:
            stats[f"layer{i:02d}.attn_logit_bound"] = q * k / 8.0
    return stats


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", help="16 kHz WAV (multi-channel is averaged to mono)")
    parser.add_argument("--model-dir", default=os.environ.get("NEMOTRON_DIAR_DIR"),
                        help="checkpoint directory (config.json, model.safetensors, processor_config.json); "
                             "default $NEMOTRON_DIAR_DIR")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="f32")
    parser.add_argument("--q8-weights", action="store_true",
                        help="round-trip every 2-D weight through GGML q8_0 before casting to --dtype")
    parser.add_argument("--start", type=float, default=0.0, help="excerpt start, seconds")
    parser.add_argument("--duration", type=float, help="excerpt length, seconds (default: to the end)")
    parser.add_argument("--threads", type=int, help="torch CPU threads")
    parser.add_argument("--out", help="write probabilities (10 ms) to this .npz")
    parser.add_argument("--dump-steps", help="write the per-step record to this .npz")
    parser.add_argument("--dump-mel", action="store_true", help="also store the log-mel input in --dump-steps")
    parser.add_argument("--teacher-force", help="replay the cache and FIFO of this --dump-steps file")
    parser.add_argument("--activation-stats", help="write max |activation| per layer to this .json")
    parser.add_argument("--verify", action="store_true",
                        help="with --dump-steps: check that tracing changed nothing (a second, untraced forward "
                             "must give identical logits) and that the tracked rows match the cache exactly")
    args = parser.parse_args()
    if not args.model_dir:
        parser.error("--model-dir or $NEMOTRON_DIAR_DIR is required")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.dtype != "f32" and args.device == "cpu":
        print("note: f16/bf16 on CPU is slow in PyTorch; --device mps is the usual choice", file=sys.stderr)
    if args.teacher_force and args.verify:
        parser.error("--verify applies to a free-running run, not to --teacher-force")

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = AutoModelForAudioFrameClassification.from_pretrained(args.model_dir, dtype=torch.float32)
    q8_names = apply_q8_weights(model) if args.q8_weights else []
    model = model.to(device=args.device, dtype=DTYPES[args.dtype]).eval()
    t_load = time.perf_counter() - t0

    audio = load_audio(args.wav, args.start, args.duration)
    audio_s = len(audio) / SAMPLE_RATE
    t0 = time.perf_counter()
    inputs = processor(audio, sampling_rate=SAMPLE_RATE).to(args.device, dtype=model.dtype)
    sync(args.device)
    t_features = time.perf_counter() - t0

    act_stats = install_activation_stats(model) if args.activation_stats else None
    recorder = _StepRecorder()
    cache_cls = None
    if args.dump_steps or args.teacher_force:
        inputs_embeds = model.model.audio_tower.embedder(inputs["input_features"])
        if args.teacher_force:
            dump = np.load(args.teacher_force)
            cache_cls = make_replaying_cache(recorder, dump, inputs_embeds, model.silence_embeds)
        else:
            cache_cls = make_tracing_cache(recorder, inputs_embeds, model.silence_embeds, check_provenance=args.verify)

    t0 = time.perf_counter()
    with speaker_cache_class(cache_cls) if cache_cls else contextlib.nullcontext():
        logits = model(**inputs).logits
    sync(args.device)
    t_model = time.perf_counter() - t0
    probs = logits[0].float().sigmoid().cpu().numpy()

    verified = None
    if args.verify and args.dump_steps:
        plain = model(**inputs).logits
        verified = bool(torch.equal(plain, logits))
        if not verified:
            sys.exit("--verify: traced and untraced forwards differ")

    mps_mb = torch.mps.driver_allocated_memory() / 2**20 if args.device == "mps" else None
    meta = {
        "wav": os.path.abspath(args.wav), "offset_s": args.start, "audio_s": audio_s,
        "device": args.device, "dtype": args.dtype, "q8_weights": args.q8_weights,
        "teacher_force": args.teacher_force, "load_s": t_load, "features_s": t_features, "model_s": t_model,
        "rtfx": audio_s / (t_features + t_model), "peak_rss_mb": peak_rss_mb(), "mps_driver_mb_end": mps_mb,
        "torch": torch.__version__, "threads": torch.get_num_threads(), "verified": verified,
        "q8_tensors": len(q8_names),
    }
    if args.out:
        np.savez_compressed(args.out, probs=probs, frame_s=0.01, offset_s=args.start, meta=json.dumps(meta))
    if args.dump_steps:
        extra = {"meta": json.dumps(meta), "probs": probs}
        if args.dump_mel:
            extra["mel"] = inputs["input_features"][0].float().cpu().numpy()
        recorder.save(args.dump_steps, extra)
    if act_stats is not None:
        with open(args.activation_stats, "w") as f:
            json.dump(finish_activation_stats(act_stats), f, indent=1, sort_keys=True)

    print(f"audio {audio_s:.1f} s  load {t_load:.1f} s  features {t_features:.2f} s  model {t_model:.2f} s  "
          f"RTFx {meta['rtfx']:.1f}  peak RSS {meta['peak_rss_mb']:.0f} MB"
          + (f"  MPS driver {mps_mb:.0f} MB" if mps_mb is not None else "")
          + (f"  steps {len(recorder.steps)}" if recorder.steps else "")
          + (f"  verified {verified}" if verified is not None else ""))
    active = (probs > 0.5).sum(axis=0) * 0.01
    print("speech seconds per slot at 0.5: " + "  ".join(f"{i}:{s:.1f}" for i, s in enumerate(active)))


if __name__ == "__main__":
    main()
