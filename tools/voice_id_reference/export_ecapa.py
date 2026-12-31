#!/usr/bin/env python3
"""Export `speechbrain/spkrec-ecapa-voxceleb` to lunatic-local's `ecapa_tdnn_speaker` checkpoint.

Offline tool (never a runtime dependency). Downloads the pinned upstream revision, copies every
`embedding_model.ckpt` tensor verbatim (exact SpeechBrain names, F32; `num_batches_tracked`
stays I64) plus `mean_var_norm_emb.{glob_mean,glob_std}` into `model.safetensors`, computes the
file's SHA-256, and writes `config.json`. Given `--fixture-wav` it also runs upstream SpeechBrain
on that clip and writes golden Rust-parity fixtures.

Output checkpoint directory (`--out-dir`):
  config.json        `model_type = "ecapa_tdnn_speaker"`, architecture, fbank, weights_sha256
  model.safetensors  tensor schema documented in crates/model/src/speaker_embedding/mod.rs

Fixture directory (`--fixture-out`, when `--fixture-wav` is passed):
  config.json, model.safetensors  copies of the exported files
  audio.wav                       16 kHz mono IEEE-float WAV of the exact fixture PCM
  fbank.npy                       `mean_var_norm(Fbank(pcm))` [T, 80] F32 (post sentence norm)
                                  == `FbankFrontend::extract`
  raw_emb.npy                     `embedding_model(feats)` [192] F32 (before mean_var_norm_emb)
  norm_emb.npy                    L2-normalized `mean_var_norm_emb(raw_emb)` [192] F32
                                  == `EcapaTdnn::embed_16k`

The fixture WAV must already be 16 kHz mono (upstream SpeechBrain does no resampling; lunatic-local
decodes `audio.wav` without resampling so both sides see identical samples).

Examples:
  export_ecapa.py --out-dir models/spkrec-ecapa-voxceleb
  export_ecapa.py --out-dir models/spkrec-ecapa-voxceleb \
      --fixture-wav clip16k.wav --fixture-out /tmp/voice-id-ref
"""

import argparse
import hashlib
import json
import os
import shutil

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

MODEL_TYPE = "ecapa_tdnn_speaker"
FRONTEND_VERSION = 1
UPSTREAM_REPO = "speechbrain/spkrec-ecapa-voxceleb"
UPSTREAM_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"

# Architecture of `embedding_model.ckpt` at UPSTREAM_REVISION (from upstream hyperparams.yaml);
# every value except `dilations` is re-derived from the tensor shapes and asserted equal.
CHANNELS = [1024, 1024, 1024, 1024, 3072]
KERNEL_SIZES = [5, 3, 3, 3, 1]
DILATIONS = [1, 2, 3, 4, 1]
RES2NET_SCALE = 8
SE_CHANNELS = 128
ATTENTION_CHANNELS = 128
EMBEDDING_DIM = 192
GLOBAL_CONTEXT = True

FBANK = {
    "sample_rate": 16000,
    "n_mels": 80,
    "n_fft": 400,
    "win_length": 400,
    "hop_length": 160,
    "f_min": 0.0,
    "f_max": 8000.0,
    "deltas": False,
    "norm_type": "sentence",
    "std_norm": False,
}

# Milestone D calibrated operating point (see recipes/voice-id/README.md#6-calibration-milestone-d):
# Validated on LibriSpeech (dev/test-clean + dev/test-other, 146 speakers, 10,751-10,977 probes)
# and AMI Meeting Corpus (12 held-out meetings, 47 diarized tracks, N=50 gallery):
#   - 1:1 EER 0.830% (3-clip centroid) / 1.342% (1-clip)
#   - Open-set 1:N at N=50: false-ID 0.679% (3-clip, 94.32% recall) / 0.368% (1-clip, 87.72% recall),
#     0.000% wrong-ID, 95.5% probe coverage
#   - AMI diarized N=50: 47/47 (100.0%) accuracy (3-clip) / 44/47 (93.6%) (1-clip), 0/47 LOTO false-ID
# For larger galleries (N >= 100), pass tighter accept_threshold overrides (e.g. 0.55).
OPERATING_POINT = {
    "accept_threshold": 0.50,
    "ambiguity_margin": 0.10,
    "min_speech_ms": 1000,
    "overlap_threshold": 0.3,
}

REQUIRED_TENSORS = [
    "blocks.0.conv.conv.weight",
    "blocks.0.norm.norm.weight",
    "blocks.1.tdnn1.conv.conv.weight",
    "blocks.1.res2net_block.blocks.0.conv.conv.weight",
    "blocks.1.se_block.conv1.conv.weight",
    "blocks.3.tdnn2.conv.conv.weight",
    "mfa.conv.conv.weight",
    "asp.tdnn.conv.conv.weight",
    "asp.conv.conv.weight",
    "asp_bn.norm.weight",
    "fc.conv.weight",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ckpt(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if hasattr(obj, "state_dict"):
        obj = obj.state_dict()
    if not isinstance(obj, dict):
        raise SystemExit(f"{path}: unexpected checkpoint type {type(obj).__name__}")
    return obj


def build_tensors(emb_sd, norm_sd):
    missing = [k for k in REQUIRED_TENSORS if k not in emb_sd]
    if missing:
        raise SystemExit(f"embedding_model.ckpt missing tensors: {missing}")
    for key in ("glob_mean", "glob_std"):
        if key not in norm_sd:
            raise SystemExit(f"mean_var_norm_emb.ckpt missing {key}")

    tensors = {}
    for key in sorted(emb_sd):
        v = emb_sd[key].detach().cpu()
        if v.is_floating_point():
            tensors[key] = v.to(torch.float32).contiguous()
        elif v.dtype in (torch.int64, torch.int32):
            tensors[key] = v.to(torch.int64).contiguous()
        else:
            raise SystemExit(f"{key}: unsupported dtype {v.dtype}")
    for key in ("glob_mean", "glob_std"):
        tensors[f"mean_var_norm_emb.{key}"] = (
            norm_sd[key].detach().cpu().to(torch.float32).contiguous()
        )
    return tensors


def derive_arch(emb_sd):
    """Re-derive architecture from tensor shapes and assert it matches the pinned checkpoint."""
    g = lambda key: list(emb_sd[key].shape)
    channels = [
        g("blocks.0.conv.conv.weight")[0],
        g("blocks.1.tdnn1.conv.conv.weight")[0],
        g("blocks.2.tdnn1.conv.conv.weight")[0],
        g("blocks.3.tdnn1.conv.conv.weight")[0],
        g("mfa.conv.conv.weight")[0],
    ]
    kernel_sizes = [
        g("blocks.0.conv.conv.weight")[2],
        g("blocks.1.res2net_block.blocks.0.conv.conv.weight")[2],
        g("blocks.2.res2net_block.blocks.0.conv.conv.weight")[2],
        g("blocks.3.res2net_block.blocks.0.conv.conv.weight")[2],
        g("mfa.conv.conv.weight")[2],
    ]
    res2net_scale = channels[1] // g("blocks.1.res2net_block.blocks.0.conv.conv.weight")[0]
    se_channels = g("blocks.1.se_block.conv1.conv.weight")[0]
    attention_channels = g("asp.tdnn.conv.conv.weight")[0]
    embedding_dim = g("fc.conv.weight")[0]
    arch = {
        "n_mels": g("blocks.0.conv.conv.weight")[1],
        "channels": channels,
        "kernel_sizes": kernel_sizes,
        "dilations": DILATIONS,
        "res2net_scale": res2net_scale,
        "se_channels": se_channels,
        "attention_channels": attention_channels,
        "embedding_dim": embedding_dim,
        "global_context": GLOBAL_CONTEXT,
    }
    expected = {
        "n_mels": FBANK["n_mels"],
        "channels": CHANNELS,
        "kernel_sizes": KERNEL_SIZES,
        "dilations": DILATIONS,
        "res2net_scale": RES2NET_SCALE,
        "se_channels": SE_CHANNELS,
        "attention_channels": ATTENTION_CHANNELS,
        "embedding_dim": EMBEDDING_DIM,
        "global_context": GLOBAL_CONTEXT,
    }
    if arch != expected:
        raise SystemExit(f"checkpoint architecture drift: derived {arch} != expected {expected}")
    return arch


def export(out_dir, revision):
    emb_path = hf_hub_download(UPSTREAM_REPO, "embedding_model.ckpt", revision=revision)
    norm_path = hf_hub_download(UPSTREAM_REPO, "mean_var_norm_emb.ckpt", revision=revision)
    emb_sd = load_ckpt(emb_path)
    norm_sd = load_ckpt(norm_path)
    arch = derive_arch(emb_sd)
    tensors = build_tensors(emb_sd, norm_sd)

    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.safetensors")
    tmp = model_path + ".tmp"
    save_file(tensors, tmp, metadata={"format": "pt"})
    os.replace(tmp, model_path)
    weights_sha256 = sha256_file(model_path)

    config = {
        "model_type": MODEL_TYPE,
        "frontend_version": FRONTEND_VERSION,
        "embedding_dim": arch["embedding_dim"],
        "n_mels": arch["n_mels"],
        "channels": arch["channels"],
        "kernel_sizes": arch["kernel_sizes"],
        "dilations": arch["dilations"],
        "res2net_scale": arch["res2net_scale"],
        "se_channels": arch["se_channels"],
        "attention_channels": arch["attention_channels"],
        "global_context": arch["global_context"],
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": revision,
        "weights_sha256": weights_sha256,
        "fbank": dict(FBANK, n_mels=arch["n_mels"]),
    }
    if OPERATING_POINT is not None:
        config["operating_point"] = OPERATING_POINT
    cfg_path = os.path.join(out_dir, "config.json")
    tmp = cfg_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    os.replace(tmp, cfg_path)

    model_key = f"{MODEL_TYPE}:v{FRONTEND_VERSION}:{arch['embedding_dim']}:{weights_sha256[:16]}"
    print(f"wrote {model_path} ({len(tensors)} tensors, sha256 {weights_sha256})")
    print(f"wrote {cfg_path} (model_key {model_key})")
    return config


def write_fixtures(out_dir, revision, fixture_wav, fixture_out):
    try:
        import soundfile as sf
        import speechbrain
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization
    except ImportError as e:
        raise SystemExit(
            f"--fixture-wav needs torch, soundfile and speechbrain installed: {e}"
        )

    pcm, sr = sf.read(fixture_wav, dtype="float32", always_2d=False)
    if pcm.ndim != 1 or sr != FBANK["sample_rate"]:
        raise SystemExit(
            f"{fixture_wav}: need 16 kHz mono PCM, got {sr} Hz with shape {pcm.shape}"
        )

    emb_path = hf_hub_download(UPSTREAM_REPO, "embedding_model.ckpt", revision=revision)
    norm_path = hf_hub_download(UPSTREAM_REPO, "mean_var_norm_emb.ckpt", revision=revision)
    emb_sd = load_ckpt(emb_path)
    norm_sd = load_ckpt(norm_path)

    fbank = Fbank(n_mels=FBANK["n_mels"])
    mvn = InputNormalization(norm_type=FBANK["norm_type"], std_norm=FBANK["std_norm"])
    mvn_emb = InputNormalization(norm_type="global", std_norm=False)
    emb_model = ECAPA_TDNN(
        input_size=FBANK["n_mels"],
        channels=CHANNELS,
        kernel_sizes=KERNEL_SIZES,
        dilations=DILATIONS,
        attention_channels=ATTENTION_CHANNELS,
        res2net_scale=RES2NET_SCALE,
        se_channels=SE_CHANNELS,
        global_context=GLOBAL_CONTEXT,
        lin_neurons=EMBEDDING_DIM,
    )
    # strict load proves the reconstructed upstream model matches the exported state dict 1:1.
    emb_model.load_state_dict(emb_sd, strict=True)
    emb_model.eval()
    mvn_emb.eval()
    mvn_emb.glob_mean = norm_sd["glob_mean"].float().cpu()
    mvn_emb.glob_std = norm_sd["glob_std"].float().cpu()
    # `count` is absent in some upstream/state_dict exports and unused in eval mode.
    if "count" in norm_sd:
        mvn_emb.count = int(torch.as_tensor(norm_sd["count"]).item())

    wav = torch.from_numpy(np.ascontiguousarray(pcm)).float().unsqueeze(0)
    lengths = torch.ones(1)
    with torch.no_grad():
        feats = mvn(fbank(wav), lengths)
        raw_emb = emb_model(feats, lengths)
        normed = mvn_emb(raw_emb, lengths)
        norm_emb = torch.nn.functional.normalize(normed.reshape(-1), dim=-1)
    fbank_np = feats[0].numpy().astype(np.float32)
    raw_np = raw_emb.reshape(-1).numpy().astype(np.float32)
    norm_np = norm_emb.numpy().astype(np.float32)
    if not (np.isfinite(fbank_np).all() and np.isfinite(raw_np).all() and np.isfinite(norm_np).all()):
        raise SystemExit("upstream SpeechBrain produced non-finite fixtures")

    os.makedirs(fixture_out, exist_ok=True)
    for name in ("config.json", "model.safetensors"):
        src = os.path.join(out_dir, name)
        dst = os.path.join(fixture_out, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
    audio_path = os.path.join(fixture_out, "audio.wav")
    sf.write(audio_path, pcm, FBANK["sample_rate"], subtype="FLOAT", format="WAV")
    np.save(os.path.join(fixture_out, "fbank.npy"), fbank_np)
    np.save(os.path.join(fixture_out, "raw_emb.npy"), raw_np)
    np.save(os.path.join(fixture_out, "norm_emb.npy"), norm_np)
    print(
        f"wrote fixtures in {fixture_out}: fbank {fbank_np.shape} "
        f"[{fbank_np.min():.3f}, {fbank_np.max():.3f}], norm_emb dim {norm_np.shape[0]} "
        f"|v|={float(np.linalg.norm(norm_np)):.6f} "
        f"(speechbrain {getattr(speechbrain, '__version__', 'unknown')})"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-dir", required=True, help="speaker checkpoint directory to write")
    parser.add_argument(
        "--revision",
        default=UPSTREAM_REVISION,
        help=f"speechbrain/spkrec-ecapa-voxceleb revision (default {UPSTREAM_REVISION})",
    )
    parser.add_argument("--fixture-wav", help="16 kHz mono WAV to emit golden fixtures for")
    parser.add_argument("--fixture-out", help="directory for golden Rust-parity fixtures")
    args = parser.parse_args()
    if bool(args.fixture_wav) != bool(args.fixture_out):
        parser.error("--fixture-wav and --fixture-out must be given together")

    export(args.out_dir, args.revision)
    if args.fixture_wav:
        write_fixtures(args.out_dir, args.revision, args.fixture_wav, args.fixture_out)


if __name__ == "__main__":
    main()
