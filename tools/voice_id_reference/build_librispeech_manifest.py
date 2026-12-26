#!/usr/bin/env python3
"""Build a `tools/voice_id_reference/eval_voice_id.py` speaker manifest from a LibriSpeech
directory tree (offline tool; never a runtime dependency).

LibriSpeech unpacks to `<root>/<subset>/<speaker>/<chapter>/<speaker>-<chapter>-<utterance>.flac`
(e.g. `LibriSpeech/test-clean/1089/134691/1089-134691-00000.flac`). For every speaker the
utterances are sorted by file name; the first `--enroll` of them enroll the speaker and the rest
become its test probes. Speakers of a subset named with `--unknown-subset` enroll nothing and
only contribute unknown (impostor) probes, which is how the harness measures cross-condition
open-set identification (`test-clean` enrolled, `test-other` unknown).

The harness needs 16 kHz mono WAV input. With `--decode` each clip is decoded once with
`ffmpeg` into `--wav-dir` (kept between runs; ~10x the FLAC size) and the manifest points at the
WAV copies; without it the manifest references the FLAC files and the harness's `embed-voice`
calls need a build that decodes them itself.

    python3 build_librispeech_manifest.py --root /data/LibriSpeech \
        --subsets test-clean --unknown-subset test-other --enroll 1 \
        --decode --wav-dir /data/ls-wav --out /data/librispeech/speakers.json
    python3 build_librispeech_manifest.py --self-test   # synthetic tree, no dataset needed
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile


def flac_to_wav(flac, wav):
    """16 kHz mono PCM WAV via ffmpeg (LibriSpeech is already 16 kHz mono; this only repacks)."""
    os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", flac, "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", wav],
        check=True,
    )


def collect(root, subset):
    """`{speaker: [(utterance_id, flac_path)]}` for one subset, utterances sorted by id."""
    base = os.path.join(root, subset)
    if not os.path.isdir(base):
        raise SystemExit(f"subset directory not found: {base}")
    speakers = {}
    for speaker in sorted(os.listdir(base)):
        sdir = os.path.join(base, speaker)
        if not os.path.isdir(sdir):
            continue
        for chapter in sorted(os.listdir(sdir)):
            cdir = os.path.join(sdir, chapter)
            if not os.path.isdir(cdir):
                continue
            for name in sorted(os.listdir(cdir)):
                if name.endswith(".flac"):
                    utt = name[: -len(".flac")]
                    speakers.setdefault(speaker, []).append((utt, os.path.join(cdir, name)))
    if not speakers:
        raise SystemExit(f"no .flac utterances under {base}")
    return speakers


def build_manifest(root, subsets, unknown_subsets, enroll, decode, wav_dir):
    speakers = []
    for subset in subsets:
        per_speaker = collect(root, subset)
        unknown = subset in unknown_subsets
        for speaker, utts in sorted(per_speaker.items()):
            def paths(selected):
                out = []
                for flac in selected:
                    if decode:
                        rel = os.path.relpath(flac, os.path.join(root, subset))[:-len(".flac")] + ".wav"
                        wav = os.path.join(wav_dir, subset, rel)
                        if not os.path.exists(wav):
                            flac_to_wav(flac, wav)
                        out.append(os.path.abspath(wav))
                    else:
                        out.append(os.path.abspath(flac))
                return out
            flacs = [flac for _, flac in utts]
            speakers.append(
                {
                    "id": speaker if not unknown else f"unknown-{subset}-{speaker}",
                    "subset": subset,
                    "enroll": [] if unknown else paths(flacs[:enroll]),
                    "test": paths(flacs[enroll:]) if not unknown else paths(flacs),
                }
            )
    return {"speakers": speakers}


def self_test():
    """Synthetic LibriSpeech tree with ffmpeg-encoded FLAC; verifies the enrollment split,
    unknown-subset handling and WAV decoding."""
    if not shutil.which("ffmpeg"):
        print("self-test skipped: ffmpeg not installed")
        return 0
    root = tempfile.mkdtemp(prefix="ls-manifest-selftest-")
    wav_dir = tempfile.mkdtemp(prefix="ls-manifest-selftest-wav-")
    for subset, spk in (("test-clean", "1089"), ("test-other", "8224")):
        for chapter in ("134691", "2705"):
            d = os.path.join(root, subset, spk, chapter)
            os.makedirs(d)
            for utt in ("00000", "00001", "00002"):
                flac = os.path.join(d, f"{spk}-{chapter}-{utt}.flac")
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.5",
                     "-ac", "1", "-acodec", "flac", flac],
                    check=True,
                )
    manifest = build_manifest(root, ["test-clean", "test-other"], {"test-other"}, 1, True, wav_dir)
    clean = [s for s in manifest["speakers"] if s["subset"] == "test-clean"]
    other = [s for s in manifest["speakers"] if s["subset"] == "test-other"]
    assert len(clean) == 1 and len(other) == 1, manifest
    spk = clean[0]
    assert spk["id"] == "1089" and len(spk["enroll"]) == 1 and len(spk["test"]) == 5, spk
    # Sorted by utterance id: the first clip of the first chapter enrolls.
    assert spk["enroll"][0].endswith("1089-134691-00000.wav"), spk["enroll"]
    assert all(p.startswith(wav_dir) and os.path.exists(p) for p in spk["enroll"] + spk["test"])
    unk = other[0]
    assert unk["id"] == "unknown-test-other-8224" and unk["enroll"] == [] and len(unk["test"]) == 6, unk
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels:stream=codec_name",
                            "-of", "json", unk["test"][0]], capture_output=True, text=True, check=True)
    streams = json.loads(probe.stdout)["streams"]
    assert streams[0]["sample_rate"] == "16000" and streams[0]["channels"] == 1, streams
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(wav_dir, ignore_errors=True)
    print("build_librispeech_manifest self-test ok")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="LibriSpeech root directory (contains the subset directories)")
    ap.add_argument("--subsets", default="test-clean", help="comma-separated subsets to include (default test-clean)")
    ap.add_argument("--unknown-subset", action="append", default=[], help="subset whose speakers enroll nothing (impostor probes only); repeatable")
    ap.add_argument("--enroll", type=int, default=1, help="enrollment clips per speaker (default 1)")
    ap.add_argument("--decode", action="store_true", help="decode every clip to 16 kHz mono WAV with ffmpeg")
    ap.add_argument("--wav-dir", help="directory for the decoded WAVs (required with --decode)")
    ap.add_argument("--out", help="write the manifest JSON here (default stdout)")
    ap.add_argument("--self-test", action="store_true", help="run the synthetic self-test and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.root or not args.out:
        ap.error("--root and --out are required")
    if args.decode and not args.wav_dir:
        ap.error("--wav-dir is required with --decode")
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    manifest = build_manifest(args.root, subsets, set(args.unknown_subset), max(1, args.enroll), args.decode, args.wav_dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    enrolled = sum(1 for s in manifest["speakers"] if s["enroll"])
    clips = sum(len(s["enroll"]) + len(s["test"]) for s in manifest["speakers"])
    print(f"{len(manifest['speakers'])} speakers ({enrolled} enrolled), {clips} clips -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
