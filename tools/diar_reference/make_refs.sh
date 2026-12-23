#!/usr/bin/env bash
# Build the Rust tests' reference data: for each clip, cut the audio, run the Transformers reference on the CPU in
# f32 with the per-step dump and the mel input, and export everything as raw arrays (export_raw.py).
#
# Environment (defaults in brackets):
#   PY                   python with the README's packages [~/.local/share/lunatic-diar/venv/bin/python]
#   NEMOTRON_DIAR_DIR    the checkpoint directory (required)
#   NEMOTRON_DIAR_REF    output root, one directory per clip [~/.local/share/lunatic-diar/ref]
#   NEMOTRON_DIAR_DATA   recordings: nat-reference-16k.wav, yt/WhXPEmdNRpA.wav, ami/wav/EN2002b.wav
#                        [~/.local/share/lunatic-diar/data]
#
# Clips (each directory gets audio.wav, index.json, <array>.bin, meta.json, segments.json):
#   memo10s     first 10 s of nat-reference-16k.wav
#   silence5s   5 s of zeros
#   lisp2m      WhXPEmdNRpA.wav from 600 s for 120 s (two speakers)
#   en2002b     EN2002b.wav, the whole meeting
#   odd27_21s   WhXPEmdNRpA.wav from 600 s for 27.21 s (435360 samples)
#   odd27_2s1   WhXPEmdNRpA.wav from 600 s for 27.2 s plus one sample (435201 samples)
#
# Usage: make_refs.sh [clip ...]     (default: all clips)

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/.local/share/lunatic-diar/venv/bin/python}"
REF="${NEMOTRON_DIAR_REF:-$HOME/.local/share/lunatic-diar/ref}"
DATA="${NEMOTRON_DIAR_DATA:-$HOME/.local/share/lunatic-diar/data}"
: "${NEMOTRON_DIAR_DIR:?set NEMOTRON_DIAR_DIR to the nemotron-3-diarization checkpoint directory}"
export NEMOTRON_DIAR_DIR

# cut_wav SRC START_SAMPLE N_SAMPLES DST   (SRC "zeros" makes N_SAMPLES of silence)
cut_wav() {
    "$PY" -I -c '
import sys, numpy as np, soundfile as sf
src, start, n, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if src == "zeros":
    audio = np.zeros(n, np.float32)
else:
    audio, sr = sf.read(src, start=start, stop=start + n, dtype="float32")
    assert sr == 16000 and audio.ndim == 1 and len(audio) == n, (sr, audio.shape, n)
sf.write(dst, audio, 16000, subtype="PCM_16")
' "$@"
}

build() {
    local clip="$1" src="$2" start="$3" n="$4"
    local dir="$REF/$clip" work
    work="$(mktemp -d)"
    mkdir -p "$dir"
    echo "== $clip"
    if [[ "$src" == "whole" ]]; then
        cp "$DATA/ami/wav/EN2002b.wav" "$dir/audio.wav"
    else
        cut_wav "$src" "$start" "$n" "$dir/audio.wav"
    fi
    "$PY" -I "$HERE/run_reference.py" "$dir/audio.wav" --device cpu --dtype f32 \
        --dump-steps "$work/steps.npz" --dump-mel --out "$work/probs.npz"
    rm -f "$dir"/*.bin "$dir/index.json"
    "$PY" -I "$HERE/export_raw.py" "$work/steps.npz" "$dir" --check
    "$PY" -I "$HERE/export_raw.py" "$work/probs.npz" "$dir" --merge --check
    "$PY" -I "$HERE/segments.py" "$work/probs.npz" --format json > "$dir/segments.json"
    rm -rf "$work"
}

LISP="$DATA/yt/WhXPEmdNRpA.wav"
declare -a ALL=(memo10s silence5s lisp2m en2002b odd27_21s odd27_2s1)
CLIPS=("$@")
[[ ${#CLIPS[@]} -gt 0 ]] || CLIPS=("${ALL[@]}")

for clip in "${CLIPS[@]}"; do
    case "$clip" in
        memo10s)   build "$clip" "$DATA/nat-reference-16k.wav" 0 160000 ;;
        silence5s) build "$clip" zeros 0 80000 ;;
        lisp2m)    build "$clip" "$LISP" 9600000 1920000 ;;
        en2002b)   build "$clip" whole 0 0 ;;
        odd27_21s) build "$clip" "$LISP" 9600000 435360 ;;
        odd27_2s1) build "$clip" "$LISP" 9600000 435201 ;;
        *) echo "unknown clip: $clip" >&2; exit 2 ;;
    esac
done
