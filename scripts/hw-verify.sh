#!/usr/bin/env bash
# Run on a hardware host outside timed benchmark windows.
set -euo pipefail

if [[ ${LUNATIC_FORCE_NO_GPU+x} ]]; then
    echo "Unset LUNATIC_FORCE_NO_GPU to run hardware verification." >&2
    exit 1
fi

host_os="$(uname -s)"
if [[ $# -eq 0 ]]; then
    case "$host_os" in
        Darwin) backend=metal ;;
        Linux) backend=cuda ;;
        *) echo "Unsupported hardware verification host." >&2; exit 2 ;;
    esac
elif [[ $# -eq 2 && $1 == --backend ]]; then
    backend=$2
else
    echo "Usage: $0 [--backend metal|cuda]" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
export LUNATIC_REQUIRE_GPU=1
case "$backend" in
    metal)
        [[ "$host_os" == Darwin ]] || { echo "--backend metal requires macOS (got $host_os)." >&2; exit 2; }
        exec cargo test --release --locked --features metal -p serve --lib lanes::tests:: -- --test-threads=1
        ;;
    cuda)
        [[ "$host_os" == Linux ]] || { echo "--backend cuda requires Linux (got $host_os)." >&2; exit 2; }
        exec cargo test --release --locked --features cuda -p cuda --test qwen4_slots_parity --test qwen4_tree_parity -- --test-threads=1
        ;;
    *) echo "Usage: $0 [--backend metal|cuda]" >&2; exit 2 ;;
esac
