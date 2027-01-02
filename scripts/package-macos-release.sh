#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

TAG="${1:-}"
TARGET_TRIPLE="${2:-aarch64-apple-darwin}"
BIN_DIR="${BIN_DIR:-target/release}"
OUT_DIR="${OUT_DIR:-dist}"

if [[ -z "${TAG}" || "${TAG}" != v* ]]; then
  echo "usage: $0 vX.Y.Z [target-triple]" >&2
  exit 1
fi

EXPECTED_VER="${TAG#v}"
ACTUAL_VER_OUT="$("${BIN_DIR}/lunatic-local" --version)"
ACTUAL_VER="${ACTUAL_VER_OUT#lunatic-local }"
if [[ "${ACTUAL_VER_OUT}" != "lunatic-local ${EXPECTED_VER}" ]]; then
  echo "version mismatch: tag '${TAG}' expects 'lunatic-local ${EXPECTED_VER}', got '${ACTUAL_VER_OUT}'" >&2
  exit 1
fi

EXPECTED_ARCH="arm64"
if [[ "${TARGET_TRIPLE}" == x86_64-* ]]; then
  EXPECTED_ARCH="x86_64"
fi

# Only macOS system frameworks (/System/Library/Frameworks/*) and system libraries (/usr/lib/*)
# are permitted so the packaged binary runs out-of-the-box on any clean Mac without Homebrew/Nix.
ALLOWED_MACOS_LIBS_REGEX='^(/System/Library/(Frameworks|PrivateFrameworks)/|/usr/lib/)'

BINS=(lunatic-local perf_graph perf_inkling perf_tts)

for bin in "${BINS[@]}"; do
  bin_path="${BIN_DIR}/${bin}"
  if [[ ! -x "${bin_path}" ]]; then
    echo "missing executable: ${bin_path}" >&2
    exit 1
  fi

  archs="$(lipo -archs "${bin_path}")"
  if [[ "${archs}" != "${EXPECTED_ARCH}" ]]; then
    echo "${bin}: expected Mach-O arch '${EXPECTED_ARCH}' for '${TARGET_TRIPLE}', got '${archs}'" >&2
    exit 1
  fi

  # Parse shared library load commands from `otool -L` (skipping the first header line).
  dyn_libs="$(otool -L "${bin_path}" | tail -n +2 | awk '{print $1}')"
  if [[ -z "${dyn_libs}" ]]; then
    echo "${bin}: failed to parse shared library dependencies from otool -L" >&2
    exit 1
  fi
  while IFS= read -r lib; do
    [[ -z "${lib}" ]] && continue
    if [[ ! "${lib}" =~ ${ALLOWED_MACOS_LIBS_REGEX} ]]; then
      echo "${bin}: disallowed non-system dynamic library dependency '${lib}' (must link only /System/Library/* and /usr/lib/*)" >&2
      exit 1
    fi
  done <<<"${dyn_libs}"

  if [[ -n "${CHECK_MACOS_MIN:-}" ]]; then
    minos="$(otool -l "${bin_path}" | awk '/LC_BUILD_VERSION/{f=1; next} f && /minos/{print $2; exit}')"
    if [[ -z "${minos}" ]]; then
      echo "${bin}: failed to extract LC_BUILD_VERSION minos from otool -l" >&2
      exit 1
    fi
    minos_exceeds() {
      awk -v g="$1" -v r="$2" 'BEGIN{
        split(g, a, "."); split(r, b, ".");
        for (i = 1; i <= 3; i++) {
          gv = a[i] + 0; rv = b[i] + 0;
          if (gv > rv) exit 0;
          if (gv < rv) exit 1;
        }
        exit 1
      }'
    }
    if minos_exceeds "${minos}" "${CHECK_MACOS_MIN}"; then
      echo "${bin}: LC_BUILD_VERSION minos '${minos}' exceeds CHECK_MACOS_MIN='${CHECK_MACOS_MIN}' (set MACOSX_DEPLOYMENT_TARGET=${CHECK_MACOS_MIN})" >&2
      exit 1
    fi
  fi
done

ASSET_BASE="lunatic-local-${TAG}-${TARGET_TRIPLE}"
STAGE_DIR="${OUT_DIR}/${ASSET_BASE}"
rm -rf "${STAGE_DIR}" "${OUT_DIR}/${ASSET_BASE}.tar.gz" "${OUT_DIR}/${ASSET_BASE}.tar.gz.sha256"
mkdir -p "${STAGE_DIR}"

for bin in "${BINS[@]}"; do
  cp "${BIN_DIR}/${bin}" "${STAGE_DIR}/${bin}"
  # Strip local debug symbols (-x preserves global/weak Objective-C & dynamic linker symbols)
  # and re-apply an ad-hoc Mach-O code signature required by Apple Silicon AMFI after strip.
  strip -x "${STAGE_DIR}/${bin}"
  codesign --force --sign - "${STAGE_DIR}/${bin}"
  codesign --verify --verbose=1 "${STAGE_DIR}/${bin}" >/dev/null
done

# Smoke-test the stripped + ad-hoc-signed binary under Apple Silicon AMFI.
POST_STRIP_VER="$("${STAGE_DIR}/lunatic-local" --version)"
if [[ "${POST_STRIP_VER}" != "lunatic-local ${EXPECTED_VER}" ]]; then
  echo "post-strip version check failed: got '${POST_STRIP_VER}'" >&2
  exit 1
fi
"${STAGE_DIR}/lunatic-local" --help >/dev/null
"${STAGE_DIR}/perf_graph" --help >/dev/null
"${STAGE_DIR}/perf_inkling" --help >/dev/null
"${STAGE_DIR}/perf_tts" --help >/dev/null

for doc in LICENSE NOTICE README.md AGENTS.md; do
  if [[ ! -f "${doc}" ]]; then
    echo "missing required release file: ${doc}" >&2
    exit 1
  fi
  cp "${doc}" "${STAGE_DIR}/${doc}"
done
if ! grep -q "Copyright 2026 LunaRoute, Inc." "${STAGE_DIR}/LICENSE" || ! grep -q "Copyright 2026 LunaRoute, Inc." "${STAGE_DIR}/NOTICE"; then
  echo "LICENSE/NOTICE missing required 'Copyright 2026 LunaRoute, Inc.' notice" >&2
  exit 1
fi

COPYFILE_DISABLE=1 tar -C "${OUT_DIR}" -czf "${OUT_DIR}/${ASSET_BASE}.tar.gz" "${ASSET_BASE}"
rm -rf "${STAGE_DIR}"

(
  cd "${OUT_DIR}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${ASSET_BASE}.tar.gz" > "${ASSET_BASE}.tar.gz.sha256"
    sha256sum -c "${ASSET_BASE}.tar.gz.sha256" >/dev/null
  else
    shasum -a 256 "${ASSET_BASE}.tar.gz" > "${ASSET_BASE}.tar.gz.sha256"
    shasum -a 256 -c "${ASSET_BASE}.tar.gz.sha256" >/dev/null
  fi
)

echo "packaged ${OUT_DIR}/${ASSET_BASE}.tar.gz (lunatic-local ${ACTUAL_VER})"
cat "${OUT_DIR}/${ASSET_BASE}.tar.gz.sha256"
