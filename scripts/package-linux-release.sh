#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

TAG="${1:-}"
TARGET_TRIPLE="${2:-x86_64-unknown-linux-gnu}"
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

ALLOWED_LIBS_REGEX='^(libc\.so\.6|libm\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-x86-64\.so\.2)$'

for bin in lunatic-local perf_inkling; do
  bin_path="${BIN_DIR}/${bin}"
  if [[ ! -x "${bin_path}" ]]; then
    echo "missing executable: ${bin_path}" >&2
    exit 1
  fi

  dyn_out="$(readelf -d "${bin_path}")"
  mapfile -t needed < <(sed -n 's/.*Shared library: \[\(.*\)\].*/\1/p' <<<"${dyn_out}")
  if [[ "${#needed[@]}" -eq 0 ]]; then
    echo "${bin}: failed to parse DT_NEEDED entries from readelf -d" >&2
    exit 1
  fi
  for lib in "${needed[@]}"; do
    if [[ ! "${lib}" =~ ${ALLOWED_LIBS_REGEX} ]]; then
      echo "${bin}: disallowed dynamic library dependency '${lib}' (GPU drivers must be dlopen'd at runtime)" >&2
      exit 1
    fi
  done

  if [[ -n "${CHECK_GLIBC_MAX:-}" ]]; then
    if [[ "${CHECK_GLIBC_MAX}" != "2.35" ]]; then
      echo "unsupported CHECK_GLIBC_MAX='${CHECK_GLIBC_MAX}' (expected '2.35')" >&2
      exit 1
    fi
    sym_out="$(objdump -T "${bin_path}")"
    if ! grep -q 'GLIBC_' <<<"${sym_out}"; then
      echo "${bin}: no GLIBC dynamic symbol versions found in objdump -T output" >&2
      exit 1
    fi
    if grep -E 'GLIBC_([3-9]\.|2\.(3[6-9]|[4-9][0-9]|[1-9][0-9]{2,}))' <<<"${sym_out}" >&2; then
      echo "${bin}: references GLIBC > 2.35 symbols; build on Ubuntu 22.04 container for portable Linux compatibility" >&2
      exit 1
    fi
  fi
done

ASSET_BASE="lunatic-local-${TAG}-${TARGET_TRIPLE}"
STAGE_DIR="${OUT_DIR}/${ASSET_BASE}"
rm -rf "${STAGE_DIR}" "${OUT_DIR}/${ASSET_BASE}.tar.gz" "${OUT_DIR}/${ASSET_BASE}.tar.gz.sha256"
mkdir -p "${STAGE_DIR}"

for bin in lunatic-local perf_inkling; do
  cp "${BIN_DIR}/${bin}" "${STAGE_DIR}/${bin}"
  strip "${STAGE_DIR}/${bin}"
done
"${STAGE_DIR}/lunatic-local" --help >/dev/null
"${STAGE_DIR}/perf_inkling" --help >/dev/null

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

tar -C "${OUT_DIR}" -czf "${OUT_DIR}/${ASSET_BASE}.tar.gz" "${ASSET_BASE}"
rm -rf "${STAGE_DIR}"

(
  cd "${OUT_DIR}"
  sha256sum "${ASSET_BASE}.tar.gz" > "${ASSET_BASE}.tar.gz.sha256"
)

echo "packaged ${OUT_DIR}/${ASSET_BASE}.tar.gz (lunatic-local ${ACTUAL_VER})"
cat "${OUT_DIR}/${ASSET_BASE}.tar.gz.sha256"
