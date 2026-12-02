# Linux GitHub Actions CI & Tagged Release Pipeline (`lunatic-local`)

**Date:** 2026-12-01  
**Status:** Approved

## Intent & Why
Automate continuous integration and tagged Linux `x86_64` binary releases on GitHub Actions (`lunaroute/lunatic-local`) so every PR/push validates both the Vulkan and Blackwell `sm_120a` CUDA backends, and pushing a `vX.Y.Z` tag publishes a single portable Linux release tarball (`glibc >= 2.35`) with SHA-256 checksums.

## Goals, Non-Goals, Constraints
- **Goals:**
  1. Build a unified `x86_64-unknown-linux-gnu` release binary (`--features vulkan,cuda`, `CUDA_SM=sm_120a`) inside `nvidia/cuda:13.1.2-devel-ubuntu22.04` (`glibc 2.35`) with pinned `shaderc` `glslc` + CUDA 13.1 `nvcc`, dynamically `dlopen`ing Vulkan or CUDA at runtime (`ldd` links only `libc`, `libm`, `libgcc_s`).
  2. Add `--version` / `-V` to `lunatic-local` so release jobs reject tag/version mismatches (`vX.Y.Z` vs `Cargo.toml`), and guard GPU-execution tests so GPU-less GitHub Actions runners compile and test the entire workspace (`--features vulkan,cuda`, including SPIR-V + `sm_120a` cubin ELF symbol checks) while skipping live hardware launches cleanly when no GPU is attached.
  3. Ship `.github/workflows/ci.yml` (`push: main`, `pull_request`) and `.github/workflows/release.yml` (`push: tags: v*`, `workflow_dispatch`) packaging `lunatic-local-<tag>-x86_64-unknown-linux-gnu.tar.gz` (`lunatic-local` + `perf_inkling`) and `.sha256` into a GitHub Release, verified locally in a GPU-less `nvidia/cuda:13.1.2-devel-ubuntu22.04` Docker run.
- **Non-Goals:** macOS/Windows/ARM64 cross-builds or self-hosted GPU runners.
- **Constraints:** Zero hard `DT_NEEDED` dependencies on `libcuda.so` or `libvulkan.so`; `glibc` floor `<= 2.35`; `--locked` builds enforced.

## Approaches
1. **Chosen — Unified `--features vulkan,cuda` build in `nvidia/cuda:13.1.2-devel-ubuntu22.04`:** Single portable binary (`glibc 2.35+`), preinstalled CUDA 13.1 `nvcc`, fast pinned `glslc` tarball.
2. **Rejected — Separate `-vulkan` / `-cuda` binaries:** Redundant since both `ash` (`loaded`) and `cudarc` (`dynamic-loading`) `dlopen` drivers on demand.
3. **Rejected — Bare `ubuntu-24.04` or `musl`:** `ubuntu-24.04` bumps `glibc` to `2.39` and downloads ~4 GB of CUDA packages per run; static `musl` breaks `dlopen` against host GPU drivers.
