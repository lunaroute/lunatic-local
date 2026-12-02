# Linux GitHub Actions CI & Tagged Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add GitHub Actions CI (`.github/workflows/ci.yml`) and `v*` tagged Linux binary releases (`.github/workflows/release.yml`) producing a single portable `x86_64-unknown-linux-gnu` (`glibc 2.35+`) tarball embedding both Vulkan SPIR-V shaders and Blackwell `sm_120a` CUDA cubins.

**Architecture:** Add `--version`/`-V` to `lunatic-local` and GPU-availability guards (`cuda::runtime::has_cuda_gpu()`, `vk::Gpu::new().ok()`) so GPU-less CI runners compile all shaders/cubins, verify `sm_120a` ELF kernel symbols, and run all pure/unit tests without failing on missing `/dev/nvidia0` or Vulkan ICDs. Run both CI and release jobs inside `nvidia/cuda:13.1.2-devel-ubuntu22.04` with pinned `shaderc` `glslc`, verify `ldd` has zero `libcuda`/`libvulkan` `DT_NEEDED` entries, check tag-vs-binary version match, and publish `lunatic-local-<tag>-x86_64-unknown-linux-gnu.tar.gz` + `.sha256` via `softprops/action-gh-release` / `gh release`.

**Tech Stack:** GitHub Actions, Docker (`nvidia/cuda:13.1.2-devel-ubuntu22.04`), `shaderc` `glslc`, CUDA 13.1 `nvcc`, Rust (`cargo --locked --features vulkan,cuda`).

**Spec:** `docs/superpowers/specs/2026-12-01-linux-ci-release-design.md`

## Global Constraints

- Built binaries must have **zero** `DT_NEEDED` entries for `libcuda`, `libcublas`, or `libvulkan` (`dlopen`-only) and require `GLIBC <= 2.35` (Ubuntu 22.04 baseline).
- Release workflow must fail before packaging if the git tag `vX.Y.Z` does not match `lunatic-local --version` (`lunatic-local X.Y.Z`).
- GPU-less CI (`cargo test --workspace --locked --features vulkan,cuda` without `/dev/nvidia*` or Vulkan hardware) must compile every Vulkan shader and `sm_120a` CUDA cubin, verify embedded cubin ELF kernel names, and pass with 0 failures (while still running full GPU execution tests whenever a GPU is present, unless `LUNATIC_REQUIRE_GPU=1` forces failure on missing GPU).

## Review Focus

- **Tag / `Cargo.toml` version mismatch (`v0.2.0` tagged while `Cargo.toml` says `0.1.0`):** `lunatic-local --version` must print `lunatic-local <CARGO_PKG_VERSION>` and exit `0`, and the packaging script must assert `${tag#v} == ${bin_version}` before creating the archive. Pinned in Task 1 & Task 2.
- **Silent skip vs real cubin verification on GPU-less CI:** Skipping `Device::get(0)` on GPU-less CI must NOT skip checking `BUILD_SM == "sm_120a"` and parsing the compiled ELF `.text.ink2_*` sections of `cuda::CUBINS`. Pinned in Task 1.
- **Unintended dynamic library linkage (`libvulkan.so` / `libcuda.so` / `GLIBC_2.39`):** CI and release packaging must inspect `readelf -d` / `ldd` and fail if anything outside `libc.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libpthread.so.0`, `libdl.so.2`, `librt.so.1`, `ld-linux-x86-64.so.2` is linked or if `GLIBC_2.3[6-9]` symbols appear. Pinned in Task 2.
- **Vulkan tests in `crates/kernels/tests/{inkling_ops,kq_probe,align_probe}.rs` on GPU-less runners:** Non-ignored tests in `kernels` calling `vk::Gpu::new().unwrap()` would panic on GPU-less CI; they must skip cleanly when `vk::Gpu::new()` returns `Err` (unless `LUNATIC_REQUIRE_GPU=1`). Pinned in Task 1.
- **GitHub Actions permissions & concurrency:** Workflows must declare minimal top-level `permissions: contents: read` (elevating `contents: write` only on the release publish job) and `workflow_dispatch` dry-run support without attempting to publish a release when not triggered on a `v*` tag. Pinned in Task 2.

---

### Task 1: CLI `--version` Flag & Headless-CI Test Guards (`crates/{cli,cuda,kernels,serve}`)

**Files:**
- Modify: `crates/cli/src/lib.rs`
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/bin/perf_inkling.rs`
- Modify: `crates/cuda/src/runtime.rs`
- Modify: `crates/cuda/tests/{kernels_smoke.rs, runner_parity.rs, mtp_spec.rs}`
- Modify: `crates/serve/tests/pure.rs`
- Modify: `crates/kernels/tests/{inkling_ops.rs, kq_probe.rs, align_probe.rs}`

**Interfaces:**
- Produces:
  - `lunatic_local::version_string() -> String` (`"lunatic-local 0.1.0"`, printed by `lunatic-local --version` / `-V` with exit code `0`).
  - `cuda::runtime::{has_cuda_gpu() -> bool, cubin_kernel_names(image: &[u8]) -> Result<Vec<String>>}`.

- [ ] **Step 1: Write failing tests for `--version` and headless ELF cubin verification**

1. In `crates/cli/src/lib.rs`, add `version_string_matches_pkg_version` asserting `super::version_string() == format!("lunatic-local {}", env!("CARGO_PKG_VERSION"))`.
2. In `crates/cuda/tests/kernels_smoke.rs`, add `embedded_sm120a_cubins_expose_all_required_elf_entrypoints_without_gpu` calling `cuda::runtime::cubin_kernel_names` across `cuda::CUBINS` (zero `Device::get(0)` calls!) and asserting all required `ink2_*` entrypoints are present.

- [ ] **Step 2: Run tests to verify failure**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --locked --release -p lunatic-local -p cuda --no-default-features --features cuda`
Expected: FAIL (`version_string` and `cubin_kernel_names` not yet defined).

- [ ] **Step 3: Implement `--version` and GPU-less skip guards**

- `crates/cli/src/lib.rs` & `src/main.rs`: add `pub fn version_string() -> String`; in `main.rs`, if `args.iter().any(|a| a == "--version" || a == "-V")`, print `{}", lunatic_local::version_string()` and return `Ok(())`.
- `crates/cuda/src/runtime.rs`: export `pub fn cubin_kernel_names(image: &[u8]) -> Result<Vec<String>>` (wrapping `kernel_names_from_elf`) and `pub fn has_cuda_gpu() -> bool` (`if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() { return false; } Device::get(0).is_ok()`, panicking if `LUNATIC_REQUIRE_GPU=1` and `Device::get(0).is_err()`).
- Guard live GPU execution in `crates/cuda/tests/{kernels_smoke,runner_parity,mtp_spec}.rs`, `crates/serve/tests/pure.rs`, and `crates/cli/src/bin/perf_inkling.rs` with `if !cuda::runtime::has_cuda_gpu() { eprintln!("skipping: no CUDA GPU"); return Ok(()); }`.
- Guard non-ignored `vk::Gpu::new()` calls in `crates/kernels/tests/{inkling_ops,kq_probe,align_probe}.rs` so missing Vulkan hardware skips cleanly unless `LUNATIC_REQUIRE_GPU=1` (and mark `kq_probe`/`align_probe` model-dependent probes `#[ignore]` or skip when `MODEL` is absent).

- [ ] **Step 4: Verify both with GPU (T400) and simulated GPU-less (`LUNATIC_FORCE_NO_GPU=1`)**

Run:
1. `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --locked --release -p tokenizer -p cuda -p serve -p lunatic-local --no-default-features --features cuda`
2. `LUNATIC_FORCE_NO_GPU=1 NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a cargo test --locked --release -p tokenizer -p cuda -p serve -p lunatic-local --no-default-features --features cuda`
Expected: PASS in both modes (`embedded_sm120a_cubins_expose_all_required_elf_entrypoints_without_gpu` runs even under `LUNATIC_FORCE_NO_GPU=1`).

- [ ] **Step 5: Commit**

```bash
git add crates/cli crates/cuda crates/serve crates/kernels
git commit -m "feat(cli,ci): add --version flag and headless-CI GPU skip guards"
```

---

### Task 2: GitHub Actions CI & Tagged Linux Release Workflows + Local Container Dry-Run

**Files:**
- Create: `scripts/package-linux-release.sh`
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/release.yml`
- Modify: `README.md`

**Interfaces:**
- Produces:
  - `scripts/package-linux-release.sh <version_tag> [target_triple]` — verifies `lunatic-local --version` matches `<version_tag>`, checks `readelf -d` (`DT_NEEDED` allowlist) and `objdump -T` (`GLIBC <= 2.35` when built on Ubuntu 22.04), strips `target/release/{lunatic-local,perf_inkling}`, and writes `dist/lunatic-local-<version_tag>-<target_triple>.tar.gz` + `.sha256`.
  - `.github/workflows/ci.yml` & `.github/workflows/release.yml`.

- [ ] **Step 1: Write failing test for `scripts/package-linux-release.sh` version-mismatch rejection**

Create a small bash test run checking that `bash scripts/package-linux-release.sh v9.9.9` fails before `scripts/package-linux-release.sh` exists (and after creation, rejects `v9.9.9` while succeeding on `v0.1.0`).

- [ ] **Step 2: Run script check to verify failure**

Run: `bash scripts/package-linux-release.sh v0.1.0`
Expected: FAIL (`No such file or directory`).

- [ ] **Step 3: Implement `scripts/package-linux-release.sh`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, and `README.md` release docs**

- `scripts/package-linux-release.sh`:
  - Validates `tag` starts with `v`, runs `target/release/lunatic-local --version`, asserts output equals `"lunatic-local ${tag#v}"`.
  - Runs `readelf -d target/release/lunatic-local` and fails if any `NEEDED` shared library is outside `libc.so.6|libm.so.6|libgcc_s.so.1|libpthread.so.0|libdl.so.2|librt.so.1|ld-linux-x86-64.so.2` (proving zero compile-time `libcuda`/`libvulkan` link!).
  - When `CHECK_GLIBC_MAX=2.35` is set (in CI/release container), inspects `objdump -T target/release/lunatic-local` and fails if any `GLIBC_2.3[6-9]` or `GLIBC_2.[4-9]` symbol is referenced.
  - Copies & `strip`s `lunatic-local` and `perf_inkling` (+ `README.md`) into `dist/lunatic-local-${tag}-${triple}/`, creates `.tar.gz` + `.sha256`.
- `.github/workflows/ci.yml`:
  - Triggers on `push` (`branches: [main]`) and `pull_request`.
  - Runs on `ubuntu-24.04` inside `container: nvidia/cuda:13.1.2-devel-ubuntu22.04` (`permissions: contents: read`), installs `curl`, `ca-certificates`, `git`, `binutils`, `pkg-config`, pinned `shaderc` `glslc` (`20261126-124242/install.tgz`), stable Rust (`dtolnay/rust-toolchain`), `Swatinem/rust-cache`, runs `CUDA_SM=sm_120a cargo test --workspace --locked --features vulkan,cuda`, builds `CUDA_SM=sm_120a cargo build --release --locked --features vulkan,cuda --bins`, and validates packaging via `CHECK_GLIBC_MAX=2.35 bash scripts/package-linux-release.sh "v$(cargo pkgid -p lunatic-local | cut -d# -f2 | cut -d: -f2)"`.
- `.github/workflows/release.yml`:
  - Triggers on `push: tags: ["v*"]` and `workflow_dispatch` (input `tag` default `v0.1.0` for dry-run artifact builds).
  - Job `build-linux-x86_64` runs the same `nvidia/cuda:13.1.2-devel-ubuntu22.04` container test + unified `--features vulkan,cuda` release build + `CHECK_GLIBC_MAX=2.35 bash scripts/package-linux-release.sh`, uploading `dist/*.tar.gz` and `dist/*.sha256` via `actions/upload-artifact@v4`.
  - Job `publish-release` (`if: startsWith(github.ref, 'refs/tags/v')`, `needs: build-linux-x86_64`, `permissions: contents: write`) downloads the artifact and publishes the GitHub Release with `gh release create "${GITHUB_REF_NAME}" dist/* --generate-notes --verify-tag`.

- [ ] **Step 4: Dry-run the EXACT GPU-less CI/release pipeline locally inside `docker run --rm nvidia/cuda:13.1.2-devel-ubuntu22.04`**

Run a local GPU-less Docker container mounting the repo read-only (copying source into `/tmp/src` inside `nvidia/cuda:13.1.2-devel-ubuntu22.04`), installing `glslc` + Rust, running:
1. `CUDA_SM=sm_120a cargo test --workspace --locked --features vulkan,cuda`
2. `CUDA_SM=sm_120a cargo build --release --locked --features vulkan,cuda --bins`
3. `! bash scripts/package-linux-release.sh v9.9.9` (must fail on version mismatch!)
4. `CHECK_GLIBC_MAX=2.35 bash scripts/package-linux-release.sh v0.1.0`
Expected: PASS — unified Vulkan+CUDA binary builds cleanly, all workspace tests pass without a GPU, `GLIBC <= 2.35` and `DT_NEEDED` checks pass, and `dist/lunatic-local-v0.1.0-x86_64-unknown-linux-gnu.tar.gz` + `.sha256` are produced cleanly.

- [ ] **Step 5: Commit**

```bash
git add scripts/package-linux-release.sh .github/workflows/ci.yml .github/workflows/release.yml README.md
git commit -m "ci(release): add unified Vulkan+CUDA Linux CI and tagged GitHub Release workflows"
```
