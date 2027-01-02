#!/usr/bin/env python3
"""Gate CUBIN_TABLES-selected CUDA cubins via `cuobjdump --dump-resource-usage`.

Reads ONLY the explicit manifest generated from `CUBIN_TABLES` during the current build
(never `.cubin-cache` or an uncleaned `OUT_DIR` glob) and fails closed if `cuobjdump` is
unavailable, any function has incomplete/missing resource fields, or any kernel exceeds
per-SM hardware limits.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Per-SM architectural limits calibrated against real Linux CI cuobjdump output (87 cubins, 4,272 kernels):
# - `cuobjdump --dump-resource-usage` reports per-thread `REG`, `STACK`, and static `SHARED` per kernel;
#   it does not statically report launch-bounds threads-per-block.
# - `reg <= 255` is the hardware register-per-thread ceiling (`ptxas` spills above 255).
# - `smem`: 49,152 B (48 KiB) default on sm_86; 101,376 B (99 KiB) opt-in on sm_120a/sm_121a
#   (measured max shipped kernel: gl_attn_gqa16_tc_part_m16 at 76,844 B; 0 violations on sm_86 at 49,152 B).
# - `stack <= 16_384` is the runaway-spill guard (0 violations across all 4,272 shipped kernels).
ARCH_SMEM_LIMITS = {
    "sm_120a": 101_376,
    "sm_121a": 101_376,
    "sm_120": 101_376,
    "sm_121": 101_376,
}
DEFAULT_LIMITS = {"reg": 255, "smem": 49_152, "stack": 16_384}

FUNC_RE = re.compile(r"Function\s+([^\s:]+)\s*:")
REG_RE = re.compile(r"\bREG:(\d+)\b")
STACK_RE = re.compile(r"\bSTACK:(\d+)\b")
SHARED_RE = re.compile(r"\bSHARED:(\d+)\b")


def parse_resource_usage(output: str) -> tuple[list[dict], list[str]]:
    """Parse `cuobjdump --dump-resource-usage` into `(complete_records, parse_errors)`.

    Accumulates REG/STACK/SHARED across all lines of each `Function <name>:` block and
    rejects any function missing one or more required fields.
    """
    records: list[dict] = []
    errors: list[str] = []
    current_name: str | None = None
    reg: int | None = None
    stack: int | None = None
    smem: int | None = None

    def flush() -> None:
        nonlocal current_name, reg, stack, smem
        if current_name is None:
            return
        missing = [k for k, v in (("REG", reg), ("STACK", stack), ("SHARED", smem)) if v is None]
        if missing:
            errors.append(f"function {current_name}: missing resource field(s): {', '.join(missing)}")
        else:
            records.append({
                "function": current_name,
                "reg": reg,
                "stack": stack,
                "smem": smem,
            })
        current_name = None
        reg = None
        stack = None
        smem = None

    for line in output.splitlines():
        fm = FUNC_RE.search(line)
        if fm:
            flush()
            current_name = fm.group(1)
            continue
        if current_name is None:
            continue
        rm = REG_RE.search(line)
        sm = STACK_RE.search(line)
        shm = SHARED_RE.search(line)
        if rm:
            reg = int(rm.group(1))
        if sm:
            stack = int(sm.group(1))
        if shm:
            smem = int(shm.group(1))
    flush()
    return records, errors


def load_manifest(manifest_path: Path) -> list[tuple[str, str, Path]]:
    """Load `(arch, name, cubin_path)` rows from `cubin-manifest.tsv`."""
    entries: list[tuple[str, str, Path]] = []
    for raw in manifest_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"invalid manifest line (expected 3 tab-separated fields): {raw!r}")
        arch, name, cubin_str = parts
        entries.append((arch, name, Path(cubin_str)))
    if not entries:
        raise ValueError(f"manifest {manifest_path} contains no cubin entries")
    return entries


def check_entries(
    entries: list[tuple[str, str, Path]],
    cuobjdump: str,
    max_reg: int | None = None,
    max_smem: int | None = None,
    max_stack: int | None = None,
) -> tuple[int, list[str]]:
    """Inspect each manifest cubin and return `(kernel_count, violations)`."""
    violations: list[str] = []
    kernel_count = 0
    for arch, name, cubin_path in entries:
        reg_lim = DEFAULT_LIMITS["reg"] if max_reg is None else max_reg
        smem_lim = ARCH_SMEM_LIMITS.get(arch, DEFAULT_LIMITS["smem"]) if max_smem is None else max_smem
        stack_lim = DEFAULT_LIMITS["stack"] if max_stack is None else max_stack

        if not cubin_path.is_file():
            violations.append(f"{arch}/{name}: missing cubin file {cubin_path}")
            continue
        proc = subprocess.run(
            [cuobjdump, "--dump-resource-usage", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:200]
            violations.append(f"{arch}/{name}: cuobjdump failed (exit {proc.returncode}): {detail}")
            continue
        records, parse_errors = parse_resource_usage(proc.stdout)
        for pe in parse_errors:
            violations.append(f"{arch}/{name}: {pe}")
        if not records and not parse_errors:
            violations.append(f"{arch}/{name}: no kernels parsed from cuobjdump output (fail-closed)")
            continue
        for rec in records:
            kernel_count += 1
            fn = rec["function"]
            if rec["reg"] > reg_lim:
                violations.append(f"{arch}/{name}::{fn}: REG {rec['reg']} > {reg_lim}")
            if rec["smem"] > smem_lim:
                violations.append(f"{arch}/{name}::{fn}: SHARED {rec['smem']} > {smem_lim}")
            if rec["stack"] > stack_lim:
                violations.append(f"{arch}/{name}::{fn}: STACK {rec['stack']} > {stack_lim}")
    return kernel_count, violations


def resolve_cuobjdump(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"cuobjdump not found at {explicit!r}")
    for cand in ("/usr/local/cuda/bin/cuobjdump",):
        if Path(cand).is_file():
            return cand
    found = shutil.which("cuobjdump")
    if found:
        return found
    raise FileNotFoundError("cuobjdump is required to gate CUDA cubin resource usage")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path, help="Path to cubin-manifest.tsv")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    ap.add_argument("--max-reg", type=int, default=None)
    ap.add_argument("--max-smem", type=int, default=None)
    ap.add_argument("--max-stack", type=int, default=None)
    args = ap.parse_args()

    try:
        cuobjdump = resolve_cuobjdump(args.cuobjdump)
        entries = load_manifest(args.manifest)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    kernel_count, violations = check_entries(
        entries,
        cuobjdump,
        max_reg=args.max_reg,
        max_smem=args.max_smem,
        max_stack=args.max_stack,
    )
    if violations:
        print(
            f"FAIL: {len(violations)} cubin resource violation(s) across {len(entries)} cubins ({kernel_count} kernels):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"OK: {len(entries)} CUBIN_TABLES cubins ({kernel_count} kernels) within per-SM limits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
