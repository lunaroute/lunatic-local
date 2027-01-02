#!/usr/bin/env python3
"""Unit tests for scripts/check-cubin-limits.py and package-macos-release.sh minos check."""

import importlib.util
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SCRIPT_PATH = SCRIPTS / "check-cubin-limits.py"
PKG_SCRIPT = SCRIPTS / "package-macos-release.sh"

spec = importlib.util.spec_from_file_location("check_cubin_limits", SCRIPT_PATH)
ccl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccl)

SAMPLE_OK = """
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:512
 Function _Z11good_kernelPf:
  REG:64 STACK:0 SHARED:16384
 Function _Z12other_kernelPf:
  REG:128 STACK:512 SHARED:49152
"""

SAMPLE_OVER_LIMIT = """
Resource usage:
 Function _Z10bad_kernelPf:
  REG:256 STACK:20000 SHARED:131072
"""


def write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def write_fake_cuobjdump(path: Path) -> None:
    write_exec(
        path,
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "print(open(sys.argv[-1]).read())\n",
    )


class CubinLimitsTest(unittest.TestCase):
    def test_parse_and_accept_within_limits(self):
        recs, errs = ccl.parse_resource_usage(SAMPLE_OK)
        self.assertEqual(errs, [])
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0], {"function": "_Z11good_kernelPf", "reg": 64, "stack": 0, "smem": 16384})
        self.assertEqual(recs[1], {"function": "_Z12other_kernelPf", "reg": 128, "stack": 512, "smem": 49152})

    def test_multiline_and_incomplete_function_fail_closed(self):
        split_over = """
Resource usage:
 Function _Z5splitPf:
  REG:64
  STACK:0
  SHARED:65536
 Function _Z7missingPf:
  REG:32
"""
        recs, errs = ccl.parse_resource_usage(split_over)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["smem"], 65536)
        self.assertEqual(len(errs), 1)
        self.assertIn("_Z7missingPf", errs[0])
        self.assertIn("STACK", errs[0])
        self.assertIn("SHARED", errs[0])

    def test_cli_exit_codes_and_ignores_unlisted_file(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake = d / "cuobjdump"
            write_fake_cuobjdump(fake)
            good = d / "good.cubin"
            bad = d / "bad.cubin"
            empty = d / "empty.cubin"
            unlisted = d / "stale_cache_over_limit.cubin"
            good.write_text(SAMPLE_OK)
            bad.write_text(SAMPLE_OVER_LIMIT)
            empty.write_text("Resource usage:\n")
            unlisted.write_text(SAMPLE_OVER_LIMIT)

            m_ok = d / "ok.tsv"
            m_ok.write_text(f"sm_120a\tgood\t{good}\n")
            r_ok = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--manifest", str(m_ok), "--cuobjdump", str(fake)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertIn("2 kernels", r_ok.stdout)

            m_bad = d / "bad.tsv"
            m_bad.write_text(f"sm_120a\tbad\t{bad}\n")
            r_bad = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--manifest", str(m_bad), "--cuobjdump", str(fake)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_bad.returncode, 1)
            self.assertIn("REG 256 > 255", r_bad.stderr)
            self.assertIn("SHARED 131072 > 101376", r_bad.stderr)
            self.assertIn("STACK 20000 > 16384", r_bad.stderr)

            # Fail closed when cuobjdump exits 0 with zero parsed kernels.
            m_empty = d / "empty.tsv"
            m_empty.write_text(f"sm_120a\tempty\t{empty}\n")
            r_empty = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--manifest", str(m_empty), "--cuobjdump", str(fake)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_empty.returncode, 1)
            self.assertIn("no kernels parsed", r_empty.stderr)

            # Forced limit override negative control.
            r_lim = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--manifest", str(m_ok), "--cuobjdump", str(fake), "--max-reg", "32"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_lim.returncode, 1)
            self.assertIn("REG 64 > 32", r_lim.stderr)

            # Missing cuobjdump fails with exit 2.
            r_miss = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--manifest", str(m_ok), "--cuobjdump", "/nonexistent/cuobjdump"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_miss.returncode, 2)

    def test_real_package_macos_script_enforces_full_minos(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bin_dir = d / "bin"
            stub_dir = d / "stubs"
            out_dir = d / "dist"
            bin_dir.mkdir()
            stub_dir.mkdir()
            out_dir.mkdir()

            for name in ("lunatic-local", "perf_graph", "perf_inkling", "perf_tts"):
                write_exec(
                    bin_dir / name,
                    "#!/usr/bin/env bash\n"
                    "if [[ \"${1:-}\" == \"--version\" ]]; then echo 'lunatic-local 0.9.0'; fi\n"
                    "exit 0\n",
                )
            write_exec(stub_dir / "lipo", "#!/usr/bin/env bash\necho arm64\n")
            write_exec(
                stub_dir / "otool",
                "#!/usr/bin/env bash\n"
                "if [[ \"$1\" == \"-L\" ]]; then\n"
                "  echo \"$2:\"\n"
                "  echo '    /usr/lib/libSystem.B.dylib (compatibility version 1.0.0)'\n"
                "else\n"
                "  echo 'cmd LC_BUILD_VERSION'\n"
                "  echo \"    minos ${STUB_MINOS}\"\n"
                "fi\n",
            )
            write_exec(stub_dir / "strip", "#!/usr/bin/env bash\nexit 0\n")
            write_exec(stub_dir / "codesign", "#!/usr/bin/env bash\nexit 0\n")

            def run_pkg(minos: str) -> subprocess.CompletedProcess:
                env = {
                    "PATH": f"{stub_dir}:/usr/bin:/bin",
                    "BIN_DIR": str(bin_dir),
                    "OUT_DIR": str(out_dir),
                    "CHECK_MACOS_MIN": "15.0",
                    "STUB_MINOS": minos,
                }
                return subprocess.run(
                    ["bash", str(PKG_SCRIPT), "v0.9.0", "aarch64-apple-darwin"],
                    cwd=str(SCRIPTS.parent),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            self.assertEqual(run_pkg("15.0").returncode, 0)
            self.assertEqual(run_pkg("14.7").returncode, 0)
            for bad_minos in ("15.5", "15.0.1", "16.0"):
                with self.subTest(minos=bad_minos):
                    r = run_pkg(bad_minos)
                    self.assertNotEqual(r.returncode, 0, f"expected {bad_minos} to fail CHECK_MACOS_MIN=15.0")
                    self.assertIn(f"minos '{bad_minos}' exceeds CHECK_MACOS_MIN='15.0'", r.stderr)


if __name__ == "__main__":
    unittest.main()
