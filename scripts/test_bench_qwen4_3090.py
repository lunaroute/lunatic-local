import unittest

from bench_qwen4_3090 import parse_log, summarize, validate_result


class SweepTests(unittest.TestCase):
    def test_parse(self):
        result = parse_log("""
[pp2048 CUDA RTX 3090] 6000.00 t/s (341.3 ms, VRAM=20.00 GiB)
[plain] 24-tok parity vs llama.cpp: 24/24 | text=Ok("...")
[bench plain] prompt=23 tok (200.0 t/s), gen=256 tok | wall_tg=190.01 t/s
[bench mtp  ] prompt=23 tok (200.0 t/s), gen=256 tok | wall_tg=273.17 t/s
[bench df2  ] gen=256 tok | wall_tg=350.12 t/s
  [df2 python] exact=256/256 | plain=190.02 t/s -> df2=450.15 t/s (2.37x)
[tokens plain] count=256 fnv1a64=0123456789abcdef
[tokens mtp] count=256 fnv1a64=abcdef0123456789
""")
        self.assertEqual(result["fixture_match"], 24)
        self.assertEqual(result["metrics"], {"pp2048": 6000.0, "plain": 190.01,
                         "mtp": 273.17, "df2": 350.12, "plain_python": 190.02,
                         "df2_python": 450.15})
        self.assertEqual(result["tokens"]["plain"], (256, "0123456789abcdef"))

    def test_same_tp_baseline_and_unstable_outputs(self):
        def row(tp, name, rate, fingerprint):
            return {"tp": tp, "candidate": name, "metrics": {"plain": rate},
                    "tokens": {"plain": (256, fingerprint)}, "fixture_match": 24}
        rows = [row(1, "baseline", 100, "a"), row(1, "baseline", 110, "a"),
                row(1, "candidate", 115, "a"), row(2, "baseline", 200, "b"),
                row(2, "candidate", 220, "b")]
        result = {(r["tp"], r["candidate"]): r for r in summarize(rows)}
        self.assertAlmostEqual(result[1, "candidate"]["metrics"]["plain"]["vs_baseline"], 115 / 105)
        self.assertEqual(result[1, "baseline"]["metrics"]["plain"]["mad"], 5)
        self.assertTrue(result[2, "candidate"]["same_tokens"])
        rows.append(row(1, "baseline", 100, "different"))
        result = {(r["tp"], r["candidate"]): r for r in summarize(rows)}
        self.assertFalse(result[1, "candidate"]["same_tokens"])
        self.assertTrue(result[2, "candidate"]["same_tokens"])

    def test_incomplete_or_invalid_results_rejected(self):
        row = {"metrics": {"plain": 100, "mtp": 150, "pp2048": 6000},
               "tokens": {"plain": (256, "a"), "mtp": (256, "b")}, "fixture_match": 24}
        validate_result(row, 256, 2048, False, 2)
        with self.assertRaises(ValueError):
            validate_result(row, 256, 2048, True, 2)
        with self.assertRaises(ValueError):
            validate_result(row, 512, 2048, False, 2)
        row["metrics"]["plain"] = 0
        with self.assertRaises(ValueError):
            validate_result(row, 256, 2048, False, 2)
        row["tp"], row["candidate"] = 1, "baseline"
        self.assertIsNone(summarize([row])[0]["metrics"]["plain"]["vs_baseline"])

    def test_coding_and_sampled_workloads(self):
        text = "[plain] 24-tok parity vs llama.cpp: 24/24 | text=Ok(\"...\")\n"
        text += "[bench plain] wall_tg=200.00 t/s\n[bench df2] wall_tg=300.00 t/s\n"
        labels = ["plain", "df2"]
        for name in ("code_async", "code_patch", "tool_json"):
            text += f"[df2 {name}] exact=512/512 | plain=200.00 t/s -> df2=300.00 t/s\n"
            text += f"[df2 T=0.6 {name}] exact=512/512 | plain=180.00 t/s -> df2=280.00 t/s\n"
            labels.extend(f"{mode}_{name}" for mode in ("plain", "df2", "sample_plain", "sample_df2"))
        text += "\n".join(f"[tokens {label}] count=512 fnv1a64=0123456789abcdef" for label in labels)
        row = parse_log(text)
        validate_result(row, 512, 0, True, 2, coding=True, sampled=True)
        self.assertEqual(row["metrics"]["df2_code_async"], 300)
        self.assertEqual(row["metrics"]["sample_df2_code_async"], 280)
        with self.assertRaisesRegex(ValueError, "top-k mismatch"):
            validate_result(row, 512, 0, True, 2, coding=True, sampled=True, sample_top_k=40)
        row = parse_log("[sample-config] temperature=0.6 top_k=40 top_p=0.95\n" + text)
        self.assertEqual(row["sample_top_k"], 40)
        validate_result(row, 512, 0, True, 2, coding=True, sampled=True, sample_top_k=40)
        with self.assertRaisesRegex(ValueError, "top-k mismatch"):
            validate_result(row, 512, 0, True, 2, coding=True, sampled=True)
        del row["tokens"]["sample_df2_tool_json"]
        with self.assertRaises(ValueError):
            validate_result(row, 512, 0, True, 2, coding=True, sampled=True, sample_top_k=40)

    def test_missing_fingerprints_never_pass(self):
        rows = [{"tp": 1, "candidate": "baseline", **parse_log("")}]
        self.assertFalse(summarize(rows)[0]["same_tokens"])
        self.assertFalse(summarize(rows)[0]["fixture_ok"])


if __name__ == "__main__":
    unittest.main()
