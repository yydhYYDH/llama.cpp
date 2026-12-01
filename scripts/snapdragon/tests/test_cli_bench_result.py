#!/usr/bin/env python3

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "cli-bench-result.py"
PROMPT = (
    "slot print_timing: id  0 | task 0 | prompt eval time =    1602.58 ms /    22 tokens "
    "(72.84 ms per token, 13.73 tokens per second)"
)
DECODE = (
    "slot print_timing: id  0 | task 0 |        eval time =    3277.94 ms /    64 tokens "
    "(51.22 ms per token, 19.52 tokens per second)"
)
TIMINGS = f"{PROMPT}\n{DECODE}\n"


class CliBenchResultTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "stderr.log"

    def run_tool(self, stderr, *args, native_exit=0, prompt_tokens=22, eval_tokens=64):
        self.log.write_text(stderr, encoding="utf-8")
        return subprocess.run(
            [
                sys.executable, str(SCRIPT), "--stderr", str(self.log),
                "--exit-code", str(native_exit), "--prompt-tokens", str(prompt_tokens),
                "--eval-tokens", str(eval_tokens), *args,
            ],
            capture_output=True, text=True, check=False,
        )

    def assert_valid(self, result):
        self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
        data = json.loads(result.stdout)
        self.assertIs(data["valid"], True)
        self.assertEqual(data["native_exit_code"], 0)
        self.assertEqual(data["schema_version"], 1)
        return data

    def assert_rejected(self, result, native_exit=0):
        self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
        data = json.loads(result.stdout)
        self.assertIs(data["valid"], False)
        self.assertEqual(data["native_exit_code"], native_exit)
        self.assertTrue(data["reason"])
        self.assertNotIn("prompt_eval", data)
        self.assertNotIn("eval", data)

    def test_accepts_plain_and_timestamped_native_timings(self):
        for prefix in ("", "0.08.686.824 I "):
            with self.subTest(prefix=prefix):
                data = self.assert_valid(self.run_tool(f"{prefix}{PROMPT}\n{prefix}{DECODE}\n"))
                self.assertEqual(data["prompt_eval"]["tokens"], 22)
                self.assertEqual(data["prompt_eval"]["timed_tokens"], 22)
                self.assertEqual(data["prompt_eval"]["ms"], 1602.58)
                self.assertAlmostEqual(data["prompt_eval"]["tokens_per_second"], 22000 / 1602.58)
                self.assertEqual(data["eval"]["tokens"], 64)
                self.assertEqual(data["eval"]["timed_tokens"], 63)
                self.assertEqual(data["eval"]["ms"], 3277.94)
                self.assertAlmostEqual(data["eval"]["tokens_per_second"], 63000 / 3277.94)

    def test_accepts_all_required_literals(self):
        stderr = f"ggml-hex: HTP0 hwinfo: threads 8\nusing draft[0].gguf\n{TIMINGS}"
        self.assert_valid(self.run_tool(
            stderr, "--require-stderr", "HTP0 hwinfo:", "--require-stderr", "draft[0].gguf",
        ))

    def test_crash_rejects_even_complete_timings(self):
        self.assert_rejected(self.run_tool(TIMINGS, native_exit=139), native_exit=139)

    def test_rejects_generation_that_stops_early(self):
        self.assert_rejected(self.run_tool(TIMINGS.replace("64 tokens", "52 tokens")))

    def test_rejects_different_prompt_token_count(self):
        self.assert_rejected(self.run_tool(TIMINGS.replace("22 tokens", "20 tokens")))

    def test_rejects_timings_from_different_slots_or_tasks(self):
        for timing in (DECODE.replace("id  0", "id  1"), DECODE.replace("task 0", "task 1")):
            with self.subTest(timing=timing):
                self.assert_rejected(self.run_tool(f"{PROMPT}\n{timing}\n"))

    def test_rejects_ambiguous_duplicate_timings(self):
        self.assert_rejected(self.run_tool(TIMINGS + TIMINGS))

    def test_rejects_an_extra_malformed_timing(self):
        self.assert_rejected(self.run_tool(TIMINGS + DECODE.replace("3277.94", "nan")))

    def test_rejects_incomplete_timing_records(self):
        for timing in (DECODE.split(" (")[0], DECODE.replace("64 tokens", "64 tokens/s")):
            with self.subTest(timing=timing):
                self.assert_rejected(self.run_tool(f"{PROMPT}\n{timing}\n"))

    def test_requires_final_native_timings(self):
        self.assert_rejected(self.run_tool("[ Prompt: 13.7 t/s | Generation: 19.5 t/s ]\n"))

    def test_rejects_missing_literal_evidence(self):
        stderr = f"ggml-hex: HTP0 hwinfo: threads 8\nusing draft0Xgguf\n{TIMINGS}"
        self.assert_rejected(self.run_tool(
            stderr, "--require-stderr", "HTP0 hwinfo:", "--require-stderr", "draft[0].gguf",
        ))

    def test_rejects_nonpositive_or_nonfinite_elapsed_time(self):
        for duration in ("0.00", "-0.01", "nan", "inf"):
            with self.subTest(duration=duration):
                self.assert_rejected(self.run_tool(TIMINGS.replace("3277.94", duration, 1)))

    def test_invalid_requested_token_count_is_a_usage_error(self):
        for count in (0, 1):
            with self.subTest(count=count):
                result = self.run_tool(TIMINGS, eval_tokens=count)
                self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))

    def test_empty_required_evidence_is_a_usage_error(self):
        result = self.run_tool(TIMINGS, "--require-stderr", "")
        self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))


if __name__ == "__main__":
    unittest.main()
