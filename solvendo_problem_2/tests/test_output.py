"""End-to-end output schema, format checker, and claims_check.json validation tests."""

import json
import subprocess
import sys
import unittest

from config import (
    DEFAULT_ANSWERS_PATH,
    DEFAULT_CLAIMS_CHECK_PATH,
    DEFAULT_CLAIMS_PATH,
    PROJECT_ROOT,
)


class TestOutput(unittest.TestCase):
    def test_official_check_format_passes(self):
        res = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "check_format.py"),
                str(DEFAULT_ANSWERS_PATH),
                str(DEFAULT_CLAIMS_PATH),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("OK:", res.stdout)

    def test_answers_schema_and_bounds(self):
        answers = json.loads(DEFAULT_ANSWERS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(answers), 30)
        allowed = {"supported", "contradicted", "unverifiable"}
        expected_keys = {"claim_id", "verdict", "confidence", "primary_source", "reasoning"}
        for row in answers:
            self.assertEqual(set(row.keys()), expected_keys)
            self.assertIn(row["verdict"], allowed)
            self.assertGreaterEqual(row["confidence"], 0.34)
            self.assertLessEqual(row["confidence"], 0.98)
            self.assertTrue(row["reasoning"].strip())
            if row["verdict"] in {"supported", "contradicted"}:
                self.assertTrue(row["primary_source"].startswith("https://"))

    def test_claims_check_schema(self):
        check = json.loads(DEFAULT_CLAIMS_CHECK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(set(check.keys()), {"expected_correct", "expected_brier", "how_you_measured"})
        self.assertGreaterEqual(check["expected_correct"], 0)
        self.assertLessEqual(check["expected_correct"], 30)
        self.assertGreaterEqual(check["expected_brier"], 0.0)
        self.assertLessEqual(check["expected_brier"], 2.0)
        self.assertTrue(len(check["how_you_measured"]) > 50)


if __name__ == "__main__":
    unittest.main()
