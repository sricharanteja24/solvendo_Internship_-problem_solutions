"""Unit tests verifying Solvendo's exact three-class Brier score formula and PDF reference table."""

import unittest

from src.confidence_calibrator import (
    brier_score_dataset,
    brier_score_single,
    expected_brier_for_confidence,
)


class TestBrierScore(unittest.TestCase):
    def test_pdf_reference_table_values(self):
        # Every single row from Solvendo Problem B PDF page 4
        self.assertAlmostEqual(brier_score_single("supported", 1.0, "supported"), 0.000, places=6)
        self.assertAlmostEqual(brier_score_single("supported", 0.9, "supported"), 0.015, places=6)
        self.assertAlmostEqual(brier_score_single("supported", 0.7, "supported"), 0.135, places=6)
        self.assertAlmostEqual(brier_score_single("supported", 0.5, "supported"), 0.375, places=6)
        self.assertAlmostEqual(brier_score_single("supported", 0.7, "contradicted"), 1.235, places=6)
        self.assertAlmostEqual(brier_score_single("supported", 0.9, "unverifiable"), 1.715, places=6)
        self.assertAlmostEqual(brier_score_single("supported", 1.0, "contradicted"), 2.000, places=6)

    def test_pdf_calibration_property_70_percent_accuracy(self):
        # PDF example: 70% right -> 0.7 gives 0.465, 0.9 gives 0.525, 0.34 gives ~0.659
        gts = ["supported"] * 7 + ["contradicted"] * 3
        score_07 = brier_score_dataset([("supported", 0.7)] * 10, gts)
        score_09 = brier_score_dataset([("supported", 0.9)] * 10, gts)
        score_34 = brier_score_dataset([("supported", 0.34)] * 10, gts)

        self.assertAlmostEqual(score_07, 0.465, places=3)
        self.assertAlmostEqual(score_09, 0.525, places=3)
        self.assertAlmostEqual(score_34, 0.659, places=3)
        self.assertLess(score_07, score_09)
        self.assertLess(score_07, score_34)

    def test_analytical_expected_brier(self):
        self.assertAlmostEqual(expected_brier_for_confidence(1.0), 0.0, places=6)
        self.assertAlmostEqual(expected_brier_for_confidence(0.7), 0.465, places=6)
        self.assertAlmostEqual(expected_brier_for_confidence(0.5), 0.625, places=6)


if __name__ == "__main__":
    unittest.main()
