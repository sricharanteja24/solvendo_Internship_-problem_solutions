"""Unit tests for ClaimAnalyzer entity, date, trap, and unverifiability cue detection."""

import unittest

from src.claim_analyzer import ClaimAnalyzer
from src.schemas import ClaimInput


class TestClaimParser(unittest.TestCase):
    def setUp(self):
        self.analyzer = ClaimAnalyzer()

    def test_compound_claim_decomposition_and_trap_detection(self):
        claim = ClaimInput(
            claim_id="c-14",
            claim="Finland and Sweden both joined NATO in 2023.",
            stated_source="NATO, 'Member countries'.",
            as_of="2026-12-04",
        )
        analyzed = self.analyzer.analyze(claim)
        self.assertIn("2023", analyzed.dates_mentioned)
        self.assertIn("NATO", analyzed.official_authority)
        self.assertTrue(any("Compound entity" in t for t in analyzed.ambiguities_and_traps))

    def test_unverifiable_cue_detection(self):
        claim = ClaimInput(
            claim_id="c-23",
            claim="A confidential annex to the most recent IAEA Board of Governors report sets out a verification timetable that has not been made public.",
            stated_source="Diplomatic sources familiar with the report.",
            as_of="2026-12-04",
        )
        analyzed = self.analyzer.analyze(claim)
        self.assertGreaterEqual(len(analyzed.unverifiable_signals), 2)


if __name__ == "__main__":
    unittest.main()
