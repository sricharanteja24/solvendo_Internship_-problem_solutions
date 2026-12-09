"""Unit tests for Stage-2 independent verdict validation and anti-news enforcement."""

import unittest

from src.claim_analyzer import ClaimAnalyzer
from src.schemas import ClaimEvidenceRecord, ClaimInput, Stage1Evaluation
from src.verdict_validator import VerdictValidator


class TestVerdicts(unittest.TestCase):
    def test_stage2_rejects_secondary_news_source_for_supported_verdict(self):
        analyzer = ClaimAnalyzer()
        validator = VerdictValidator()

        claim = ClaimInput(
            claim_id="c-test",
            claim="Sample geopolitical claim.",
            stated_source="News report",
            as_of="2026-12-04",
        )
        analyzed = analyzer.analyze(claim)
        evidence = ClaimEvidenceRecord(
            claim_id="c-test",
            claim=claim.claim,
            stated_source=claim.stated_source,
            as_of=claim.as_of,
            topic="Test",
            official_authority="UN",
            primary_sources=[],
            evidence_status="no_public_primary_record_found",
            key_finding="Only news reporting available.",
        )
        stage1 = Stage1Evaluation(
            claim_id="c-test",
            verdict="supported",
            primary_source="https://www.reuters.com/article/test",
            reasoning="Reuters reported this fact.",
            evidence_directness=0.5,
            evidence_completeness=0.5,
            exact_match_score=0.5,
            ambiguity_score=0.5,
        )
        stage2 = validator.validate(analyzed, evidence, stage1)
        self.assertFalse(stage2.approved)
        self.assertEqual(stage2.audited_verdict, "unverifiable")


if __name__ == "__main__":
    unittest.main()
