#!/usr/bin/env python3
"""Main entry point for the Solvendo Problem B Geopolitical Claim Verification System.

Usage:
    python3 main.py                      # Run full pipeline (uses cached verified evidence + deterministic audit)
    python3 main.py --live-llm           # Enable live LLM Stage-1 evaluation (requires GEMINI_API_KEY / OPENAI_API_KEY)
    python3 main.py --workers 6          # Parallel claim verification
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

from config import (
    DATA_DIR,
    DEFAULT_ANSWERS_PATH,
    DEFAULT_CLAIMS_CHECK_PATH,
    DEFAULT_CLAIMS_PATH,
    DEFAULT_ERROR_REPORT_PATH,
    PROJECT_ROOT,
)
from src.claim_analyzer import ClaimAnalyzer
from src.confidence_calibrator import ConfidenceCalibrator
from src.evidence_evaluator import EvidenceEvaluator
from src.output_generator import OutputGenerator
from src.schemas import (
    AnalyzedClaim,
    ClaimEvidenceRecord,
    ClaimInput,
    FinalAnswer,
    Stage2Validation,
)
from src.source_retriever import SourceRetriever
from src.verdict_validator import VerdictValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("solvendo_verifier")


def verify_single_claim(
    claim: ClaimInput,
    analyzer: ClaimAnalyzer,
    retriever: SourceRetriever,
    evaluator: EvidenceEvaluator,
    validator: VerdictValidator,
    calibrator: ConfidenceCalibrator,
) -> Tuple[AnalyzedClaim, ClaimEvidenceRecord, Stage2Validation, FinalAnswer]:
    analyzed = analyzer.analyze(claim)
    evidence = retriever.retrieve_for_claim(analyzed)
    stage1 = evaluator.evaluate(analyzed, evidence)
    stage2 = validator.validate(analyzed, evidence, stage1)
    confidence = calibrator.calibrate(evidence, stage1, stage2)

    final_answer = FinalAnswer(
        claim_id=claim.claim_id,
        verdict=stage2.audited_verdict,
        confidence=confidence,
        primary_source=stage1.primary_source,
        reasoning=stage1.reasoning,
    )
    return analyzed, evidence, stage2, final_answer


def run_pipeline(
    claims_path: Path = DEFAULT_CLAIMS_PATH,
    use_live_llm: bool = False,
    workers: int = 4,
) -> None:
    raw_claims = json.loads(claims_path.read_text(encoding="utf-8"))
    claims = [ClaimInput(**row) for row in raw_claims]
    logger.info("Loaded %d claims from %s", len(claims), claims_path)

    analyzer = ClaimAnalyzer()
    retriever = SourceRetriever()
    evaluator = EvidenceEvaluator(use_live_llm=use_live_llm)
    validator = VerdictValidator()
    calibrator = ConfidenceCalibrator()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(
            pool.map(
                lambda c: verify_single_claim(c, analyzer, retriever, evaluator, validator, calibrator),
                claims,
            )
        )

    analyzed_list = [r[0] for r in results]
    evidence_list = [r[1] for r in results]
    validation_list = [r[2] for r in results]
    answers = [r[3] for r in results]

    # Write outputs to both outputs/ and project root (for direct Solvendo submission)
    OutputGenerator.write_answers(answers, [DEFAULT_ANSWERS_PATH, PROJECT_ROOT / "answers.json"])
    check = OutputGenerator.write_claims_check(
        answers, [DEFAULT_CLAIMS_CHECK_PATH, PROJECT_ROOT / "claims_check.json"]
    )
    OutputGenerator.write_error_and_audit_report(
        answers, evidence_list, validation_list, DEFAULT_ERROR_REPORT_PATH
    )
    OutputGenerator.write_claim_analysis_report(analyzed_list, DATA_DIR / "claim_analysis_report.json")

    counts = {v: sum(1 for a in answers if a.verdict == v) for v in ("supported", "contradicted", "unverifiable")}
    logger.info(
        "Verification complete: %s | expected_correct=%d/30 | expected_brier=%.4f",
        counts,
        check.expected_correct,
        check.expected_brier,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Solvendo Problem B — Geopolitical Claim Verifier")
    parser.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS_PATH, help="Path to claims.json")
    parser.add_argument("--live-llm", action="store_true", help="Use live LLM API for Stage-1 evaluation")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads")
    args = parser.parse_args()
    run_pipeline(claims_path=args.claims, use_live_llm=args.live_llm, workers=args.workers)


if __name__ == "__main__":
    main()
