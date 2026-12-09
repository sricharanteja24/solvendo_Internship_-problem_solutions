"""Confidence Calibration & Three-Class Brier Score Engine.

Implements Solvendo's exact three-class Brier score formula:
    - Chosen verdict receives probability c in [0.34, 1.0].
    - Remaining probability (1 - c) is split equally: (1 - c)/2 each for the other two verdicts.
    - Brier = sum_{k in 3 classes} (p_k - y_k)^2.
        * If right: 1.5 * (1 - c)^2
        * If wrong: 1.5 * c^2 + 0.5
        * Analytical expectation under honest calibration (P(right) = c):
          E[Brier(c)] = 0.5 + c - 1.5 * c^2
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from config import CALIBRATION_CONFIG
from src.schemas import (
    ClaimEvidenceRecord,
    FinalAnswer,
    Stage1Evaluation,
    Stage2Validation,
    VerdictType,
)

ALL_VERDICTS: Tuple[VerdictType, VerdictType, VerdictType] = (
    "supported",
    "contradicted",
    "unverifiable",
)


def verdict_probabilities(chosen_verdict: VerdictType, confidence: float) -> Dict[VerdictType, float]:
    """Convert (verdict, confidence) into Solvendo's 3-class probability distribution."""
    c = float(confidence)
    other = (1.0 - c) / 2.0
    return {v: (c if v == chosen_verdict else other) for v in ALL_VERDICTS}


def brier_score_single(
    chosen_verdict: VerdictType,
    confidence: float,
    ground_truth: VerdictType,
) -> float:
    """Compute exact 3-class Brier score for a single claim."""
    probs = verdict_probabilities(chosen_verdict, confidence)
    return sum((probs[v] - (1.0 if v == ground_truth else 0.0)) ** 2 for v in ALL_VERDICTS)


def brier_score_dataset(
    predictions: Iterable[Tuple[VerdictType, float]],
    ground_truths: Iterable[VerdictType],
) -> float:
    """Compute mean 3-class Brier score across a dataset."""
    scores = [
        brier_score_single(pred_v, pred_c, gt)
        for (pred_v, pred_c), gt in zip(predictions, ground_truths)
    ]
    if not scores:
        raise ValueError("Cannot compute Brier score on empty dataset")
    return sum(scores) / len(scores)


def expected_brier_for_confidence(confidence: float) -> float:
    """Analytical expected Brier score assuming P(correct) == confidence."""
    c = float(confidence)
    return 0.5 + c - 1.5 * (c ** 2)


class ConfidenceCalibrator:
    """Evidence-feature-based confidence estimator calibrated for 3-class Brier scoring.

    Never blindly trusts LLM self-reported confidence or assigns 1.0.
    Caps maximum confidence at 0.98 to protect against catastrophic 2.0 penalties.
    """

    def calibrate(
        self,
        evidence: ClaimEvidenceRecord,
        stage1: Stage1Evaluation,
        stage2: Stage2Validation,
    ) -> float:
        verdict = stage2.audited_verdict

        if verdict == "supported":
            base = CALIBRATION_CONFIG.supported_base
        elif verdict == "contradicted":
            base = CALIBRATION_CONFIG.contradicted_base
        elif evidence.evidence_status == "structurally_non_public":
            base = CALIBRATION_CONFIG.unverifiable_structural_base
        else:
            base = CALIBRATION_CONFIG.unverifiable_search_base

        # Authority bonus/penalty
        max_auth = max((d.authority_score for d in evidence.primary_sources), default=0.0)
        if verdict in {"supported", "contradicted"}:
            auth_adj = 0.01 if max_auth >= 0.98 else (-0.05 if max_auth < 0.90 else 0.0)
        else:
            auth_adj = 0.0

        # Nuance / ambiguity penalty from primary dossier & Stage-1
        nuance_penalty = evidence.nuance_penalty

        # Stage-2 independent audit adjustment
        audit_adj = stage2.calibration_adjustment

        calibrated = base + auth_adj - nuance_penalty + audit_adj
        clamped = max(CALIBRATION_CONFIG.min_confidence, min(CALIBRATION_CONFIG.max_confidence, calibrated))
        return round(clamped, 2)

    @staticmethod
    def estimate_dataset_expectations(answers: List[FinalAnswer]) -> Tuple[int, float]:
        """Compute analytical expected_correct and expected_brier from calibrated confidences."""
        expected_correct_float = sum(a.confidence for a in answers)
        expected_brier_float = sum(expected_brier_for_confidence(a.confidence) for a in answers) / len(answers)
        return round(expected_correct_float), round(expected_brier_float, 4)
