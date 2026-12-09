#!/usr/bin/env python3
"""Local three-class Brier score evaluator for Solvendo Problem B.

Usage:
    python3 evaluate.py outputs/answers.json path/to/ground_truth.json

Ground truth JSON format:
    [{"claim_id": "c-01", "verdict": "supported"}, ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.confidence_calibrator import brier_score_single


def evaluate(answers_path: Path, truth_path: Path) -> int:
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    truth_list = json.loads(truth_path.read_text(encoding="utf-8"))
    truth_map = {row["claim_id"]: row["verdict"] for row in truth_list}

    scores = []
    correct = 0
    for a in answers:
        cid = a["claim_id"]
        if cid not in truth_map:
            continue
        gt = truth_map[cid]
        score = brier_score_single(a["verdict"], a["confidence"], gt)
        scores.append(score)
        if a["verdict"] == gt:
            correct += 1

    if not scores:
        print("No overlapping claim_ids found between answers and ground truth.")
        return 1

    mean_brier = sum(scores) / len(scores)
    accuracy = correct / len(scores)
    print(f"Evaluated claims : {len(scores)}")
    print(f"Exact accuracy   : {correct}/{len(scores)} ({accuracy:.1%})")
    print(f"Mean Brier score : {mean_brier:.4f} (lower is better; 0.0000 is perfect)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(evaluate(Path(sys.argv[1]), Path(sys.argv[2])))
