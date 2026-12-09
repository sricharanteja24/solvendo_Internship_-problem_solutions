# Solvendo Internship 2026 — Problem B: The Verifier

An evidence-driven geopolitical claim verification system built to verify all 30 statements in `data/claims.json` as of `2026-12-04`, citing authoritative primary official documents and producing Brier-calibrated confidence scores.

## Submission Files (Exact Solvendo PDF Specification)

- `answers.json` (also synced at `outputs/answers.json`) — 30 verified entries matching `check_format.py`.
- `claims_check.json` (also synced at `outputs/claims_check.json`) — expected correctness, expected three-class Brier score, and measurement methodology.
- `check_format.py` — Official Solvendo format checker (passes with exit code 0).

## Quick Start

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the verification pipeline (deterministic cached-evidence mode, no API key required)
python3 main.py

# 4. Optional: run with live LLM Stage-1 evaluation
cp .env.example .env  # add GEMINI_API_KEY or OPENAI_API_KEY
python3 main.py --live-llm --workers 6

# 5. Validate output format against Solvendo's official checker
python3 check_format.py answers.json data/claims.json

# 6. Run the full unit & integration test suite
python3 -m unittest discover -s tests -v

# 7. Evaluate against a ground-truth label file (when available)
python3 evaluate.py answers.json path/to/ground_truth.json
```

## Architecture Overview

1. **Claim Understanding (`src/claim_analyzer.py`)** — Extracts geopolitical topic, official authority, dates, numerical figures, atomic propositions, structural unverifiability cues, and known verification traps (signatories vs. states parties, ordinal accession ranks, `as_of` temporal anchors, treaty text vs. historical dates).
2. **Primary Source Retrieval (`src/source_retriever.py` & `src/document_processor.py`)** — Prioritizes official depositary/institutional domains (`treaties.un.org`, `legal.un.org`, `un.org`, `wto.org`, `nato.int`), enforces primary-vs-secondary domain scoring, caches responses on disk, parses HTML/PDF/JSON/CSV, and sanitizes untrusted text against prompt injection.
3. **Stage-1 Evidence Evaluator (`src/evidence_evaluator.py`)** — Compares each claim and its `as_of` date against primary-source passages (supports live Gemini/OpenAI structured JSON calls plus deterministic replay over verified evidence dossiers in `evidence/claim_evidence/`).
4. **Stage-2 Independent Validator (`src/verdict_validator.py`)** — Adversarially audits Stage-1 verdicts to verify primary-source authority (automatically downgrading news-only definitive claims to `unverifiable`), temporal alignment, and compound-claim completeness.
5. **Confidence Calibrator (`src/confidence_calibrator.py`)** — Computes evidence-feature-based confidence scores capped at `0.98` (never `1.0` or raw LLM self-reported confidence) and implements Solvendo's exact three-class Brier score formula.
6. **Output Generator (`src/output_generator.py`)** — Produces schema-validated `answers.json`, `claims_check.json`, `outputs/error_report.json`, and `data/claim_analysis_report.json`.

See `REPORT.md` for the full 30-claim analysis, trap taxonomy, model selection rationale, and calibration math.
