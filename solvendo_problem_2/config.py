"""Central configuration for the Solvendo Problem B Geopolitical Claim Verifier.

All API keys are loaded strictly from environment variables (never hardcoded).
Supports live LLM verification (Gemini / OpenAI / Anthropic) as well as
deterministic cached-evidence replay mode when running offline or auditing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
EVIDENCE_DIR = PROJECT_ROOT / "evidence" / "claim_evidence"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / "evidence" / "http_cache"

DEFAULT_CLAIMS_PATH = DATA_DIR / "claims.json"
DEFAULT_ANSWERS_PATH = OUTPUTS_DIR / "answers.json"
DEFAULT_CLAIMS_CHECK_PATH = OUTPUTS_DIR / "claims_check.json"
DEFAULT_ERROR_REPORT_PATH = OUTPUTS_DIR / "error_report.json"

# Official authoritative domains prioritized for primary-source verification
AUTHORITATIVE_DOMAINS: Dict[str, float] = {
    "treaties.un.org": 1.00,
    "legal.un.org": 0.99,
    "un.org": 0.96,
    "wto.org": 0.99,
    "nato.int": 0.99,
    "icc-cpi.int": 0.98,
    "iaea.org": 0.98,
    "icj-cij.org": 0.99,
    "europa.eu": 0.95,
    "gov": 0.94,
    "int": 0.90,
}

# Secondary / non-primary domains usable ONLY as discovery leads, never as primary evidence
SECONDARY_LEAD_DOMAINS: List[str] = [
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "nytimes.com",
    "theguardian.com",
    "icanw.org",
    "banmonitor.org",
    "ipu.org",
    "wikipedia.org",
]


@dataclass(frozen=True)
class ModelConfig:
    """LLM model routing configuration."""

    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini"))
    # Primary evaluator: strong reasoning model for claim-vs-evidence comparison
    evaluator_model: str = field(
        default_factory=lambda: os.getenv("EVALUATOR_MODEL", "gemini-2.5-pro")
    )
    # Independent Stage-2 validator: separate prompt/persona or cross-family model
    validator_model: str = field(
        default_factory=lambda: os.getenv("VALIDATOR_MODEL", "gemini-2.5-flash")
    )
    # Lightweight extractor for entity/claim decomposition
    extractor_model: str = field(
        default_factory=lambda: os.getenv("EXTRACTOR_MODEL", "gemini-2.5-flash")
    )
    temperature: float = 0.0
    max_retries: int = 3
    timeout_seconds: int = 60

    @property
    def api_key(self) -> str:
        env_map = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        key_name = env_map.get(self.provider.lower(), "GEMINI_API_KEY")
        return os.getenv(key_name, "")


@dataclass(frozen=True)
class RetrievalConfig:
    """HTTP retrieval, rate-limiting, and caching configuration."""

    user_agent: str = "SolvendoVerifier/1.0 (+https://solvendo.io; research-verification)"
    timeout_seconds: int = 20
    max_retries: int = 3
    backoff_base_seconds: float = 1.5
    min_request_interval_seconds: float = 0.5
    max_passage_chars: int = 4000
    enable_disk_cache: bool = True


@dataclass(frozen=True)
class CalibrationConfig:
    """Bounds and discipline parameters for three-class Brier score calibration."""

    min_confidence: float = 0.34
    max_confidence: float = 0.98  # Cap below 1.0 to guard against catastrophic 2.0 Brier penalty
    supported_base: float = 0.96
    contradicted_base: float = 0.96
    unverifiable_structural_base: float = 0.90
    unverifiable_search_base: float = 0.78


MODEL_CONFIG = ModelConfig()
RETRIEVAL_CONFIG = RetrievalConfig()
CALIBRATION_CONFIG = CalibrationConfig()
