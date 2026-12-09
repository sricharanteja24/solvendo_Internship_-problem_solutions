"""Primary Source Retrieval & Caching Module.

Prioritizes official authoritative domains (UNTC, WTO, NATO, ICC, IAEA, official
governments), enforces source-authority scoring, caches HTTP responses on disk,
and handles retries and rate limiting gracefully.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from config import (
    AUTHORITATIVE_DOMAINS,
    CACHE_DIR,
    EVIDENCE_DIR,
    RETRIEVAL_CONFIG,
    SECONDARY_LEAD_DOMAINS,
)
from src.document_processor import DocumentProcessor
from src.schemas import AnalyzedClaim, ClaimEvidenceRecord, SourceDocument

logger = logging.getLogger(__name__)


def classify_domain_authority(url: str) -> Tuple[bool, float]:
    """Return (is_primary_official, authority_score) for a given URL."""
    if not url or not url.startswith(("http://", "https://")):
        return False, 0.0
    host = (urlparse(url).hostname or "").lower()
    for sec in SECONDARY_LEAD_DOMAINS:
        if host == sec or host.endswith("." + sec):
            return False, 0.35
    for domain, score in AUTHORITATIVE_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return True, score
    return False, 0.40


class SourceRetriever:
    """Retrieves and caches primary official documents or loads curated evidence dossiers."""

    def __init__(
        self,
        evidence_dir: Path = EVIDENCE_DIR,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.evidence_dir = evidence_dir
        self.cache_dir = cache_dir
        self.processor = DocumentProcessor()
        self._last_request_ts: float = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": RETRIEVAL_CONFIG.user_agent})

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < RETRIEVAL_CONFIG.min_request_interval_seconds:
            time.sleep(RETRIEVAL_CONFIG.min_request_interval_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def fetch_url(self, url: str, keywords: Optional[List[str]] = None) -> SourceDocument:
        """Fetch a URL with disk caching, retries, and format-aware passage extraction."""
        is_primary, auth_score = classify_domain_authority(url)
        retrieval_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        if RETRIEVAL_CONFIG.enable_disk_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cp = self._cache_path(url)
            if cp.exists():
                cached = json.loads(cp.read_text(encoding="utf-8"))
                return SourceDocument(**cached)

        last_error: Optional[str] = None
        for attempt in range(1, RETRIEVAL_CONFIG.max_retries + 1):
            try:
                self._respect_rate_limit()
                resp = self.session.get(url, timeout=RETRIEVAL_CONFIG.timeout_seconds)
                resp.raise_for_status()
                ctype = resp.headers.get("Content-Type", "").lower()

                if "pdf" in ctype or url.lower().endswith(".pdf"):
                    pages = self.processor.parse_pdf(resp.content)
                    full_text = "\n\n".join(f"[Page {p}] {t}" for p, t in pages)
                    doc_fmt = "pdf"
                elif "json" in ctype or url.lower().endswith(".json"):
                    full_text = self.processor.parse_json(resp.text)
                    doc_fmt = "json"
                elif "csv" in ctype or url.lower().endswith(".csv"):
                    full_text = self.processor.parse_csv(resp.text)
                    doc_fmt = "csv"
                else:
                    full_text = self.processor.parse_html(resp.text)
                    doc_fmt = "html"

                passages = self.processor.extract_relevant_passages(
                    full_text, keywords or [], window_chars=800, max_passages=4
                )
                doc = SourceDocument(
                    url=url,
                    title=urlparse(url).path.split("/")[-1] or urlparse(url).hostname or url,
                    issuing_authority=urlparse(url).hostname or "Unknown",
                    is_primary_official=is_primary,
                    authority_score=auth_score,
                    document_format=doc_fmt,
                    retrieval_date=retrieval_date,
                    extracted_passages=passages,
                )
                if RETRIEVAL_CONFIG.enable_disk_cache:
                    self._cache_path(url).write_text(doc.model_dump_json(indent=2), encoding="utf-8")
                return doc
            except Exception as exc:
                last_error = str(exc)
                logger.warning("Attempt %d failed for %s: %s", attempt, url, exc)
                time.sleep(RETRIEVAL_CONFIG.backoff_base_seconds * attempt)

        return SourceDocument(
            url=url,
            title="Unavailable Source",
            issuing_authority=urlparse(url).hostname or "Unknown",
            is_primary_official=is_primary,
            authority_score=0.0,
            document_format="unavailable",
            retrieval_date=retrieval_date,
            extracted_passages=[],
            access_limitation=f"Retrieval failed after {RETRIEVAL_CONFIG.max_retries} attempts: {last_error}",
        )

    def load_cached_evidence(self, claim_id: str) -> Optional[ClaimEvidenceRecord]:
        """Load verified primary-source evidence dossier for a claim if present."""
        path = self.evidence_dir / f"{claim_id}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ClaimEvidenceRecord(**data)

    def retrieve_for_claim(
        self,
        analyzed: AnalyzedClaim,
        live_urls: Optional[Dict[str, List[str]]] = None,
    ) -> ClaimEvidenceRecord:
        """Retrieve evidence dossier (preferring cached verified dossiers, with live URL fallback)."""
        cached = self.load_cached_evidence(analyzed.claim_id)
        if cached is not None:
            return cached

        urls = (live_urls or {}).get(analyzed.claim_id, [])
        primary_docs: List[SourceDocument] = []
        secondary_docs: List[SourceDocument] = []
        for url in urls:
            doc = self.fetch_url(url, keywords=analyzed.entities + analyzed.dates_mentioned)
            if doc.is_primary_official:
                primary_docs.append(doc)
            else:
                secondary_docs.append(doc)

        status = (
            "structurally_non_public"
            if analyzed.unverifiable_signals and not primary_docs
            else "no_public_primary_record_found"
        )
        return ClaimEvidenceRecord(
            claim_id=analyzed.claim_id,
            claim=analyzed.claim,
            stated_source=analyzed.stated_source,
            as_of=analyzed.as_of,
            topic=analyzed.topic,
            official_authority=analyzed.official_authority,
            primary_sources=primary_docs,
            secondary_leads=secondary_docs,
            evidence_status=status,
            key_finding="Live retrieval completed; awaiting LLM evaluation."
            if primary_docs
            else "No public primary official document found.",
            temporal_check_passed=True,
        )
