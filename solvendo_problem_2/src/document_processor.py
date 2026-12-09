"""Document Processing & Passage Retrieval Module.

Supports HTML, PDF, JSON, and CSV parsing, relevant passage extraction,
and prompt-injection sanitization (treating all retrieved document text strictly
as untrusted evidence).
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import List, Tuple
from bs4 import BeautifulSoup
from pypdf import PdfReader

# Patterns commonly used in indirect prompt-injection attacks inside web pages/PDFs
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+a", re.IGNORECASE),
    re.compile(r"output\s+verdict\s*:\s*(?:supported|contradicted)", re.IGNORECASE),
]


class DocumentProcessor:
    """Parses official documents and extracts high-signal passages safely."""

    @staticmethod
    def sanitize_untrusted_text(text: str) -> str:
        """Neutralize any prompt-injection patterns and normalize whitespace."""
        cleaned = text
        for pattern in INJECTION_PATTERNS:
            cleaned = pattern.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def parse_html(self, raw_html: str) -> str:
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        return self.sanitize_untrusted_text(text)

    def parse_pdf(self, pdf_bytes: bytes) -> List[Tuple[int, str]]:
        """Extract text page-by-page preserving 1-indexed page numbers."""
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages: List[Tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            cleaned = self.sanitize_untrusted_text(text)
            if cleaned:
                pages.append((idx, cleaned))
        return pages

    def parse_json(self, raw_json: str) -> str:
        data = json.loads(raw_json)
        return self.sanitize_untrusted_text(json.dumps(data, indent=2, ensure_ascii=False))

    def parse_csv(self, raw_csv: str, max_rows: int = 200) -> str:
        reader = csv.reader(io.StringIO(raw_csv))
        lines = [" | ".join(row) for _, row in zip(range(max_rows), reader)]
        return self.sanitize_untrusted_text("\n".join(lines))

    def extract_relevant_passages(
        self,
        text: str,
        keywords: List[str],
        window_chars: int = 500,
        max_passages: int = 5,
    ) -> List[str]:
        """Score paragraphs by keyword overlap and return top relevant passages."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if len(p.strip()) >= 25]
        if not paragraphs:
            return [text[:window_chars]] if text else []

        norm_keywords = [k.lower() for k in keywords if len(k) > 2]
        scored = []
        for para in paragraphs:
            low = para.lower()
            hits = sum(1 for kw in norm_keywords if kw in low)
            if hits > 0:
                scored.append((hits, para[:window_chars]))

        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return [paragraphs[0][:window_chars]]
        return [p for _, p in scored[:max_passages]]
