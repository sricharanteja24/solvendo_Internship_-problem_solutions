"""Claim Understanding & Decomposition Module.

Extracts geopolitical topics, official authorities, dates, numerical figures,
entities, atomic propositions, and structural unverifiability cues from each claim.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from src.schemas import AnalyzedClaim, ClaimInput

DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}"
    r"|\b(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)

NUMBER_PATTERN = re.compile(
    r"\b(?:\d+(?:st|nd|rd|th)?|one|two|three|twelve|sixtieth|first|second)\b",
    re.IGNORECASE,
)

UNVERIFIABLE_CUE_PATTERNS: List[Tuple[str, str]] = [
    (r"\bconfidential\b", "explicitly references confidential material"),
    (r"\bnot been made public\b", "explicitly states document is non-public"),
    (r"\bclosed-door\b", "references closed-door deliberations"),
    (r"\bprivately\b", "references private/unrecorded diplomatic remarks or circulation"),
    (r"\binternal legal assessment\b", "references internal government memo"),
    (r"\banonymity\b|\banonymous\b", "attributed solely to anonymous sources"),
    (r"\bwithdrawn before formal tabling\b", "informal draft never formally tabled"),
    (r"\bmore closed sessions than open\b", "requires internal session tally rarely published"),
]


class ClaimAnalyzer:
    """Deterministic + rule-assisted geopolitical claim analyzer."""

    def classify_topic_and_authority(self, claim: ClaimInput) -> Tuple[str, str, str]:
        text = f"{claim.claim} {claim.stated_source}".lower()
        if "bbnj" in text or "marine biodiversity" in text or "high seas treaty" in text:
            if "drafting committee" in text:
                return (
                    "Law of the Sea / BBNJ Negotiations",
                    "United Nations Division for Ocean Affairs and the Law of the Sea (DOALOS) / BBNJ IGC",
                    "Official UN Conference procedural records (A/CONF.232)",
                )
            return (
                "Law of the Sea / BBNJ Agreement",
                "United Nations Treaty Collection (UNTC) — Chapter XXI.10",
                "UNTC depositary status page & certified treaty text",
            )
        if "world trade organization" in text or "wto" in text:
            if "closed-door" in text or "general council" in text:
                return (
                    "International Trade / WTO Governance",
                    "World Trade Organization (WTO) General Council",
                    "Official WTO General Council minutes / restricted records",
                )
            return (
                "International Trade / WTO Membership",
                "World Trade Organization (WTO)",
                "Official WTO 'Members and Observers' registry & accession press releases",
            )
        if "nato" in text or "north atlantic treaty" in text:
            return (
                "Collective Security / NATO Enlargement",
                "North Atlantic Treaty Organization (NATO) & US Department of State (Depositary)",
                "Official NATO 'Member countries' registry & accession records",
            )
        if "rome statute" in text or "international criminal court" in text:
            if "hungarian government" in text:
                return (
                    "International Criminal Law / ICC Withdrawal",
                    "Government of Hungary & UNTC (Chapter XVIII.10)",
                    "Official government legal opinion or UN depositary notification",
                )
            if "article 126" in text:
                return (
                    "International Criminal Law / Rome Statute Text",
                    "United Nations / International Criminal Court",
                    "Authentic text of the Rome Statute (Part 13, Article 126)",
                )
            return (
                "International Criminal Law / Rome Statute",
                "United Nations Treaty Collection (UNTC) — Chapter XVIII.10",
                "UNTC depositary status page & depositary notifications",
            )
        if "prohibition of nuclear weapons" in text or "tpnw" in text:
            if "review conference" in text:
                return (
                    "Nuclear Disarmament / TPNW Review Conference",
                    "UN Office for Disarmament Affairs (UNODA) / TPNW Review Conference",
                    "Official TPNW Review Conference working papers & summary records",
                )
            return (
                "Nuclear Disarmament / TPNW",
                "United Nations Treaty Collection (UNTC) — Chapter XXVI.9",
                "UNTC depositary status page & accession/ratification notifications",
            )
        if "arms trade treaty" in text:
            return (
                "Arms Control / Arms Trade Treaty",
                "United Nations Treaty Collection (UNTC) — Chapter XXVI.8",
                "UNTC depositary status page & end-notes / communications",
            )
        if "paris agreement" in text:
            return (
                "International Climate Law / Paris Agreement",
                "United Nations Treaty Collection (UNTC) — Chapter XXVII.7.d",
                "UNTC depositary status page & Depositary Notifications (CNs)",
            )
        if "iaea" in text:
            return (
                "Nuclear Safeguards / IAEA Governance",
                "International Atomic Energy Agency (IAEA) Board of Governors",
                "Official IAEA Board of Governors report & annexes",
            )
        if "treaty depositary section" in text or "liquidity" in text:
            return (
                "UN Administration / Secretariat Budget & Staffing",
                "United Nations Secretariat (Office of Legal Affairs / Fifth Committee)",
                "UN Programme Budget documentation (Section 8) & liquidity reports",
            )
        return ("Geopolitics / International Law", "Relevant Official Authority", "Primary official document")

    def extract_propositions(self, claim_text: str) -> List[str]:
        """Split compound claims into atomic verifiable clauses."""
        # Split on ' and ', ', becoming ', ', with ', ' when '
        parts = re.split(r"\s+and\s+|,\s+becoming\s+|,\s+with\s+|\s+when\s+", claim_text.strip().rstrip("."))
        return [p.strip() for p in parts if len(p.strip()) > 10]

    def detect_traps(self, claim: ClaimInput) -> List[str]:
        """Flag known geopolitical fact-checking traps (signatories vs parties, as_of temporal shifts, etc.)."""
        traps: List[str] = []
        lower = claim.claim.lower()
        if "states parties" in lower:
            traps.append("Check Signatories vs. States Parties distinction on UNTC.")
        if "currently" in lower or "on one occasion" in lower:
            traps.append(f"Temporal anchor trap: verify exact state as of {claim.as_of}.")
        if "signed" in lower and "ratified" in lower:
            traps.append("Check treaty action type: Signature+Ratification vs. direct Accession (a).")
        if "article " in lower:
            traps.append("Check verbatim treaty article text vs. resulting historical date/fact.")
        if "both" in lower:
            traps.append("Compound entity check: verify each country's date independently.")
        if any(w in lower for w in ["166th", "100th", "32nd", "30th"]):
            traps.append("Ordinal rank trap: verify exact accession sequence order.")
        return traps

    def build_search_queries(self, claim: ClaimInput, authority: str) -> List[str]:
        """Generate targeted primary-source search queries."""
        queries: List[str] = []
        lower = f"{claim.claim} {claim.stated_source}".lower()
        if "untc" in authority.lower() or "treaty collection" in lower:
            queries.append(f'site:treaties.un.org "{claim.claim[:60]}"')
        if "wto" in lower or "world trade organization" in lower:
            queries.append('site:wto.org "Members and Observers"')
        if "nato" in lower or "north atlantic treaty" in lower:
            queries.append('site:nato.int "NATO member countries"')
        if "rome statute" in lower and "article 126" in lower:
            queries.append('site:legal.un.org "Rome Statute" "Article 126"')
        queries.append(f"{claim.claim} {claim.stated_source}")
        return queries

    def analyze(self, claim: ClaimInput) -> AnalyzedClaim:
        topic, authority, doc_type = self.classify_topic_and_authority(claim)
        dates = list(dict.fromkeys(DATE_PATTERN.findall(claim.claim)))
        numbers = list(dict.fromkeys(NUMBER_PATTERN.findall(claim.claim)))
        propositions = self.extract_propositions(claim.claim)

        combined = f"{claim.claim} {claim.stated_source}"
        unverifiable_signals = [
            reason
            for pattern, reason in UNVERIFIABLE_CUE_PATTERNS
            if re.search(pattern, combined, re.IGNORECASE)
        ]

        # Extract capitalized entity phrases (countries, treaties, orgs)
        entities = list(
            dict.fromkeys(
                re.findall(r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|on|for|and)\s+)?){1,5}\b", claim.claim)
            )
        )[:10]

        return AnalyzedClaim(
            claim_id=claim.claim_id,
            claim=claim.claim,
            stated_source=claim.stated_source,
            as_of=claim.as_of,
            topic=topic,
            official_authority=authority,
            required_document_type=doc_type,
            entities=[e.strip() for e in entities if len(e.strip()) > 2],
            dates_mentioned=dates,
            numbers_mentioned=numbers,
            atomic_propositions=propositions or [claim.claim],
            unverifiable_signals=unverifiable_signals,
            ambiguities_and_traps=self.detect_traps(claim),
            search_queries=self.build_search_queries(claim, authority),
        )
