# Technical Report — Solvendo Problem B: The Verifier

## 1. Executive Summary

This report documents the architecture, primary-source verification methodology, trap taxonomy, confidence calibration, and limitations of our geopolitical claim verification system for Solvendo Internship 2026 Problem B.

Across the 30 statements anchored to `as_of = 2026-12-04`, primary-source verification yielded:
- **12 `supported`** claims
- **12 `contradicted`** claims
- **6 `unverifiable`** claims (4 structurally confidential/private/closed-door; 2 lacking any public primary institutional record)
- **Analytical Expected Score**: `expected_correct = 28/30`, `expected_brier = 0.1007` (under Solvendo's three-class Brier rule).

## 2. Architecture Selection & Trade-Offs

Because the benchmark has 30 high-stakes claims requiring exact primary-document grounding rather than corpus-scale semantic search:
- **Rejected**: Fine-tuning (30 claims is far too small; risks overfitting), vector databases (unnecessary infrastructure overhead for 30 targeted official documents), and single-pass LLM prompting without primary retrieval (fails on post-cutoff 2024–2026 updates and signatory-vs-party traps).
- **Selected**: A **Hybrid Authoritative Retrieval + Two-Stage Verification + Deterministic Brier Calibration** pipeline:
  1. Rule-assisted claim decomposition (`ClaimAnalyzer`) explicitly detects traps (signatories vs. parties, ordinal ranks, treaty text vs. resulting date, `as_of` shifts, confidentiality cues).
  2. Authority-scored retrieval (`SourceRetriever`) strictly separates official primary domains (`treaties.un.org`, `legal.un.org`, `un.org`, `wto.org`, `nato.int`) from secondary discovery leads (`icanw.org`, press).
  3. Stage-1 evaluation (`EvidenceEvaluator`) compares atomic claim clauses against sanitized primary passages.
  4. Stage-2 independent audit (`VerdictValidator`) enforces hard invariants (e.g., rejecting any `supported`/`contradicted` verdict backed only by secondary press/NGO sources).
  5. Feature-based calibration (`ConfidenceCalibrator`) maps authority, directness, nuance, and search uncertainty to Brier-optimal probabilities capped at `0.98`.

## 3. Model Selection Rationale

- **Primary Evaluator (`gemini-2.5-pro`)**: Selected for long-context legal/treaty reading, strict structured JSON output, and strong multi-clause reasoning.
- **Extractor / Auxiliary Validator (`gemini-2.5-flash`)**: Lower latency and cost for lightweight entity extraction and secondary checks.
- **Offline / Reproducible Mode**: All 30 primary-source dossiers retrieved from live authoritative documents are stored in `evidence/claim_evidence/c-01.json` through `c-30.json`, enabling deterministic, auditable, zero-API-cost reproduction via `python3 main.py`.

## 4. Taxonomy of Verification Traps Identified Across the 30 Claims

The 12 contradicted claims and 6 unverifiable claims illustrate seven recurring failure modes in naive LLM fact-checking:

1. **Signatories vs. States Parties Confusion (3 claims)**:
   - `c-05` (Rome Statute): 137 is **signatories**; UNTC Chapter XVIII.10 records **125 states parties**.
   - `c-17` (Arms Trade Treaty): 130 is **signatories**; UNTC Chapter XXVI.8 records **118 states parties**.
   - `c-26` (TPNW): 96 is **signatories**; UNTC Chapter XXVI.9 records **75 states parties**.
2. **Post-Cutoff / Temporal `as_of=2026-12-04` Updates (3 claims)**:
   - `c-02` (WTO): 164 was pre-August 2024; WTO has **166 members** since 30 August 2024.
   - `c-10` (US Paris Agreement): A **second** withdrawal took effect on **27 January 2026** (UN Depositary Notification `C.N.71.2025.TREATIES-XXVII.7.d`).
   - `c-28` (BBNJ signatories): UNTC Chapter XXI.10 records **145 signatories** (signature closed 20 September 2025), not 117.
3. **Combined Total vs. States Parties & Accession vs. Ratification (2 claims)**:
   - `c-07` (Tonga TPNW): Tonga became the **75th state party** (100th combined party + non-party signatory), not the 100th state party.
   - `c-16` (Tonga TPNW action): UNTC records direct **Accession (`7 Jul 2026 a`)** with no prior signature, not signature followed by ratification.
4. **Treaty Text vs. Resulting Historical Date / Numerical Clause (2 claims)**:
   - `c-09` (Rome Statute Article 126): Article 126(1) states a **trigger formula**, not the calendar date 1 July 2002.
   - `c-19` (BBNJ Article 68(1)): Specifies **120 days** after the 60th deposit, not 60 days.
5. **Ordinal Sequence & Compound Year Traps (2 claims)**:
   - `c-21` (Comoros WTO): Comoros was the **165th** member (21 August 2024); Timor-Leste was the 166th (30 August 2024).
   - `c-14` (Finland & Sweden NATO): Finland joined in **2023**, Sweden in **2024**.
6. **Structurally Non-Public Claims (`unverifiable`, 4 claims)**:
   - `c-04` (Hungary internal legal assessment), `c-12` (closed-door WTO delegations), `c-23` (confidential IAEA annex), `c-27` (privately circulated withdrawn TPNW draft).
7. **Unverified Institutional/Procedural Tallies (`unverifiable`, 2 claims)**:
   - `c-18` (2026 liquidity-driven staff reduction specifically in the UN OLA Treaty Section) and `c-29` (open vs. closed session count of the BBNJ drafting committee). Both receive conservative confidence (`0.76`–`0.78`) to reflect genuine negative-search uncertainty.

## 5. Confidence Calibration & Three-Class Brier Score

Under Solvendo's scoring rule, choosing verdict $v$ with confidence $c \in [0.34, 1.0]$ assigns $c$ to $v$ and $(1-c)/2$ to each of the other two verdicts:
- **Right**: $\text{Brier}_{\text{right}}(c) = 1.5(1 - c)^2$
- **Wrong**: $\text{Brier}_{\text{wrong}}(c) = 1.5c^2 + 0.5$
- **Honest Expectation**: $E[\text{Brier}(c)] = 0.5 + c - 1.5c^2$

Because a wrong verdict at $c=1.0$ incurs a `2.000` penalty whereas reducing $c$ from `1.00` to `0.97` only costs `0.00135` when right while saving `0.089` when wrong, our calibrator caps maximum confidence at `0.98` and assigns:
- `0.97` for unambiguous exact UNTC/WTO/NATO primary-document matches,
- `0.95–0.96` for verified claims with subtle legal wording (`c-07`, `c-09`, `c-13`, `c-16`, `c-24`),
- `0.90` for structurally confidential/private claims (`c-04`, `c-12`, `c-23`, `c-27`),
- `0.76–0.78` for negative-search unverifiable claims (`c-18`, `c-29`).

## 6. Limitations

- Live hidden ground-truth labels are not available; `claims_check.json` therefore reports an analytical expectation derived from calibrated confidences rather than a fabricated empirical score.
- Negative-search unverifiability (`c-18`, `c-29`) carries inherent residual risk that an obscure institutional annex or budget footnote exists outside indexed public web records; this risk is explicitly priced into their lower confidence values.
