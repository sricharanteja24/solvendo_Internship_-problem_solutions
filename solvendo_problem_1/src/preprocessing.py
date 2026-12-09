"""Preprocessing and normalization for company registry records.

Handles:
- Legal suffix canonicalization and stripping (including common typos/variants)
- Standard business abbreviation expansion (& -> and, Intl. -> International, etc.)
- Spaceless core-name generation (recovers space-shift typos like 'YashornE xports')
- Character 3-gram and token set precomputation
- Swapped city / address_line detection and repair
- City extraction from address_line when city is missing
- Dynamic unambiguous city -> jurisdiction inference from the input registries
- Multi-format incorporation date parsing with DD/MM/YYYY vs MM/DD/YYYY ambiguity
  handling and invalid/sentinel date filtering ('N/A', '-', '0000-00-00', '31/02/1990')
- Numeric registry_ref extraction
"""

import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import pandas as pd

REQUIRED_COLUMNS = (
    "record_id",
    "name",
    "jurisdiction",
    "city",
    "address_line",
    "incorporated",
    "registry_ref",
)

# Ordered longest/most-specific first so compound suffixes match before simple ones.
LEGAL_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(private\s+limited|pvt\.?\s*ltd\.?|pvt\.?\s*limited|p\.?\s*ltd\.?|private\s+ltd\.?|prvate\s+limited)\b\.?", re.I), "PVT_LTD"),
    (re.compile(r"\b(pte\.?\s*ltd\.?|pte\.?\s*limited|pet\.?\s*ltd\.?)\b\.?", re.I), "PTE_LTD"),
    (re.compile(r"\b(co\.?\s*,?\s*ltd\.?)\b\.?", re.I), "CO_LTD"),
    (re.compile(r"\b(kabushiki?\s+kaisha|k\.?\s*k\.?)\b\.?", re.I), "KK"),
    (re.compile(r"\b(aktiengesellschaft|a\.?\s*g\.?)\b\.?", re.I), "AG"),
    (re.compile(r"\b(s\.?\s*a\.?\s*r\.?\s*l\.?|sarl)\b\.?", re.I), "SARL"),
    (re.compile(r"\b(g\.?\s*m\.?\s*b\.?\s*h\.?|gmbh)\b\.?", re.I), "GMBH"),
    (re.compile(r"\b(l\.?\s*l\.?\s*c\.?|llc)\b\.?", re.I), "LLC"),
    (re.compile(r"\b(p\.?\s*l\.?\s*c\.?|plc)\b\.?", re.I), "PLC"),
    (re.compile(r"\b(f\.?\s*z\.?\s*e\.?|fze)\b\.?", re.I), "FZE"),
    (re.compile(r"\b(b\.?\s*v\.?|bv)\b\.?", re.I), "BV"),
    (re.compile(r"\b(n\.?\s*v\.?|nv)\b\.?", re.I), "NV"),
    (re.compile(r"\b(s\.?\s*a\.?|sa)\b\.?", re.I), "SA"),
    (re.compile(r"\b(ltda\.?)\b\.?", re.I), "LTDA"),
    (re.compile(r"\b(limited|ltd\.?)\b\.?", re.I), "LTD"),
    (re.compile(r"\b(incorporated|incorrporated|inc\.?)\b\.?", re.I), "INC"),
    (re.compile(r"\b(corporation|corp\.?)\b\.?", re.I), "CORP"),
]

ABBR_MAP: Dict[str, str] = {
    "intl": "international",
    "bros": "brothers",
    "bors": "brothers",
    "o/s": "overseas",
    "os": "overseas",
    "pharma": "pharmaceuticals",
    "engg": "engineering",
    "elec": "electronics",
    "inds": "industries",
    "chem": "chemicals",
    "ent": "enterprises",
    "tech": "technologies",
    "infra": "infrastructure",
}

MONTHS: Dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
DAYS_IN_MONTH = (0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
TOKEN_RE = re.compile(r"[a-z0-9]+")
NON_DIGIT_RE = re.compile(r"\D+")

# Record tuple field indices (compact tuple representation avoids dict overhead on 100k rows)
IDX_RID = 0
IDX_CORE_STR = 1
IDX_SPACELESS = 2
IDX_TOKS = 3
IDX_TOK_SET = 4
IDX_NGRAMS = 5
IDX_LEGAL = 6
IDX_JUR = 7
IDX_CITY = 8
IDX_ADDR = 9
IDX_HAS_ADDR_NUM = 10
IDX_YEAR = 11
IDX_YMDS = 12
IDX_REF = 13
IDX_INF_JUR = 14
IDX_CITY3 = 15


def load_registry_csv(path: str) -> pd.DataFrame:
    """Load and validate a registry CSV file."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input file {path!r} is missing required columns: {missing}")
    return df


def parse_date(s: str) -> Tuple[Optional[int], Optional[frozenset]]:
    """Parse incorporation date into (year, frozenset_of_possible_(Y,M,D)).

    Returns (None, None) for empty, sentinel, or invalid calendar dates.
    For ambiguous DD/MM/YYYY vs MM/DD/YYYY strings, both valid interpretations
    are retained so cross-format matches are never penalized.
    """
    s = s.strip()
    if not s or s in ("N/A", "-", "0000-00-00"):
        return None, None
    n = len(s)
    if n == 4 and s.isdigit():
        y = int(s)
        return (y, None) if 1800 <= y <= 2030 else (None, None)
    if n == 10 and s[4] == "-" and s[7] == "-":
        try:
            y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
            if 1800 <= y <= 2030 and 1 <= m <= 12 and 1 <= d <= DAYS_IN_MONTH[m]:
                return y, frozenset(((y, m, d),))
        except ValueError:
            pass
        return None, None
    if n == 10 and s[2] == "/" and s[5] == "/":
        try:
            p1, p2, y = int(s[:2]), int(s[3:5]), int(s[6:10])
            if 1800 <= y <= 2030:
                cands = []
                if 1 <= p2 <= 12 and 1 <= p1 <= DAYS_IN_MONTH[p2]:
                    cands.append((y, p2, p1))
                if 1 <= p1 <= 12 and 1 <= p2 <= DAYS_IN_MONTH[p1] and p1 != p2:
                    cands.append((y, p1, p2))
                if cands:
                    return y, frozenset(cands)
        except ValueError:
            pass
        return None, None
    parts = s.split()
    if len(parts) == 3 and parts[0].isdigit() and parts[2].isdigit():
        m = MONTHS.get(parts[1].lower()[:3])
        if m:
            d, y = int(parts[0]), int(parts[2])
            if 1800 <= y <= 2030 and 1 <= d <= DAYS_IN_MONTH[m]:
                return y, frozenset(((y, m, d),))
    return None, None


def normalize_name(name: str):
    """Normalize company name and extract canonical legal form, tokens, and 3-grams."""
    s = name.strip().lower()
    if not s:
        return "", "", (), frozenset(), frozenset(), ""
    legal = ""
    for pat, label in LEGAL_PATTERNS:
        m = pat.search(s)
        if m and m.end() >= len(s) - 2:
            legal = label
            s = s[: m.start()]
            break
    s = s.replace("&", " and ").replace("o/s", " overseas ")
    toks = [ABBR_MAP.get(t, t) for t in TOKEN_RE.findall(s)]
    core_str = " ".join(toks)
    spaceless = "".join(toks)
    tok_set = frozenset(toks)
    if len(spaceless) >= 3:
        ngrams = frozenset(spaceless[i : i + 3] for i in range(len(spaceless) - 2))
    elif spaceless:
        ngrams = frozenset((spaceless,))
    else:
        ngrams = frozenset()
    return core_str, spaceless, tuple(toks), tok_set, ngrams, legal


def _preprocess_single_df(df: pd.DataFrame) -> List[tuple]:
    n = len(df)
    rids = df["record_id"].tolist()
    names = df["name"].tolist()
    jurs = df["jurisdiction"].tolist()
    cities = df["city"].tolist()
    addrs = df["address_line"].tolist()
    incs = df["incorporated"].tolist()
    refs = df["registry_ref"].tolist()

    recs = []
    for i in range(n):
        c = cities[i].strip()
        a = addrs[i].strip()
        # Repair swapped city / address_line (street addresses contain digits)
        if any(ch.isdigit() for ch in c):
            c, a = a, c
        # Extract city from trailing ", City" in address_line if city is missing
        if not c and "," in a:
            c = a.split(",")[-1].strip()
        c_low = c.lower()
        a_low = a.lower()
        j_up = jurs[i].strip().upper()
        core_str, spaceless, toks, tok_set, ngrams, legal = normalize_name(names[i])
        y, ymds = parse_date(incs[i])
        ref_digits = NON_DIGIT_RE.sub("", refs[i]) if refs[i] else ""
        has_addr_num = any(ch.isdigit() for ch in a_low)
        recs.append((
            rids[i].strip(), core_str, spaceless, toks, tok_set, ngrams, legal,
            j_up, c_low, a_low, has_addr_num, y, ymds, ref_digits,
        ))
    return recs


def preprocess_registries(df_a: pd.DataFrame, df_b: pd.DataFrame) -> Tuple[List[tuple], List[tuple]]:
    """Preprocess both registries and dynamically infer unambiguous city -> jurisdiction."""
    raw_a = _preprocess_single_df(df_a)
    raw_b = _preprocess_single_df(df_b)

    # Build unambiguous city -> jurisdiction map dynamically from input data
    city_jur_counts: Dict[str, Counter] = defaultdict(Counter)
    for recs in (raw_a, raw_b):
        for r in recs:
            if r[IDX_CITY] and r[IDX_JUR]:
                city_jur_counts[r[IDX_CITY]][r[IDX_JUR]] += 1

    city_to_jur: Dict[str, str] = {}
    for c, cnt in city_jur_counts.items():
        top_j, top_n = cnt.most_common(1)[0]
        total = sum(cnt.values())
        if total >= 3 and (top_n / total) >= 0.98:
            city_to_jur[c] = top_j

    def _attach(recs: List[tuple]) -> List[tuple]:
        out = []
        for r in recs:
            inf_jur = r[IDX_JUR] or city_to_jur.get(r[IDX_CITY], "")
            c3 = r[IDX_CITY][:3] if r[IDX_CITY] else ""
            out.append(r + (inf_jur, c3))
        return out

    return _attach(raw_a), _attach(raw_b)
