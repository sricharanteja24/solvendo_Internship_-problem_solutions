"""Pairwise feature engineering for company entity resolution.

Computes 26 informative, missing-value-aware features per candidate pair:
- Name similarity: exact spaceless match, character 3-gram Jaccard, token Jaccard,
  first-token exact & normalized edit similarity, last-token exact, first-2-tokens
  exact, full spaceless edit similarity, prefix-truncation indicator, name missingness
- Identifier & attribute agreement/conflict: registry_ref, inferred jurisdiction,
  city (with prefix-abbreviation matching), street-numbered address, incorporation
  date (exact YMD, year-only, conflict), legal form
- Evidence aggregation: agreeing field count, conflicting field count, YMD+location
"""

from typing import List, Tuple

import numpy as np

from .preprocessing import (
    IDX_ADDR,
    IDX_CITY,
    IDX_HAS_ADDR_NUM,
    IDX_INF_JUR,
    IDX_LEGAL,
    IDX_NGRAMS,
    IDX_REF,
    IDX_SPACELESS,
    IDX_TOK_SET,
    IDX_TOKS,
    IDX_YEAR,
    IDX_YMDS,
)

FEATURE_NAMES: Tuple[str, ...] = (
    "exact_spaceless",
    "ngram3_jaccard",
    "tok_jaccard",
    "tok0_exact",
    "tok0_sim",
    "last_tok_exact",
    "first2_toks_exact",
    "spaceless_edit_sim",
    "prefix_trunc_match",
    "name_missing",
    "ref_exact",
    "ref_conflict",
    "jur_exact",
    "jur_conflict",
    "city_exact_or_pre",
    "city_conflict",
    "addr_exact",
    "addr_conflict",
    "ymd_exact",
    "year_exact_only",
    "date_conflict",
    "legal_exact",
    "legal_conflict",
    "num_agree_fields",
    "num_conflict_fields",
    "ymd_and_city_or_jur",
)

IDX_FEAT_REF_EXACT = FEATURE_NAMES.index("ref_exact")


def norm_edit_sim(s1: str, s2: str) -> float:
    """Fast normalized Levenshtein similarity in [0, 1] with length-ratio early exit."""
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    max_l = l1 if l1 > l2 else l2
    if abs(l1 - l2) > max_l * 0.45:
        return 0.0
    prev = list(range(l2 + 1))
    curr = [0] * (l2 + 1)
    for i in range(1, l1 + 1):
        curr[0] = i
        c1 = s1[i - 1]
        for j in range(1, l2 + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            a = prev[j] + 1
            b = curr[j - 1] + 1
            c = prev[j - 1] + cost
            curr[j] = a if a < b and a < c else (b if b < c else c)
        prev, curr = curr, prev
    return 1.0 - prev[l2] / max_l


def extract_pair_features(ra: tuple, rb: tuple) -> List[float]:
    """Compute the 26-dimensional feature vector for a single (ra, rb) candidate pair."""
    sp_a, sp_b = ra[IDX_SPACELESS], rb[IDX_SPACELESS]
    name_missing = 1.0 if (not sp_a or not sp_b) else 0.0

    if name_missing:
        exact_sp = ng_jac = tok_jac = tok0_ex = tok0_sim = 0.0
        last_ex = first2_ex = sp_edit = pre_trunc = 0.0
    else:
        exact_sp = 1.0 if sp_a == sp_b else 0.0
        if exact_sp:
            ng_jac = tok_jac = tok0_ex = tok0_sim = last_ex = sp_edit = pre_trunc = 1.0
            first2_ex = 1.0 if (len(ra[IDX_TOKS]) >= 2 and len(rb[IDX_TOKS]) >= 2) else 0.5
        else:
            nga, ngb = ra[IDX_NGRAMS], rb[IDX_NGRAMS]
            inter = len(nga & ngb)
            union = len(nga) + len(ngb) - inter
            ng_jac = inter / union if union else 0.0

            ta, tb = ra[IDX_TOK_SET], rb[IDX_TOK_SET]
            ti = len(ta & tb)
            tu = len(ta) + len(tb) - ti
            tok_jac = ti / tu if tu else 0.0

            toks_a, toks_b = ra[IDX_TOKS], rb[IDX_TOKS]
            t0a, t0b = toks_a[0], toks_b[0]
            tok0_ex = 1.0 if t0a == t0b else 0.0
            if tok0_ex:
                tok0_sim = 1.0
            elif ng_jac > 0.15 or t0a[:2] == t0b[:2]:
                tok0_sim = norm_edit_sim(t0a, t0b)
            else:
                tok0_sim = 0.0

            last_ex = 1.0 if (len(toks_a) >= 2 and len(toks_b) >= 2 and toks_a[-1] == toks_b[-1]) else 0.0
            first2_ex = (
                1.0
                if (len(toks_a) >= 2 and len(toks_b) >= 2 and toks_a[0] == toks_b[0] and toks_a[1] == toks_b[1])
                else 0.0
            )
            if ng_jac >= 0.30 or tok0_sim >= 0.70:
                sp_edit = norm_edit_sim(sp_a, sp_b)
            else:
                sp_edit = 0.0

            min_l = len(sp_a) if len(sp_a) < len(sp_b) else len(sp_b)
            pre_trunc = 1.0 if (min_l >= 7 and (sp_a.startswith(sp_b) or sp_b.startswith(sp_a))) else 0.0

    # Registry ref
    ref_a, ref_b = ra[IDX_REF], rb[IDX_REF]
    ref_ex = 1.0 if (ref_a and ref_b and ref_a == ref_b) else 0.0
    ref_conf = 1.0 if (ref_a and ref_b and ref_a != ref_b) else 0.0

    # Inferred jurisdiction
    ja, jb = ra[IDX_INF_JUR], rb[IDX_INF_JUR]
    jur_ex = 1.0 if (ja and jb and ja == jb) else 0.0
    jur_conf = 1.0 if (ja and jb and ja != jb) else 0.0

    # City
    ca, cb = ra[IDX_CITY], rb[IDX_CITY]
    if ca and cb:
        if ca == cb or ca.startswith(cb) or cb.startswith(ca):
            city_ex, city_conf = 1.0, 0.0
        else:
            city_ex, city_conf = 0.0, 1.0
    else:
        city_ex, city_conf = 0.0, 0.0

    # Street-numbered address
    if ra[IDX_HAS_ADDR_NUM] and rb[IDX_HAS_ADDR_NUM]:
        if ra[IDX_ADDR] == rb[IDX_ADDR]:
            addr_ex, addr_conf = 1.0, 0.0
        else:
            addr_ex, addr_conf = 0.0, 1.0
    else:
        addr_ex, addr_conf = 0.0, 0.0

    # Incorporation date
    ya, ymd_a = ra[IDX_YEAR], ra[IDX_YMDS]
    yb, ymd_b = rb[IDX_YEAR], rb[IDX_YMDS]
    ymd_ex = y_only_ex = date_conf = 0.0
    if ya is not None and yb is not None:
        if ya != yb:
            date_conf = 1.0
        elif ymd_a is not None and ymd_b is not None:
            if ymd_a & ymd_b:
                ymd_ex = 1.0
            else:
                date_conf = 1.0
        else:
            y_only_ex = 1.0

    # Legal form
    la, lb = ra[IDX_LEGAL], rb[IDX_LEGAL]
    leg_ex = 1.0 if (la and lb and la == lb) else 0.0
    leg_conf = 1.0 if (la and lb and la != lb) else 0.0

    num_agree = ref_ex + jur_ex + city_ex + addr_ex + ymd_ex + 0.5 * y_only_ex + 0.5 * leg_ex
    num_conf = ref_conf + jur_conf + city_conf + addr_conf + date_conf + 0.5 * leg_conf
    ymd_loc = 1.0 if (ymd_ex and (city_ex or jur_ex)) else 0.0

    return [
        exact_sp, ng_jac, tok_jac, tok0_ex, tok0_sim, last_ex, first2_ex, sp_edit,
        pre_trunc, name_missing, ref_ex, ref_conf, jur_ex, jur_conf, city_ex,
        city_conf, addr_ex, addr_conf, ymd_ex, y_only_ex, date_conf, leg_ex,
        leg_conf, num_agree, num_conf, ymd_loc,
    ]


def build_feature_matrix(
    recs_a: List[tuple],
    recs_b: List[tuple],
    pairs: List[Tuple[int, int]],
) -> np.ndarray:
    """Build an (N, 26) float64 feature matrix for a list of (ai, bi) index pairs."""
    if not pairs:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    feats = [extract_pair_features(recs_a[ai], recs_b[bi]) for ai, bi in pairs]
    return np.asarray(feats, dtype=np.float64)
