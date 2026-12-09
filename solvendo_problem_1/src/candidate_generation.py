"""Multi-pass blocking and ultra-fast Stage-1 screening for candidate generation.

Avoids O(N*M) exhaustive comparison across 2.5 billion pairs by combining
multiple complementary inverted indices on Register B:
  1. Exact numeric registry_ref
  2. Exact spaceless normalized core name
  3. Prefix/suffix of spaceless core name (global and jurisdiction-scoped)
  4. First distinctive token (jurisdiction-scoped + missing-jurisdiction fallback)
  5. First token + last token (brand + sector) and 4-char prefix/suffix + sector
  6. Exact street-numbered address_line
  7. Exact full incorporation date (Y,M,D) + jurisdiction / 3-char city prefix

Followed by a fast Stage-1 screen that discards pairs with hard contradictions
or zero plausible overlap before expensive edit-distance feature computation.
"""

from collections import defaultdict
from typing import Dict, List, Tuple

from .preprocessing import (
    IDX_ADDR,
    IDX_CITY,
    IDX_CITY3,
    IDX_HAS_ADDR_NUM,
    IDX_INF_JUR,
    IDX_NGRAMS,
    IDX_REF,
    IDX_SPACELESS,
    IDX_TOKS,
    IDX_YEAR,
    IDX_YMDS,
)


class CandidateGenerator:
    """Multi-pass inverted-index blocker over preprocessed Register B records."""

    def __init__(self, recs_b: List[tuple]):
        self.recs_b = recs_b
        self.idx_ref: Dict[str, List[int]] = defaultdict(list)
        self.idx_spaceless: Dict[str, List[int]] = defaultdict(list)
        self.idx_sp_pre10: Dict[str, List[int]] = defaultdict(list)
        self.idx_sp_suf12: Dict[str, List[int]] = defaultdict(list)
        self.idx_sp_pre8_jur: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self.idx_sp_suf11_jur: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self.idx_tok0_jur: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self.idx_tok0_nojur: Dict[str, List[int]] = defaultdict(list)
        self.idx_tok0_all: Dict[str, List[int]] = defaultdict(list)
        self.idx_tok0_last: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self.idx_p4_last_jur: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
        self.idx_s4_last_jur: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
        self.idx_addr: Dict[str, List[int]] = defaultdict(list)
        self.idx_ymd_jur: Dict[Tuple[tuple, str], List[int]] = defaultdict(list)
        self.idx_ymd_c3: Dict[Tuple[tuple, str], List[int]] = defaultdict(list)
        self.idx_ymd_all: Dict[tuple, List[int]] = defaultdict(list)

        self._build_indices()

    def _build_indices(self) -> None:
        for bi, r in enumerate(self.recs_b):
            sp = r[IDX_SPACELESS]
            toks = r[IDX_TOKS]
            jur = r[IDX_INF_JUR]
            c3 = r[IDX_CITY3]

            if r[IDX_REF]:
                self.idx_ref[r[IDX_REF]].append(bi)
            if sp:
                self.idx_spaceless[sp].append(bi)
                if len(sp) >= 10:
                    self.idx_sp_pre10[sp[:10]].append(bi)
                elif len(sp) >= 4:
                    self.idx_sp_pre10[sp].append(bi)
                if len(sp) >= 12:
                    self.idx_sp_suf12[sp[-12:]].append(bi)
                if jur:
                    if len(sp) >= 8:
                        self.idx_sp_pre8_jur[(sp[:8], jur)].append(bi)
                    if len(sp) >= 11:
                        self.idx_sp_suf11_jur[(sp[-11:], jur)].append(bi)
            if toks and len(toks[0]) >= 3:
                t0 = toks[0]
                self.idx_tok0_all[t0].append(bi)
                if jur:
                    self.idx_tok0_jur[(t0, jur)].append(bi)
                else:
                    self.idx_tok0_nojur[t0].append(bi)
                if len(toks) >= 2:
                    tl = toks[-1]
                    self.idx_tok0_last[(t0, tl)].append(bi)
                    if jur:
                        self.idx_p4_last_jur[(t0[:4], tl, jur)].append(bi)
                        self.idx_s4_last_jur[(t0[-4:], tl, jur)].append(bi)
            if r[IDX_HAS_ADDR_NUM]:
                self.idx_addr[r[IDX_ADDR]].append(bi)
            if r[IDX_YMDS]:
                for ymd in r[IDX_YMDS]:
                    self.idx_ymd_all[ymd].append(bi)
                    if jur:
                        self.idx_ymd_jur[(ymd, jur)].append(bi)
                    if c3:
                        self.idx_ymd_c3[(ymd, c3)].append(bi)

    def get_candidates_for_record(self, ra: tuple) -> List[int]:
        """Return deduplicated, Stage-1 screened candidate B indices for one A record."""
        cands = set()
        ref = ra[IDX_REF]
        sp = ra[IDX_SPACELESS]
        toks = ra[IDX_TOKS]
        jur = ra[IDX_INF_JUR]
        c3 = ra[IDX_CITY3]

        if ref and ref in self.idx_ref:
            cands.update(self.idx_ref[ref])
        if sp:
            if sp in self.idx_spaceless:
                cands.update(self.idx_spaceless[sp])
            if len(sp) >= 10:
                bl = self.idx_sp_pre10.get(sp[:10])
                if bl and len(bl) <= 150:
                    cands.update(bl)
            elif len(sp) >= 4:
                bl = self.idx_sp_pre10.get(sp)
                if bl and len(bl) <= 150:
                    cands.update(bl)
            if len(sp) >= 12:
                bl = self.idx_sp_suf12.get(sp[-12:])
                if bl and len(bl) <= 150:
                    cands.update(bl)
            if jur:
                if len(sp) >= 8:
                    bl = self.idx_sp_pre8_jur.get((sp[:8], jur))
                    if bl and len(bl) <= 150:
                        cands.update(bl)
                if len(sp) >= 11:
                    bl = self.idx_sp_suf11_jur.get((sp[-11:], jur))
                    if bl and len(bl) <= 150:
                        cands.update(bl)
        if toks and len(toks[0]) >= 3:
            t0 = toks[0]
            if jur:
                bl = self.idx_tok0_jur.get((t0, jur))
                if bl and len(bl) <= 150:
                    cands.update(bl)
                bl = self.idx_tok0_nojur.get(t0)
                if bl and len(bl) <= 150:
                    cands.update(bl)
            else:
                bl = self.idx_tok0_all.get(t0)
                if bl and len(bl) <= 300:
                    cands.update(bl)
            if len(toks) >= 2:
                tl = toks[-1]
                bl = self.idx_tok0_last.get((t0, tl))
                if bl and len(bl) <= 100:
                    cands.update(bl)
                if jur:
                    bl = self.idx_p4_last_jur.get((t0[:4], tl, jur))
                    if bl and len(bl) <= 100:
                        cands.update(bl)
                    bl = self.idx_s4_last_jur.get((t0[-4:], tl, jur))
                    if bl and len(bl) <= 100:
                        cands.update(bl)
        if ra[IDX_HAS_ADDR_NUM]:
            bl = self.idx_addr.get(ra[IDX_ADDR])
            if bl and len(bl) <= 100:
                cands.update(bl)
        if ra[IDX_YMDS]:
            for ymd in ra[IDX_YMDS]:
                if jur:
                    bl = self.idx_ymd_jur.get((ymd, jur))
                    if bl:
                        cands.update(bl)
                if c3:
                    bl = self.idx_ymd_c3.get((ymd, c3))
                    if bl:
                        cands.update(bl)
                if not jur and not c3:
                    bl = self.idx_ymd_all.get(ymd)
                    if bl and len(bl) <= 50:
                        cands.update(bl)

        if not cands:
            return []

        # Stage-1 ultra-fast screening: discard pairs with hard contradictions or
        # zero plausible name/identifier overlap before full feature extraction.
        recs_b = self.recs_b
        ca = ra[IDX_CITY]
        ya = ra[IDX_YEAR]
        ymda = ra[IDX_YMDS]
        has_aa = ra[IDX_HAS_ADDR_NUM]
        aa = ra[IDX_ADDR]
        nga = ra[IDX_NGRAMS]
        len_nga = len(nga)
        t0a = toks[0] if toks else ""
        len_spa = len(sp)

        screened: List[int] = []
        for bi in cands:
            rb = recs_b[bi]
            # 1. Registry ref check (exact match always kept; mismatch dropped)
            ref_b = rb[IDX_REF]
            if ref and ref_b:
                if ref == ref_b:
                    screened.append(bi)
                continue

            # 2. Hard jurisdiction conflict
            jb = rb[IDX_INF_JUR]
            if jur and jb and jur != jb:
                continue

            # 3. Hard city conflict (accounting for 3-letter prefix abbreviations)
            cb = rb[IDX_CITY]
            if ca and cb and ca != cb and not (ca.startswith(cb) or cb.startswith(ca)):
                continue

            # 4. Hard date conflict (after filtering invalid/sentinel dates)
            yb = rb[IDX_YEAR]
            ymd_match = False
            if ya is not None and yb is not None:
                if ya != yb:
                    continue
                ymdb = rb[IDX_YMDS]
                if ymda is not None and ymdb is not None:
                    if ymda & ymdb:
                        ymd_match = True
                    else:
                        continue

            # 5. Hard street-numbered address conflict
            addr_match = False
            if has_aa and rb[IDX_HAS_ADDR_NUM]:
                if aa == rb[IDX_ADDR]:
                    addr_match = True
                else:
                    continue

            # 6. Keep if strong non-name anchor OR plausible name similarity
            if ymd_match or addr_match:
                screened.append(bi)
                continue

            sp_b = rb[IDX_SPACELESS]
            if not sp or not sp_b:
                continue
            if sp == sp_b:
                screened.append(bi)
                continue

            # Check prefix truncation (e.g. "yoryerunit" vs "yoryerunitedseeds")
            min_l = len_spa if len_spa < len(sp_b) else len(sp_b)
            if min_l >= 7 and (sp.startswith(sp_b) or sp_b.startswith(sp)):
                screened.append(bi)
                continue

            # Fast C-level frozenset 3-gram Jaccard gate
            ngb = rb[IDX_NGRAMS]
            if len_nga and ngb:
                inter = len(nga & ngb)
                if inter * 5 >= (len_nga + len(ngb) - inter):  # Jaccard >= 0.20
                    screened.append(bi)
                    continue

            # Fallback if exact first distinctive token matches
            toks_b = rb[IDX_TOKS]
            if t0a and toks_b and t0a == toks_b[0]:
                screened.append(bi)

        return screened
