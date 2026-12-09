#!/usr/bin/env python3
"""Offline, single-core CLI inference script for Solvendo Problem A - The Reconciler.

Usage:
    python3 main.py <register_a.csv> <register_b.csv> <matches.csv>
"""

import os

# Enforce single-threaded BLAS/OpenMP before importing NumPy/Pandas
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import csv
import sys
import time
from pathlib import Path

from src.candidate_generation import CandidateGenerator
from src.feature_engineering import build_feature_matrix
from src.matching import HybridGBDTMatcher
from src.preprocessing import IDX_RID, load_registry_csv, preprocess_registries


def run_reconciler(path_a: str, path_b: str, path_out: str, model_path: str) -> None:
    t0 = time.perf_counter()

    if not os.path.isfile(path_a):
        raise FileNotFoundError(f"Register A file not found: {path_a}")
    if not os.path.isfile(path_b):
        raise FileNotFoundError(f"Register B file not found: {path_b}")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Pre-trained model file not found: {model_path}")

    # 1. Load & validate CSVs
    df_a = load_registry_csv(path_a)
    df_b = load_registry_csv(path_b)
    t_load = time.perf_counter()

    # 2. Preprocess both registries
    recs_a, recs_b = preprocess_registries(df_a, df_b)
    t_prep = time.perf_counter()

    # 3. Multi-pass candidate generation + Stage-1 screening
    cand_gen = CandidateGenerator(recs_b)
    t_idx = time.perf_counter()

    candidate_pairs = []
    for ai, ra in enumerate(recs_a):
        for bi in cand_gen.get_candidates_for_record(ra):
            candidate_pairs.append((ai, bi))
    t_cand = time.perf_counter()

    # 4. Feature extraction + Hybrid GBDT prediction
    model = HybridGBDTMatcher.load(model_path)
    X = build_feature_matrix(recs_a, recs_b, candidate_pairs)
    t_feat = time.perf_counter()

    preds = model.predict(X)
    t_pred = time.perf_counter()

    # 5. Write headerless, deduplicated 2-column matches.csv
    out_parent = Path(path_out).resolve().parent
    out_parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    written = 0
    with open(path_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for idx, is_match in enumerate(preds):
            if is_match:
                ai, bi = candidate_pairs[idx]
                pair_ids = (recs_a[ai][IDX_RID], recs_b[bi][IDX_RID])
                if pair_ids not in seen:
                    seen.add(pair_ids)
                    writer.writerow(pair_ids)
                    written += 1

    t_end = time.perf_counter()
    print(
        f"Completed reconciliation: {written:,} matches written to {path_out}\n"
        f"Timings (1 CPU core): load={t_load-t0:.2f}s | prep={t_prep-t_load:.2f}s | "
        f"index={t_idx-t_prep:.2f}s | block+screen={t_cand-t_idx:.2f}s ({len(candidate_pairs):,} pairs) | "
        f"features={t_feat-t_cand:.2f}s | predict={t_pred-t_feat:.2f}s | "
        f"write={t_end-t_pred:.2f}s | TOTAL={t_end-t0:.2f}s",
        file=sys.stderr,
    )


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: python3 main.py <register_a.csv> <register_b.csv> <matches.csv>", file=sys.stderr)
        sys.exit(2)

    root_dir = Path(__file__).resolve().parent
    model_path = str(root_dir / "models" / "matching_model.json")
    run_reconciler(sys.argv[1], sys.argv[2], sys.argv[3], model_path)


if __name__ == "__main__":
    main()
