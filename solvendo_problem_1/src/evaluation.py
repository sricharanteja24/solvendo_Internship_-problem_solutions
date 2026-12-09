"""Evaluation metrics and leakage-free group splitting by a_record_id."""

from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
import pandas as pd


def compute_metrics(
    predicted_pairs: Set[Tuple[int, int]],
    true_pairs: Set[Tuple[int, int]],
) -> Dict[str, float]:
    """Compute exact Precision, Recall, F1, TP, FP, FN handling many-to-many matches."""
    tp = len(predicted_pairs & true_pairs)
    fp = len(predicted_pairs - true_pairs)
    fn = len(true_pairs - predicted_pairs)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def split_sample_key_by_a_id(
    df_key: pd.DataFrame,
    a_id_to_idx: Dict[str, int],
    b_id_to_idx: Dict[str, int],
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[Dict[str, Set[int]], Dict[str, Set[Tuple[int, int]]]]:
    """Split sample_key.csv strictly by unique a_record_id to prevent data leakage."""
    unique_a = sorted(df_key["a_record_id"].unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_a))
    n_tr = int(train_frac * len(unique_a))
    n_va = int(val_frac * len(unique_a))

    a_splits = {
        "train": {a_id_to_idx[unique_a[i]] for i in perm[:n_tr]},
        "val": {a_id_to_idx[unique_a[i]] for i in perm[n_tr : n_tr + n_va]},
        "test": {a_id_to_idx[unique_a[i]] for i in perm[n_tr + n_va :]},
    }
    true_splits: Dict[str, Set[Tuple[int, int]]] = {"train": set(), "val": set(), "test": set()}

    for _, row in df_key.iterrows():
        bid = row["b_record_id"].strip()
        if not bid:
            continue
        ai = a_id_to_idx[row["a_record_id"].strip()]
        bi = b_id_to_idx[bid]
        if ai in a_splits["train"]:
            true_splits["train"].add((ai, bi))
        elif ai in a_splits["val"]:
            true_splits["val"].add((ai, bi))
        else:
            true_splits["test"].add((ai, bi))

    return a_splits, true_splits


def kfold_split_a_ids(
    unique_a_indices: Iterable[int],
    n_folds: int = 5,
    seed: int = 42,
) -> List[Set[int]]:
    """Deterministic K-fold partition of unique A record indices."""
    arr = np.array(sorted(unique_a_indices), dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)
    folds = np.array_split(arr, n_folds)
    return [set(int(x) for x in f) for f in folds]
