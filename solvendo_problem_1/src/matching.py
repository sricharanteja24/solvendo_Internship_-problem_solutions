"""Hybrid Gradient Boosted Decision Tree (GBDT) matcher in pure NumPy.

Architecture:
- Deterministic exact numeric registry_ref match override (100% precision on labeled data)
- Second-order L2-regularized shallow GBDT (depth 3, 50 trees) trained on
  pairwise similarity, agreement, conflict, and missingness features
- Pure NumPy vectorized inference (1 CPU thread, zero XGBoost/sklearn dependency)
- Human-readable JSON model serialization (no pickle)
"""

import json
import math
from typing import Any, Dict, List, Optional

import numpy as np

from .feature_engineering import FEATURE_NAMES, IDX_FEAT_REF_EXACT


class TreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "val")

    def __init__(
        self,
        val: float = 0.0,
        feat: int = -1,
        thresh: float = 0.0,
        left: Optional["TreeNode"] = None,
        right: Optional["TreeNode"] = None,
    ):
        self.val = float(val)
        self.feat = int(feat)
        self.thresh = float(thresh)
        self.left = left
        self.right = right

    def to_dict(self) -> Dict[str, Any]:
        if self.feat == -1:
            return {"v": round(self.val, 6)}
        return {
            "f": self.feat,
            "t": round(self.thresh, 6),
            "l": self.left.to_dict(),
            "r": self.right.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TreeNode":
        if "v" in d:
            return cls(val=d["v"])
        return cls(
            feat=d["f"],
            thresh=d["t"],
            left=cls.from_dict(d["l"]),
            right=cls.from_dict(d["r"]),
        )


def _build_tree(
    X: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    depth: int,
    max_depth: int,
    min_child_weight: float,
    reg_lambda: float,
) -> TreeNode:
    G = float(g.sum())
    H = float(h.sum())
    leaf_val = -G / (H + reg_lambda)
    if depth >= max_depth or len(g) < 12 or H < 2.0 * min_child_weight:
        return TreeNode(val=leaf_val)

    best_gain = 1e-6
    best_feat = -1
    best_thresh = 0.0
    base_score = (G * G) / (H + reg_lambda)

    for f in range(X.shape[1]):
        col = X[:, f]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        if len(uniq) > 16:
            threshs = np.unique(np.quantile(col, np.linspace(0.05, 0.95, 16)))
        else:
            threshs = (uniq[:-1] + uniq[1:]) * 0.5
        for th in threshs:
            mask = col <= th
            Hl = float(h[mask].sum())
            Hr = H - Hl
            if Hl < min_child_weight or Hr < min_child_weight:
                continue
            Gl = float(g[mask].sum())
            Gr = G - Gl
            gain = (Gl * Gl) / (Hl + reg_lambda) + (Gr * Gr) / (Hr + reg_lambda) - base_score
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thresh = float(th)

    if best_feat == -1:
        return TreeNode(val=leaf_val)

    mask = X[:, best_feat] <= best_thresh
    left = _build_tree(X[mask], g[mask], h[mask], depth + 1, max_depth, min_child_weight, reg_lambda)
    right = _build_tree(X[~mask], g[~mask], h[~mask], depth + 1, max_depth, min_child_weight, reg_lambda)
    return TreeNode(feat=best_feat, thresh=best_thresh, left=left, right=right)


def _predict_tree(node: TreeNode, X: np.ndarray) -> np.ndarray:
    if node.feat == -1:
        return np.full(len(X), node.val, dtype=np.float64)
    out = np.empty(len(X), dtype=np.float64)
    mask = X[:, node.feat] <= node.thresh
    if mask.any():
        out[mask] = _predict_tree(node.left, X[mask])
    if (~mask).any():
        out[~mask] = _predict_tree(node.right, X[~mask])
    return out


class HybridGBDTMatcher:
    """Hybrid exact-ref + shallow GBDT binary matcher."""

    def __init__(
        self,
        n_trees: int = 50,
        learning_rate: float = 0.12,
        max_depth: int = 3,
        min_child_weight: float = 3.0,
        reg_lambda: float = 2.5,
        threshold: float = 0.50,
    ):
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.threshold = threshold
        self.base_score: float = 0.0
        self.trees: List[TreeNode] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HybridGBDTMatcher":
        p0 = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
        self.base_score = math.log(p0 / (1.0 - p0))
        F = np.full(len(y), self.base_score, dtype=np.float64)
        self.trees = []
        for _ in range(self.n_trees):
            prob = 1.0 / (1.0 + np.exp(-np.clip(F, -30.0, 30.0)))
            g = prob - y
            h = np.maximum(prob * (1.0 - prob), 1e-6)
            tree = _build_tree(
                X, g, h, 0,
                max_depth=self.max_depth,
                min_child_weight=self.min_child_weight,
                reg_lambda=self.reg_lambda,
            )
            F += self.learning_rate * _predict_tree(tree, X)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        F = np.full(len(X), self.base_score, dtype=np.float64)
        for tree in self.trees:
            F += self.learning_rate * _predict_tree(tree, X)
        probs = 1.0 / (1.0 + np.exp(-np.clip(F, -30.0, 30.0)))
        # Hybrid deterministic override: exact numeric registry_ref match
        probs = np.where(X[:, IDX_FEAT_REF_EXACT] > 0.5, 1.0, probs)
        return probs

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        th = self.threshold if threshold is None else threshold
        return self.predict_proba(X) >= th

    def save(self, path: str) -> None:
        payload = {
            "model_type": "HybridGBDTMatcher",
            "feature_names": list(FEATURE_NAMES),
            "n_trees": self.n_trees,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "threshold": round(float(self.threshold), 6),
            "base_score": round(float(self.base_score), 6),
            "trees": [t.to_dict() for t in self.trees],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    @classmethod
    def load(cls, path: str) -> "HybridGBDTMatcher":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if tuple(payload["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Model feature_names do not match current feature engineering schema.")
        model = cls(
            n_trees=payload["n_trees"],
            learning_rate=payload["learning_rate"],
            max_depth=payload["max_depth"],
            min_child_weight=payload["min_child_weight"],
            reg_lambda=payload["reg_lambda"],
            threshold=payload["threshold"],
        )
        model.base_score = payload["base_score"]
        model.trees = [TreeNode.from_dict(d) for d in payload["trees"]]
        return model
