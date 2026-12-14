"""ID3 decision tree written from scratch (the ID3 assignment).

Classic ID3 (Quinlan, 1986):
* every split uses the feature with the highest information gain
  (entropy before the split minus the weighted entropy after it),
* a split is multi-way: one branch per value of the chosen feature,
* a feature is used at most once on any path from the root,
* it works on categorical values, so continuous columns are cut into
  quantile bins first (the bin edges are learned from the training rows only).

The class follows the scikit-learn estimator API (fit / predict /
predict_proba), so it can be scored with the same cross-validation as the
other models. The saved web-app model uses scikit-learn's
DecisionTreeClassifier(criterion="entropy") instead, which needs no extra
file next to the app; see train_heart_model.py.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def entropy(y: np.ndarray) -> float:
    """Shannon entropy (bits) of a label array."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def information_gain(x: np.ndarray, y: np.ndarray) -> float:
    """Entropy of y minus the weighted entropy of y after splitting on x."""
    total = entropy(y)
    after = 0.0
    for v in np.unique(x):
        mask = x == v
        after += mask.mean() * entropy(y[mask])
    return total - after


class ID3Classifier(ClassifierMixin, BaseEstimator):
    """From-scratch ID3 tree.

    Parameters
    ----------
    continuous : list of column indices to discretise into quantile bins.
    n_bins : number of quantile bins for each continuous column.
    max_depth : stop splitting below this depth (None = no limit).
    min_samples_split : a node with fewer rows becomes a leaf.
    min_gain : a split must gain at least this many bits.
    """

    def __init__(self, continuous=(), n_bins=3, max_depth=None,
                 min_samples_split=2, min_gain=0.0):
        self.continuous = continuous
        self.n_bins = n_bins
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain

    # ---- preprocessing -------------------------------------------------
    def _discretise(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float).copy()
        for j, edges in self.bin_edges_.items():
            X[:, j] = np.digitize(X[:, j], edges)
        return X

    # ---- training ------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.bin_edges_ = {}
        for j in self.continuous:
            qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            self.bin_edges_[j] = np.unique(np.quantile(X[:, j], qs))
        Xd = self._discretise(X)
        self.tree_ = self._build(Xd, y, set(range(X.shape[1])), depth=0)
        return self

    def _leaf(self, y):
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        return {"leaf": True, "proba": counts / counts.sum()}

    def _build(self, X, y, features, depth):
        if (len(np.unique(y)) == 1 or not features
                or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return self._leaf(y)
        gains = {j: information_gain(X[:, j], y) for j in features}
        best = max(gains, key=gains.get)
        if gains[best] <= self.min_gain:
            return self._leaf(y)
        node = {"leaf": False, "feature": best, "children": {},
                "default": self._leaf(y)}  # used for values not seen in training
        rest = features - {best}
        for v in np.unique(X[:, best]):
            mask = X[:, best] == v
            node["children"][v] = self._build(X[mask], y[mask], rest, depth + 1)
        return node

    # ---- prediction ----------------------------------------------------
    def _proba_row(self, row):
        node = self.tree_
        while not node["leaf"]:
            node = node["children"].get(row[node["feature"]], node["default"])
        return node["proba"]

    def predict_proba(self, X):
        Xd = self._discretise(X)
        return np.vstack([self._proba_row(r) for r in Xd])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # ---- inspection ----------------------------------------------------
    def to_text(self, feature_names=None, node=None, indent=""):
        """Readable tree, for the report."""
        node = self.tree_ if node is None else node
        names = feature_names or [f"x{j}" for j in range(self.n_features_in_)]
        if node["leaf"]:
            return f"{indent}-> class {self.classes_[node['proba'].argmax()]} (p={node['proba'].max():.2f})\n"
        out = ""
        f = node["feature"]
        for v, child in node["children"].items():
            label = f"bin {int(v)}" if f in self.bin_edges_ else f"{v:g}"
            out += f"{indent}{names[f]} = {label}\n"
            out += self.to_text(names, child, indent + "    ")
        return out
