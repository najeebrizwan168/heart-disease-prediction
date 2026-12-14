"""Synthetic training rows for the heart disease data.

Synthetic rows are only ever added to TRAINING data. Every score in the
report is measured on real patients only.

Methods (each makes `mult` x as many synthetic rows as there are real ones,
class by class, so the disease / no-disease balance stays the same):

* smotenc - SMOTE for mixed data: a new row lies between a real patient and one
            of its 5 nearest neighbours of the same class; categorical values are
            copied from the neighbours (majority vote).
* copula  - Gaussian copula per class: learns each column's distribution and the
            correlations between columns, then samples new rows from that.
* jitter  - copies of real rows with small Gaussian noise on the continuous
            columns (5% of each column's spread).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, clone

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = [c for c in FEATURES if c not in CONTINUOUS]
INT_CONT = ["age", "trestbps", "chol", "thalach"]  # whole numbers in the real data


def _finish(Xs: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Round and clip synthetic rows to values a real patient could have."""
    for c in CONTINUOUS:
        Xs[c] = Xs[c].clip(X[c].min(), X[c].max())
    for c in INT_CONT:
        Xs[c] = Xs[c].round()
    Xs["oldpeak"] = Xs["oldpeak"].round(1)
    return Xs[FEATURES]


def smotenc(X, y, mult, rng):
    from imblearn.over_sampling import SMOTENC
    counts = y.value_counts()
    target = {k: int(v * (1 + mult)) for k, v in counts.items()}
    sm = SMOTENC(categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
                 sampling_strategy=target, k_neighbors=5,
                 random_state=int(rng.integers(1 << 31)))
    Xr, yr = sm.fit_resample(X, y)
    Xs, ys = Xr.iloc[len(X):].copy(), yr.iloc[len(X):]
    return _finish(Xs, X), ys


def copula(X, y, mult, rng):
    parts, labels = [], []
    for cls in np.unique(y):
        Xc = X[y == cls]
        n = len(Xc) * mult
        # Normal scores of each column's ranks, then their correlation.
        u = (Xc.rank(method="average") - 0.5) / len(Xc)
        z = norm.ppf(u.clip(1e-6, 1 - 1e-6))
        corr = np.corrcoef(z, rowvar=False)
        corr = np.nan_to_num(corr) + np.eye(len(FEATURES)) * 1e-6
        zs = rng.multivariate_normal(np.zeros(len(FEATURES)), corr, size=n)
        us = norm.cdf(zs)
        cols = {}
        for j, c in enumerate(FEATURES):
            vals = np.sort(Xc[c].to_numpy(dtype=float))
            if c in CONTINUOUS:  # smooth inverse of the empirical distribution
                cols[c] = np.interp(us[:, j], np.linspace(0, 1, len(vals)), vals)
            else:               # categorical: pick an observed value
                cols[c] = vals[np.minimum((us[:, j] * len(vals)).astype(int), len(vals) - 1)]
        parts.append(pd.DataFrame(cols))
        labels.append(np.full(n, cls))
    Xs = pd.concat(parts, ignore_index=True)
    return _finish(Xs, X), pd.Series(np.concatenate(labels), name=y.name)


def jitter(X, y, mult, rng):
    idx = np.tile(np.arange(len(X)), mult)
    Xs = X.iloc[idx].copy().reset_index(drop=True)
    for c in CONTINUOUS:
        Xs[c] = Xs[c] + rng.normal(0, 0.05 * X[c].std(), size=len(Xs))
    return _finish(Xs, X), y.iloc[idx].reset_index(drop=True)


METHODS = {"smotenc": smotenc, "copula": copula, "jitter": jitter}


def augment(X, y, method, mult, seed=42):
    X = pd.DataFrame(X, columns=FEATURES).reset_index(drop=True).astype(float)
    y = pd.Series(np.asarray(y), name="target").reset_index(drop=True)
    if method is None or mult == 0:
        return X, y
    rng = np.random.default_rng(seed)
    Xs, ys = METHODS[method](X, y, mult, rng)
    return (pd.concat([X, Xs], ignore_index=True),
            pd.concat([y, ys.reset_index(drop=True)], ignore_index=True))


class AugmentedClassifier(ClassifierMixin, BaseEstimator):
    """Fits `estimator` on real + synthetic rows; predicts like `estimator`.

    Used only for evaluation: inside cross-validation it adds synthetic rows to
    each training fold, never to the fold being scored.
    """

    def __init__(self, estimator=None, method=None, mult=1, seed=42):
        self.estimator = estimator
        self.method = method
        self.mult = mult
        self.seed = seed

    def fit(self, X, y):
        Xa, ya = augment(X, y, self.method, self.mult, self.seed)
        self.estimator_ = clone(self.estimator).fit(Xa, ya)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(pd.DataFrame(X, columns=FEATURES).astype(float))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
