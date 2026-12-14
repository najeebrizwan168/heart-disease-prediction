"""
Synthetic patient generator for the Heart Disease Prediction System.

Method: class-conditional **Gaussian copula** with empirical marginals.

For each class (healthy / disease) separately:
  1. every feature is converted to normal scores (rank -> uniform -> standard normal);
  2. the correlation matrix of those scores is estimated (this keeps relationships
     such as "older patients have a lower maximum heart rate");
  3. new rows are sampled from a multivariate normal with that correlation;
  4. each value is mapped back through the feature's own empirical distribution
     (quantile function) of that class.

Because of step 4, every generated value is realistic. Categorical codes are always
codes that really exist, numeric values stay inside the observed range, and each
class keeps its own typical profile. Generating per class keeps the meaning of
the ``target`` label identical to the source file (target = 1 -> healthy group).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from . import ml

INTEGER_COLS = ["age", "trestbps", "chol", "thalach"]
CONTINUOUS_COLS = INTEGER_COLS + ["oldpeak"]
DISCRETE_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

# Codes that mean "missing / unknown" in the Kaggle file. Rows with them are not used as a source.
INVALID_CODES = {"ca": [4], "thal": [0]}


def clean_source(df: pd.DataFrame) -> pd.DataFrame:
    df = ml.validate_dataset(df)
    mask = pd.Series(True, index=df.index)
    for col, bad in INVALID_CODES.items():
        mask &= ~df[col].isin(bad)
    return df[mask].reset_index(drop=True)


def _nearest_psd_corr(c: np.ndarray) -> np.ndarray:
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 1.0)
    vals, vecs = np.linalg.eigh((c + c.T) / 2)
    vals = np.clip(vals, 1e-6, None)
    c = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def _sample_class(rows: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    cols = ml.FEATURES
    X = rows[cols].to_numpy(dtype=float)
    m = len(X)
    # 1. normal scores
    U = np.column_stack([(rankdata(X[:, j], method="average") - 0.5) / m for j in range(X.shape[1])])
    Z = norm.ppf(U)
    # 2. correlation (constant columns give NaN -> treated as independent)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Z, rowvar=False)
    corr = _nearest_psd_corr(np.atleast_2d(corr))
    # 3. sample
    Zs = rng.multivariate_normal(np.zeros(len(cols)), corr, size=n)
    Us = np.clip(norm.cdf(Zs), 1e-6, 1 - 1e-6)
    # 4. inverse empirical CDF per feature
    out = {}
    for j, col in enumerate(cols):
        src = X[:, j]
        if col in CONTINUOUS_COLS:
            vals = np.quantile(src, Us[:, j], method="linear")
            if col in INTEGER_COLS:
                vals = np.rint(vals).astype(int)
            else:
                vals = np.round(vals, 1)
        else:
            vals = np.quantile(src, Us[:, j], method="inverted_cdf").astype(int)
        out[col] = vals
    return pd.DataFrame(out, columns=cols)


def generate(source: pd.DataFrame, n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic patients with the same columns and label meaning as ``source``."""
    src = clean_source(source)
    rng = np.random.default_rng(seed)
    share = src["target"].value_counts(normalize=True)
    counts = {t: int(round(n * share.get(t, 0))) for t in (0, 1)}
    counts[1] = n - counts[0]  # make the total exact
    parts = []
    for t, k in counts.items():
        part = _sample_class(src[src["target"] == t], k, rng)
        part["target"] = t
        parts.append(part)
    syn = pd.concat(parts, ignore_index=True)
    syn = syn.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle
    return syn[ml.REQUIRED_COLUMNS]


def quality_report(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    """Compare synthetic vs real data (class means and exact-copy check)."""
    real = clean_source(real)
    rows = []
    for f in CONTINUOUS_COLS:
        for t, name in ((1, "healthy"), (0, "disease")):
            rows.append({
                "feature": f, "group": name,
                "real_mean": round(float(real.loc[real.target == t, f].mean()), 2),
                "synthetic_mean": round(float(syn.loc[syn.target == t, f].mean()), 2),
            })
    merged = syn.merge(real.drop_duplicates(), how="inner", on=ml.REQUIRED_COLUMNS)
    return {
        "n_synthetic": int(len(syn)),
        "synthetic_healthy": int((syn.target == 1).sum()),
        "synthetic_disease": int((syn.target == 0).sum()),
        "exact_copies_of_real_patients": int(len(merged)),
        "means": rows,
    }
