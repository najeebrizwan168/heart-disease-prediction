"""Can the SVM + Naive Bayes + ID3 model reach 90%? Honest experiments.

Same protocol as train_heart_model.py: 241-row train split, repeated
stratified 10-fold CV (5 x), seed 42, tuning inside each fold. Synthetic rows
are added to the training part of each fold only; every score is on real
patients. Results go to results/heart_model/experiments_90.csv.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import pandas as pd
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import train_heart_model as T
from augment import AugmentedClassifier


def bagged_id3():
    """Many ID3 (entropy) trees on bootstrap samples, averaged (bagging)."""
    tree = DecisionTreeClassifier(criterion="entropy", random_state=T.SEED)
    pipe = Pipeline([("clean", T.cleaner()),
                     ("bag", BaggingClassifier(tree, n_estimators=200, random_state=T.SEED))])
    grid = {"bag__estimator__max_depth": [3, 5, None], "bag__estimator__min_samples_leaf": [1, 5],
            "bag__max_features": [0.5, 1.0]}
    return GridSearchCV(pipe, grid, cv=T.INNER, scoring="roc_auc", n_jobs=1)


def voting(id3=T.id3_tree_model, weights=None):
    return VotingClassifier([("svm", T.svm_model()), ("nb", T.nb_model()), ("id3", id3())],
                            voting="soft", weights=weights)


VARIANTS = {
    "voting (current)": lambda: voting(),
    "voting, bagged ID3": lambda: voting(bagged_id3),
    "voting, weights 2:2:1": lambda: voting(weights=[2, 2, 1]),
    "voting, bagged ID3, 2:2:1": lambda: voting(bagged_id3, [2, 2, 1]),
}
for method in ("smotenc", "copula", "jitter"):
    for mult in (1, 3, 5):
        VARIANTS[f"voting + {method} x{mult}"] = (
            lambda m=method, k=mult: AugmentedClassifier(voting(), m, k))
        VARIANTS[f"voting bagged ID3 + {method} x{mult}"] = (
            lambda m=method, k=mult: AugmentedClassifier(voting(bagged_id3), m, k))


def main(names):
    df = pd.read_csv(T.DATA, encoding="utf-8-sig").drop_duplicates().reset_index(drop=True)
    X, y = df[T.FEATURES].astype(float), df[T.TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=T.SEED)
    outer = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=T.SEED)
    out = T.OUT / "experiments_90.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    for name in names:
        if len(done) and name in set(done.model):
            continue
        t = time.time()
        cv = cross_validate(VARIANTS[name](), X_tr, y_tr, cv=outer, n_jobs=-1,
                            scoring=["accuracy", "roc_auc"], return_train_score=False)
        m = VARIANTS[name]().fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        from sklearn.metrics import accuracy_score, roc_auc_score
        row = dict(model=name, cv_accuracy=cv["test_accuracy"].mean(),
                   cv_accuracy_std=cv["test_accuracy"].std(), cv_roc_auc=cv["test_roc_auc"].mean(),
                   test_accuracy=accuracy_score(y_te, (p >= 0.5).astype(int)),
                   test_roc_auc=roc_auc_score(y_te, p), seconds=round(time.time() - t))
        print(f"{name:40s} CV {row['cv_accuracy']:.3f} ± {row['cv_accuracy_std']:.3f} "
              f"AUC {row['cv_roc_auc']:.3f} | test {row['test_accuracy']:.3f} "
              f"AUC {row['test_roc_auc']:.3f} ({row['seconds']}s)", flush=True)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))
