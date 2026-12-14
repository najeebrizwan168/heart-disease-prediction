"""Train the heart disease model for the prediction agent.

The model is built from the three assignments:

* SVM          - support vector machine (RBF / linear kernel, tuned C and gamma)
* Naive Bayes  - Gaussian Naive Bayes
* ID3          - entropy (information gain) decision tree

plus two ways of combining them:

* Soft voting  - average of the three models' probabilities
* Stacking     - a logistic regression that learns how much to trust each model

Data: heart.csv (UCI Cleveland, 303 rows, 13 features). The Kaggle
"johnsmith88/heart-disease-dataset" (1,025 rows) holds the same 13 features,
but its rows are mostly repeats of these same patients, so it adds no new
patients and would leak copies of test rows into training. The Kaggle
"sulianova/cardiovascular-disease-dataset" uses different features (height,
weight, cholesterol level 1-3, smoking, ...) that the agent's 13-feature input
does not have, so it is not used for this model.

Fair evaluation (no test-set tuning):

1. Drop exact duplicate rows.
2. Hold out 20% as a test set (stratified, seed 42). It is scored once, at the end.
3. On the other 80%: repeated stratified 10-fold CV (5 repeats, seed 42).
   Every model's settings are tuned by an inner 5-fold grid search inside
   each outer fold (nested CV).
4. The best model is picked by CV accuracy (ties broken by ROC-AUC), not by
   the test set.
5. The picked model is retrained on all rows and saved as
   ml_models/heart_model.joblib, a drop-in replacement for the web app's model.

The saved file is a plain scikit-learn Pipeline. It takes the 13 features in
this order (as a pandas DataFrame with these column names, or a 2-D array in
the same order) and has predict() and predict_proba():

    age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak,
    slope, ca, thal

Invalid codes in the data (thal = 0, ca = 4) are treated as missing and
replaced by the most common value inside the pipeline.

Run:  python train_heart_model.py
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from id3 import ID3Classifier

HERE = Path(__file__).resolve().parent
DATA = HERE / "heart.csv"
OUT = HERE / "results" / "heart_model"
MODEL_DIR = HERE / "ml_models"
SEED = 42

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
TARGET = "target"

warnings.filterwarnings("ignore", category=UserWarning)
# SVC(probability=True) is deprecated in scikit-learn 1.9+ but still works and keeps the
# saved model loadable in older scikit-learn versions. Quiet the warning, in workers too.
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning,ignore::UserWarning")


# ---------------------------------------------------------------------------
# Preprocessing (plain scikit-learn only, so the saved file loads anywhere)
# ---------------------------------------------------------------------------
# Step 1 replaces the invalid codes. A ColumnTransformer outputs its named
# columns first and the rest after them, so the column order after step 1 is:
CLEAN_ORDER = ["thal", "ca"] + [c for c in FEATURES if c not in ("thal", "ca")]


def idx(names):
    """Column positions after the cleaning step."""
    return [CLEAN_ORDER.index(n) for n in names]


def cleaner():
    return ColumnTransformer(
        [("thal", SimpleImputer(missing_values=0, strategy="most_frequent"), [FEATURES.index("thal")]),
         ("ca", SimpleImputer(missing_values=4, strategy="most_frequent"), [FEATURES.index("ca")])],
        remainder="passthrough")


def scaled_onehot():
    """Scale continuous columns, one-hot encode categorical ones (for the SVM)."""
    return ColumnTransformer(
        [("num", StandardScaler(), idx(CONTINUOUS)),
         ("cat", OneHotEncoder(handle_unknown="ignore"), idx(CATEGORICAL))])


# ---------------------------------------------------------------------------
# Models, each tuned by an inner grid search
# ---------------------------------------------------------------------------
INNER = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def svm_model():
    pipe = Pipeline([("clean", cleaner()), ("prep", scaled_onehot()),
                     ("svm", SVC(probability=True, random_state=SEED))])
    grid = [{"svm__kernel": ["linear"], "svm__C": [0.01, 0.1, 1]},
            {"svm__kernel": ["rbf"], "svm__C": [0.1, 1, 10], "svm__gamma": ["scale", 0.01, 0.1]}]
    return GridSearchCV(pipe, grid, cv=INNER, scoring="roc_auc", n_jobs=1)


def nb_model():
    pipe = Pipeline([("clean", cleaner()), ("nb", GaussianNB())])
    grid = {"nb__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2]}
    return GridSearchCV(pipe, grid, cv=INNER, scoring="roc_auc", n_jobs=1)


def id3_tree_model():
    """ID3 criterion (entropy / information gain) in scikit-learn's tree.

    scikit-learn's tree makes binary splits on thresholds (CART style) instead
    of ID3's multi-way splits, but chooses splits by the same information gain.
    """
    pipe = Pipeline([("clean", cleaner()),
                     ("id3", DecisionTreeClassifier(criterion="entropy", random_state=SEED))])
    grid = {"id3__max_depth": [2, 3, 4, 5, None], "id3__min_samples_leaf": [1, 5, 10, 20]}
    return GridSearchCV(pipe, grid, cv=INNER, scoring="roc_auc", n_jobs=1)


def bagged_id3_model():
    """Bagging of ID3 (entropy) trees: 200 trees, each on a bootstrap sample of
    the patients (and, if tuned so, half the features), probabilities averaged.
    A single tree on 300 rows is unstable; averaging many makes it steadier."""
    tree = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    pipe = Pipeline([("clean", cleaner()),
                     ("bag", BaggingClassifier(tree, n_estimators=200, random_state=SEED))])
    grid = {"bag__estimator__max_depth": [3, 5, None], "bag__estimator__min_samples_leaf": [1, 5],
            "bag__max_features": [0.5, 1.0]}
    return GridSearchCV(pipe, grid, cv=INNER, scoring="roc_auc", n_jobs=1)


def id3_scratch_model():
    """The from-scratch ID3 (id3.py): multi-way splits, binned continuous columns."""
    est = ID3Classifier(continuous=[FEATURES.index(c) for c in CONTINUOUS])
    grid = {"n_bins": [2, 3, 4], "max_depth": [2, 3, 4, None], "min_samples_split": [2, 10, 20]}
    return GridSearchCV(est, grid, cv=INNER, scoring="roc_auc", n_jobs=1)


def voting_model():
    return VotingClassifier([("svm", svm_model()), ("nb", nb_model()), ("id3", id3_tree_model())],
                            voting="soft")


def voting_bagged_model():
    return VotingClassifier([("svm", svm_model()), ("nb", nb_model()), ("id3", bagged_id3_model())],
                            voting="soft")


def stacking_model():
    return StackingClassifier([("svm", svm_model()), ("nb", nb_model()), ("id3", id3_tree_model())],
                              final_estimator=LogisticRegression(max_iter=1000),
                              cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
                              stack_method="predict_proba")


MODELS = {
    "SVM": svm_model,
    "Naive Bayes": nb_model,
    "ID3 (entropy tree)": id3_tree_model,
    "ID3 (from scratch)": id3_scratch_model,
    "ID3 bagged (200 entropy trees)": bagged_id3_model,
    "Soft voting (SVM+NB+ID3)": voting_model,
    "Soft voting (SVM+NB+bagged ID3)": voting_bagged_model,
    "Stacking (SVM+NB+ID3)": stacking_model,
}
# Only pure scikit-learn models can be the web app's drop-in model.
DEPLOYABLE = [m for m in MODELS if m != "ID3 (from scratch)"]


def scores(y, pred, proba):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA, encoding="utf-8-sig")
    df = raw.drop_duplicates().reset_index(drop=True)
    X, y = df[FEATURES], df[TARGET].astype(int)
    print(f"Rows: {len(raw)} read, {len(raw) - len(df)} duplicate dropped, {len(df)} used "
          f"({int(y.sum())} label 1 = no disease / {int((1 - y).sum())} label 0 = disease)")
    print(f"Invalid codes: thal=0 in {(X.thal == 0).sum()} rows, ca=4 in {(X.ca == 4).sum()} rows "
          "(treated as missing)")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {len(X_tr)} rows, held-out test {len(X_te)} rows\n")

    outer = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows, fold_acc = [], {}
    for name, make in MODELS.items():
        t = time.time()
        cv = cross_validate(make(), X_tr, y_tr, cv=outer, scoring=metrics, n_jobs=-1,
                            return_train_score=True)
        fold_acc[name] = cv["test_accuracy"]
        row = {"model": name}
        for m in metrics:
            row[f"cv_{m}"] = cv[f"test_{m}"].mean()
        row["cv_accuracy_std"] = cv["test_accuracy"].std()
        row["train_accuracy"] = cv["train_accuracy"].mean()
        rows.append(row)
        print(f"{name:26s} CV acc {row['cv_accuracy']:.3f} ± {row['cv_accuracy_std']:.3f}  "
              f"AUC {row['cv_roc_auc']:.3f}  train acc {row['train_accuracy']:.3f}  "
              f"({time.time() - t:.0f}s)")

    res = pd.DataFrame(rows)

    # Held-out test: every model trained on the 80% once, scored once.
    fitted = {}
    for i, name in enumerate(MODELS):
        m = MODELS[name]().fit(X_tr, y_tr)
        fitted[name] = m
        p = m.predict_proba(X_te)[:, 1]
        for k, v in scores(y_te, (p >= 0.5).astype(int), p).items():
            res.loc[i, f"test_{k}"] = v
    res.to_csv(OUT / "scores.csv", index=False)

    # Pick by CV only.
    ranked = res[res.model.isin(DEPLOYABLE)].sort_values(["cv_accuracy", "cv_roc_auc"],
                                                         ascending=False)
    best = ranked.iloc[0]
    print(f"\nPicked by CV: {best.model}")
    print(res[["model", "cv_accuracy", "cv_roc_auc", "test_accuracy", "test_roc_auc"]]
          .round(3).to_string(index=False))

    # Settings each tuned model chose on the 80% train split.
    chosen = {}
    for name, m in fitted.items():
        if isinstance(m, GridSearchCV):
            chosen[name] = m.best_params_
        else:
            chosen[name] = {sub: est.best_params_ for sub, est in m.named_estimators_.items()}

    # Confusion matrix of the picked model on the held-out test.
    p_best = fitted[best.model].predict_proba(X_te)[:, 1]
    cm = confusion_matrix(y_te, (p_best >= 0.5).astype(int))

    # Readable trees for the report.
    tree = fitted["ID3 (entropy tree)"].best_estimator_.named_steps["id3"]
    tree_text = export_text(tree, feature_names=CLEAN_ORDER)
    scratch = fitted["ID3 (from scratch)"].best_estimator_
    scratch_text = scratch.to_text(FEATURES)
    (OUT / "id3_trees.txt").write_text(
        "scikit-learn entropy tree (trained on the 80% split)\n" + tree_text +
        "\n\nFrom-scratch ID3 (trained on the 80% split; continuous columns in "
        f"{scratch.n_bins} quantile bins)\n" + scratch_text)

    # Plot: CV accuracy per fold.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(MODELS)
    ax.boxplot([fold_acc[n] for n in names], orientation="horizontal", tick_labels=names)
    ax.set_xlabel("Accuracy per CV fold (5 x 10-fold, train split)")
    ax.set_title("Heart disease: SVM, Naive Bayes, ID3 and combined models")
    fig.tight_layout()
    fig.savefig(OUT / "cv_accuracy.png", dpi=120)
    plt.close(fig)

    # Final model: the picked model retrained on all rows.
    final = MODELS[best.model]().fit(X, y)
    model_path = MODEL_DIR / "heart_model.joblib"
    joblib.dump(final, model_path)

    # Smoke test of the saved file, as the web app would use it.
    loaded = joblib.load(model_path)
    sample = pd.DataFrame([dict(age=63, sex=1, cp=3, trestbps=145, chol=233, fbs=1, restecg=0,
                                thalach=150, exang=0, oldpeak=2.3, slope=0, ca=0, thal=1)])
    p_df = loaded.predict_proba(sample)[0, 1]
    p_arr = loaded.predict_proba(sample.to_numpy())[0, 1]
    assert abs(p_df - p_arr) < 1e-9, "DataFrame and array input disagree"
    print(f"\nSaved {model_path.relative_to(HERE)}; sample patient -> class "
          f"{int(loaded.predict(sample)[0])}, P(disease) = {p_df:.2f}")

    info = {
        "model": best.model,
        "built_from": ["SVM", "Naive Bayes", "ID3"],
        "features": FEATURES,
        "target": ("1 or 0 as in heart.csv. Note: in this Kaggle copy of the UCI data the labels are reversed "
                   "against the dataset's description: 1 = no heart disease (less than 50% artery narrowing, "
                   "UCI num = 0), 0 = heart disease (UCI num > 0). See results/why_not_90/report.md."),
        "trained_on": f"{DATA.name}, {len(df)} rows (UCI Cleveland, duplicates removed)",
        "cv_protocol": "repeated stratified 10-fold x5, seed 42, nested 5-fold grid search, "
                       f"on the {len(X_tr)}-row train split",
        "cv_accuracy": round(float(best.cv_accuracy), 4),
        "cv_accuracy_std": round(float(best.cv_accuracy_std), 4),
        "cv_precision": round(float(best.cv_precision), 4),
        "cv_recall": round(float(best.cv_recall), 4),
        "cv_f1": round(float(best.cv_f1), 4),
        "cv_roc_auc": round(float(best.cv_roc_auc), 4),
        "test_rows": len(X_te),
        "test_accuracy": round(float(best.test_accuracy), 4),
        "test_roc_auc": round(float(best.test_roc_auc), 4),
        "test_confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                  "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "note": "Final model retrained on all rows after picking; test scores are from "
                "the model trained on the 80% split.",
        "scikit_learn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(info, indent=2))
    (OUT / "chosen_settings.json").write_text(json.dumps(chosen, indent=2, default=str))
    print("Wrote ml_models/metrics.json and results/heart_model/")


if __name__ == "__main__":
    main()
