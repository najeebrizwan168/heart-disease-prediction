"""
Machine-learning engine of the Heart Disease Prediction System.

* The prediction model combines the three course assignments:
  a Support Vector Machine, Gaussian Naive Bayes and ID3 decision trees
  (200 entropy / information-gain trees, bagged). Their predicted
  probabilities are averaged (soft voting).
* Each assignment model is also scored on its own with repeated stratified
  cross-validation on the training split, for the comparison table; the
  combined model is always the one used for predictions. Honest metrics come
  from an untouched hold-out split.
* The final model is re-fitted on the whole dataset and saved with joblib,
  so predictions are instant (the original project re-trained on every request).
* Settings (linear SVM with C = 1, Naive Bayes var_smoothing = 1e-6, trees of
  depth 5 with at least 5 patients per leaf, each tree seeing half the
  features) were chosen by nested cross-validation on the real UCI Cleveland
  patients; see the separate model-training report.

IMPORTANT – label convention
----------------------------
In the popular Kaggle version of the UCI Cleveland dataset (``heart.csv``),
``target = 1`` actually marks the *healthy* group: those rows are younger,
have a higher maximum heart rate, far less exercise-induced angina, lower
ST depression and fewer blocked vessels. ``target = 0`` is the disease group.
This matches the original UCI counts (165 healthy / 138 diseased).
We therefore define ``disease = 1 - target``. If you upload a dataset where
``target = 1`` really means disease, set ``TARGET_ONE_MEANS_HEALTHY = False``.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from django.conf import settings
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)

TARGET_ONE_MEANS_HEALTHY = True
RANDOM_STATE = 42

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "ca", "thal"]
REQUIRED_COLUMNS = FEATURES + ["target"]

# Human-readable meaning of every coded value, as encoded in this dataset.
CHOICES = {
    "sex": [(1, "Male"), (0, "Female")],
    "cp": [(3, "Typical angina"), (1, "Atypical angina"), (2, "Non-anginal pain"), (0, "Asymptomatic (no chest pain)")],
    "fbs": [(0, "No (≤ 120 mg/dl)"), (1, "Yes (> 120 mg/dl)")],
    "restecg": [(1, "Normal"), (2, "ST-T wave abnormality"), (0, "Left ventricular hypertrophy")],
    "exang": [(0, "No"), (1, "Yes")],
    "slope": [(2, "Upsloping"), (1, "Flat"), (0, "Downsloping")],
    "ca": [(0, "0 vessels"), (1, "1 vessel"), (2, "2 vessels"), (3, "3 vessels")],
    "thal": [(2, "Normal"), (1, "Fixed defect"), (3, "Reversible defect")],
}

LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Major vessels coloured by fluoroscopy",
    "thal": "Thalassemia (thallium stress test)",
}

UNITS = {"age": "years", "trestbps": "mm Hg", "chol": "mg/dl", "thalach": "bpm", "oldpeak": "mm"}

MODEL_FILENAME = "heart_model.joblib"
METRICS_FILENAME = "metrics.json"

_lock = threading.Lock()
_cache: dict = {"bundle": None, "mtime": None}


class DatasetError(ValueError):
    """Raised when an uploaded dataset cannot be used for training."""


# --------------------------------------------------------------------------- data
def load_dataset(path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001 – any parsing problem is a dataset error
        raise DatasetError(f"Could not read the CSV file: {exc}") from exc
    return validate_dataset(df)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError("Missing required column(s): " + ", ".join(missing))
    df = df[REQUIRED_COLUMNS]
    df = df.apply(pd.to_numeric, errors="coerce")
    before = len(df)
    df = df.dropna()
    if len(df) < 50:
        raise DatasetError(f"Need at least 50 complete numeric rows to train, found {len(df)} (of {before}).")
    if not set(df["target"].unique()).issubset({0, 1}):
        raise DatasetError("Column 'target' must only contain 0 and 1.")
    if df["target"].nunique() < 2:
        raise DatasetError("Column 'target' must contain both classes (0 and 1).")
    for col in ["sex", "fbs", "exang"] + CATEGORICAL:
        df[col] = df[col].astype(int)
    df["target"] = df["target"].astype(int)
    return df.reset_index(drop=True)


def split_xy(df: pd.DataFrame):
    X = df[FEATURES]
    y = (1 - df["target"]) if TARGET_ONE_MEANS_HEALTHY else df["target"]
    return X, y.astype(int).rename("disease")


# --------------------------------------------------------------------------- models
MODEL_NAME = "SVM + Naive Bayes + ID3 (soft voting)"


def _cleaner():
    """``thal = 0`` and ``ca = 4`` are "missing" codes in heart.csv (7 patients):
    replace them with the most common value. Other values pass through unchanged."""
    return ColumnTransformer(
        [
            ("thal", SimpleImputer(missing_values=0, strategy="most_frequent"), ["thal"]),
            ("ca", SimpleImputer(missing_values=4, strategy="most_frequent"), ["ca"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def _svm():
    """Assignment 1 – Support Vector Machine (linear kernel) on scaled numbers and one-hot codes."""
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), BINARY + CATEGORICAL),
        ]
    )
    svm = CalibratedClassifierCV(SVC(kernel="linear", C=1.0, random_state=RANDOM_STATE), ensemble=False)
    return Pipeline([("prep", prep), ("svm", svm)])


def _naive_bayes():
    """Assignment 2 – Gaussian Naive Bayes."""
    return GaussianNB(var_smoothing=1e-6)


def _id3():
    """Assignment 3 – ID3: decision trees that split by information gain (entropy).
    200 trees, each grown on a bootstrap sample of the patients with half the
    features, and their probabilities averaged (bagging); one tree alone is unstable."""
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE)
    return BaggingClassifier(tree, n_estimators=200, max_features=0.5, random_state=RANDOM_STATE)


def candidate_models():
    return {
        MODEL_NAME: VotingClassifier(
            [("svm", _svm()), ("nb", _naive_bayes()), ("id3", _id3())], voting="soft"
        ),
        "Support Vector Machine": _svm(),
        "Naive Bayes": _naive_bayes(),
        "ID3 (bagged entropy trees)": _id3(),
    }


def build_pipeline(estimator):
    return Pipeline([("prep", _cleaner()), ("clf", estimator)])


def train(dataset_path=None, model_dir=None, verbose=False) -> dict:
    """Train, evaluate and persist the model. Returns the metrics dictionary."""
    dataset_path = Path(dataset_path or settings.DEFAULT_DATASET)
    model_dir = Path(model_dir or settings.ML_MODEL_DIR)
    # Repeated rows (the same patient twice) would let a patient sit in both the
    # training and the test split, which inflates the scores.
    df = load_dataset(dataset_path).drop_duplicates().reset_index(drop=True)
    X, y = split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)

    comparison = []
    for name, est in candidate_models().items():
        scores = cross_val_score(build_pipeline(est), X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)
        pipe = build_pipeline(est).fit(X_train, y_train)
        test_acc = accuracy_score(y_test, pipe.predict(X_test))
        comparison.append(
            {"name": name, "cv_mean": float(scores.mean()), "cv_std": float(scores.std()), "test_accuracy": float(test_acc)}
        )
        if verbose:
            print(f"  {name:<24} CV {scores.mean():.3f} +/- {scores.std():.3f}   hold-out {test_acc:.3f}")

    # The prediction model is always the combination of the three assignments.
    best = next(r for r in comparison if r["name"] == MODEL_NAME)
    best_name = best["name"]
    pipe = build_pipeline(candidate_models()[best_name]).fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    metrics = {
        "model_name": best_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "cv_mean": best["cv_mean"],
        "cv_std": best["cv_std"],
        # rows = actual (healthy, disease); cols = predicted (healthy, disease)
        "confusion_matrix": cm.tolist(),
        "comparison": sorted(comparison, key=lambda r: -r["cv_mean"]),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_disease": int(y.sum()),
        "n_healthy": int(len(y) - y.sum()),
        "dataset": dataset_path.name,
        "sklearn_version": sklearn.__version__,
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    }

    # If the dataset is synthetic, attach its quality / real-world check report.
    report_path = dataset_path.with_name(dataset_path.stem + "_report.json")
    if report_path.exists():
        try:
            metrics["synthetic_report"] = json.loads(report_path.read_text())
        except ValueError:
            pass

    # Final production model: same algorithm, re-fitted on all available rows.
    final = build_pipeline(candidate_models()[best_name]).fit(X, y)

    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = model_dir / (MODEL_FILENAME + ".tmp")
    joblib.dump({"pipeline": final, "metrics": metrics}, tmp)
    tmp.replace(model_dir / MODEL_FILENAME)
    (model_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2))
    with _lock:
        _cache["bundle"] = None
        _cache["mtime"] = None
    return metrics


def _model_path():
    return Path(settings.ML_MODEL_DIR) / MODEL_FILENAME


def get_bundle() -> dict:
    """Load the persisted model (cached). Trains a new one if missing or incompatible."""
    path = _model_path()
    with _lock:
        if path.exists():
            mtime = path.stat().st_mtime
            if _cache["bundle"] is not None and _cache["mtime"] == mtime:
                return _cache["bundle"]
            try:
                bundle = joblib.load(path)
                if bundle["metrics"].get("sklearn_version") != sklearn.__version__:
                    raise ValueError("model was trained with a different scikit-learn version")
                _cache.update(bundle=bundle, mtime=mtime)
                return bundle
            except Exception as exc:  # noqa: BLE001
                logger.warning("Re-training model because it could not be loaded: %s", exc)
    train(dataset_path=active_dataset_path())
    with _lock:
        bundle = joblib.load(path)
        _cache.update(bundle=bundle, mtime=path.stat().st_mtime)
        return bundle


def active_dataset_path():
    """Newest admin-uploaded dataset that still exists on disk, else the bundled one."""
    from .models import Admin_Helath_CSV

    for ds in Admin_Helath_CSV.objects.order_by("-id"):
        try:
            if ds.csv_file and Path(ds.csv_file.path).exists():
                return ds.csv_file.path
        except (ValueError, NotImplementedError):
            continue
    return settings.DEFAULT_DATASET


def get_metrics() -> dict:
    return get_bundle()["metrics"]


# --------------------------------------------------------------------------- prediction
@dataclass
class Prediction:
    has_disease: bool
    probability: float  # probability of heart disease, 0..1
    accuracy: float  # hold-out accuracy of the model, 0..1
    model_name: str

    @property
    def risk_level(self):
        if self.probability >= 0.65:
            return "High"
        if self.probability >= 0.35:
            return "Moderate"
        return "Low"


def predict(values: dict) -> Prediction:
    bundle = get_bundle()
    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    prob = float(bundle["pipeline"].predict_proba(row)[0, 1])
    m = bundle["metrics"]
    return Prediction(has_disease=prob >= 0.5, probability=prob, accuracy=m["accuracy"], model_name=m["model_name"])


def describe(values: dict) -> list[tuple[str, str]]:
    """Readable (label, value) pairs for an input record."""
    out = []
    for f in FEATURES:
        if f not in values:
            continue
        v = values[f]
        if f in CHOICES:
            text = dict(CHOICES[f]).get(int(v), str(v))
        else:
            num = float(v)
            text = f"{num:g}"
            if f in UNITS:
                text += f" {UNITS[f]}"
        out.append((LABELS[f], text))
    return out


def risk_factors(values: dict) -> list[str]:
    """Plain-language clinical warning signs present in the input (rule based, for guidance only)."""
    notes = []
    g = values.get
    if g("trestbps") is not None and float(g("trestbps")) >= 140:
        notes.append(f"High resting blood pressure ({float(g('trestbps')):g} mm Hg; normal is below 120).")
    if g("chol") is not None and float(g("chol")) >= 240:
        notes.append(f"High cholesterol ({float(g('chol')):g} mg/dl; desirable is below 200).")
    if int(g("fbs", 0)) == 1:
        notes.append("Fasting blood sugar above 120 mg/dl (possible diabetes).")
    if int(g("exang", 0)) == 1:
        notes.append("Chest pain (angina) during exercise.")
    if g("oldpeak") is not None and float(g("oldpeak")) >= 2:
        notes.append(f"Marked ST depression during exercise ({float(g('oldpeak')):g} mm).")
    if int(g("ca", 0)) >= 1:
        notes.append(f"{int(g('ca'))} major vessel(s) showing narrowing on fluoroscopy.")
    if int(g("thal", 2)) in (1, 3):
        notes.append("Abnormal thallium stress test (" + dict(CHOICES["thal"])[int(g("thal"))].lower() + ").")
    if int(g("cp", 1)) == 0:
        notes.append("Asymptomatic chest-pain category, which is strongly linked to heart disease in this dataset.")
    if g("age") is not None and g("thalach") is not None:
        predicted_max = 220 - float(g("age"))
        if float(g("thalach")) < 0.7 * predicted_max:
            notes.append(
                f"Low maximum heart rate ({float(g('thalach')):g} bpm, under 70% of the age-predicted {predicted_max:g} bpm)."
            )
    return notes


def feature_summary(df: pd.DataFrame | None = None) -> list[dict]:
    """Mean of each numeric feature for healthy vs. disease groups (for the admin model page)."""
    if df is None:
        df = load_dataset(active_dataset_path())
    X, y = split_xy(df)
    rows = []
    for f in NUMERIC + BINARY:
        rows.append(
            {
                "feature": LABELS[f],
                "healthy": float(np.round(X.loc[y == 0, f].mean(), 2)),
                "disease": float(np.round(X.loc[y == 1, f].mean(), 2)),
            }
        )
    return rows
