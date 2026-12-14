"""SVM kernels on the heart disease data (UCI Cleveland, heart.csv).

This brings the SVM assignment in assignments/usman-svm-logic-gates/ (Usman's
svm.py on four-input logic gates) to this project's real data. The same three
kernels are compared:

* linear  - one separating hyperplane
* poly    - polynomial kernel, degree 4, coef0=1
* rbf     - Gaussian kernel, gamma="scale"

Two settings per kernel:

* assignment - exactly the assignment's settings (C = 1000, poly gamma = 1).
  C = 1000 is close to a hard margin, which suits clean truth tables.
* tuned      - C (and gamma / degree) picked by an inner 5-fold grid search
  inside every outer fold (nested CV), so no test data is used for tuning.

Evaluation is the same fair protocol used to compare the repos: repeated
stratified 10-fold cross-validation, 5 repeats, seed 42, identical folds for
every model. Features are standardised inside each fold (SVMs need scaling).

Run:  python svm_heart.py                  (train, save results/svm_heart/, then prompt)
      python svm_heart.py --no-interactive (train and save only)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
KERNELS = ("linear", "poly", "rbf")
C_ASSIGNMENT = 1000.0  # the assignment's near-hard-margin C
ASSIGNMENT_PARAMS = {
    "linear": dict(kernel="linear"),
    "poly": dict(kernel="poly", degree=4, coef0=1.0, gamma=1.0),
    "rbf": dict(kernel="rbf", gamma="scale"),
}
GRIDS = {
    "linear": {"svc__C": [0.001, 0.01, 0.1, 1, 10]},
    "poly": {"svc__C": [0.01, 0.1, 1, 10], "svc__degree": [2, 3, 4]},
    "rbf": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01, 0.1]},
}
TUNED_FIXED = {"linear": dict(kernel="linear"),
               "poly": dict(kernel="poly", coef0=1.0, gamma="scale"),
               "rbf": dict(kernel="rbf")}
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
# Reference palette, light mode: kernels get the first three categorical slots, other models gray.
COLORS = {"linear": "#257de0", "poly": "#f47230", "rbf": "#00b894", "other": "#9c9c9c",
          "pos": "#ec4647", "neg": "#257de0", "text": "#191919", "muted": "#666666"}


def outer_cv() -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=42)


def inner_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path, encoding="utf-8-sig")
    return data[FEATURES], data["target"]


def assignment_svm(kernel: str):
    return make_pipeline(StandardScaler(), SVC(C=C_ASSIGNMENT, **ASSIGNMENT_PARAMS[kernel]))


def tuned_svm(kernel: str):
    pipe = make_pipeline(StandardScaler(), SVC(**TUNED_FIXED[kernel]))
    return GridSearchCV(pipe, GRIDS[kernel], cv=inner_cv(), scoring="accuracy")


def other_models() -> dict:
    """This repo's other models, with the notebook's settings (no random-seed search)."""
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "Linear SVM (notebook, unscaled, C=1)": SVC(kernel="linear"),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=0),
        "Random Forest": RandomForestClassifier(random_state=0),
        "XGBoost": XGBClassifier(objective="binary:logistic", random_state=42),
        # The notebook's Keras net is Dense(11, relu) -> Dense(1, sigmoid) with Adam.
        # TensorFlow is not needed here, so the same shape is trained with scikit-learn.
        "Neural Network (11 relu, sklearn)": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(11,), max_iter=2000, random_state=0)),
    }


def evaluate(name: str, model, X, y, family: str, setting: str) -> dict:
    scores = cross_validate(model, X, y, cv=outer_cv(), scoring=SCORING, return_train_score=True)
    return {
        "model": name, "family": family, "setting": setting,
        "cv_accuracy": scores["test_accuracy"].mean(), "cv_accuracy_std": scores["test_accuracy"].std(),
        "precision": scores["test_precision"].mean(), "recall": scores["test_recall"].mean(),
        "f1": scores["test_f1"].mean(), "roc_auc": scores["test_roc_auc"].mean(),
        "train_accuracy": scores["train_accuracy"].mean(),
    }


def notebook_split_accuracy(model, X, y) -> float:
    """Accuracy on the notebook's own 80/20 split (random_state=0), for reference only."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)
    return accuracy_score(y_test, model.fit(X_train, y_train).predict(X_test))


def fit_details(X, y) -> tuple[pd.DataFrame, dict]:
    """Fit every SVM on all 303 rows: support vectors, chosen parameters, linear weights."""
    rows, final = [], {}
    for kernel in KERNELS:
        for setting, model in (("assignment", assignment_svm(kernel)), ("tuned", tuned_svm(kernel))):
            model.fit(X, y)
            pipe = model.best_estimator_ if setting == "tuned" else model
            svc = pipe.named_steps["svc"]
            params = ({k.replace("svc__", ""): v for k, v in model.best_params_.items()}
                      if setting == "tuned" else {"C": C_ASSIGNMENT})
            row = {"kernel": kernel, "setting": setting,
                   "params_on_all_rows": ", ".join(f"{k}={v}" for k, v in params.items()),
                   "support_vectors": int(svc.n_support_.sum()),
                   "support_vector_percent": 100 * svc.n_support_.sum() / len(y),
                   "margin_width": np.nan}
            if kernel == "linear":
                norm = float(np.linalg.norm(svc.coef_[0]))
                row["margin_width"] = 2.0 / norm if norm > 1e-9 else np.nan
            rows.append(row)
            final[(kernel, setting)] = pipe
    return pd.DataFrame(rows), final


def out_of_fold_predictions(X, y) -> pd.DataFrame:
    """Every patient's decision value from a model that never saw that patient (tuned SVMs)."""
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    frame = X.copy()
    frame.insert(0, "row", np.arange(len(y)))
    frame["target"] = y.values
    for kernel in KERNELS:
        values = cross_val_predict(tuned_svm(kernel), X, y, cv=cv, method="decision_function")
        frame[f"{kernel}_decision_value"] = values
        frame[f"{kernel}_predicted"] = (values > 0).astype(int)
        frame[f"{kernel}_correct"] = frame[f"{kernel}_predicted"] == frame["target"]
    return frame


# ---------------------------------------------------------------- plots

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=COLORS["muted"])
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def plot_accuracy(svm: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    positions = np.arange(len(KERNELS))
    width = 0.36
    for ax, metric, title in ((axes[0], "cv_accuracy", "Cross-validated accuracy (unseen patients)"),
                              (axes[1], "train_accuracy", "Training accuracy (patients already seen)")):
        for offset, setting, alpha, hatch in ((-width / 2, "assignment", 0.45, "//"), (width / 2, "tuned", 1.0, "")):
            sub = svm[svm.setting == setting].set_index("kernel").reindex(KERNELS)
            values = sub[metric].values * 100
            bars = ax.bar(positions + offset, values, width - 0.04,
                          color=[COLORS[k] for k in KERNELS], alpha=alpha, hatch=hatch,
                          edgecolor="white", linewidth=0,
                          label="Assignment settings (C=1000)" if setting == "assignment" else "Tuned (nested CV)")
            ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8, color=COLORS["text"])
        ax.set_xticks(positions, KERNELS)
        ax.set(ylim=(50, 108), ylabel="Accuracy (%)")
        ax.set_title(title, fontsize=11, color=COLORS["text"])
        _style(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("SVM kernels on heart.csv: with C=1000, poly and RBF memorise the training patients; tuned C generalises",
                 fontsize=12, color=COLORS["text"])
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_decision_values(oof: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    bins = np.linspace(-3, 3, 31)
    for ax, kernel in zip(axes, KERNELS):
        values = oof[f"{kernel}_decision_value"].clip(-3, 3)
        ax.hist(values[oof.target == 0], bins=bins, color=COLORS["neg"], alpha=0.75, label="no disease (0)")
        ax.hist(values[oof.target == 1], bins=bins, color=COLORS["pos"], alpha=0.6, label="disease (1)")
        for line, style in ((0, "-"), (1, "--"), (-1, "--")):
            ax.axvline(line, color="#555555" if line == 0 else "#aaaaaa", ls=style, lw=1)
        acc = oof[f"{kernel}_correct"].mean() * 100
        ax.set_title(f"{kernel} (tuned) - {acc:.1f}% correct", fontsize=11, color=COLORS["text"])
        ax.set_xlabel("decision value f(x), clipped at ±3  (> 0 = predicted disease)")
        _style(ax)
    axes[0].set_ylabel("Patients")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Out-of-fold SVM decision values: real patients overlap, unlike the clean logic gates",
                 fontsize=12, color=COLORS["text"])
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_linear_weights(final: dict, destination: Path) -> pd.DataFrame:
    svc = final[("linear", "tuned")].named_steps["svc"]
    weights = pd.Series(svc.coef_[0], index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    colors = [COLORS["pos"] if w > 0 else COLORS["neg"] for w in weights]
    ax.barh(weights.index, weights.values, color=colors, height=0.7)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_xlabel("weight on standardised feature (+ pushes towards disease)")
    ax.set_title("Linear SVM (tuned C) weights per feature", fontsize=11, color=COLORS["text"])
    _style(ax)
    ax.grid(axis="x", color="#eeeeee", lw=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return weights.rename("weight").reset_index().rename(columns={"index": "feature"})


def plot_boundaries_2d(X, y, destination: Path) -> None:
    """Project to 2 principal components so the kernel boundaries can be seen (illustration only)."""
    Z = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    Z = StandardScaler().fit_transform(Z)
    xx, yy = np.meshgrid(np.linspace(Z[:, 0].min() - 0.5, Z[:, 0].max() + 0.5, 300),
                         np.linspace(Z[:, 1].min() - 0.5, Z[:, 1].max() + 0.5, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), sharex=True, sharey=True)
    for col, kernel in enumerate(KERNELS):
        for row, setting in enumerate(("assignment", "tuned")):
            ax = axes[row, col]
            if setting == "assignment":
                model = SVC(C=C_ASSIGNMENT, **ASSIGNMENT_PARAMS[kernel]).fit(Z, y)
            else:
                search = GridSearchCV(SVC(**TUNED_FIXED[kernel]),
                                      {k.replace("svc__", ""): v for k, v in GRIDS[kernel].items()},
                                      cv=inner_cv()).fit(Z, y)
                model = search.best_estimator_
            f = model.decision_function(grid).reshape(xx.shape)
            ax.contourf(xx, yy, f > 0, levels=[-0.5, 0.5, 1.5], colors=["#dbe8f8", "#fbdcdc"])
            ax.contour(xx, yy, f, levels=[-1, 0, 1], colors=["#888888", "#333333", "#888888"],
                       linestyles=["--", "-", "--"], linewidths=[0.8, 1.2, 0.8])
            ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=12, c=COLORS["neg"], edgecolors="white", linewidths=0.4)
            ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=12, c=COLORS["pos"], edgecolors="white", linewidths=0.4)
            train_acc = (model.predict(Z) == y).mean() * 100
            label = "C=1000 (assignment)" if setting == "assignment" else "tuned C"
            ax.set_title(f"{kernel}, {label}: {train_acc:.0f}% on these points, "
                         f"{int(model.n_support_.sum())} SVs", fontsize=9.5, color=COLORS["text"])
            ax.tick_params(colors=COLORS["muted"], labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("principal component 2")
    for ax in axes[-1, :]:
        ax.set_xlabel("principal component 1")
    fig.suptitle("Decision boundaries on 2 principal components (blue = no disease, red = disease). "
                 "Illustration only: the real models use all 13 features",
                 fontsize=11, color=COLORS["text"])
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def plot_vs_models(results: pd.DataFrame, destination: Path) -> None:
    order = results.sort_values("cv_accuracy")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    colors = [COLORS[r.kernel] if r.family == "SVM" else COLORS["other"] for r in order.itertuples()]
    for ax, metric, title, lim in ((axes[0], "cv_accuracy", "Accuracy (%)", (55, 90)),
                                   (axes[1], "roc_auc", "ROC-AUC", (0.6, 0.95))):
        scale = 100 if metric == "cv_accuracy" else 1
        values = order[metric] * scale
        bars = ax.barh(order.model, values, color=colors, height=0.68)
        ax.bar_label(bars, fmt="%.1f" if scale == 100 else "%.3f", padding=3, fontsize=8, color=COLORS["text"])
        ax.set_xlim(*lim)
        ax.set_title(title, fontsize=11, color=COLORS["text"])
        _style(ax)
        ax.grid(axis="x", color="#eeeeee", lw=0.8)
        ax.grid(axis="y", visible=False)
    fig.suptitle("SVM kernels vs this repo's other models (same 5x10-fold CV, seed 42; "
                 "colored = SVM, gray = other models)", fontsize=11.5, color=COLORS["text"])
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- report

def markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def write_report(results: pd.DataFrame, details: pd.DataFrame, weights: pd.DataFrame, output: Path) -> None:
    svm = results[results.family == "SVM"].copy()
    best = svm.sort_values("cv_accuracy", ascending=False).iloc[0]
    best_other = results[results.family != "SVM"].sort_values("cv_accuracy", ascending=False).iloc[0]
    svm_table = pd.DataFrame({
        "kernel": svm.kernel, "setting": svm.setting,
        "CV accuracy": [f"{pct(a)} ± {s * 100:.1f}" for a, s in zip(svm.cv_accuracy, svm.cv_accuracy_std)],
        "train accuracy": svm.train_accuracy.map(pct),
        "overfit gap": [f"{(t - c) * 100:.1f} pts" for t, c in zip(svm.train_accuracy, svm.cv_accuracy)],
        "precision": svm.precision.map(pct), "recall": svm.recall.map(pct),
        "F1": svm.f1.map(lambda v: f"{v:.3f}"), "ROC-AUC": svm.roc_auc.map(lambda v: f"{v:.3f}"),
        "notebook split": svm.notebook_split_accuracy.map(pct),
    })
    detail_table = details.copy()
    detail_table["support_vector_percent"] = detail_table.support_vector_percent.map(lambda v: f"{v:.0f}%")
    detail_table["margin_width"] = detail_table.margin_width.map(lambda v: "" if np.isnan(v) else f"{v:.3f}")
    ranking = results.sort_values("cv_accuracy", ascending=False)
    rank_table = pd.DataFrame({
        "model": ranking.model, "CV accuracy": ranking.cv_accuracy.map(pct),
        "ROC-AUC": ranking.roc_auc.map(lambda v: f"{v:.3f}"),
        "train accuracy": ranking.train_accuracy.map(pct),
    })
    top = weights.reindex(weights.weight.abs().sort_values(ascending=False).index).head(5)
    top_text = ", ".join(f"{r.feature} ({r.weight:+.2f})" for r in top.itertuples())
    assignment = svm[svm.setting == "assignment"].set_index("kernel")
    sections = [
        "# SVM kernels on the heart disease data",
        "This applies the SVM assignment in `assignments/usman-svm-logic-gates/` (Usman's `svm.py`, four-input logic "
        "gates) to this project's `heart.csv` (303 patients, 13 features). The same three kernels are used: linear, "
        "polynomial (degree 4, coef0 = 1) and RBF. Each kernel is run twice: with the assignment's settings "
        "(C = 1000, poly gamma = 1) and with C, gamma and degree tuned by an inner 5-fold grid search inside every "
        "outer fold (nested CV). Features are standardised inside each fold.",
        "All scores use repeated stratified 10-fold cross-validation (5 repeats, seed 42), the same folds for every "
        "model, so they are scores on patients the model did not see. The last column is the notebook's own single "
        "80/20 split (random_state = 0), kept only for reference: one test row there is 1.6 points.",
        "## SVM results by kernel", markdown_table(svm_table),
        "![SVM accuracy](accuracy_by_kernel.png)",
        "## What changes from logic gates to real patients",
        f"- **C = 1000 overfits here.** On the truth tables C = 1000 was right because every row is clean and the "
        f"goal is to reproduce all 16 rows. On patient data the classes overlap, so a near-hard margin bends the "
        f"boundary around single patients: the polynomial kernel reaches {pct(assignment.loc['poly', 'train_accuracy'])} "
        f"training accuracy but only {pct(assignment.loc['poly', 'cv_accuracy'])} on unseen patients, and RBF "
        f"{pct(assignment.loc['rbf', 'train_accuracy'])} vs {pct(assignment.loc['rbf', 'cv_accuracy'])}. A smaller C "
        f"(a softer margin) fixes this. The linear kernel is not hurt by C = 1000 "
        f"({pct(assignment.loc['linear', 'cv_accuracy'])}), because one flat hyperplane over 13 features cannot "
        f"bend around single patients.",
        "- **Linear is enough.** XOR needed a non-linear kernel; heart disease does not. The tuned linear SVM is as good "
        "as the tuned RBF kernel within noise (fold-to-fold std is about ±7 points), so the data is close to linearly "
        "separable with some overlap.",
        "- **Many support vectors.** Gates needed 5 to 16 support vectors. Here a large share of all patients become "
        "support vectors, because many patients sit inside the margin.",
        "The histograms below come from one 10-fold run of the tuned kernels (the decision values in "
        "`svm_predictions.csv`), so their percentages differ a little from the 5-repeat averages above.",
        "![Decision values](decision_values.png)",
        "## Support vectors, chosen parameters and margin (fitted on all 303 rows)",
        markdown_table(detail_table),
        "## Linear SVM weights",
        f"The tuned linear SVM's largest weights (standardised features) are: {top_text}. Positive weights push "
        "towards disease (target 1).",
        "![Linear weights](linear_weights.png)",
        "## Kernel boundaries, seen in 2D",
        "The 13 features are projected onto 2 principal components only to draw the boundaries; the scores above "
        "use all 13 features. With C = 1000 the poly and RBF kernels draw islands around single patients; tuned C "
        "draws a smooth boundary.",
        "![Boundaries](boundaries_2d.png)",
        "## SVM versus the other models in this project",
        markdown_table(rank_table),
        f"Best SVM: **{best.model}** with {pct(best.cv_accuracy)} accuracy and ROC-AUC {best.roc_auc:.3f}. Best other "
        f"model: **{best_other.model}** with {pct(best_other.cv_accuracy)} and ROC-AUC {best_other.roc_auc:.3f}. "
        "Differences under about 3 points are within noise on 303 rows. The neural network row is a scikit-learn "
        "MLP with the notebook's Keras shape (11 relu units, sigmoid output), so TensorFlow is not needed.",
        "![SVM vs other models](svm_vs_models.png)",
        "## Files",
        "`svm_summary.csv` (all scores), `svm_details.csv` (support vectors, parameters, margin), "
        "`linear_weights.csv`, `svm_predictions.csv` (every patient's out-of-fold decision value and prediction "
        "for each tuned kernel) and the five figures.",
    ]
    (output / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- run

def run(data_path: Path, output: Path) -> dict:
    X, y = load_data(data_path)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kernel in KERNELS:
            for setting, model in (("assignment", assignment_svm(kernel)), ("tuned", tuned_svm(kernel))):
                name = f"SVM {kernel} ({'C=1000' if setting == 'assignment' else 'tuned'})"
                row = evaluate(name, model, X, y, "SVM", setting)
                row["kernel"] = kernel
                row["notebook_split_accuracy"] = notebook_split_accuracy(model, X, y)
                rows.append(row)
                print(f"{name:<28} CV acc {row['cv_accuracy'] * 100:5.1f}%  AUC {row['roc_auc']:.3f}  "
                      f"train {row['train_accuracy'] * 100:5.1f}%")
        for name, model in other_models().items():
            row = evaluate(name, model, X, y, "other", "notebook defaults")
            row["kernel"] = ""
            row["notebook_split_accuracy"] = notebook_split_accuracy(model, X, y)
            rows.append(row)
            print(f"{name:<36} CV acc {row['cv_accuracy'] * 100:5.1f}%  AUC {row['roc_auc']:.3f}")
        results = pd.DataFrame(rows)
        details, final = fit_details(X, y)
        oof = out_of_fold_predictions(X, y)
        svm = results[results.family == "SVM"]
        plot_accuracy(svm, output / "accuracy_by_kernel.png")
        plot_decision_values(oof, output / "decision_values.png")
        weights = plot_linear_weights(final, output / "linear_weights.png")
        plot_boundaries_2d(X, y, output / "boundaries_2d.png")
        plot_vs_models(results, output / "svm_vs_models.png")
    results.round(4).to_csv(output / "svm_summary.csv", index=False)
    details.round(4).to_csv(output / "svm_details.csv", index=False)
    weights.round(4).to_csv(output / "linear_weights.csv", index=False)
    oof.round(4).to_csv(output / "svm_predictions.csv", index=False)
    write_report(results, details, weights, output)
    print(f"\nSVM heart results saved to: {output}")
    return final


def interactive(final: dict) -> None:
    print("\nSVM HEART DISEASE PREDICTION (type q to exit)")
    print("Enter 13 values in this order: " + " ".join(FEATURES))
    print("Example (first patient in heart.csv): 63 1 3 145 233 1 0 150 0 2.3 0 0 1")
    while True:
        try:
            text = input("\nPatient values: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text.lower() in ("q", "quit", "exit"):
            return
        try:
            values = [float(v) for v in text.replace(",", " ").split()]
            if len(values) != len(FEATURES):
                raise ValueError(f"Expected {len(FEATURES)} numbers, got {len(values)}.")
        except ValueError as exc:
            print(exc)
            continue
        x = pd.DataFrame([values], columns=FEATURES)
        print(f"{'Kernel':<8} {'f(x)':>9} {'Prediction':>12}")
        for kernel in KERNELS:
            model = final[(kernel, "tuned")]
            score = float(model.decision_function(x)[0])
            print(f"{kernel:<8} {score:>9.3f} {'disease' if score > 0 else 'no disease':>12}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "heart.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "svm_heart")
    parser.add_argument("--no-interactive", action="store_true", help="Train and save results, then exit.")
    args = parser.parse_args()
    final = run(args.data, args.output_dir)
    if not args.no_interactive:
        interactive(final)


if __name__ == "__main__":
    main()
