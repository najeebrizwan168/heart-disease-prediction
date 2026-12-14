"""Why does heart disease accuracy stop near 85% and not reach 90%?

Root-cause study. Every score is on real patients, with the same honest
protocol as train_heart_model.py (241-row train split, repeated stratified
10-fold CV x5, seed 42, tuning inside each fold; 61-row held-out test).

Parts (run all, or name some):  python why_not_90.py [zoo curve noise stats features leak]

  zoo      - many strong models beyond the three assignments: does any reach 90%?
  curve    - learning curves: would more patients help, and how many for 90%?
  noise    - patients every model gets wrong, label overlap, Bayes-error estimate
  stats    - how precisely 85% vs 90% can be measured with 61 / 302 patients
  features - which features carry signal; effect of the invalid ca / thal codes
  leak     - how 90-100% claims arise: duplicated rows, seed picking, test tuning

Outputs: results/why_not_90/ (CSV, JSON, PNG). report.md there is written by hand
from these outputs.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import beta, binom
from sklearn.decomposition import PCA
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import train_heart_model as T

OUT = T.HERE / "results" / "why_not_90"
SEED = T.SEED
INNER = T.INNER
OUTER = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)


def load():
    df = pd.read_csv(T.DATA, encoding="utf-8-sig").drop_duplicates().reset_index(drop=True)
    X, y = df[T.FEATURES].astype(float), df[T.TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    return X, y, X_tr, X_te, y_tr, y_te


def onehot(est):
    return Pipeline([("clean", T.cleaner()), ("prep", T.scaled_onehot()), ("m", est)])


def raw(est):
    return Pipeline([("clean", T.cleaner()), ("m", est)])


def gs(pipe, grid):
    return GridSearchCV(pipe, {f"m__{k}": v for k, v in grid.items()}, cv=INNER,
                        scoring="roc_auc", n_jobs=1)


# ---------------------------------------------------------------------------
# zoo: is the method the bottleneck?
# ---------------------------------------------------------------------------
def zoo_models():
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "Logistic regression": lambda: gs(onehot(LogisticRegression(max_iter=2000)),
                                          {"C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
        "kNN": lambda: gs(onehot(KNeighborsClassifier()),
                          {"n_neighbors": [5, 9, 15, 25], "weights": ["uniform", "distance"]}),
        "MLP neural net": lambda: gs(onehot(MLPClassifier(max_iter=2000, random_state=SEED)),
                                     {"hidden_layer_sizes": [(8,), (32,), (32, 16)],
                                      "alpha": [1e-3, 1e-1, 1.0]}),
        "Random forest": lambda: gs(raw(RandomForestClassifier(n_estimators=300, random_state=SEED)),
                                    {"max_depth": [3, 6, None], "min_samples_leaf": [1, 5],
                                     "max_features": ["sqrt", 0.5]}),
        "Extra trees": lambda: gs(raw(ExtraTreesClassifier(n_estimators=300, random_state=SEED)),
                                  {"max_depth": [3, 6, None], "min_samples_leaf": [1, 5],
                                   "max_features": ["sqrt", 0.5]}),
        "Gradient boosting (sklearn)": lambda: gs(raw(HistGradientBoostingClassifier(random_state=SEED)),
                                                  {"learning_rate": [0.03, 0.1], "max_depth": [2, 3],
                                                   "max_iter": [100, 300]}),
        "XGBoost": lambda: gs(raw(XGBClassifier(random_state=SEED, n_jobs=1, verbosity=0)),
                              {"learning_rate": [0.03, 0.1], "max_depth": [2, 3],
                               "n_estimators": [100, 300], "subsample": [0.8]}),
        "LightGBM": lambda: gs(raw(LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1)),
                               {"learning_rate": [0.03, 0.1], "num_leaves": [4, 8],
                                "n_estimators": [100, 300], "min_child_samples": [10, 20]}),
        "Stacking of 6 models": lambda: StackingClassifier(
            [("lr", onehot(LogisticRegression(C=0.1, max_iter=2000))),
             ("svm", onehot(SVC(kernel="linear", C=0.1, probability=True, random_state=SEED))),
             ("nb", raw(GaussianNB())),
             ("rf", raw(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED))),
             ("et", raw(ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED))),
             ("knn", onehot(KNeighborsClassifier(n_neighbors=15)))],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=StratifiedKFold(5, shuffle=True, random_state=SEED)),
    }


def part_zoo():
    X, y, X_tr, X_te, y_tr, y_te = load()
    path = OUT / "zoo.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    for name, make in zoo_models().items():
        if len(done) and name in set(done.model):
            continue
        t = time.time()
        cv = cross_validate(make(), X_tr, y_tr, cv=OUTER, n_jobs=-1, scoring=["accuracy", "roc_auc"])
        m = make().fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        row = dict(model=name, cv_accuracy=cv["test_accuracy"].mean(),
                   cv_accuracy_std=cv["test_accuracy"].std(), cv_roc_auc=cv["test_roc_auc"].mean(),
                   test_accuracy=accuracy_score(y_te, p >= 0.5), test_roc_auc=roc_auc_score(y_te, p),
                   group="other")
        print(f"{name:30s} CV {row['cv_accuracy']:.3f} ± {row['cv_accuracy_std']:.3f} "
              f"AUC {row['cv_roc_auc']:.3f} | test {row['test_accuracy']:.3f} ({time.time()-t:.0f}s)",
              flush=True)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(path, index=False)
    # Add the assignment models from the main run (same folds, same protocol).
    main = pd.read_csv(T.OUT / "scores.csv")
    main = main[main.model != "ID3 (from scratch)"]
    main = main[["model", "cv_accuracy", "cv_accuracy_std", "cv_roc_auc", "test_accuracy",
                 "test_roc_auc"]].assign(group="assignment")
    allm = pd.concat([done, main], ignore_index=True).sort_values("cv_accuracy")
    allm.to_csv(OUT / "zoo_all.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = ["#2a6fdb" if g == "assignment" else "#8a8f98" for g in allm.group]
    ax.barh(allm.model, allm.cv_accuracy * 100, xerr=allm.cv_accuracy_std * 100 / np.sqrt(50) * 1.96,  # rough 95% range of the mean
            color=colors, capsize=3)
    ax.axvline(90, color="#d1495b", ls="--", lw=1.5)
    ax.text(90.2, -0.6, "90% goal", color="#d1495b", fontsize=9)
    ax.set_xlim(70, 93)
    ax.set_xlabel("Cross-validated accuracy on real patients (%)  [blue = your assignments]")
    ax.set_title("Every method lands at 76-86%; none reaches 90%")
    fig.tight_layout()
    fig.savefig(OUT / "1_models.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# curve: would more data help?
# ---------------------------------------------------------------------------
def curve_models():
    return {
        "Logistic regression": lambda: onehot(LogisticRegression(C=0.1, max_iter=2000)),
        "SVM (linear)": lambda: onehot(SVC(kernel="linear", C=0.1, probability=True, random_state=SEED)),
        "Voting SVM+NB+ID3": lambda: VotingClassifier(
            [("svm", onehot(SVC(kernel="linear", C=0.1, probability=True, random_state=SEED))),
             ("nb", raw(GaussianNB(var_smoothing=1e-6))),
             ("id3", raw(DecisionTreeClassifier(criterion="entropy", max_depth=5,
                                                min_samples_leaf=10, random_state=SEED)))],
            voting="soft"),
        "Random forest": lambda: raw(RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                            random_state=SEED, n_jobs=1)),
    }


def _curve_one(name, make, X, y, fracs):
    from joblib import Parallel, delayed

    def run(tr, te, f, rep):
        rng = np.random.default_rng(rep)
        Xt, yt = X.iloc[tr], y.iloc[tr]
        if f < 1:
            keep = []
            for c in (0, 1):
                idx = np.where(yt == c)[0]
                keep += list(rng.choice(idx, int(round(len(idx) * f)), replace=False))
            Xt, yt = Xt.iloc[keep], yt.iloc[keep]
        m = make().fit(Xt, yt)
        return f, len(yt), accuracy_score(y.iloc[te], m.predict(X.iloc[te]))

    jobs = [(tr, te, f, i) for i, (tr, te) in enumerate(OUTER.split(X, y)) for f in fracs]
    res = Parallel(n_jobs=-1)(delayed(run)(*j) for j in jobs)
    d = pd.DataFrame(res, columns=["frac", "n_train", "accuracy"]).assign(model=name)
    return d.groupby(["model", "frac"]).agg(n_train=("n_train", "mean"),
                                            accuracy=("accuracy", "mean"),
                                            std=("accuracy", "std")).reset_index()


def part_curve():
    X, y, *_ = load()  # all 302 patients; each point is 10-fold CV x5
    fracs = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows = [_curve_one(n, m, X, y, fracs) for n, m in curve_models().items()]
    lc = pd.concat(rows, ignore_index=True)
    lc.to_csv(OUT / "learning_curve.csv", index=False)

    def law(n, a, b, c):
        return a - b * np.power(n, -c)

    fits, fig = {}, plt.figure(figsize=(9, 5.5))
    ax = fig.gca()
    grid = np.linspace(25, 3000, 400)
    for (name, d), col in zip(lc.groupby("model"), ["#2a6fdb", "#e07a1f", "#3aa655", "#8a5cc2"]):
        ax.plot(d.n_train, d.accuracy * 100, "o", color=col, label=name)
        try:
            p, _ = curve_fit(law, d.n_train, d.accuracy, p0=[0.85, 1, 0.5],
                             bounds=([0.5, 0, 0.01], [1.0, 50, 3]), maxfev=20000)
            ax.plot(grid, law(grid, *p) * 100, "-", color=col, lw=1)
            need = None
            if p[0] > 0.9:
                need = float((p[1] / (p[0] - 0.9)) ** (1 / p[2]))
            fits[name] = {"plateau_accuracy": round(float(p[0]), 4), "b": float(p[1]),
                          "c": float(p[2]), "patients_needed_for_90": need,
                          "accuracy_at_272": round(float(d.accuracy.iloc[-1]), 4),
                          "gain_last_doubling": round(float(
                              d.accuracy.iloc[-1] - d[d.frac == 0.5].accuracy.iloc[0]), 4)}
        except RuntimeError:
            fits[name] = {"fit": "failed"}
    ax.axhline(90, color="#d1495b", ls="--", lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("Training patients (log scale); dots = measured, lines = fitted trend")
    ax.set_ylabel("Accuracy on real patients (%)")
    ax.set_ylim(60, 95)
    ax.set_title("Accuracy rises slowly with more patients and levels off below 90%")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "2_learning_curve.png", dpi=130)
    plt.close(fig)
    (OUT / "learning_curve_fit.json").write_text(json.dumps(fits, indent=2))
    print(json.dumps(fits, indent=2))


# ---------------------------------------------------------------------------
# noise: patients nobody can classify
# ---------------------------------------------------------------------------
def part_noise():
    X, y, *_ = load()
    models = {**{k: v for k, v in curve_models().items()},
              "Naive Bayes": lambda: raw(GaussianNB(var_smoothing=1e-6)),
              "kNN (15)": lambda: onehot(KNeighborsClassifier(n_neighbors=15)),
              "Extra trees": lambda: raw(ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                                              random_state=SEED, n_jobs=1))}
    oof = {}
    for name, make in models.items():
        ps = []
        for r in range(5):
            cv = StratifiedKFold(10, shuffle=True, random_state=SEED + r)
            ps.append(cross_val_predict(make(), X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1])
        oof[name] = np.mean(ps, axis=0)
    P = pd.DataFrame(oof)
    wrong = (P.ge(0.5).astype(int).ne(y.values, axis=0))
    n_wrong = wrong.sum(axis=1)
    acc_each = 1 - wrong.mean()
    always = n_wrong == len(models)
    most = n_wrong >= len(models) - 1
    never = n_wrong == 0
    # Best possible if a model were right whenever ANY model is right (oracle).
    oracle = 1 - always.mean()

    # Neighbours in the same scaled one-hot space the SVM uses.
    prep = Pipeline([("clean", T.cleaner()), ("prep", T.scaled_onehot())]).fit(X)
    Z = prep.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=11).fit(Z)
    dist, ind = nn.kneighbors(Z)
    other = (y.values[ind[:, 1:]] != y.values[:, None]).mean(axis=1)
    e1 = (y.values[ind[:, 1]] != y.values).mean()  # leave-one-out 1-NN error
    bayes_low = (1 - np.sqrt(1 - 2 * e1)) / 2      # Cover & Hart lower bound
    # Pairs of patients that are near-identical but have opposite diagnoses.
    close = dist[:, 1] <= np.quantile(dist[:, 1], 0.10)
    opp_close = int((close & (y.values[ind[:, 1]] != y.values)).sum())

    hard = df_hard = pd.concat([X, y.rename("target"), n_wrong.rename("models_wrong"),
                                P.mean(axis=1).rename("avg_p_label1"),
                                pd.Series(other, name="share_of_10_neighbours_other_class")], axis=1)
    df_hard[most].sort_values("models_wrong", ascending=False).to_csv(OUT / "hard_patients.csv",
                                                                     index=False)
    profile = []
    for lab, name in [(0, "label 0 = heart disease"), (1, "label 1 = no heart disease")]:
        g = df_hard[df_hard.target == lab]
        for grp, mask in [("easy (all models right)", g.models_wrong == 0),
                          ("hard (all models wrong)", g.models_wrong == len(models))]:
            s = g[mask]
            profile.append({"true class": name, "group": grp, "patients": len(s),
                            **{c: round(s[c].mean(), 2) for c in
                               ["age", "sex", "cp", "thalach", "exang", "oldpeak", "ca", "thal"]},
                            "avg model P(label 1 = no disease)": round(s.avg_p_label1.mean(), 2),
                            "neighbours of other class": round(s.share_of_10_neighbours_other_class.mean(), 2)})
    pd.DataFrame(profile).to_csv(OUT / "hard_vs_easy_profile.csv", index=False)

    res = {
        "patients": len(y),
        "models": list(models),
        "oof_accuracy_each_model": {k: round(float(v), 4) for k, v in acc_each.items()},
        "wrong_by_all_models": int(always.sum()),
        "wrong_by_all_or_all_but_one": int(most.sum()),
        "right_by_all_models": int(never.sum()),
        "oracle_accuracy_if_any_model_right_counts": round(float(oracle), 4),
        "share_wrong_by_all": round(float(always.mean()), 4),
        "loo_1nn_error": round(float(e1), 4),
        "bayes_error_lower_bound_cover_hart": round(float(bayes_low), 4),
        "max_accuracy_implied_by_that_bound": round(float(1 - bayes_low), 4),
        "closest_10pct_pairs_with_opposite_label": opp_close,
        "closest_10pct_pairs": int(close.sum()),
        "hard_patients_avg_share_neighbours_other_class": round(float(other[always].mean()), 3),
        "easy_patients_avg_share_neighbours_other_class": round(float(other[never].mean()), 3),
    }
    (OUT / "noise.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # Picture: 2-D map of all patients, hard ones circled.
    xy = PCA(2, random_state=SEED).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for lab, col, name in [(0, "#d1495b", "heart disease (label 0)"), (1, "#3aa655", "no heart disease (label 1)")]:
        m = y.values == lab
        ax.scatter(xy[m, 0], xy[m, 1], s=18, c=col, alpha=0.55, label=name)
    ax.scatter(xy[always.values, 0], xy[always.values, 1], s=110, facecolors="none",
               edgecolors="black", lw=1.3, label=f"wrong by all {len(models)} models ({int(always.sum())})")
    ax.set_xlabel("Map of all 13 features, direction 1")
    ax.set_ylabel("direction 2")
    ax.set_title("The two groups overlap; the circled patients sit inside the other group")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "3_overlap_map.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# stats: can 85% and 90% even be told apart?
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def part_stats():
    main = pd.read_csv(T.OUT / "scores.csv")
    best = main[main.model == "Soft voting (SVM+NB+bagged ID3)"].iloc[0]
    k = int(round(best.test_accuracy * 61))
    lo, hi = wilson(k, 61)
    res = {
        "test_correct": f"{k} of 61",
        "test_accuracy": round(k / 61, 4),
        "test_95ci_wilson": [round(lo, 3), round(hi, 3)],
        "one_patient_is": round(1 / 61, 4),
        "cv_fold_std": round(float(best.cv_accuracy_std), 4),
        "p_test_at_least_90_if_true_85": round(float(1 - binom.cdf(54, 61, 0.85)), 3),
        "p_test_at_most_82_if_true_90": round(float(binom.cdf(50, 61, 0.90)), 3),
        "patients_needed_to_tell_85_from_90": int(np.ceil(
            ((1.96 * np.sqrt(0.875 * 0.125 * 2) + 0.84 * np.sqrt(0.85 * 0.15 + 0.9 * 0.1)) / 0.05) ** 2)),
    }
    (OUT / "stats.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    # Picture: range of test scores you would see with 61 patients.
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ks = np.arange(40, 62)
    for p, col in [(0.85, "#2a6fdb"), (0.90, "#d1495b")]:
        ax.bar(ks / 61 * 100 + (0.35 if p == 0.9 else -0.35), binom.pmf(ks, 61, p), width=0.7,
               color=col, alpha=0.75, label=f"model truly {p:.0%} accurate")
    ax.axvline(k / 61 * 100, color="black", lw=1.2)
    ax.text(k / 61 * 100 + 0.3, ax.get_ylim()[1] * 0.9, f"our test: {k}/61", fontsize=9)
    ax.set_xlabel("Accuracy you would measure on a 61-patient test set (%)")
    ax.set_ylabel("Chance")
    ax.set_title("With 61 test patients, an 85% and a 90% model give overlapping scores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "4_test_set_size.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def part_features():
    X, y, *_ = load()
    make = lambda: onehot(LogisticRegression(C=0.1, max_iter=2000))
    imps = []
    for i, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)):
        m = make().fit(X.iloc[tr], y.iloc[tr])
        r = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="accuracy", n_repeats=20,
                                   random_state=i)
        imps.append(r.importances_mean)
    imp = pd.Series(np.mean(imps, axis=0), index=T.FEATURES).sort_values(ascending=False)

    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)
    acc = lambda cols, XX=X, yy=y: cross_validate(
        Pipeline([("prep", __import__("sklearn.compose", fromlist=["ColumnTransformer"]).ColumnTransformer(
            [("num", __import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler(),
              [c for c in cols if c in T.CONTINUOUS]),
             ("cat", __import__("sklearn.preprocessing", fromlist=["OneHotEncoder"]).OneHotEncoder(
                 handle_unknown="ignore"), [c for c in cols if c in T.CATEGORICAL])])),
                  ("m", LogisticRegression(C=0.1, max_iter=2000))]),
        XX[cols], yy, cv=cv, scoring="accuracy", n_jobs=-1)["test_score"].mean()
    order = list(imp.index)
    topk = [{"features": k, "used": ", ".join(order[:k]), "cv_accuracy": round(acc(order[:k]), 4)}
            for k in range(1, 14)]
    valid = ~((X.thal == 0) | (X.ca == 4))
    res = {
        "permutation_importance_accuracy_drop": imp.round(4).to_dict(),
        "top_k_features_cv_accuracy": topk,
        "rows_with_invalid_ca_or_thal": int((~valid).sum()),
        "cv_accuracy_all_rows": round(acc(T.FEATURES), 4),
        "cv_accuracy_without_invalid_rows": round(acc(T.FEATURES, X[valid], y[valid]), 4),
    }
    (OUT / "features.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    imp[::-1].mul(100).plot.barh(ax=ax[0], color="#2a6fdb")
    ax[0].set_xlabel("Accuracy lost when this feature is scrambled (points)")
    ax[0].set_title("Which features carry the signal")
    t = pd.DataFrame(topk)
    ax[1].plot(t.features, t.cv_accuracy * 100, "o-", color="#2a6fdb")
    ax[1].axhline(90, color="#d1495b", ls="--")
    ax[1].set_xlabel("Number of strongest features used")
    ax[1].set_ylabel("CV accuracy (%)")
    ax[1].set_ylim(65, 92)
    ax[1].set_title("A handful of features give almost all the accuracy")
    fig.tight_layout()
    fig.savefig(OUT / "5_features.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# leak: how 90-100% claims arise
# ---------------------------------------------------------------------------
def part_leak():
    X, y, X_tr, X_te, y_tr, y_te = load()
    rng = np.random.default_rng(SEED)
    # 1) Duplicated data like the 1,025-row Kaggle file: 302 patients repeated
    #    to 1,025 rows, then a plain random 80/20 split.
    idx = np.concatenate([np.arange(len(X)), rng.choice(len(X), 1025 - len(X), replace=True)])
    Xd, yd = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    a, b, c, d = train_test_split(Xd, yd, test_size=0.2, random_state=SEED, stratify=yd)
    seen = pd.merge(b.reset_index(), a.drop_duplicates(), how="inner").shape[0]
    rows = []
    for name, est in [("Random forest", RandomForestClassifier(n_estimators=300, random_state=SEED)),
                      ("Decision tree (ID3 entropy)", DecisionTreeClassifier(criterion="entropy",
                                                                            random_state=SEED)),
                      ("kNN (1)", onehot(KNeighborsClassifier(1)))]:
        leak = accuracy_score(d, raw(est).fit(a, c).predict(b)) if name != "kNN (1)" else \
            accuracy_score(d, est.fit(a, c).predict(b))
        honest = accuracy_score(y_te, (raw(est) if name != "kNN (1)" else est).fit(X_tr, y_tr).predict(X_te))
        rows.append({"model": name, "duplicated 1,025-row data, random split": leak,
                     "real 302 patients, clean split": honest})
    # 2) Seed picking: try 200 random seeds, keep the one that scores best on the test set.
    seeds = [accuracy_score(y_te, raw(RandomForestClassifier(n_estimators=100, random_state=s))
                            .fit(X_tr, y_tr).predict(X_te)) for s in range(200)]
    # 3) Test-set tuning: try many settings, report the best test score.
    tuned = [accuracy_score(y_te, onehot(SVC(kernel=k, C=C, gamma=g)).fit(X_tr, y_tr).predict(X_te))
             for k in ["linear", "rbf", "poly"] for C in [0.01, 0.1, 1, 10, 100]
             for g in ["scale", 0.01, 0.1, 1]]
    # 4) Same random split but many different splits: how high can one lucky split go?
    split_scores = []
    for s in range(200):
        a2, b2, c2, d2 = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
        split_scores.append(accuracy_score(d2, onehot(LogisticRegression(C=0.1, max_iter=2000))
                                           .fit(a2, c2).predict(b2)))
    split_scores = np.array(split_scores)
    res = {
        "duplicated_set_test_rows": len(b),
        "duplicated_set_test_rows_also_in_train": int(seen),
        "duplicate_leak": rows,
        "rf_seed_picking": {"average_test": round(float(np.mean(seeds)), 4),
                            "best_of_200_seeds": round(float(np.max(seeds)), 4)},
        "svm_test_set_tuning": {"settings_tried": len(tuned), "median": round(float(np.median(tuned)), 4),
                                "best_reported": round(float(np.max(tuned)), 4)},
        "logistic_regression_200_random_splits": {
            "mean": round(float(split_scores.mean()), 4), "min": round(float(split_scores.min()), 4),
            "max": round(float(split_scores.max()), 4),
            "share_of_splits_at_or_above_90": round(float((split_scores >= 0.9).mean()), 3)},
    }
    (OUT / "leakage.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["Honest\n(our protocol)", "Lucky split\n(best of 200)", "Seed picking\n(best of 200)",
              "Tuning on test\n(best of 60)", "Duplicated rows\n(1,025-row file)"]
    vals = [0.852, split_scores.max(), np.max(seeds), np.max(tuned),
            max(r["duplicated 1,025-row data, random split"] for r in rows)]
    cols = ["#2a6fdb"] + ["#d1495b"] * 4
    ax.bar(labels, np.array(vals) * 100, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v * 100 + 0.6, f"{v:.0%}", ha="center", fontsize=10)
    ax.axhline(90, color="black", ls="--", lw=1)
    ax.set_ylim(70, 104)
    ax.set_ylabel("Reported accuracy (%)")
    ax.set_title("Same data, same kind of model: how 90-100% numbers get reported")
    fig.tight_layout()
    fig.savefig(OUT / "6_how_90_claims_happen.png", dpi=130)
    plt.close(fig)


PARTS = {"zoo": part_zoo, "curve": part_curve, "noise": part_noise, "stats": part_stats,
         "features": part_features, "leak": part_leak}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[1:] or list(PARTS):
        print(f"\n=== {p} ===", flush=True)
        t = time.time()
        PARTS[p]()
        print(f"({time.time() - t:.0f}s)", flush=True)
