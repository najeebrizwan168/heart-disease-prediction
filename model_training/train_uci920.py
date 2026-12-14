"""Check whether the full UCI heart data (920 patients, 4 hospitals) beats the Cleveland-only model.

Target: disease = num > 0 (1 = heart disease, 0 = no heart disease).
Honest protocol: every score is on patients the model never saw.
"""
import json, sys, warnings
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, VotingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
warnings.filterwarnings("ignore")

NUM = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

def load(path):
    d = pd.read_csv(path)
    d = d.drop_duplicates(subset=[c for c in d.columns if c != "id"])
    for c in ["trestbps", "chol"]:          # 0 means "not measured" in this file
        d.loc[d[c] == 0, c] = np.nan
    for c in CAT:
        d[c] = d[c].astype(object).where(d[c].notna(), "missing").astype(str)
    d["y"] = (d["num"] > 0).astype(int)
    return d

def prep():
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])

def models():
    svm = SVC(kernel="linear", C=1, probability=True, random_state=0)
    nb = GaussianNB(var_smoothing=1e-6)
    bag = BaggingClassifier(DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=5),
                            n_estimators=100, max_features=0.5, random_state=0, n_jobs=-1)
    return {
        "Voting SVM+NB+bagged ID3 (your assignments)": Pipeline([("p", prep()), ("m", VotingClassifier(
            [("svm", svm), ("nb", nb), ("id3", bag)], voting="soft"))]),
        "SVM": Pipeline([("p", prep()), ("m", svm)]),
        "Naive Bayes": Pipeline([("p", prep()), ("m", nb)]),
        "Bagged ID3": Pipeline([("p", prep()), ("m", bag)]),
        "Logistic regression": Pipeline([("p", prep()), ("m", LogisticRegression(max_iter=3000))]),
        "Random forest": Pipeline([("p", prep()), ("m", RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=-1))]),
        "Gradient boosting": Pipeline([("p", prep()), ("m", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0))]),
    }

def run(path, out):
    d = load(path)
    X, y = d[NUM + CAT], d["y"].values
    cle = (d["dataset"] == "Cleveland").values
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=42)
    rows = []
    # A) Test on Cleveland patients; train on Cleveland only vs Cleveland + the other 3 hospitals
    ci = np.where(cle)[0]; oi = np.where(~cle)[0]
    for name, m in models().items():
        accA, accB, aucA, aucB = [], [], [], []
        for tr, te in cv.split(ci, y[ci]):
            tr_c, te_c = ci[tr], ci[te]
            for idx, acc, auc in [(tr_c, accA, aucA), (np.r_[tr_c, oi], accB, aucB)]:
                m.fit(X.iloc[idx], y[idx]); p = m.predict_proba(X.iloc[te_c])[:, 1]
                acc.append(accuracy_score(y[te_c], p >= 0.5)); auc.append(roc_auc_score(y[te_c], p))
        diff = np.array(accB) - np.array(accA)
        rows.append({"model": name, "cleveland_only_acc": np.mean(accA), "cleveland_only_std": np.std(accA),
                     "plus_other_hospitals_acc": np.mean(accB), "plus_other_hospitals_std": np.std(accB),
                     "gain_points": diff.mean() * 100, "folds_better": int((diff > 0).sum()),
                     "folds_worse": int((diff < 0).sum()), "cleveland_only_auc": np.mean(aucA),
                     "plus_other_hospitals_auc": np.mean(aucB)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/cleveland_test.csv", index=False)
    # B) All 920 patients, pooled CV, accuracy per hospital
    rows2 = []
    for name, m in models().items():
        accs, per = [], {h: [] for h in d["dataset"].unique()}
        for tr, te in cv.split(X, y):
            m.fit(X.iloc[tr], y[tr]); pr = m.predict(X.iloc[te]); accs.append(accuracy_score(y[te], pr))
            for h in per:
                k = (d["dataset"].values[te] == h)
                if k.any(): per[h].append(accuracy_score(y[te][k], pr[k]))
        r = {"model": name, "all_920_acc": np.mean(accs), "std": np.std(accs)}
        r.update({f"acc_{h}": np.mean(v) for h, v in per.items()}); rows2.append(r); print(r, flush=True)
    pd.DataFrame(rows2).to_csv(f"{out}/all_920.csv", index=False)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
