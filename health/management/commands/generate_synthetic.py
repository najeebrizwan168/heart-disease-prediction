import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from health import ml, synthetic


class Command(BaseCommand):
    help = (
        "Generate a synthetic heart-disease dataset (default 500 patients) from the real UCI data, "
        "check its quality, and measure how a model trained on it performs on REAL held-out patients."
    )

    def add_arguments(self, parser):
        parser.add_argument("-n", "--rows", type=int, default=500)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--out", default=str(settings.SYNTHETIC_DATASET))

    def handle(self, *args, **o):
        n, seed, out = o["rows"], o["seed"], Path(o["out"])
        real = ml.load_dataset(settings.REAL_DATASET)
        real_clean = synthetic.clean_source(real)
        X_real, y_real = ml.split_xy(real_clean)

        # ---- 1. Honest check: Train on Synthetic, Test on Real (TSTR) -------------------------
        # The generator only sees 80% of the real patients; the other 20% are never used for
        # generation and serve as an unbiased real-world test set.
        src_idx, test_idx = train_test_split(
            real_clean.index, test_size=0.2, stratify=y_real, random_state=seed
        )
        gen_src, real_test = real_clean.loc[src_idx], real_clean.loc[test_idx]
        syn_eval = synthetic.generate(gen_src, n=n, seed=seed)
        Xs, ys = ml.split_xy(syn_eval)
        Xt, yt = ml.split_xy(real_test)
        Xr, yr = ml.split_xy(gen_src)

        def score(est, train_X, train_y):
            pipe = ml.build_pipeline(est).fit(train_X, train_y)
            return accuracy_score(yt, pipe.predict(Xt)), roc_auc_score(yt, pipe.predict_proba(Xt)[:, 1])

        per_model = {}
        for name in ml.candidate_models():
            a_s, u_s = score(ml.candidate_models()[name], Xs, ys)
            a_r, u_r = score(ml.candidate_models()[name], Xr, yr)
            per_model[name] = {"synthetic_trained_accuracy": round(a_s, 4), "synthetic_trained_roc_auc": round(u_s, 4),
                               "real_trained_accuracy": round(a_r, 4), "real_trained_roc_auc": round(u_r, 4)}
        lr = per_model["Logistic Regression"]
        tstr_acc, tstr_auc = lr["synthetic_trained_accuracy"], lr["synthetic_trained_roc_auc"]
        trtr_acc, trtr_auc = lr["real_trained_accuracy"], lr["real_trained_roc_auc"]

        # ---- 2. Final dataset: generated from all real patients -------------------------------
        syn = synthetic.generate(real_clean, n=n, seed=seed)
        out.parent.mkdir(parents=True, exist_ok=True)
        syn.to_csv(out, index=False)

        report = synthetic.quality_report(real, syn)
        report.update({
            "method": "class-conditional Gaussian copula with empirical marginals",
            "seed": seed,
            "source_rows_used": int(len(real_clean)),
            "real_test_rows": int(len(real_test)),
            "tstr_accuracy_on_real": round(tstr_acc, 4),
            "tstr_roc_auc_on_real": round(tstr_auc, 4),
            "baseline_real_trained_accuracy": round(trtr_acc, 4),
            "baseline_real_trained_roc_auc": round(trtr_auc, 4),
            "real_check_per_model": per_model,
        })
        out.with_name(out.stem + "_report.json").write_text(json.dumps(report, indent=2))

        self.stdout.write(self.style.SUCCESS(f"Synthetic dataset written: {out}  ({len(syn)} patients)"))
        self.stdout.write(f"  healthy (target=1): {report['synthetic_healthy']}   disease (target=0): {report['synthetic_disease']}")
        self.stdout.write(f"  exact copies of real patients: {report['exact_copies_of_real_patients']}")
        self.stdout.write("  Class means  real -> synthetic:")
        for r in report["means"]:
            self.stdout.write(f"    {r['feature']:<9} {r['group']:<8} {r['real_mean']:>7} -> {r['synthetic_mean']}")
        self.stdout.write("  Real-world check on held-out REAL patients the generator never saw:")
        self.stdout.write(f"    {'algorithm':<24} {'trained on ' + str(n) + ' synthetic':<28} trained on {len(gen_src)} real")
        for name, r in per_model.items():
            self.stdout.write(
                f"    {name:<24} acc {r['synthetic_trained_accuracy'] * 100:5.1f}%  AUC {r['synthetic_trained_roc_auc']:.3f}     "
                f"acc {r['real_trained_accuracy'] * 100:5.1f}%  AUC {r['real_trained_roc_auc']:.3f}")
