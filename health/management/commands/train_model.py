from django.core.management.base import BaseCommand

from health import ml


class Command(BaseCommand):
    help = "Train / re-train the heart disease prediction model and print its evaluation metrics."

    def add_arguments(self, parser):
        parser.add_argument("--dataset", help="Path to a CSV dataset (defaults to the active dataset).")

    def handle(self, *args, **opts):
        path = opts.get("dataset") or ml.active_dataset_path()
        self.stdout.write(f"Training on {path}\nCandidate models (5-fold x2 cross-validation on the training split):")
        m = ml.train(dataset_path=path, verbose=True)
        cm = m["confusion_matrix"]
        self.stdout.write(self.style.SUCCESS(f"\nSelected model : {m['model_name']}"))
        self.stdout.write(f"CV accuracy    : {m['cv_mean'] * 100:.2f}% +/- {m['cv_std'] * 100:.2f}%")
        self.stdout.write(f"Hold-out test  : accuracy {m['accuracy'] * 100:.2f}%  precision {m['precision'] * 100:.2f}%  "
                          f"recall {m['recall'] * 100:.2f}%  F1 {m['f1'] * 100:.2f}%  ROC-AUC {m['roc_auc']:.3f}")
        self.stdout.write(f"Confusion matrix (rows = actual healthy/disease, cols = predicted): {cm}")
