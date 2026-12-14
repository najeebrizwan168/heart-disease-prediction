# Model training (SVM + Naive Bayes + ID3)

This folder holds the work behind the web app's prediction model. It is built from the three course assignments: SVM, Naive Bayes and ID3.

| File | What it does |
|---|---|
| `svm_heart.py` | SVM assignment on the heart data (kernels, decision values, linear weights) |
| `id3.py` | ID3 written from scratch (multi-way splits by information gain) |
| `train_heart_model.py` | Trains and compares SVM, Naive Bayes, ID3 and their combinations with nested cross-validation; picks the deployed model |
| `augment.py`, `experiments_90.py` | Tries synthetic training data, weighting and bagging to reach 90% |
| `why_not_90.py` | Finds out why accuracy stops near 85% (16 models, learning curves, overlapping patients, test-set size, leakage) |
| `train_uci920.py` | Tests the full 920-patient UCI data from 4 hospitals (`data/heart_disease_uci.csv`) |

The results and charts are in `results/`, each with a `report.md`:

- `results/heart_model/report.md`
- `results/svm_heart/report.md`
- `results/why_not_90/report.md`
- `results/uci920/report.md`

## Main results (real patients only)
- **Deployed model:** soft voting of a linear SVM, Naive Bayes and 200 bagged ID3 (entropy) trees.
  - 85.2% ± 6.0 cross-validated accuracy, ROC-AUC 0.915.
  - In the app's own evaluation: 85.9% cross-validated, and 86.9% on 61 hold-out patients.
- **Why not 90%:** about 9% of patients have measurements that look like the other group, and every method tried lands at 76-86%. Neither synthetic data nor the 920-patient data raised accuracy.
- **Labels:** in `heart.csv`, `target = 1` means no heart disease and `target = 0` means heart disease. The app handles this (`TARGET_ONE_MEANS_HEALTHY` in `health/ml.py`).

## Run
```bash
pip install scikit-learn pandas numpy joblib matplotlib
python train_heart_model.py
python why_not_90.py zoo curve noise stats features leak
python train_uci920.py data/heart_disease_uci.csv results/uci920
```
`experiments_90.py` also needs `imbalanced-learn`, and `why_not_90.py` uses `xgboost` and `lightgbm` if they are installed.
