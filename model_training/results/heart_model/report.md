# Heart disease model for the prediction agent (Dec 14, 2026)

Built from three assignments: **SVM**, **Naive Bayes** and **ID3**. Script: `train_heart_model.py` (ID3 from scratch in `id3.py`; 90% experiments in `experiments_90.py` and `augment.py`).

## Data
- `heart.csv`: UCI Cleveland heart disease data, 303 rows, 13 features, 1 duplicate row dropped, so 302 rows (164 with label 1, 138 with label 0; label 1 means no disease, see below).
- 2 rows have thal = 0 and 4 have ca = 4 (invalid codes). They are treated as missing and replaced by the most common value inside the saved model.
- The two Kaggle datasets that were suggested could not be downloaded here (this cloud's network blocks api.kaggle.com).
  - johnsmith88/heart-disease-dataset has the same 13 features. Its 1,025 rows are mostly repeats of the same patients as heart.csv, so it adds no new patients, and its repeats would leak copies of test rows into training.
  - sulianova/cardiovascular-disease-dataset (70,000 rows) has different features (height, weight, cholesterol level 1-3, glucose, smoking, alcohol, activity). The agent's 13-feature input can't be filled from it, so it can only train a separate model with a different input form.

## Method (fair, no test-set tuning)
1. Held-out test set: 20% (61 rows), stratified, seed 42, scored once at the end.
2. On the 241 training rows: repeated stratified 10-fold CV, 5 repeats, seed 42. Every model's settings are tuned by a 5-fold grid search inside each outer fold (nested CV).
3. The best model is picked by CV accuracy, then retrained on all 302 rows and saved.

## Results

| Model | CV accuracy | CV ROC-AUC | Train accuracy | Test accuracy | Test ROC-AUC |
|---|---|---|---|---|---|
| SVM (linear, C=1) | 84.7% ± 6.8 | 0.913 | 87.3% | 78.7% | 0.894 |
| Naive Bayes (Gaussian) | 84.1% ± 6.5 | 0.897 | 85.7% | 83.6% | 0.891 |
| ID3 (entropy tree, depth 5, leaf 10) | 76.0% ± 7.3 | 0.815 | 85.1% | 78.7% | 0.865 |
| ID3 (from scratch, multi-way) | 75.9% ± 8.2 | 0.842 | 84.9% | 78.7% | 0.852 |
| ID3 bagged (200 entropy trees) | 84.1% ± 7.3 | 0.910 | 91.5% | 80.3% | 0.903 |
| Soft voting (SVM + NB + ID3) | 85.1% ± 6.7 | 0.906 | 88.2% | 80.3% | 0.912 |
| **Soft voting (SVM + NB + bagged ID3)** | **85.2% ± 6.0** | **0.915** | 88.6% | 82.0% | 0.923 |
| Stacking (SVM + NB + ID3) | 85.1% ± 6.4 | 0.911 | 88.0% | 82.0% | 0.916 |

- **Picked (Dec 14, second run): soft voting of SVM, Naive Bayes and bagged ID3.** It averages the three models' probabilities. The ID3 part is 200 entropy trees (depth 5, leaf 5, half the features each) on bootstrap samples, averaged, which makes ID3 much steadier (76% alone -> 84%). It has the best CV accuracy and ROC-AUC, the smallest spread across folds, and the best held-out test scores, though all of these gains are small (within noise).
- The first saved model (plain voting, 85.1%) is kept as `ml_models/backup/heart_model_v1_voting.joblib`.
- One fold is about 24 rows, so differences under about 3 points are noise. SVM, Naive Bayes, voting and stacking are all about equal. Both ID3 trees are clearly weaker alone (76%), which is normal for a single tree on 300 rows. In the vote, the two stronger models carry most of the weight.
- Test confusion matrix of the picked model (61 rows), by heart.csv's labels: 30 of 33 label-1 rows right, 20 of 28 label-0 rows right. **The labels in this Kaggle file are reversed** (1 = no disease, 0 = disease; see `results/why_not_90/report.md`), so in real terms the model found 20 of 28 sick patients and cleared 30 of 33 healthy ones.
- The 61-row test set moves about 1.6 points per row, so CV is the steadier number to quote.

## ID3: two versions
- `id3.py` is classic ID3: information gain, one branch per value, continuous columns cut into quantile bins. It scores like scikit-learn's version (75.9% vs 76.0%).
- The saved model uses scikit-learn's `DecisionTreeClassifier(criterion="entropy")`. It picks splits by the same information gain, but makes yes/no splits on thresholds (CART style). It is used because the saved file then needs nothing but scikit-learn to load in the web app.
- Both trees are written out in `id3_trees.txt`.

## Saved model
- `ml_models/heart_model.joblib`: a scikit-learn Pipeline with `predict()` and `predict_proba()`.
- Input: the 13 features in this order, as a DataFrame with these column names or a 2-D array in the same order: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal (same coding as heart.csv).
- Output: the label as coded in heart.csv. In this Kaggle file 1 means NO heart disease and 0 means heart disease (reversed against its description; checked against the original UCI rows). `predict_proba(x)[:, 0]` is the probability of heart disease. How the web app reads the output has to be checked once its code is here.
- `ml_models/metrics.json`: the scores above, for the app to show.
- Saved with scikit-learn 1.10.0. A joblib file generally loads only in the same scikit-learn version, so if the web app uses another version, run `python train_heart_model.py` in the app's environment to rebuild the file (about 20 minutes).

## Trying for 90% (Dec 14)
Script: `experiments_90.py`, results in `experiments_90.csv`. Same CV and test rows as above; synthetic rows were added only to the training part of each fold, and every score is on real patients.

| What was tried | CV accuracy | Test accuracy |
|---|---|---|
| Voting (first model) | 85.1% | 80.3% |
| Voting, weights SVM 2 : NB 2 : ID3 1 | 85.2% | 82.0% |
| Voting with bagged ID3 (saved) | 85.2% | 82.0% |
| Voting with bagged ID3, weights 2:2:1 | 84.9% | 82.0% |
| + SMOTENC synthetic rows, 1x / 3x / 5x the real data | 84.6% / 83.2% / 82.7% | 78.7% each |
| + Gaussian copula synthetic rows, 1x / 3x / 5x | 84.6% / 85.1% / 84.7% | 83.6% / 78.7% / 82.0% |
| + Jittered copies (noise), 1x / 3x / 5x | 81.4% / 81.4% / 82.3% | 77.0% / 78.7% / 82.0% |

- **90% was not reached on real patients.** The best honest score is 85.2% (CV) and 82.0% (held-out test).
- Synthetic data did not help. Synthetic rows are made from the same 241 patients, so they hold no new information, only more copies of the same patterns (and some noise). The models were not short of rows; they are limited by how much the 13 measurements can tell apart.
- More real data was not available here: Kaggle and the UCI repository (the full 920-row, 4-hospital heart data) are both blocked by this cloud's network.
- Published honest results on this dataset are mostly 83-88%. Reports of 90-100% usually come from test rows that also appear in training: the 1,025-row Kaggle version repeats the same patients 3-4 times, so a random split puts copies of test patients in training, or synthetic rows are scored as if they were patients. Neither measures how the model does on a new patient.
- The synthetic-data code is in `augment.py` (SMOTENC, Gaussian copula, jitter), for the report or for a future, larger dataset.

## Files
- `scores.csv`: all metrics, CV and test
- `chosen_settings.json`: settings each tuned model chose
- `cv_accuracy.png`: accuracy per CV fold for each model
- `id3_trees.txt`: both ID3 trees
- `experiments_90.csv`: the 90% experiments above
