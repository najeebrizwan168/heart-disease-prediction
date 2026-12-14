# Why the heart disease model stops near 85% and not 90%

Dec 14, 2026. Script: `why_not_90.py` (all numbers below come from its output files in this folder).

**Short answer: the limit is the data, not the training method.** In this dataset, about 1 in 10 patients has measurements that look like the other group. Every model tried, 16 in all, misclassifies the same patients. More training tricks, other algorithms and synthetic rows can't fix that. Only more real patients or more informative measurements can.

Every score here is on real patients only, with the honest protocol used for the saved model: 302 unique patients, 61 held out as a test set, and repeated 10-fold cross-validation (5 repeats, seed 42) on the other 241, with all tuning inside each fold.

## Main reasons, ranked

### 1. The two groups overlap: about 9% of patients look like the other group (main reason)
- Seven different models were each scored out-of-fold on all 302 patients. **27 patients (8.9%) are misclassified by all seven.** Another 7 are misclassified by six of the seven.
- Those 27 sit inside the other group. On average, 78% of their 10 closest patients (by the 13 features) have the opposite diagnosis. For patients every model gets right, it is 13%. See `3_overlap_map.png`.
- What they look like (`hard_vs_easy_profile.csv`):
  - **19 sick patients who look healthy:** high maximum heart rate (159), almost no chest pain on exercise (5%), little ST depression (0.3), few blocked vessels on fluoroscopy (0.5). These are nearly the same values as the clearly healthy patients (161, 8%, 0.45, 0.3).
  - **8 healthy patients who look sick:** low maximum heart rate (131), exercise angina in half, ST depression 1.6, 1.1 blocked vessels. These are close to the clearly sick patients.
- Even a perfect "pick the right model for each patient" oracle would reach only 91.1%, because no model gets those 27 right.
- A nearest-neighbour test gives a rough estimate of the best accuracy any method can reach on this data: about **85%**. This is the Cover-Hart bound from the leave-one-out 1-NN error of 25%. It is only approximate on 302 rows, but it matches what every model reaches.
- Why this happens medically: the label is the angiography result (more than 50% narrowing in any major artery). The 13 features are indirect signs: symptoms, a resting ECG, an exercise test and blood values. Some people with a narrowed artery pass the exercise test, and some without one fail it.

### 2. The 13 features carry limited information
- Three features give almost all the accuracy (`5_features.png`, `features.json`): **ca** (vessels seen on fluoroscopy), **thal** (thallium stress test) and **cp** (chest pain type). With only these three, logistic regression gets 84.7%. With all 13 it gets 85.4%. The other ten features add less than one point together.
- Age and fasting blood sugar add nothing once the others are known. Cholesterol and resting blood pressure add very little.
- The original UCI database recorded 76 attributes per patient; this file keeps the commonly used 14 (13 + label).
- The 6 rows with invalid codes (thal = 0, ca = 4) are not the problem. Leaving them out changes accuracy from 85.4% to 85.3%.

### 3. Few patients, and more of them helps only slowly
- Learning curves on all 302 patients (`2_learning_curve.png`, `learning_curve.csv`):
  - 27 training patients: about 80%
  - 136 training patients: 83-84%
  - 272 training patients: 84-85%
- Doubling from 136 to 272 patients added only 0.7 to 1.5 points, and from about 160 patients the curves are nearly flat.
- Fitted trends put 90% at about 3,500 patients (logistic regression) to 34,000 (random forest). For the voting model the trend levels off at 89%, so it would never reach 90%. These long-range estimates are very rough, but every one says thousands of real patients, not hundreds.
- Synthetic rows (SMOTENC, Gaussian copula, jitter; see `../heart_model/experiments_90.csv`) did not help. They are made from the same 241 patients, so they add no new information, and they can't separate patients who overlap.

### 4. It is not the training method
`1_models.png`, `zoo_all.csv`. Sixteen models, all with the same folds and tuning inside each fold:

| Model | CV accuracy | Test (61) |
|---|---|---|
| Stacking of 6 models (LR, SVM, NB, RF, extra trees, kNN) | 86.1% | 82.0% |
| **Saved: voting SVM + NB + bagged ID3** | **85.2%** | 82.0% |
| Logistic regression | 85.1% | 85.2% |
| MLP neural net | 84.8% | 83.6% |
| SVM | 84.7% | 78.7% |
| Extra trees | 84.3% | 82.0% |
| Naive Bayes | 84.1% | 83.6% |
| Random forest | 84.0% | 82.0% |
| kNN | 84.0% | 77.0% |
| XGBoost | 82.5% | 80.3% |
| Gradient boosting | 81.6% | 77.0% |
| LightGBM | 79.7% | 78.7% |
| ID3 single tree | 76.0% | 78.7% |

- Very different methods (linear, kernel, probabilistic, tree ensembles, boosting, a neural net) all stop at 84-86%. If the method were the problem, at least one would break out.
- The biggest boosting models (XGBoost, LightGBM) do worse. They overfit 241 rows.
- The best, the 6-model stacking, is 0.9 points above the saved model. That is inside the noise (fold-to-fold spread ±6 points), and it scores the same on the test set, so the saved model was not changed.
- Your three assignments combined (85.2%) are at the top of the range. The approach is right.

### 5. With 61 test patients, 85% and 90% can't even be told apart reliably
`4_test_set_size.png`, `stats.json`.
- One test patient is 1.6 points. The saved model's 50 of 61 (82.0%) has a 95% range of **70.5% to 89.6%**.
- A model that is truly 85% accurate would score 90% or more on a 61-patient test 17% of the time, by luck alone.
- Telling 85% from 90% reliably would need about 700 test patients.

## Why some reports show 90-100% on this data
`6_how_90_claims_happen.png`, `leakage.json`. These are the same models and data, scored in the ways that produce those claims:

| How it was scored | Reported accuracy |
|---|---|
| Honest (our protocol) | 85.2% |
| One lucky random split (best of 200 splits, logistic regression) | 93.4%; 12.5% of all splits give 90% or more |
| Seed picking (random forest, best of 200 seeds, on the test set) | 83.6% (average 80.2%) |
| Tuning on the test set (best of 60 SVM settings) | 82.0% (median 77.0%) |
| Duplicated rows, like the 1,025-row Kaggle file (random forest) | **99.0%** |
| Duplicated rows (ID3 tree / 1-NN) | 97.1% / 97.6% |

- The 1,025-row Kaggle file is this same set of about 300 patients repeated 3-4 times. In the copy built here, 187 of the 205 test rows also sit in the training rows. The model just remembers them, and the score says nothing about a new patient.
- With the same models, the clean split gives 75-80%.
- Careful studies on the Cleveland data usually report accuracy in the mid-80s, the same as here.

## A data problem found on the way: the labels are reversed
In this Kaggle copy (`heart.csv`), **label 1 means no heart disease and label 0 means heart disease**, the opposite of the dataset's description.
- The first row (age 63, male, resting blood pressure 145, cholesterol 233, max heart rate 150, ST depression 2.3) is the first patient of the original UCI Cleveland file, whose diagnosis there is 0 (no disease). Here it is labelled 1.
- Label-1 patients have the healthy profile: higher maximum heart rate (158 vs 139), far less exercise angina (14% vs 55%), less ST depression (0.6 vs 1.6) and fewer blocked vessels (0.3 vs 1.2).

This doesn't change any accuracy, because swapped labels are learned just as well. It does change what the app tells a patient. The saved model's output is the label as in `heart.csv`, so `predict()` = 1 means no heart disease, and `predict_proba(x)[:, 0]` is the chance of heart disease. When the project's code arrives, how the prediction agent reads the output has to be checked, and fixed if it shows 1 as "disease". `ml_models/metrics.json` and the model report now say this.

## What would actually raise accuracy
1. **More real patients with the same 13 features.** The full UCI heart data has 920 patients from 4 hospitals (Cleveland, Hungary, Switzerland, Long Beach VA). It can't be downloaded from this cloud, but you could download it yourself and upload it here.
   - The other three hospitals have many blanks in ca, thal and slope, the strongest features, and different patient groups. So expect a point or two at most, not a jump to 90%.
2. **More informative measurements**, for example the full exercise-test record or other attributes from the original 76. That needs a different dataset.
3. **Choosing what to optimise.** For a screening app, catching more sick patients (recall) can matter more than raw accuracy. The decision threshold can trade some false alarms for fewer missed patients. If wanted, it should be chosen on training folds only.

## Files
- `1_models.png` to `6_how_90_claims_happen.png`: charts
- `zoo.csv`, `zoo_all.csv`: model comparison
- `learning_curve.csv`, `learning_curve_fit.json`: learning curves
- `noise.json`, `hard_patients.csv`, `hard_vs_easy_profile.csv`: overlap and hard patients
- `stats.json`: test-set precision
- `features.json`: feature importance and feature subsets
- `leakage.json`: how inflated scores arise

## Check of the 1,025-row file you uploaded (Dec 14)
- It holds the same 302 patients as `heart.csv`, with the same labels; the other 723 rows are repeats. It adds no new patients.
- With a normal random 80/20 split, 202 of the 205 test rows are also in the training rows, and random forest scores 100%.
- Scored so that no patient is in both training and test, the same models give 80.2% (random forest) and 82.1% (logistic regression).
