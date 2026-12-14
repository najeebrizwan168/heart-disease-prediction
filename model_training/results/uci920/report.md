# Training on the full UCI heart data (920 patients, 4 hospitals)

Dec 14, 2026. Script: `train_uci920.py`. Data: `heart_disease_uci.csv` (you uploaded it), 920 patients from Cleveland (304), Hungary (293), Switzerland (123) and VA Long Beach (200). 2 repeated rows dropped.

- **Labels:** in this file `num` > 0 means heart disease, so here 1 = heart disease (the right way round, unlike `heart.csv`).
- **Missing values:** many in the other hospitals: `ca` is missing for 611 patients, `thal` for 486, `slope` for 309. These are the strongest features. Cholesterol = 0 and blood pressure = 0 were treated as missing.
- The hospital name was not used as a feature, because an app user won't enter it.

## A) Does adding the other 3 hospitals help on Cleveland patients?
Same Cleveland test patients (10-fold CV, 5 repeats); trained either on Cleveland only, or on Cleveland plus all 617 patients from the other hospitals.

| Model | Cleveland only | + other hospitals | Change |
|---|---|---|---|
| Voting SVM+NB+bagged ID3 | 79.9% | 81.6% | +1.8 |
| SVM | 83.1% | 82.5% | -0.5 |
| Naive Bayes | 74.8% | 79.8% | +5.0 |
| Bagged ID3 | 82.5% | 81.7% | -0.8 |
| Logistic regression | 84.5% | 82.2% | -2.2 |
| Random forest | 82.6% | 82.4% | -0.2 |
| Gradient boosting | 81.6% | 84.4% | +2.8 |

The best result either way is about 84-85%, the same as the saved model (85.2%). The extra patients help weaker models but don't lift the best ones, because most of them lack `ca` and `thal`.

(Settings here are fixed, not tuned per fold, so the voting model scores lower than the tuned 85.2% model.)

## B) All 920 patients, tested across all hospitals

| Model | All 920 | Cleveland | Hungary | Switzerland | VA Long Beach |
|---|---|---|---|---|---|
| Gradient boosting | 82.6% | 84.0% | 82.5% | 93.3% | 73.9% |
| Logistic regression | 82.6% | 82.9% | 84.3% | 92.6% | 73.8% |
| Random forest | 82.4% | 82.1% | 83.0% | 92.8% | 76.0% |
| Bagged ID3 | 82.1% | 81.4% | 83.1% | 92.8% | 75.6% |
| SVM | 82.0% | 82.2% | 83.3% | 91.9% | 73.9% |
| Voting SVM+NB+bagged ID3 | 80.8% | 81.5% | 81.5% | 89.1% | 73.8% |
| Naive Bayes | 78.9% | 79.9% | 80.2% | 84.4% | 71.8% |

- Switzerland looks high only because 93% of its patients have heart disease.
- VA Long Beach patients are the hardest (about 74%).

## Conclusion
More real patients from these hospitals do not get past about 85%. This supports the main finding in `../why_not_90/report.md`: the limit is how much these features can tell apart, not the method. The saved model was not changed.
