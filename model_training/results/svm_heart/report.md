# SVM kernels on the heart disease data

This applies the SVM assignment in `assignments/usman-svm-logic-gates/` (Usman's `svm.py`, four-input logic gates) to this project's `heart.csv` (303 patients, 13 features). The same three kernels are used: linear, polynomial (degree 4, coef0 = 1) and RBF. Each kernel is run twice: with the assignment's settings (C = 1000, poly gamma = 1) and with C, gamma and degree tuned by an inner 5-fold grid search inside every outer fold (nested CV). Features are standardised inside each fold.

All scores use repeated stratified 10-fold cross-validation (5 repeats, seed 42), the same folds for every model, so they are scores on patients the model did not see. The last column is the notebook's own single 80/20 split (random_state = 0), kept only for reference: one test row there is 1.6 points.

## SVM results by kernel

| kernel | setting | CV accuracy | train accuracy | overfit gap | precision | recall | F1 | ROC-AUC | notebook split |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | assignment | 83.6% ± 7.1 | 85.8% | 2.2 pts | 81.7% | 90.6% | 0.858 | 0.900 | 82.0% |
| linear | tuned | 83.0% ± 6.4 | 85.1% | 2.1 pts | 80.4% | 91.3% | 0.854 | 0.902 | 83.6% |
| poly | assignment | 75.0% ± 6.8 | 100.0% | 25.0 pts | 77.3% | 77.5% | 0.770 | 0.785 | 78.7% |
| poly | tuned | 83.0% ± 6.5 | 86.7% | 3.8 pts | 80.3% | 91.4% | 0.854 | 0.909 | 83.6% |
| rbf | assignment | 76.6% ± 7.2 | 100.0% | 23.4 pts | 79.1% | 78.5% | 0.784 | 0.849 | 82.0% |
| rbf | tuned | 83.5% ± 6.4 | 87.0% | 3.4 pts | 81.1% | 91.5% | 0.858 | 0.904 | 83.6% |

![SVM accuracy](accuracy_by_kernel.png)

## What changes from logic gates to real patients

- **C = 1000 overfits here.** On the truth tables C = 1000 was right because every row is clean and the goal is to reproduce all 16 rows. On patient data the classes overlap, so a near-hard margin bends the boundary around single patients: the polynomial kernel reaches 100.0% training accuracy but only 75.0% on unseen patients, and RBF 100.0% vs 76.6%. A smaller C (a softer margin) fixes this. The linear kernel is not hurt by C = 1000 (83.6%), because one flat hyperplane over 13 features cannot bend around single patients.

- **Linear is enough.** XOR needed a non-linear kernel; heart disease does not. The tuned linear SVM is as good as the tuned RBF kernel within noise (fold-to-fold std is about ±7 points), so the data is close to linearly separable with some overlap.

- **Many support vectors.** Gates needed 5 to 16 support vectors. Here a large share of all patients become support vectors, because many patients sit inside the margin.

The histograms below come from one 10-fold run of the tuned kernels (the decision values in `svm_predictions.csv`), so their percentages differ a little from the 5-repeat averages above.

![Decision values](decision_values.png)

## Support vectors, chosen parameters and margin (fitted on all 303 rows)

| kernel | setting | params_on_all_rows | support_vectors | support_vector_percent | margin_width |
| --- | --- | --- | --- | --- | --- |
| linear | assignment | C=1000.0 | 113 | 37% | 1.425 |
| linear | tuned | C=1 | 117 | 39% | 1.452 |
| poly | assignment | C=1000.0 | 187 | 62% |  |
| poly | tuned | C=0.1, degree=2 | 167 | 55% |  |
| rbf | assignment | C=1000.0 | 152 | 50% |  |
| rbf | tuned | C=1, gamma=0.01 | 165 | 54% |  |

## Linear SVM weights

The tuned linear SVM's largest weights (standardised features) are: cp (+0.69), thal (-0.53), ca (-0.52), oldpeak (-0.52), sex (-0.49). Positive weights push towards disease (target 1).

![Linear weights](linear_weights.png)

## Kernel boundaries, seen in 2D

The 13 features are projected onto 2 principal components only to draw the boundaries; the scores above use all 13 features. With C = 1000 the poly and RBF kernels draw islands around single patients; tuned C draws a smooth boundary.

![Boundaries](boundaries_2d.png)

## SVM versus the other models in this project

| model | CV accuracy | ROC-AUC | train accuracy |
| --- | --- | --- | --- |
| SVM linear (C=1000) | 83.6% | 0.900 | 85.8% |
| SVM rbf (tuned) | 83.5% | 0.904 | 87.0% |
| Linear SVM (notebook, unscaled, C=1) | 83.3% | 0.899 | 85.8% |
| Logistic Regression | 83.2% | 0.898 | 85.2% |
| SVM linear (tuned) | 83.0% | 0.902 | 85.1% |
| SVM poly (tuned) | 83.0% | 0.909 | 86.7% |
| Random Forest | 82.8% | 0.906 | 100.0% |
| Naive Bayes | 81.4% | 0.897 | 84.0% |
| Neural Network (11 relu, sklearn) | 81.0% | 0.856 | 96.1% |
| XGBoost | 80.0% | 0.876 | 100.0% |
| Decision Tree | 76.7% | 0.765 | 100.0% |
| SVM rbf (C=1000) | 76.6% | 0.849 | 100.0% |
| SVM poly (C=1000) | 75.0% | 0.785 | 100.0% |
| KNN (k=7) | 66.3% | 0.700 | 74.5% |

Best SVM: **SVM linear (C=1000)** with 83.6% accuracy and ROC-AUC 0.900. Best other model: **Linear SVM (notebook, unscaled, C=1)** with 83.3% and ROC-AUC 0.899. Differences under about 3 points are within noise on 303 rows. The neural network row is a scikit-learn MLP with the notebook's Keras shape (11 relu units, sigmoid output), so TensorFlow is not needed.

![SVM vs other models](svm_vs_models.png)

## Files

`svm_summary.csv` (all scores), `svm_details.csv` (support vectors, parameters, margin), `linear_weights.csv`, `svm_predictions.csv` (every patient's out-of-fold decision value and prediction for each tuned kernel) and the five figures.
