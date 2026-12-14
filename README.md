# ❤️ AI Heart Disease Prediction System (CardioPredict AI)

> **Artificial Intelligence Project**
>
> **Developed by:** Najeeb ul Rehman · Abdul Moez · Usman
> **Supervised by:** Sir Asif

A web application that uses **Machine Learning** to estimate a person's risk of heart disease from 13 routine clinical measurements. Patients, doctors and administrators each get their own secure dashboard.

---

## Abstract
Heart disease is one of the leading causes of death worldwide, and its treatment is often expensive. If the risk can be predicted early, treatment becomes much more effective and affordable. This project applies machine-learning techniques to historical clinical data. It discovers hidden patterns and predicts the likelihood of heart disease from a patient's profile: age, sex, blood pressure, cholesterol, blood sugar, ECG results and more. Performance is evaluated with a **confusion matrix, accuracy, precision, recall, F1-score and ROC-AUC**.

## Features

| Module | What it does |
|---|---|
| **Patient** | Register and log in · run AI predictions · see risk probability and explained risk factors · prediction history · find doctors by name, city or specialization · send feedback · edit profile · print a report |
| **Doctor** | Registers and waits for **admin approval** · dashboard of patients in the same city · view their predictions · export CSV |
| **Admin** | Dashboard with statistics · add, edit, approve or delete doctors · manage patients · read feedback and contact messages · **AI model page** (metrics, confusion matrix, algorithm comparison) · **upload a new dataset and retrain** · Django database admin |
| **Public site** | Landing page, about page (team and supervisor), working contact form |

## The AI / Machine-Learning model
The prediction model combines the three machine-learning methods from our course assignments:

1. **Support Vector Machine** (linear kernel, C = 1) on scaled numbers and one-hot encoded codes.
2. **Gaussian Naive Bayes** (var_smoothing = 1e-6).
3. **ID3 decision trees:** 200 trees that split by information gain (entropy), each grown on a bootstrap sample of the patients with half of the features, depth up to 5 and at least 5 patients per leaf (bagging). One tree alone is unstable on 300 patients; averaging many makes it steadier.

Each method gives a probability of heart disease, and the model averages the three (**soft voting**).

* **Training data:** the real UCI Cleveland patients in `Machine_Learning/heart.csv` (303 rows; one patient appears twice, so 302 patients are used).
* **Missing codes:** `thal = 0` and `ca = 4` mean "not recorded" (7 patients); they are replaced with the most common value.
* **Settings** were chosen by nested cross-validation on the training patients only.
* **Evaluation:** each method is scored on its own with repeated stratified 5-fold cross-validation on the 80% training split, and the combined model is measured on an untouched 20% hold-out set of real patients.
* The model is saved with `joblib` (`ml_models/`), so predictions are instant.

### Current results (61 real hold-out patients)
| Model | Cross-validation accuracy | Hold-out accuracy |
|---|---|---|
| **SVM + Naive Bayes + ID3 (deployed)** | **85.9% ± 5.4%** | **86.9%** |
| Support Vector Machine | 82.8% | 83.6% |
| Naive Bayes | 83.8% | 83.6% |
| ID3 (bagged entropy trees) | 84.0% | 83.6% |

| Metric (deployed model, hold-out) | Score |
|---|---|
| Precision / Recall / F1 | 85.7% / 85.7% / 85.7% |
| ROC-AUC | **0.931** |
| Confusion matrix (rows actual healthy/disease, cols predicted) | [[29, 4], [4, 24]] |

These numbers were measured with scikit-learn 1.10. The app re-trains the model by itself the first time it runs with another scikit-learn version, so the figures on the model page can differ slightly. With 61 test patients, one patient is 1.6 points, so expect about ±5%.

Run `python manage.py train_model` to reproduce these numbers.

## Synthetic dataset (500 patients, earlier experiment)
An earlier version of this project trained the model only on 500 synthetic patients, stored in `Machine_Learning/synthetic_heart_500.csv`. The generator and the file are kept; an admin can still upload the file on the AI model page to train on it. The model now trains on the real patients, because synthetic patients add no new information and did not raise accuracy on real patients.

* **How they are generated:** `python manage.py generate_synthetic` (`health/synthetic.py`) uses a **class-conditional Gaussian copula with empirical marginals**, built from the real UCI Cleveland data. The 7 real rows with "missing" codes (`ca=4`, `thal=0`) are left out, so 296 rows are used.
* **Class balance:** 270 healthy (`target=1`) and 230 disease (`target=0`), the same ratio as the real data.
* **Privacy:** none of the 500 rows is a copy of a real patient.
* The quality report is saved in `Machine_Learning/synthetic_heart_500_report.json`.

### Can the accuracy be increased?
We tested 16 methods, including Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM, neural networks and stacking. All reach about **76–86% cross-validated accuracy** on real patients, and the SVM + Naive Bayes + ID3 combination is at the top. With only 303 patients, this is the realistic ceiling for this dataset. Projects that report 95%+ on it usually tune on the test set or leak data. Real improvements would come from:
1. **More data.** The full UCI collection (Cleveland, Hungary, Switzerland and VA Long Beach) has 920 patients. We tested it: because most patients from the other three hospitals have no `ca` and `thal` values, it did not raise accuracy above about 85%.
2. **More informative features**, such as smoking, BMI, family history or diabetes history.
3. **Optimising for recall** instead of accuracy, so fewer sick patients are missed. This can be done by lowering the decision threshold.

**Would a neural network do better?** No, not on this dataset. Under the same repeated cross-validation, multilayer-perceptron networks (1–2 hidden layers, several sizes and regularisation strengths) scored **79–82%**, compared with **84.4%** for Logistic Regression. Neural networks need far more than 303 examples; on small tabular data they overfit, and simple linear models usually win.

**About the old "88.5% accuracy":** the original model (Gradient Boosting with `learning_rate=1.0`) scores only **76.9%** under repeated cross-validation. Its 88.5% came from one favourable train/test split (`random_state=0`). On that exact same split, our model also scores 88.5%, but we report the honest, averaged figure.

### Important label fix
In this Kaggle version of the dataset, `target = 1` marks the **healthy** group. Those patients are younger, with a higher max heart rate, less exercise angina and fewer blocked vessels, matching the original UCI counts of 165 healthy and 138 diseased. The original version of this project read `1` as "disease", so its results were medically inverted. The system now uses `disease = 1 − target` (see `TARGET_ONE_MEANS_HEALTHY` in `health/ml.py`). The old form also had a bug that encoded *Male* as `0`; in this dataset `sex = 1` is male.

### Input encoding (as used in this dataset)
| Feature | Codes |
|---|---|
| sex | 1 = male, 0 = female |
| cp (chest pain) | 0 = asymptomatic, 1 = atypical angina, 2 = non-anginal, 3 = typical angina |
| restecg | 0 = left-ventricular hypertrophy, 1 = normal, 2 = ST-T abnormality |
| slope | 0 = downsloping, 1 = flat, 2 = upsloping |
| ca | number of major vessels (0–3) |
| thal | 1 = fixed defect, 2 = normal, 3 = reversible defect |

## Technology
Python 3.12+ · Django 6 · Django REST framework · scikit-learn · pandas · NumPy · joblib · SQLite · HTML5 / CSS3 / JavaScript (custom responsive UI, no external CSS framework)

## Run locally (Windows)
Requires **Python 3.12 or newer**. Double-click **`run.bat`**, or run these commands manually:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py generate_synthetic   # (optional) re-creates the 500-patient synthetic dataset
python manage.py train_model     # trains and evaluates the AI model (~20 s)
python manage.py seed_demo       # demo accounts
python manage.py runserver
```
Then open <http://127.0.0.1:8000>.

> **Sharing the project (zip / USB):** delete the `.venv` folder first. It only works on the computer it was made on. `run.bat` recreates it automatically.

### Demo accounts (created by `seed_demo`)
| Role | Username | Password |
|---|---|---|
| Admin (Login → Admin) | `admin` | `admin123` |
| Doctor (approved, Lahore) | `doctor` | `doctor123` |
| Doctor (pending approval) | `doctor2` | `doctor123` |
| Patient (Lahore) | `patient` | `patient123` |

> Change these passwords, and set the `DJANGO_SECRET_KEY` and `DJANGO_DEBUG=0` environment variables, before deploying anywhere public.

## Tests
```bash
python manage.py test health
```
32 automated tests cover the synthetic data generator (valid codes, ranges, label meaning, no copies), the AI model's label direction and quality (and that it is the SVM + Naive Bayes + ID3 model trained on the real patients), dataset validation, registration and login (including doctor approval), the prediction workflow, access control between patients, doctors and admins, and a crawl of every page for every role.

## Project structure
```
health/                 Django app
  ml.py                 AI engine: SVM + Naive Bayes + ID3 model, training, evaluation, prediction, risk factors
  synthetic.py          synthetic patient generator (Gaussian copula)
  views.py              all pages (role-protected)
  roles.py              admin / doctor / patient access control
  forms.py              validated forms (range limits on clinical values)
  templates/            new UI templates
  static/css/app.css    design system
  management/commands/  generate_synthetic, train_model, seed_demo
health_desease/         project settings and URLs
Machine_Learning/       real dataset (heart.csv), synthetic_heart_500.csv and its quality report
ml_models/              trained model and metrics (generated)
model_training/         how the SVM + Naive Bayes + ID3 model was built and tested (scripts, reports, charts)
```

## Disclaimer
This is an educational Artificial Intelligence project. Its predictions are estimates and **not a medical diagnosis**. Always consult a qualified doctor.

---
**© Najeeb ul Rehman, Abdul Moez & Usman** · Supervisor: **Sir Asif**
