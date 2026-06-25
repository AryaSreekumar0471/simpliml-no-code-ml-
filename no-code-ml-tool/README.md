# SimpliML — A No-Code Machine Learning Platform for Healthcare

**Interactive User Interfaces for No-Code ML in Healthcare**

> **MSc Computer Science — Master's Project (2024–2025)**
> **Author:** Arya Vasantha Kumari Sreekumar
> **School of Computing, Engineering and Built Environment**
> **Ulster University, Belfast, United Kingdom**

SimpliML is a Flask-based web application that lets healthcare professionals
build, evaluate and interpret machine-learning models on tabular clinical data
**without writing any code**. It guides a non-technical user through the full
workflow — upload, preprocessing, feature/target selection, train/test split,
class balancing, cross-validation, model training, interpretable diagnostic
plots, a downloadable report, and live interactive prediction.

This is the research prototype produced for an MSc dissertation. It is intended
for educational and research use and is **not intended for production or
clinical deployment**.

---

## Problem statement

Machine learning can support clinical decision-making, but most healthcare
professionals cannot apply it directly because the common tools require prior
programming knowledge. Existing no-code solutions tend to be generic and
typically lack step-by-step guidance and an explainable, transparent workflow
for tabular health data — they often hide critical preprocessing and
validation decisions, which is risky on small, noisy clinical datasets.

SimpliML addresses this gap with a domain-specific, educational, no-code web
platform that exposes — rather than hides — every step of the pipeline. The
project asks:

> **To what extent can an interactive no-code interface that incorporates
> preprocessing, model training, evaluation and experimentation deliver
> competitive classification performance on healthcare tabular data, and how do
> preprocessing, train/test split, class-balancing and cross-validation choices
> affect the level and stability of the results across datasets?**

The goal is to design, implement and evaluate a healthcare-specific no-code web
platform that allows domain experts to train and understand classification
models, see the effect of their preprocessing and validation choices, and
obtain interpretable, reproducible results.

---

## What it does

SimpliML guides the user through a complete, point-and-click ML pipeline:

1. **Upload** a CSV dataset (drag-and-drop or browse, with a first-rows preview).
2. **Explore** the data — column-wise missing-value counts, category frequency
   summaries, and box plots of numeric features.
3. **Preprocess** — clean column names, drop missing rows / duplicates, encode
   categoricals (one-hot or label), scale numeric features (standardize or
   normalize), and handle outliers (remove / cap / robust + KNN imputation).
4. **Select** the target column and input features (the target is automatically
   excluded from the feature list to prevent leakage).
5. **Split** the data into stratified train / test sets.
6. **Balance** the *training set only* — undersampling, SMOTE oversampling, or a
   hybrid mode with a percent slider.
7. **Configure** k-fold cross-validation (3, 5 or 10 folds), applied across all
   models.
8. **Train & visualise** — Decision Tree, K-Nearest Neighbours, or Logistic
   Regression, with model-specific diagnostics:
   - Decision Tree — tree plot and feature-importance chart
   - KNN — error-vs-k and 2D PCA decision boundary
   - Logistic Regression — ROC and precision–recall curves
   - Confusion matrix for every model
9. **Download** a single Excel report capturing every choice and result for
   reproducibility.
10. **Experiment** interactively — enter a single record and get a prediction
    with a probability bar chart.

---

## Models

Three supervised classifiers were chosen to balance interpretability and
predictive power in a healthcare context:

- **Decision Tree** — clear, hierarchical decision rules; handles numeric and
  categorical data without scaling (fixed `random_state` for reproducibility).
- **K-Nearest Neighbours** — captures non-linear, similarity-based patterns
  (`k = 5`).
- **Logistic Regression** — a strong, interpretable linear baseline with
  probabilistic outputs (`lbfgs` solver, `max_iter` set for convergence).

All models are evaluated with **stratified k-fold cross-validation**, reporting
accuracy, precision, recall and macro-F1 averaged across folds. For
visualisation and the interactive experiment, the final model is retrained on
the full training set.

---

## Datasets

The platform was evaluated on three publicly available, anonymised Kaggle
healthcare datasets (no personally identifiable information), chosen to span a
range of sizes, class distributions and feature types:

| Dataset                     | Rows     | Features | Classes      |
|-----------------------------|----------|----------|--------------|
| Heart Disease               | 304      | 14       | 2 (0, 1)     |
| Stroke Prediction           | 5,110    | 12       | 2 (0, 1)     |
| Diabetes Health Indicators  | 253,680  | 22       | 3 (0, 1, 2)  |

Datasets are **not** included in this repository — upload your own CSV through
the UI. Uploaded files are validated by type and size and held only for the
duration of the session. Each browser session works in its own isolated folder,
so multiple users can use the tool at the same time without interfering with one
another. Full experimental results are reported in the accompanying research
paper.

---

## Tech stack

- **Backend:** Python 3.12, Flask
- **ML / data:** scikit-learn, imbalanced-learn, pandas, NumPy
- **Visualisation:** Plotly, matplotlib
- **Reporting:** openpyxl (Excel export)
- **Frontend:** HTML, CSS, JavaScript, Bootstrap 5
- **Tooling:** Visual Studio Code, Git

---

## Project structure

```
no-code-ml-tool/
├── run.py                      # Entry point (development server)
├── config.py                   # Configuration (env-driven; no hard-coded secrets)
├── requirements.txt
├── simpliml/                   # Application package
│   ├── __init__.py             # create_app() application factory
│   ├── workspace.py            # Per-session file isolation (multi-user safe)
│   ├── services/               # Pure logic — no web concerns, easily testable
│   │   ├── preprocessing.py    # Cleaning / encoding / scaling / outliers
│   │   ├── balancing.py        # Class balancing + target resolution
│   │   ├── training.py         # Model factory, CV metrics, inference
│   │   ├── plots.py            # All figure builders
│   │   └── reporting.py        # Excel report builder
│   └── routes/                 # Thin HTTP controllers
│       ├── core.py             # Home, upload, delete, model selection
│       ├── preprocess.py       # EDA + preprocessing endpoints
│       ├── features.py         # Feature/target selection + train/test split
│       ├── balance.py          # Class balancing + CV folds
│       ├── decision_tree.py    # Decision Tree train / plots / report
│       ├── knn.py              # KNN train / plots / report
│       ├── logistic.py         # Logistic Regression train / plots / report
│       ├── experiment.py       # Interactive single-record prediction
│       └── helpers.py          # Shared route utilities
├── templates/                  # Jinja2 HTML templates (UI)
└── static/                     # CSS, JS, images
```

---

## Getting started

### Prerequisites
- Python 3.10+ (developed and tested on Python 3.12)

### Installation

```bash
# 1. Clone
git clone https://github.com/<your-username>/No-Code-ML-Tool.git
cd No-Code-ML-Tool

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python run.py
```

Then open <http://127.0.0.1:5000> in your browser.

### Configuration (optional)

Settings are read from environment variables, so no secrets live in the source:

| Variable                   | Purpose                                  | Default              |
|----------------------------|------------------------------------------|----------------------|
| `SIMPLIML_SECRET_KEY`      | Flask session signing key                | random per restart   |
| `SIMPLIML_ENV`             | `development` or `production`            | `development`        |
| `SIMPLIML_UPLOAD_FOLDER`   | Root folder for per-session workspaces   | `simpliml/uploads`   |
| `SIMPLIML_MAX_UPLOAD_BYTES`| Maximum upload size                      | `209715200` (200 MB) |

For a production-style run, set a secret key and use a WSGI server:

```bash
export SIMPLIML_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export SIMPLIML_ENV=production
gunicorn "run:app"
```

---

## Known limitations

This is a research prototype. Notable limitations:

- **Scope:** tabular, single-label classification only — no regression,
  temporal, text or image pipelines.
- **Model family:** Decision Tree, KNN and Logistic Regression with fixed
  hyperparameters; no ensembles, calibrated thresholds or hyperparameter search.
- **Preprocessing before split:** scaling/encoding parameters are fit on the
  whole dataset before the train/test split. This can leak a small amount of
  information from the test set into the scaler; a more rigorous approach fits
  the scaler on the training fold only (e.g. inside a scikit-learn `Pipeline`).
  The current behaviour is kept so reported results match the dissertation.
- **Performance:** very large tables can be slow end-to-end because of
  server-side preprocessing and repeated resampling / folds.
- **Not security-hardened for the open internet** — intended for local or
  controlled demonstration use.

Planned future work (per the dissertation) includes regression and
sequence-aware tasks with probability calibration, stronger baselines (random
forest, gradient boosting) with light tuning and threshold control, scalable
visualisations, background execution with caching, and authenticated workspaces
with a model registry.

---

## Acknowledgements

Developed as part of an MSc Computer Science dissertation at Ulster University.
Built with Flask, scikit-learn, imbalanced-learn, pandas, NumPy, Plotly,
matplotlib and Bootstrap.
