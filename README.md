# Bank Marketing: EDA and Model Training

This project predicts whether a customer subscribed to a bank offer (`y`).
Run one Python command to clean the data, create training-only EDA reports,
tune available classification models, compare them, and save the best model.
The workflow is implemented in Python modules; a notebook is not required.

## Quick start

Open PowerShell and run these commands from the project directory:

```powershell
cd D:\titanic\bank_marketing_ml_project
python -m pip install -r requirements.txt
python main.py
```

The full model search can take several minutes. At completion, the terminal
prints the selected model and output locations. To run the tests:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## What the program does

`main.py` coordinates three reusable pipelines:

1. **Data** — reads `data/raw/bank.csv`, validates the columns, cleans values,
   removes the post-call `duration` feature, and saves
   `data/processed/bank_clean.csv`.
2. **Training split and EDA** — separates `y`, makes one stratified 80/20
   split, then creates EDA reports from the training partition only.
3. **Model training** — tunes all available models with 3-fold stratified
   cross-validation, evaluates them on the same held-out test partition, and
   saves models and metrics.

The diagram and file-by-file explanation are in
[PROJECT_GUIDE.md](./PROJECT_GUIDE.md).
For package roles and the imports used in each Python module, see
[LIBRARIES_AND_IMPORTS.md](./LIBRARIES_AND_IMPORTS.md).

## Leakage and evaluation safeguards

- `duration` is unavailable before the phone call ends, so it is removed by
  cleaning and rejected if it appears in the training features.
- The target is not included in the feature matrix.
- Imputation, numeric scaling, and categorical one-hot encoding are fitted
  inside the scikit-learn / imbalanced-learn pipeline, separately within each
  cross-validation training fold.
- SMOTE is one of the searched pipeline options. It is applied only to the
  training fold; it never resamples validation or test rows.
- EDA sees training rows only. The held-out test set is reserved for final
  evaluation, not feature selection.
- The exported `best_model.joblib` is chosen using cross-validation F1, not by
  selecting a model after looking at test performance.

## Current run results

On the current 41,188-row dataset, ten models completed. CatBoost was skipped
because Windows Application Control blocked its native DLL (details below).
The ten completed models were Logistic Regression, Decision Tree, Random
Forest, K-Nearest Neighbors, Linear SVM, Naive Bayes, Gradient Boosting,
AdaBoost, XGBoost, and LightGBM.
The selected model was **Gradient Boosting**:

| Metric | Result |
|---|---:|
| 3-fold CV F1 | 0.4809 |
| Test F1 | 0.5181 |
| Test precision | 0.4690 |
| Test recall | 0.5787 |
| Test ROC-AUC | 0.8011 |
| Test average precision (PR-AUC) | 0.4643 |
| Test accuracy | 0.8787 |

LightGBM had the highest test ROC-AUC (0.8118) and recall (0.6519) in this run.
The comparison table contains every model's results. Accuracy is not the
selection metric because only about 11% of rows are positive (`yes`).

## Where to find outputs

- `artifacts/best_model.joblib` — selected model, including its fitted
  preprocessing pipeline. Load this file for predictions.
- `artifacts/<model>.joblib` — tuned pipeline for each model that completed.
- `results/model_comparison.csv` — metrics, CV F1, train/test F1, and selected
  parameters for each successful model; sorted by held-out test F1 for display.
- `results/best_model_summary.json` — selection rule, best model, metrics,
  feature list, and excluded leakage columns.
- `results/failed_models.json` — optional or individual models that did not
  complete, with the reason.
- `results/<model>_classification_report.json` — per-model precision, recall,
  F1, and support by class.
- `results/<model>_confusion_matrix.png`,
  `<model>_roc_curve.png`, and `<model>_precision_recall_curve.png` — test
  evaluation plots.
- `results/eda/` — training-only target counts, missing-value counts, numeric
  summary, categorical frequencies, and four EDA charts.
- `logs/training.log`, `logs/error.log`, and `logs/run_history/` — progress,
  errors, and per-run logs.

## Make predictions

The saved best model is a full fitted pipeline, so it accepts the original
predictor columns and handles imputation, scaling, and encoding itself. Give it
a pandas DataFrame with the feature names in
`results/best_model_summary.json`; do not include `y` or `duration`.

```python
import joblib
import pandas as pd

model = joblib.load("artifacts/best_model.joblib")
new_customers = pd.DataFrame(
    [
        {
            "age": 35,
            "campaign": 1,
            "pdays": 999,
            "previous": 0,
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.994,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.857,
            "nr.employed": 5191,
            "job": "admin.",
            "marital": "married",
            "education": "university.degree",
            "default": "no",
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "month": "may",
            "day_of_week": "mon",
            "poutcome": "nonexistent",
        }
    ]
)
predictions = model.predict(new_customers)
probabilities = model.predict_proba(new_customers)[:, 1]
```

The example values illustrate the input shape; replace them with a real
customer record for every required predictor column.

## Known environment issue

CatBoost is listed in `requirements.txt` and installed in the environment used
for this run, but Windows Application Control blocked loading its `_catboost`
DLL. Reinstalling the Python package may not resolve a machine policy block.
The training program logs the reason and continues with the other available
models. To train CatBoost, use an administrator-approved Python environment
where its native package is permitted, then rerun `python main.py`.

See [PROJECT_GUIDE.md](./PROJECT_GUIDE.md) for other common errors, safe
customization points, and how the modules connect.
