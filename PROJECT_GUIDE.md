# Project Guide: How the Pipelines Connect

This guide explains the project in plain language: what happens when you run
it, which file owns each step, how the saved model is produced, where to make
changes, and how to diagnose known problems.

For a package-by-package dependency list and imports by Python file, see
[LIBRARIES_AND_IMPORTS.md](./LIBRARIES_AND_IMPORTS.md).

## A simple analogy

Think of the project as a small bank-marketing factory:

- The **raw CSV** is the box of incoming ingredients.
- The **data pipeline** checks and cleans those ingredients.
- The **training/test split** separates practice examples from a final exam.
- The **EDA pipeline** is an inspector that studies only the practice examples.
- The **training pipeline** tries several machine-learning recipes and tunes
  them using cross-validation.
- The **test set** is the final exam. It is not used to tune the recipes.
- `artifacts/best_model.joblib` is the winning recipe, including its cleaning
  and encoding steps, packed for later use.
- `results/` contains the scorecards and charts explaining how the recipes did.

This separation matters: learning preprocessing from the test set or using
`duration` would give the model information it would not have when making a
real prediction.

## Project structure

```text
bank_marketing_ml_project/
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_GUIDE.md
├── PROJECT_STRUCTURE.txt
├── data/
│   ├── raw/
│   │   └── bank.csv
│   └── processed/
│       └── bank_clean.csv
├── src/
│   ├── pipelines/
│   │   ├── data_pipeline.py
│   │   ├── eda_pipeline.py
│   │   └── training_pipeline.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   └── utils/
│       ├── exceptions.py
│       └── logger.py
├── tests/
├── artifacts/
├── results/
│   └── eda/
└── logs/
    └── run_history/
```

Generated models, reports, and logs appear after a run. Some pre-existing
folders, such as `src/api/`, are not used by the current training workflow.

## Run sequence and connections

```text
python main.py
    |
    +--> src/pipelines/data_pipeline.py
    |       +--> src/data_loader.py: read and validate bank.csv
    |       +--> src/preprocessing.py: clean values and drop duration
    |       `--> data/processed/bank_clean.csv
    |
    `--> src/pipelines/training_pipeline.py
            +--> split target from features; stratified 80/20 split
            |
            +--> src/pipelines/eda_pipeline.py
            |       `--> results/eda/ (training split only)
            |
            `--> src/train.py
                    +--> src/models.py: define classifiers/search parameters
                    +--> fit preprocessing and optional SMOTE inside CV
                    +--> evaluate on the unchanged test split
                    `--> artifacts/ and results/
```

### What each Python file does

| File | Responsibility |
|---|---|
| `main.py` | Starts the run, calls the data pipeline followed by the training pipeline, reports output locations, and records unexpected failures. |
| `src/config.py` | Keeps the data, output, logging, target, feature, and leakage-column settings in one place. |
| `src/pipelines/data_pipeline.py` | Coordinates reading, validation, cleaning, and saving the processed CSV. |
| `src/data_loader.py` | Reads the semicolon-separated source CSV and checks its schema. |
| `src/preprocessing.py` | Normalizes text, converts numeric columns, validates `y`, removes `duration`, and writes the cleaned CSV. |
| `src/pipelines/training_pipeline.py` | Separates `y`, makes the shared stratified split, runs EDA on the training partition, then calls training. |
| `src/pipelines/eda_pipeline.py` | Writes training-only summaries, missing-value/frequency tables, and distribution/correlation charts. |
| `src/models.py` | Declares the classifiers, their small hyperparameter grids, class weighting, and optional boosting libraries. |
| `src/train.py` | Builds leakage-safe preprocessing/model pipelines, runs cross-validation, computes test metrics, saves model files, and writes the comparison. |
| `src/utils/logger.py` | Creates the training, error, and run-history log handlers. |
| `src/utils/exceptions.py` | Defines project-specific errors for invalid data and failed training. |
| `tests/` | Checks cleaning, target separation, leakage guards, JSON output, EDA, and stratified splitting. |

## What the model-training pipeline does

1. `split_features_target` checks that the target exists, has valid `yes`/`no`
   values, and that leakage columns are not present.
2. The target becomes `1` for `yes` and `0` for `no`.
3. `train_test_split` makes a reproducible 80/20 stratified split using seed
   `42`. This is the one split used by EDA, all models, and final evaluation.
4. For each model, an imbalanced-learn pipeline contains:
   - a column transformer;
   - median imputation and scaling for numeric features;
   - most-frequent imputation and one-hot encoding for categorical features;
   - either no resampling or SMOTE;
   - the classifier.
5. Three-fold `StratifiedKFold` and `GridSearchCV` choose settings by F1. The
   preprocessing and SMOTE steps are refitted inside each training fold.
6. The chosen estimator is evaluated on the held-out test set. ROC-AUC and
   average precision use probabilities or decision scores, depending on the
   classifier.
7. The test metrics are written to the comparison table. The best downloadable
   pipeline is chosen by CV F1, not by test-set F1.

## EDA outputs

The EDA pipeline deliberately receives only `X_train` and `y_train`. Its
outputs are under `results/eda/`:

- `eda_summary.json` — row count, feature count, class distribution, missing
  values, and the declared leakage exclusion.
- `numeric_summary.csv` — descriptive statistics for numeric predictors.
- `categorical_frequencies.csv` — counts for category values.
- `missing_values.csv` — missing count per predictor.
- `target_distribution.png` — positive/negative balance in training data.
- `numeric_distributions.png` — histograms of numeric predictors.
- `categorical_distributions.png` — top category frequencies.
- `numeric_correlation.png` — numeric-predictor correlations.

These are descriptive diagnostics, not a feature-selection report. If EDA
results are used to change predictors or model settings, make those choices
using training/CV data and keep the held-out test set untouched.

## Where to make changes

### Change the models or search ranges

Edit `src/models.py`. Add a `ModelSpec` with a unique display name, estimator,
and parameter keys prefixed with `model__`. Keep search grids small enough for
the dataset and use a fixed random seed where the estimator supports it.

### Change features or the target

Edit `src/config.py` and update the schema in `src/data_loader.py` and cleaning
logic in `src/preprocessing.py` consistently. A feature must be available at
the actual prediction time. Do not add `duration`; it is observed only after
the call. Update tests when the required schema changes.

### Change the split or CV approach

Edit `split_training_data` in `src/pipelines/training_pipeline.py` for the
train/test split. Edit `StratifiedKFold` and `GridSearchCV` in `src/train.py`
for cross-validation and tuning. Keep the final test partition outside the
search.

### Add EDA outputs

Add a report or chart to `src/pipelines/eda_pipeline.py`, then test it with a
small input in `tests/`. The public EDA function rejects `duration`, target
columns accidentally passed as features, and unexpected feature names.

### Change output locations

Edit the path constants in `src/config.py`. Avoid hard-coding machine-specific
paths in pipeline functions.

## What the current results say

Ten models completed on the checked-in Bank Marketing CSV. Gradient Boosting
was selected by 3-fold CV F1 (0.4809) and achieved test F1 0.5181. It also had
the highest test F1 in this run. LightGBM had the highest test ROC-AUC (0.8118)
and recall (0.6519). The full comparison is in
`results/model_comparison.csv`.

These scores are one reproducible experiment, not a guarantee of future
performance. In particular, the dataset is imbalanced, and the test F1 is
specific to the fixed split and threshold used by each classifier.

## Problems found and how to address them

### CatBoost cannot load its native DLL on this Windows machine

**Observed:** CatBoost is installed, but importing `_catboost` fails because
Windows Application Control blocks the DLL. The model runner records this
under `results/failed_models.json` and continues with the other models.

**What to do:** Use a Python environment/machine where the native CatBoost
package is permitted by your administrator, install the project requirements
there, and rerun. Reinstalling CatBoost alone may not fix an operating-system
policy block. Do not bypass the machine's application-control policy.

### Python says `No module named src`

**Cause:** Commands were run from the repository parent instead of the project
folder, or dependencies were installed into a different Python interpreter.

**Fix:** In PowerShell, change to `D:\titanic\bank_marketing_ml_project`, then
run `python -m pip install -r requirements.txt` and `python main.py` from that
same terminal.

### Missing package or import failure

**Fix:** Run `python -m pip install -r requirements.txt` using the same
interpreter that runs `main.py`. Optional boosting packages may still be
unavailable because of native-library or operating-system restrictions; check
`logs/training.log` and `results/failed_models.json`.

### Dataset schema or path error

**Cause:** The source file is missing, uses a different delimiter, or its
columns differ from the expected Bank Marketing schema.

**Fix:** Put the semicolon-separated `bank.csv` at `data/raw/bank.csv`, verify
its columns against `EXPECTED_COLUMNS` in `src/config.py`, and update the loader
and validation tests if using a different dataset. Do not suppress schema
errors.

### Leakage column found

**Cause:** A feature such as `duration` was reintroduced into the cleaned
dataset or passed directly to a pipeline.

**Fix:** Keep it in `LEAKAGE_COLUMNS` in `src/config.py` and remove it during
cleaning. The training and EDA entry points should continue to reject it.

### High accuracy but lower positive-class F1

**Cause:** Most customers are `no`, so accuracy can look good while many `yes`
cases are missed.

**How to assess it:** Compare F1, precision, recall, PR-AUC, and the confusion
matrix in `results/`. Do not select a model by accuracy alone. Changing the
decision threshold is a valid experiment, but choose it using training/CV data
and document the trade-off.

### Workspace changes to review before committing

The current Git worktree reports the repository-root `.gitignore` and
`notebooks/proj.ipynb` as deleted, plus `ml/` as untracked. These are not
required by the Python pipelines. Review `git status --short` and decide
whether those changes are intentional before committing. The `ml/` environment
folder should generally not be committed. These pre-existing worktree changes
were left untouched.

## Logs and tests

Normal run progress is written to `logs/training.log`; errors go to
`logs/error.log`; each run also has a file in `logs/run_history/`. For a test
failure, read the first traceback and fix the source or test data rather than
ignoring it.

Run the project tests from the project folder:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## Reproducibility note

The random seed is `42`. The saved `.joblib` files should be loaded with
compatible versions of Python, scikit-learn, imbalanced-learn, and the model
library used to create each file. Re-run training after changing dependencies
or feature definitions.
