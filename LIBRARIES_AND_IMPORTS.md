# Libraries and Python Imports

This reference explains which packages the project needs, what they do, and
which Python files import them. `requirements.txt` is the package-install list;
Python's standard library modules do not belong in that file.

## Third-party packages used by the Python workflow

| Package in `requirements.txt` | Python import name | How this project uses it |
|---|---|---|
| `pandas` | `pandas` / `pd` | Reads CSV data, holds feature and target tables, computes EDA statistics, and writes result tables. |
| `numpy` | `numpy` / `np` | Types model score arrays and normalizes NumPy values before writing JSON. |
| `matplotlib` | `matplotlib`, `matplotlib.pyplot` / `plt` | Creates EDA charts, confusion matrices, ROC curves, and precision-recall curves. The `Agg` backend saves plots without opening a desktop window. |
| `scikit-learn` | `sklearn` | Provides classifiers, preprocessing transformers, stratified splitting/CV, grid search, and evaluation metrics. |
| `imbalanced-learn` | `imblearn` | Provides `SMOTE` and a pipeline that applies sampling only inside training folds. |
| `joblib` | `joblib` | Saves each fitted model pipeline and the selected `best_model.joblib`. |
| `xgboost` | `xgboost` | Optional XGBoost classifier; imported only when the package can be loaded. |
| `lightgbm` | `lightgbm` | Optional LightGBM classifier; imported only when the package can be loaded. |
| `catboost` | `catboost` | Optional CatBoost classifier; imported only when the package can be loaded. |

### Scikit-learn components in use

- **Classifiers:** `LogisticRegression`, `DecisionTreeClassifier`,
  `RandomForestClassifier`, `KNeighborsClassifier`, `LinearSVC`,
  `GaussianNB`, `GradientBoostingClassifier`, and `AdaBoostClassifier`.
- **Preprocessing:** `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`,
  and `StandardScaler`.
- **Pipelines and model search:** `Pipeline`, `GridSearchCV`,
  `StratifiedKFold`, and `train_test_split`.
- **Metrics and curves:** accuracy, precision, recall, F1, ROC-AUC,
  classification report, confusion matrix, ROC curve, and precision-recall
  curve/average precision.

## Packages listed but not directly imported by the active pipelines

These are present in `requirements.txt`, but the current `.py` workflow does
not directly import them:

| Package | Current status |
|---|---|
| `scipy` | Not directly imported by project source; it may be installed as a dependency of the scientific/ML stack. |
| `seaborn` | Not directly used; charts are currently drawn with Matplotlib. |
| `pytest` | Not needed by the current test files, which use Python's built-in `unittest`. |
| `jupyter`, `ipykernel` | Useful for optional notebook work; `python main.py` does not require notebook execution. |

They can be removed from `requirements.txt` if the project decides not to
support those uses. Keep `scipy` if the selected versions of the ML packages
require it; package managers normally resolve such transitive requirements.

## Python standard-library imports

These come with Python and should not be added to `requirements.txt`.

| Module | Use |
|---|---|
| `json` | Writes model summaries and classification reports. |
| `time` | Measures total training and project execution time. |
| `pathlib.Path` | Builds project-relative file paths. |
| `shutil.copy2` | Copies the selected model to `artifacts/best_model.joblib`. |
| `typing.Any` | Types model estimators and flexible result dictionaries. |
| `dataclasses.dataclass` | Defines the `ModelSpec` configuration object. |
| `importlib.util.find_spec` | Checks whether optional model libraries are installed before importing them. |
| `logging`, `logging.handlers.RotatingFileHandler`, `datetime` | Writes progress, errors, and per-run log files. |
| `unittest`, `tempfile` | Runs tests and creates temporary output folders during EDA tests. |

## Imports by project file

This map lists the important imports from the project's Python source and
tests. It omits `__init__.py` files, which do not import additional packages.

| File | Main imports |
|---|---|
| `main.py` | `time`; `run_data_pipeline`; `run_training_pipeline`; `get_logger`. |
| `src/config.py` | `pathlib.Path`. |
| `src/data_loader.py` | `pathlib.Path`; `pandas`; project schema/path constants; project exceptions and logger. |
| `src/preprocessing.py` | `pathlib.Path`; `pandas`; project feature constants; loader/schema validation; project exceptions and logger. |
| `src/pipelines/data_pipeline.py` | `pandas`; loader; cleaning/saving functions; logger. |
| `src/pipelines/training_pipeline.py` | `typing.Any`; `pandas`; `train_test_split`; EDA and model-training functions; logger. |
| `src/pipelines/eda_pipeline.py` | `json`; `pathlib.Path`; Matplotlib; `pandas`; feature constants; validation exception and logger. |
| `src/models.py` | `dataclass`, `find_spec`, `Any`; scikit-learn classifier classes; optional XGBoost, LightGBM, and CatBoost classifier imports. |
| `src/train.py` | `json`, `time`, `Path`, `copy2`, `Any`; Matplotlib, NumPy, pandas; SMOTE and imbalanced-learn `Pipeline`; `joblib.dump`; scikit-learn preprocessing, search, and metric functions; project config, model specs, exceptions, and logger. |
| `src/utils/logger.py` | `logging`, `RotatingFileHandler`, `datetime`, `Path`; log paths from project config. |
| `src/utils/exceptions.py` | No imports; defines project-specific exception classes. |
| `tests/test_preprocessing.py` | `unittest`, `pandas`; cleaner/config and `DataCleaningError`. |
| `tests/test_training.py` | `json`, `tempfile`, `unittest`, `Path`; `pandas`; `SMOTE`; EDA/training functions and project validation error. |

## Why some imports look different

- `import pandas as pd` and `import numpy as np` create short aliases used
  throughout the code.
- `import matplotlib.pyplot as plt` is the plotting interface. Calling
  `matplotlib.use("Agg")` before importing `pyplot` makes chart saving work in
  command-line environments.
- `from sklearn.pipeline import Pipeline as SklearnPipeline` distinguishes
  scikit-learn's preprocessing pipeline from `imblearn.pipeline.Pipeline`,
  which supports the SMOTE step.
- XGBoost, LightGBM, and CatBoost are imported inside `build_model_specs`.
  This is intentional: if an optional package is unavailable or cannot load
  its native library, the other classifiers can still run.

## Install and diagnose packages

Run these commands from `D:\titanic\bank_marketing_ml_project`:

```powershell
python -m pip install -r requirements.txt
python -c "import pandas, numpy, matplotlib, sklearn, imblearn, joblib; print('core packages OK')"
```

Use the same `python` command for installation and execution so packages do
not end up in a different interpreter. CatBoost was installed in the current
environment but its native DLL was blocked by Windows Application Control.
That is an operating-system policy issue, not a missing Python import; use an
approved environment where CatBoost is permitted, or continue with the other
available models.
