import json
import time
from pathlib import Path
from shutil import copy2
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_COLUMNS,
    RESULTS_DIR,
    TARGET_COLUMN,
)
from src.models import OPTIONAL_MODEL_ERRORS, ModelSpec, build_model_specs
from src.utils.exceptions import DataValidationError, ModelTrainingError
from src.utils.logger import get_logger

logger = get_logger()
RANDOM_STATE = 42


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in data:
        raise DataValidationError(f"Dataset is missing target column: {TARGET_COLUMN}")
    leaked = sorted(set(LEAKAGE_COLUMNS).intersection(data.columns))
    if leaked:
        raise DataValidationError(
            f"Leakage columns must be removed before training: {leaked}"
        )

    target = data[TARGET_COLUMN].astype("string").str.strip().str.lower()
    if target.isna().any() or not target.isin({"yes", "no"}).all():
        raise DataValidationError("Target column must contain only 'yes' or 'no'.")

    feature_columns = list(NUMERIC_COLUMNS) + list(CATEGORICAL_COLUMNS)
    missing = sorted(set(feature_columns).difference(data.columns))
    if missing:
        raise DataValidationError(f"Dataset is missing feature columns: {missing}")
    features = data.loc[:, feature_columns].copy()
    return features, target.map({"no": 0, "yes": 1}).astype("int8")


def build_preprocessor() -> ColumnTransformer:
    numeric = SklearnPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = SklearnPipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC_COLUMNS)),
            ("categorical", categorical, list(CATEGORICAL_COLUMNS)),
        ],
        verbose_feature_names_out=False,
    )


def build_training_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("sampler", "passthrough"),
            ("model", estimator),
        ]
    )


def _scores(estimator: Any, features: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(features)[:, 1]
    return estimator.decision_function(features)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _save_curves(
    name: str,
    labels: pd.Series,
    scores: np.ndarray,
    predictions: np.ndarray,
    results_dir: Path,
) -> tuple[float, float]:
    safe_name = name.lower().replace(" ", "_")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        title=f"{name} confusion matrix",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=[0, 1],
        xticklabels=["No", "Yes"],
        yticks=[0, 1],
        yticklabels=["No", "Yes"],
    )
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(results_dir / f"{safe_name}_confusion_matrix.png", dpi=140)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    roc_area = float(roc_auc_score(labels, scores))
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(false_positive_rate, true_positive_rate, label=f"AUC = {roc_area:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(title=f"{name} ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(results_dir / f"{safe_name}_roc_curve.png", dpi=140)
    plt.close(figure)

    precision_values, recall_values, _ = precision_recall_curve(labels, scores)
    pr_auc = float(average_precision_score(labels, scores))
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall_values, precision_values, label=f"Average precision = {pr_auc:.3f}")
    axis.set(title=f"{name} precision-recall curve", xlabel="Recall", ylabel="Precision")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(results_dir / f"{safe_name}_precision_recall_curve.png", dpi=140)
    plt.close(figure)
    return roc_area, pr_auc


def _train_one(
    spec: ModelSpec,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    artifacts_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    logger.info("Starting hyperparameter search for %s.", spec.name)
    pipeline = build_training_pipeline(spec.estimator)
    parameter_grid = {
        **spec.parameters,
        "sampler": [
            "passthrough",
            SMOTE(random_state=RANDOM_STATE, k_neighbors=3),
        ],
    }
    cross_validation = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=RANDOM_STATE
    )
    search = GridSearchCV(
        pipeline,
        param_grid=parameter_grid,
        scoring="f1",
        cv=cross_validation,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    best_estimator = search.best_estimator_
    logger.info(
        "%s search complete; best CV F1=%.4f; parameters=%s.",
        spec.name,
        search.best_score_,
        search.best_params_,
    )

    predictions = best_estimator.predict(x_test)
    scores = _scores(best_estimator, x_test)
    roc_area, pr_auc = _save_curves(
        spec.name, y_test, scores, predictions, results_dir
    )
    training_f1 = float(f1_score(y_train, best_estimator.predict(x_train)))
    testing_f1 = float(f1_score(y_test, predictions))
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["no", "yes"],
        output_dict=True,
        zero_division=0,
    )

    safe_name = spec.name.lower().replace(" ", "_")
    dump(best_estimator, artifacts_dir / f"{safe_name}.joblib")
    with (results_dir / f"{safe_name}_classification_report.json").open(
        "w", encoding="utf-8"
    ) as report_file:
        json.dump(report, report_file, indent=2)

    return {
        "model": spec.name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": testing_f1,
        "roc_auc": roc_area,
        "pr_auc": pr_auc,
        "cv_f1": float(search.best_score_),
        "training_f1": training_f1,
        "testing_f1": testing_f1,
        "train_test_f1_gap": training_f1 - testing_f1,
        "best_parameters": _json_safe(search.best_params_),
        "classification_report": report,
        "model_path": f"artifacts/{safe_name}.joblib",
    }


def save_training_summary(
    results: list[dict[str, Any]],
    failures: list[dict[str, str]],
    feature_columns: list[str],
    train_rows: int,
    test_rows: int,
) -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_best = max(results, key=lambda item: item["cv_f1"])
    best_estimator_path = ARTIFACTS_DIR / Path(cv_best["model_path"]).name
    copy2(best_estimator_path, ARTIFACTS_DIR / "best_model.joblib")
    summary = {
        "best_model_selected_by_cv_f1": cv_best["model"],
        "best_model_test_f1": max(results, key=lambda item: item["f1"])["model"],
        "best_model_test_roc_auc": max(results, key=lambda item: item["roc_auc"])["model"],
        "best_model_test_recall": max(results, key=lambda item: item["recall"])["model"],
        "selection_metric": "3-fold stratified cross-validation F1 on training data",
        "best_model_parameters": _json_safe(cv_best["best_parameters"]),
        "best_model_test_metrics": {
            key: cv_best[key]
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "cv_f1")
        },
        "feature_columns": feature_columns,
        "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "train_rows": train_rows,
        "test_rows": test_rows,
        "failures": failures,
    }
    with (RESULTS_DIR / "best_model_summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    with (RESULTS_DIR / "failed_models.json").open("w", encoding="utf-8") as failure_file:
        json.dump(failures, failure_file, indent=2)
    logger.info(
        "Saved best model %s (CV F1=%.4f), summary, and failure report.",
        cv_best["model"],
        cv_best["cv_f1"],
    )
    return summary


def run_training(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    started = time.perf_counter()
    logger.info("Training project started.")
    if x_train.empty or x_test.empty or y_train.empty or y_test.empty:
        raise DataValidationError("Training and test partitions must not be empty.")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise DataValidationError("Feature and target partition lengths do not match.")
    if list(x_train.columns) != list(x_test.columns):
        raise DataValidationError("Training and test feature columns do not match.")
    leaked = sorted(set(LEAKAGE_COLUMNS).intersection(x_train.columns))
    if leaked:
        raise DataValidationError(f"Leakage columns must not be trained: {leaked}")

    logger.info(
        "Stratified split complete; train=%d, test=%d, class_distribution=%s.",
        len(x_train),
        len(x_test),
        y_train.value_counts().to_dict(),
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_model_specs(RANDOM_STATE)
    installed = {spec.optional_module for spec in specs if spec.optional_module}
    failures = []
    for module_name, display_name in (
        ("xgboost", "XGBoost"),
        ("lightgbm", "LightGBM"),
        ("catboost", "CatBoost"),
    ):
        if module_name not in installed:
            reason = OPTIONAL_MODEL_ERRORS.get(module_name, "Optional package unavailable.")
            logger.warning(
                "%s was skipped: %s",
                display_name,
                reason,
            )
            failures.append(
                {
                    "model": display_name,
                    "error_type": "OptionalDependencyError",
                    "error": reason,
                    "status": "skipped",
                }
            )

    results = []
    for spec in specs:
        logger.info("Training %s.", spec.name)
        try:
            result = _train_one(
                spec, x_train, y_train, x_test, y_test, ARTIFACTS_DIR, RESULTS_DIR
            )
        except Exception as exc:
            logger.exception("Training or evaluation failed for %s.", spec.name)
            failures.append(
                {"model": spec.name, "error_type": type(exc).__name__, "error": str(exc)}
            )
            continue
        results.append(result)
        logger.info("Completed and saved %s.", spec.name)

    if not results:
        raise ModelTrainingError(
            "No model completed training successfully. See logs/error.log for details."
        )

    comparison = pd.DataFrame(
        [{key: value for key, value in item.items() if key != "classification_report"}
         for item in results]
    ).sort_values("f1", ascending=False)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    cv_best = max(results, key=lambda item: item["cv_f1"])
    save_training_summary(
        results,
        failures,
        list(x_train.columns),
        len(x_train),
        len(x_test),
    )

    elapsed = time.perf_counter() - started
    logger.info(
        "Training complete: %d models succeeded, %d failed, elapsed=%.1f seconds; best by CV F1=%s.",
        len(results),
        len(failures),
        elapsed,
        cv_best["model"],
    )
    return {
        "best_model": cv_best["model"],
        "successful_models": len(results),
        "failed_models": failures,
        "summary_path": RESULTS_DIR / "best_model_summary.json",
        "comparison_path": RESULTS_DIR / "model_comparison.csv",
    }