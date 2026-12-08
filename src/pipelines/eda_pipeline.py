import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    EDA_RESULTS_DIR,
    LEAKAGE_COLUMNS,
    NUMERIC_COLUMNS,
)
from src.utils.exceptions import DataValidationError
from src.utils.logger import get_logger

logger = get_logger()


def _target_names(target: pd.Series) -> pd.Series:
    return target.map({0: "no", 1: "yes"}).fillna(target.astype("string"))


def _save_target_distribution(target: pd.Series, output_dir: Path) -> None:
    counts = _target_names(target).value_counts().reindex(["no", "yes"], fill_value=0)
    figure, axis = plt.subplots(figsize=(5, 4))
    bars = axis.bar(counts.index, counts.values, color=["#4C78A8", "#F58518"])
    axis.set(title="Training target distribution", xlabel="Subscription", ylabel="Rows")
    axis.bar_label(bars)
    figure.tight_layout()
    figure.savefig(output_dir / "target_distribution.png", dpi=140)
    plt.close(figure)


def _save_numeric_distributions(features: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(14, 10))
    for axis, column in zip(axes.flat, NUMERIC_COLUMNS):
        axis.hist(features[column].dropna(), bins=25, color="#4C78A8", edgecolor="white")
        axis.set(title=column, ylabel="Rows")
    figure.suptitle("Training numeric-feature distributions")
    figure.tight_layout()
    figure.savefig(output_dir / "numeric_distributions.png", dpi=140)
    plt.close(figure)


def _save_categorical_distributions(features: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 5, figsize=(18, 9))
    for axis, column in zip(axes.flat, CATEGORICAL_COLUMNS):
        counts = (
            features[column]
            .astype("string")
            .fillna("<missing>")
            .value_counts()
            .head(10)
            .sort_values()
        )
        axis.barh(counts.index.astype(str), counts.values, color="#72B7B2")
        axis.set(title=column, xlabel="Rows")
        axis.tick_params(axis="y", labelsize=8)
    figure.suptitle("Training categorical-feature frequencies (top 10)")
    figure.tight_layout()
    figure.savefig(output_dir / "categorical_distributions.png", dpi=140)
    plt.close(figure)


def _save_numeric_correlation(features: pd.DataFrame, output_dir: Path) -> None:
    correlations = features.loc[:, list(NUMERIC_COLUMNS)].corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    figure.colorbar(image, ax=axis, label="Correlation")
    axis.set(
        title="Training numeric-feature correlations",
        xticks=range(len(NUMERIC_COLUMNS)),
        xticklabels=NUMERIC_COLUMNS,
        yticks=range(len(NUMERIC_COLUMNS)),
        yticklabels=NUMERIC_COLUMNS,
    )
    axis.tick_params(axis="x", labelrotation=60, labelsize=8)
    axis.tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "numeric_correlation.png", dpi=140)
    plt.close(figure)


def run_eda_pipeline(
    features: pd.DataFrame,
    target: pd.Series,
    output_dir: Path = EDA_RESULTS_DIR,
) -> dict[str, Path]:
    leaked = sorted(set(LEAKAGE_COLUMNS).intersection(features.columns))
    if leaked:
        raise DataValidationError(f"Leakage columns must not enter EDA features: {leaked}")
    expected = set(NUMERIC_COLUMNS).union(CATEGORICAL_COLUMNS)
    missing = sorted(expected.difference(features.columns))
    if missing:
        raise DataValidationError(f"EDA features are missing required columns: {missing}")
    unexpected = sorted(set(features.columns).difference(expected))
    if unexpected:
        raise DataValidationError(f"EDA features contain unexpected columns: {unexpected}")
    if features.empty or target.empty or target.isna().any():
        raise DataValidationError("EDA requires non-empty features and target values.")
    if len(features) != len(target):
        raise DataValidationError("EDA feature and target row counts do not match.")

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "EDA pipeline started on training partition only; rows=%d, features=%d.",
        len(features),
        features.shape[1],
    )
    numeric_summary_path = output_dir / "numeric_summary.csv"
    categorical_frequency_path = output_dir / "categorical_frequencies.csv"
    missing_values_path = output_dir / "missing_values.csv"
    summary_path = output_dir / "eda_summary.json"

    features.loc[:, list(NUMERIC_COLUMNS)].describe().T.to_csv(numeric_summary_path)
    frequencies = []
    for column in CATEGORICAL_COLUMNS:
        counts = (
            features[column]
            .astype("string")
            .fillna("<missing>")
            .value_counts(dropna=False)
        )
        frequencies.extend(
            {"feature": column, "value": str(value), "count": int(count)}
            for value, count in counts.items()
        )
    pd.DataFrame(frequencies).to_csv(categorical_frequency_path, index=False)
    features.isna().sum().rename("missing_count").to_csv(missing_values_path)

    target_counts = _target_names(target).value_counts().to_dict()
    summary = {
        "rows": int(len(features)),
        "feature_count": int(features.shape[1]),
        "target_distribution": {str(label): int(count) for label, count in target_counts.items()},
        "missing_values": {
            str(column): int(count) for column, count in features.isna().sum().items()
        },
        "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "data_scope": "stratified training partition only",
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    _save_target_distribution(target, output_dir)
    _save_numeric_distributions(features, output_dir)
    _save_categorical_distributions(features, output_dir)
    _save_numeric_correlation(features, output_dir)
    logger.info("EDA pipeline completed; reports saved to %s.", output_dir)
    return {
        "summary": summary_path,
        "numeric_summary": numeric_summary_path,
        "categorical_frequencies": categorical_frequency_path,
        "missing_values": missing_values_path,
    }
