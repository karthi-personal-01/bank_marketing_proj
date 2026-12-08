from pathlib import Path

import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_COLUMNS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)
from src.data_loader import load_raw_data, validate_schema
from src.utils.exceptions import DataCleaningError
from src.utils.logger import get_logger

logger = get_logger()


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Clean one dataset without splitting the target or fitting transforms."""
    validate_schema(data)
    cleaned = data.copy()

    for column in CATEGORICAL_COLUMNS:
        values = cleaned[column].astype("string").str.strip().str.lower()
        cleaned[column] = values.replace({"": pd.NA, "?": pd.NA})

    target = cleaned[TARGET_COLUMN].astype("string").str.strip().str.lower()
    if target.isna().any() or not target.isin({"yes", "no"}).all():
        logger.error("Target column contains missing or invalid values.")
        raise DataCleaningError("Target column must contain only 'yes' or 'no'.")
    cleaned[TARGET_COLUMN] = target

    for column in NUMERIC_COLUMNS:
        original = cleaned[column].replace({"": pd.NA, "?": pd.NA})
        converted = pd.to_numeric(original, errors="coerce")
        invalid_values = original.notna() & converted.isna()
        if invalid_values.any():
            logger.error("Numeric column contains invalid values (column=%s).", column)
            raise DataCleaningError(
                f"Numeric column contains invalid values: {column}"
            )
        cleaned[column] = converted

    cleaned = cleaned.drop(columns=list(LEAKAGE_COLUMNS))
    return cleaned


def save_clean_dataset(
    data: pd.DataFrame,
    output_path: Path = PROCESSED_DATA_PATH,
) -> Path:
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(output_path, sep=";", index=False)
    except OSError as exc:
        logger.error(
            "Cleaned dataset could not be saved (path=%s, error_type=%s).",
            output_path,
            type(exc).__name__,
        )
        raise DataCleaningError(
            f"Cleaned dataset could not be saved: {output_path}"
        ) from exc
    return output_path


def run_preprocessing(
    input_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> Path:
    cleaned = clean_dataset(load_raw_data(input_path))
    return save_clean_dataset(cleaned, output_path)