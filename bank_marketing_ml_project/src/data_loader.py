from pathlib import Path

import pandas as pd

from src.config import EXPECTED_COLUMNS, RAW_DATA_PATH
from src.utils.exceptions import DataLoadError, DataValidationError
from src.utils.logger import get_logger

logger = get_logger()


def validate_schema(data: pd.DataFrame) -> None:
    if data.columns.duplicated().any():
        logger.error("Dataset schema is invalid: duplicate column names.")
        raise DataValidationError("Dataset contains duplicate column names.")

    expected = set(EXPECTED_COLUMNS)
    actual = set(data.columns)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        logger.error(
            "Dataset schema mismatch; missing columns=%s; unexpected columns=%s.",
            missing,
            unexpected,
        )
        raise DataValidationError(
            "Dataset columns do not match the expected bank-marketing schema."
        )

    if data.empty:
        logger.error("Dataset is empty.")
        raise DataValidationError("Dataset is empty.")


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    try:
        data = pd.read_csv(path, sep=";")
    except FileNotFoundError as exc:
        logger.error(
            "Dataset file not found (path=%s, error_type=%s).",
            path,
            type(exc).__name__,
        )
        raise DataLoadError(f"Dataset file not found: {path}") from exc
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        logger.error(
            "Dataset could not be read (path=%s, error_type=%s).",
            path,
            type(exc).__name__,
        )
        raise DataLoadError("Dataset could not be read.") from exc

    validate_schema(data)
    return data