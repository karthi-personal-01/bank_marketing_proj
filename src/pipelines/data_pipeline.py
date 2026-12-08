import pandas as pd

from src.data_loader import load_raw_data
from src.preprocessing import clean_dataset, save_clean_dataset
from src.utils.logger import get_logger

logger = get_logger()


def run_data_pipeline() -> pd.DataFrame:
    logger.info("Data pipeline started.")
    raw_data = load_raw_data()
    logger.info("Raw dataset loaded; shape=%s.", raw_data.shape)
    cleaned_data = clean_dataset(raw_data)
    processed_path = save_clean_dataset(cleaned_data)
    logger.info(
        "Data pipeline completed; cleaned data saved to %s; shape=%s.",
        processed_path,
        cleaned_data.shape,
    )
    return cleaned_data
