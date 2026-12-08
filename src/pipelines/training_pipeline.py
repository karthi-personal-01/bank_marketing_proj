from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.pipelines.eda_pipeline import run_eda_pipeline
from src.train import RANDOM_STATE, run_training, split_features_target
from src.utils.logger import get_logger

logger = get_logger()


def split_training_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    features, target = split_features_target(data)
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )


def run_training_pipeline(data: pd.DataFrame) -> dict[str, Any]:
    logger.info("Training pipeline started.")
    x_train, x_test, y_train, y_test = split_training_data(data)
    logger.info(
        "Stratified split completed; train rows=%d, test rows=%d.",
        len(x_train),
        len(x_test),
    )

    eda_outputs = run_eda_pipeline(x_train, y_train)
    logger.info("Training preprocessing and tuning pipeline started.")
    training_summary = run_training(x_train, x_test, y_train, y_test)
    training_summary["eda_outputs"] = eda_outputs
    logger.info("Training pipeline completed; best model=%s.", training_summary["best_model"])
    return training_summary
