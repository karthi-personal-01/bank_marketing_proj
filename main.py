import time

from src.pipelines.data_pipeline import run_data_pipeline
from src.pipelines.training_pipeline import run_training_pipeline
from src.utils.logger import get_logger


def main() -> None:
    started = time.perf_counter()
    logger = get_logger()
    try:
        logger.info("Project execution started.")
        cleaned_data = run_data_pipeline()
        summary = run_training_pipeline(cleaned_data)
    except Exception:
        logger.exception("Project execution failed.")
        raise

    logger.info("Total project execution time: %.1f seconds.", time.perf_counter() - started)
    print(f"Best model selected by cross-validation F1: {summary['best_model']}")
    print(f"Model comparison: {summary['comparison_path']}")
    print(f"Best model summary: {summary['summary_path']}")
    print(f"EDA reports: {summary['eda_outputs']['summary'].parent}")


if __name__ == "__main__":
    main()