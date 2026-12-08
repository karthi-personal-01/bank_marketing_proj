import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config import ERROR_LOG_PATH, RUN_HISTORY_DIR, TRAINING_LOG_PATH


def get_logger() -> logging.Logger:
    logger = logging.getLogger("bank_marketing")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log_paths = (
        (TRAINING_LOG_PATH, logging.INFO),
        (ERROR_LOG_PATH, logging.ERROR),
        (RUN_HISTORY_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log", logging.INFO),
    )
    existing_paths = {
        Path(handler.baseFilename).resolve()
        for handler in logger.handlers
        if isinstance(handler, logging.FileHandler)
    }
    for path, level in log_paths:
        resolved_path = path.resolve()
        if resolved_path in existing_paths:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path,
            maxBytes=1_000_000,
            backupCount=2,
            encoding="utf-8",
        )
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger