import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config import ERROR_LOG_PATH


def get_logger() -> logging.Logger:
    logger = logging.getLogger("bank_marketing")
    logger.setLevel(logging.ERROR)
    logger.propagate = False

    log_path = ERROR_LOG_PATH.resolve()
    has_project_file_handler = any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in logger.handlers
    )
    if not has_project_file_handler:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_path,
            maxBytes=1_000_000,
            backupCount=2,
            encoding="utf-8",
        )
        handler.setLevel(logging.ERROR)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        logger.addHandler(handler)

    return logger