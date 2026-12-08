from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bank_clean.csv"
ERROR_LOG_PATH = PROJECT_ROOT / "logs" / "error.log"
TRAINING_LOG_PATH = PROJECT_ROOT / "logs" / "training.log"
RUN_HISTORY_DIR = PROJECT_ROOT / "logs" / "run_history"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
EDA_RESULTS_DIR = RESULTS_DIR / "eda"

TARGET_COLUMN = "y"
LEAKAGE_COLUMNS = ("duration",)

NUMERIC_COLUMNS = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
)

CATEGORICAL_COLUMNS = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
)

EXPECTED_COLUMNS = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    TARGET_COLUMN,
)