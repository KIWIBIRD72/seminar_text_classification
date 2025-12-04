from pathlib import Path
from dotenv import load_dotenv
import torch

from src.schemas.salary_log_schema import SalaryLogSchema

load_dotenv()

RAW_DATA_DIR = Path.cwd() / "data" / "raw"
PROCESSED_DATA_DIR = Path.cwd() / "data" / "processed"

TRAIN_REVIEW_DATA_CSV = RAW_DATA_DIR / "Train_rev1.csv"
TOKENIZED_DATA_CACHE_FILE = PROCESSED_DATA_DIR / "tokenized_cache.pkl"
REVERSE_INDEXED_DATA_FILE = PROCESSED_DATA_DIR / "tokens_with_reverse_index.json"

MISSING_SYMBOL = "NaN"
BATCH_SIZE = 128
EPOCHS = 5

device = "mps" if torch.backends.mps.is_available() else "cpu"
TARGET_COLUMN = SalaryLogSchema.Log1pSalary
