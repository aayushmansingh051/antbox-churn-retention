from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RAW_EXCEL_PATH = DATA_DIR / "online+retail+ii" / "online_retail_II.xlsx"

# Non-overlapping out-of-time cutoffs predicting the NEXT 90 days
CUTOFF_DATES = [
    "2010-12-01",
    "2011-03-01",
    "2011-06-01",
    "2011-09-01",
]
HORIZON_DAYS = 90
LOOKBACK_DAYS = 365

DEFAULT_COST = 15.0
DEFAULT_MARGIN = 0.30
DEFAULT_SAVE_RATE = 0.25
DEFAULT_BUDGET_FRAC = 0.10