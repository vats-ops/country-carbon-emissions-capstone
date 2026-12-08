
from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset paths
RAW_DATA_PATH = RAW_DATA_DIR / "owid_co2.csv"
DATA_PATH = PROCESSED_DATA_DIR / "carbon_emissions.csv"

# Output directories
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"

# Automatically create output folders
for folder in [
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    LOGS_DIR,
    REPORTS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)
