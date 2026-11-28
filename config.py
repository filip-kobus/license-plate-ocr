from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_SOURCE_DIR = PROJECT_ROOT / "data-source"
DATA_DIR = PROJECT_ROOT / "data"
SPLIT_NAMES = ("training", "validation", "testing")

DEFAULT_PLATE_HEIGHT = 48

# Vehicle types skipped when preparing crops (two-row motorcycle plates).
EXCLUDED_VEHICLE_TYPES = ("motorcycle",)
