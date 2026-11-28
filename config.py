from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_SOURCE_DIR = PROJECT_ROOT / "data-source"
SPLIT_NAMES = ("training", "validation", "testing")

# Height of the rectified plate for each layout (see notebook 01). Both are
# chosen so that characters come out about 27 px high.
ONE_ROW_PLATE_HEIGHT = 48  # car plates
TWO_ROW_PLATE_HEIGHT = 76  # motorcycle plates

# Plates with width / height below this have two rows. Measured ratios are
# 0.95-1.80 for motorcycle plates and 2.18-4.20 for car plates.
TWO_ROW_MAX_ASPECT = 2.0

# Vehicle types skipped when loading samples. Empty: all plates are used.
EXCLUDED_VEHICLE_TYPES: tuple[str, ...] = ()
