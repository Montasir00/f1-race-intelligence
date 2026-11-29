"""Project paths, API endpoints, constants, and color palettes."""

from pathlib import Path

# src/f1_analysis/config.py -> parents[2] is the project root folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
OPENF1_BASE_URL = "https://api.openf1.org/v1"

DEFAULT_TIMEOUT = 25
JOLPICA_PAGE_LIMIT = 100  # Jolpica returns at most 100 rows per request
JOLPICA_PAGE_DELAY = 0.3  # short pause between pages to avoid rate limits

# Fuel correction parameters (~0.03 s/kg, assuming 100 kg start fuel load)
FUEL_EFFECT_SEC_PER_KG = 0.03
START_FUEL_KG = 100.0

# Laps slower than (driver median * 1.07) are flagged as slow/non-representative
SLOW_LAP_THRESHOLD_FACTOR = 1.07

# Pit stops longer than (2x race median) are flagged as anomalous (red flags, repairs)
PIT_OUTLIER_FACTOR = 2.0

COMPOUND_COLORS = {
    "SOFT": "#FF1801",
    "MEDIUM": "#FFD700",
    "HARD": "#F0F0F0",
    "INTERMEDIATE": "#39B54A",
    "WET": "#0067AD",
    "UNKNOWN": "#808080",
}

CONSTRUCTOR_COLORS = {
    "red bull": "#3671C6",
    "ferrari": "#E80020",
    "mercedes": "#27F4D2",
    "mclaren": "#FF8000",
    "aston martin": "#229971",
    "alpine": "#0093CC",
    "williams": "#64C4FF",
    "alphatauri": "#5E8FAA",
    "rb f1": "#6692FF",
    "alfa romeo": "#C92D4B",
    "sauber": "#52E252",
    "haas": "#B6BABD",
}
