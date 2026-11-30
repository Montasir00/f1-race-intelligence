"""Project paths, API URLs, constants, and color palettes."""

from pathlib import Path

# Project folders (config.py is in src/f1_analysis/, so parents[2] is the root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
OPENF1_BASE_URL = "https://api.openf1.org/v1"

DEFAULT_TIMEOUT = 20
JOLPICA_PAGE_LIMIT = 100

# Fuel burn approximation: ~0.03 s per kg, with a 100 kg starting fuel load
FUEL_EFFECT_SEC_PER_KG = 0.03
START_FUEL_KG = 100.0

# Thresholds for flagging slow laps and unusual pit stops
SLOW_LAP_THRESHOLD_FACTOR = 1.07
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
