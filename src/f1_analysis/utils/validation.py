"""Helper functions to check DataFrame columns and filter valid laps."""

from collections.abc import Iterable

import pandas as pd

VALID_LAP_COL = "is_valid_representative_lap"


def require_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    name: str = "DataFrame",
) -> None:
    """Check that required columns exist in a DataFrame.

    Args:
        df: DataFrame to check.
        columns: Required column names.
        name: Name shown in the error message if a column is missing.

    Returns:
        None.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def representative_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Return only valid representative laps if the flag column exists.

    Args:
        df: Lap DataFrame.

    Returns:
        Filtered copy of the DataFrame.
    """
    if VALID_LAP_COL in df.columns:
        return df[df[VALID_LAP_COL].astype(bool)].copy()
    return df.copy()


def pace_column(df: pd.DataFrame, use_fuel_corrected: bool) -> str:
    """Pick the fuel-corrected or raw lap time column name.

    Args:
        df: Lap DataFrame.
        use_fuel_corrected: Whether to use fuel-corrected lap times.

    Returns:
        Column name string.
    """
    if use_fuel_corrected and "fuel_corrected_lap_sec" in df.columns:
        return "fuel_corrected_lap_sec"
    return "lap_time_sec"
