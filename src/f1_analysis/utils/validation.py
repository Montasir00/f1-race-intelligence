"""Validation helpers shared by the analysis and visualization modules."""

from collections.abc import Iterable

import pandas as pd

VALID_LAP_COL = "is_valid_representative_lap"


def require_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    name: str = "DataFrame",
) -> None:
    """Raise a clear ValueError if any required column is missing.

    Args:
        df: DataFrame to validate.
        columns: Column names that must be present in ``df``.
        name: Human-readable table name used in the error message.

    Returns:
        None.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def representative_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to representative racing laps when the validity column is present.

    Args:
        df: Lap-level DataFrame, optionally containing ``is_valid_representative_lap``.

    Returns:
        Copy of ``df`` restricted to valid representative laps, or a full copy if
        the validity flag column has not been added yet.
    """
    if VALID_LAP_COL in df.columns:
        return df[df[VALID_LAP_COL].astype(bool)].copy()
    return df.copy()


def pace_column(df: pd.DataFrame, use_fuel_corrected: bool) -> str:
    """Select the lap-time column to analyze, falling back to raw lap times.

    Args:
        df: Lap-level DataFrame.
        use_fuel_corrected: Whether fuel-corrected lap times are requested.

    Returns:
        Name of the target lap-time column (``'fuel_corrected_lap_sec'`` or
        ``'lap_time_sec'``).
    """
    if use_fuel_corrected and "fuel_corrected_lap_sec" in df.columns:
        return "fuel_corrected_lap_sec"
    return "lap_time_sec"
