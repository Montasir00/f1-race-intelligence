"""Cleaning and feature engineering for lap-level timing and stint data.

Pipeline order used by the notebook and dashboard:
    flag_pit_laps -> clean_lap_times -> apply_fuel_correction -> merge_laps_with_stints
"""

import logging

import numpy as np
import pandas as pd

from f1_analysis.config import (
    FUEL_EFFECT_SEC_PER_KG,
    SLOW_LAP_THRESHOLD_FACTOR,
    START_FUEL_KG,
)
from f1_analysis.utils.validation import require_columns

logger = logging.getLogger(__name__)


def flag_pit_laps(df_laps: pd.DataFrame, df_pitstops: pd.DataFrame) -> pd.DataFrame:
    """Add boolean columns ``is_pit_in_lap`` and ``is_pit_out_lap``.

    Jolpica logs a pit stop on the lap the driver enters the pit lane (in-lap);
    the subsequent lap begins from the pit exit (out-lap). Both are non-representative
    of normal racing pace.

    Args:
        df_laps: Lap timing DataFrame with ``['driver_id', 'lap_number']``.
        df_pitstops: Pit-stop DataFrame with ``['driver_id', 'lap']``.

    Returns:
        Copy of ``df_laps`` with boolean columns ``is_pit_in_lap`` and ``is_pit_out_lap``.
    """
    require_columns(df_laps, ["driver_id", "lap_number"], "df_laps")
    df = df_laps.copy()
    if df_pitstops is None or df_pitstops.empty:
        df["is_pit_in_lap"] = False
        df["is_pit_out_lap"] = False
        return df

    stops = df_pitstops.dropna(subset=["driver_id", "lap"])
    in_keys = set(zip(stops["driver_id"], stops["lap"].astype(int)))
    out_keys = {(d, lap + 1) for d, lap in in_keys}
    keys = list(zip(df["driver_id"], df["lap_number"]))
    df["is_pit_in_lap"] = [k in in_keys for k in keys]
    df["is_pit_out_lap"] = [k in out_keys for k in keys]
    return df


def clean_lap_times(
    df_laps: pd.DataFrame,
    threshold_factor: float = SLOW_LAP_THRESHOLD_FACTOR,
    exclude_first_lap: bool = True,
) -> pd.DataFrame:
    """Flag non-representative laps without deleting any rows from the dataset.

    A lap is tagged with an ``exclusion_reason`` when it is:
      * missing or non-positive (``'missing_time'``),
      * lap 1 from a standing start (``'first_lap'``),
      * a pit entry or exit lap (``'pit_in_lap'``, ``'pit_out_lap'``),
      * slower than ``threshold_factor`` times the driver's median candidate lap
        (``'slow_lap'``, acting as a proxy for Safety Car / VSC / yellow flags).

    Args:
        df_laps: Lap DataFrame with ``['driver_id', 'lap_number', 'lap_time_sec']``.
        threshold_factor: Multiplier above a driver's median lap time used to flag slow laps.
        exclude_first_lap: Whether to mark Lap 1 as non-representative.

    Returns:
        Copy of ``df_laps`` with ``exclusion_reason`` and boolean
        ``is_valid_representative_lap`` columns added.
    """
    require_columns(df_laps, ["driver_id", "lap_number", "lap_time_sec"], "df_laps")
    df = df_laps.copy()
    reason = pd.Series(pd.NA, index=df.index, dtype="object")

    missing = df["lap_time_sec"].isna() | (df["lap_time_sec"] <= 0)
    reason[missing] = "missing_time"

    if exclude_first_lap:
        reason[reason.isna() & (df["lap_number"] == 1)] = "first_lap"

    pit_cols = (("is_pit_in_lap", "pit_in_lap"), ("is_pit_out_lap", "pit_out_lap"))
    for col, label in pit_cols:
        if col in df.columns:
            reason[reason.isna() & df[col].astype(bool)] = label

    candidate = reason.isna()
    medians = df.loc[candidate].groupby("driver_id")["lap_time_sec"].median()
    cutoff = df["driver_id"].map(medians) * threshold_factor
    reason[candidate & (df["lap_time_sec"] > cutoff)] = "slow_lap"

    df["exclusion_reason"] = reason
    df["is_valid_representative_lap"] = reason.isna()
    return df


def apply_fuel_correction(
    df_laps: pd.DataFrame,
    total_race_laps: int | None = None,
    fuel_effect_sec_per_kg: float = FUEL_EFFECT_SEC_PER_KG,
    start_fuel_kg: float = START_FUEL_KG,
) -> pd.DataFrame:
    """Add ``fuel_corrected_lap_sec`` normalized to the lap-1 fuel load.

    Model:
        burn_per_lap   = start_fuel_kg / total_race_laps        [kg/lap]
        correction     = fuel_effect_sec_per_kg * burn_per_lap  [s/lap]
        corrected_time = raw_time + (lap_number - 1) * correction

    Args:
        df_laps: Lap DataFrame containing ``['lap_number', 'lap_time_sec']``.
        total_race_laps: Total scheduled race distance in laps (defaults to max ``lap_number``).
        fuel_effect_sec_per_kg: Lap-time penalty per kg of fuel mass (default 0.03 s/kg).
        start_fuel_kg: Assumed starting fuel mass in kg (default 100.0 kg).

    Returns:
        Copy of ``df_laps`` with ``fuel_corrected_lap_sec`` column added.

    Raises:
        ValueError: If ``total_race_laps`` is non-positive.
    """
    require_columns(df_laps, ["lap_number", "lap_time_sec"], "df_laps")
    df = df_laps.copy()
    if df.empty:
        df["fuel_corrected_lap_sec"] = np.nan
        return df
    if total_race_laps is None:
        total_race_laps = int(df["lap_number"].max())
    if total_race_laps <= 0:
        raise ValueError("total_race_laps must be positive")

    correction_per_lap = fuel_effect_sec_per_kg * start_fuel_kg / total_race_laps
    df["fuel_corrected_lap_sec"] = (
        df["lap_time_sec"] + (df["lap_number"] - 1) * correction_per_lap
    )
    df.attrs["fuel_correction_sec_per_lap"] = correction_per_lap
    return df


def merge_laps_with_stints(
    df_laps: pd.DataFrame,
    df_stints: pd.DataFrame,
    df_results: pd.DataFrame,
) -> pd.DataFrame:
    """Join OpenF1 tyre stints onto Jolpica lap timings using driver racing numbers.

    Jolpica identifies drivers by ``driver_id`` and OpenF1 by ``driver_number``;
    ``df_results`` bridges the two keys. Laps without matching stint data retain
    ``NaN`` rather than invented compound labels.

    Args:
        df_laps: Lap DataFrame with ``['driver_id', 'lap_number']``.
        df_stints: OpenF1 stints DataFrame with ``['driver_number', 'stint_number',
            'compound', 'tyre_age_at_start', 'lap_start', 'lap_end']``.
        df_results: Race classification DataFrame with ``['driver_id', 'driver_number']``.

    Returns:
        Copy of ``df_laps`` enriched with ``['compound', 'stint_number', 'tyre_age']``.
    """
    require_columns(df_laps, ["driver_id", "lap_number"], "df_laps")
    df = df_laps.copy()
    df["_row"] = np.arange(len(df))

    if df_stints is None or df_stints.empty or df_results is None or df_results.empty:
        logger.warning("No stint data: compound and tyre_age left as NaN")
        df["compound"], df["stint_number"], df["tyre_age"] = np.nan, np.nan, np.nan
        return df.drop(columns="_row")

    valid_res = df_results.dropna(subset=["driver_number"])
    mapping = valid_res.set_index("driver_id")["driver_number"]
    df["driver_number"] = df["driver_id"].map(mapping)

    stints = df_stints.copy()
    stints["lap_end"] = stints["lap_end"].fillna(df["lap_number"].max())
    stints["tyre_age_at_start"] = stints["tyre_age_at_start"].fillna(0)

    joined = df[["_row", "driver_number", "lap_number"]].merge(
        stints,
        on="driver_number",
        how="inner",
    )
    in_range = (joined["lap_number"] >= joined["lap_start"]) & (
        joined["lap_number"] <= joined["lap_end"]
    )
    joined = joined[in_range]
    joined = joined.sort_values("stint_number").drop_duplicates("_row", keep="last")
    joined["tyre_age"] = (
        joined["tyre_age_at_start"] + (joined["lap_number"] - joined["lap_start"]) + 1
    )

    stint_cols = ["_row", "compound", "stint_number", "tyre_age"]
    df = df.merge(joined[stint_cols], on="_row", how="left")
    n_unmatched = int(df["compound"].isna().sum())
    if n_unmatched:
        logger.info("%d laps did not match any stint", n_unmatched)
    return df.drop(columns="_row")
