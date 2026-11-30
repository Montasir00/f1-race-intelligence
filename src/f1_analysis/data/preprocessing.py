"""Data cleaning, fuel correction, and tyre stint merging."""

import numpy as np
import pandas as pd

from f1_analysis.config import (
    FUEL_EFFECT_SEC_PER_KG,
    SLOW_LAP_THRESHOLD_FACTOR,
    START_FUEL_KG,
)


def pick_lap_time_column(df, use_fuel_corrected):
    """Return 'fuel_corrected_lap_sec' if requested and available, else 'lap_time_sec'."""
    if use_fuel_corrected and "fuel_corrected_lap_sec" in df.columns:
        return "fuel_corrected_lap_sec"
    return "lap_time_sec"


def flag_pit_laps(df_laps, df_pitstops):
    """Mark pit entry laps (is_pit_in_lap) and pit exit laps (is_pit_out_lap)."""
    df = df_laps.copy()
    if df_pitstops is None or df_pitstops.empty:
        df["is_pit_in_lap"] = False
        df["is_pit_out_lap"] = False
        return df

    in_pairs = set(zip(df_pitstops["driver_id"], df_pitstops["lap"]))
    out_pairs = {(driver, lap + 1) for driver, lap in in_pairs}
    lap_pairs = list(zip(df["driver_id"], df["lap_number"]))

    df["is_pit_in_lap"] = [pair in in_pairs for pair in lap_pairs]
    df["is_pit_out_lap"] = [pair in out_pairs for pair in lap_pairs]
    return df


def clean_lap_times(df_laps, threshold_factor=SLOW_LAP_THRESHOLD_FACTOR):
    """Flag Lap 1, pit laps, and slow laps (>1.07x driver median) without dropping rows."""
    df = df_laps.copy()
    reason = pd.Series(pd.NA, index=df.index, dtype="object")

    reason[df["lap_time_sec"].isna()] = "missing_time"
    reason[reason.isna() & (df["lap_number"] == 1)] = "first_lap"

    if "is_pit_in_lap" in df.columns:
        reason[reason.isna() & df["is_pit_in_lap"]] = "pit_in_lap"
    if "is_pit_out_lap" in df.columns:
        reason[reason.isna() & df["is_pit_out_lap"]] = "pit_out_lap"

    # Compare remaining laps against each driver's median lap time
    valid_so_far = reason.isna()
    medians = df[valid_so_far].groupby("driver_id")["lap_time_sec"].median()
    cutoff = df["driver_id"].map(medians) * threshold_factor
    reason[valid_so_far & (df["lap_time_sec"] > cutoff)] = "slow_lap"

    df["exclusion_reason"] = reason
    df["is_valid_representative_lap"] = reason.isna()
    return df


def apply_fuel_correction(df_laps):
    """Add fuel_corrected_lap_sec normalized to Lap-1 fuel load."""
    df = df_laps.copy()
    total_laps = int(df["lap_number"].max())
    correction_per_lap = (FUEL_EFFECT_SEC_PER_KG * START_FUEL_KG) / total_laps
    df["fuel_corrected_lap_sec"] = (
        df["lap_time_sec"] + (df["lap_number"] - 1) * correction_per_lap
    )
    return df


def merge_laps_with_stints(df_laps, df_stints, df_results):
    """Join OpenF1 tyre compound, stint_number, and tyre_age onto Jolpica laps."""
    df = df_laps.copy()
    if df_stints.empty or df_results.empty:
        df["compound"] = np.nan
        df["stint_number"] = np.nan
        df["tyre_age"] = np.nan
        return df

    # Map Jolpica driver_id to OpenF1 driver_number using the race results table
    num_map = df_results.set_index("driver_id")["driver_number"]
    df["driver_number"] = df["driver_id"].map(num_map)

    stints = df_stints.copy()
    stints["lap_end"] = stints["lap_end"].fillna(df["lap_number"].max())
    stints["tyre_age_at_start"] = stints["tyre_age_at_start"].fillna(0)

    merged = df.merge(stints, on="driver_number", how="left")
    in_stint = (merged["lap_number"] >= merged["lap_start"]) & (
        merged["lap_number"] <= merged["lap_end"]
    )
    matched = merged[in_stint].copy()
    matched = matched.sort_values("stint_number").drop_duplicates(
        subset=["driver_id", "lap_number"], keep="last"
    )
    matched["tyre_age"] = (
        matched["tyre_age_at_start"] + (matched["lap_number"] - matched["lap_start"]) + 1
    )

    keep_cols = ["driver_id", "lap_number", "compound", "stint_number", "tyre_age"]
    return df.merge(matched[keep_cols], on=["driver_id", "lap_number"], how="left")
