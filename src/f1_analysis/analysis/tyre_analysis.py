"""Tyre degradation linear regression across compounds and driver stints."""

import numpy as np
import pandas as pd
from scipy import stats


def _pick_col(df, use_fuel_corrected):
    """Return fuel_corrected_lap_sec if requested and available, else lap_time_sec."""
    if use_fuel_corrected and "fuel_corrected_lap_sec" in df.columns:
        return "fuel_corrected_lap_sec"
    return "lap_time_sec"


def compute_compound_degradation(df_laps, use_fuel_corrected=True):
    """Estimate tyre degradation slope (seconds lost per lap) for each compound."""
    col = _pick_col(df_laps, use_fuel_corrected)
    laps = df_laps[df_laps["is_valid_representative_lap"]].copy()
    laps = laps.dropna(subset=[col, "tyre_age", "compound"])
    laps = laps[laps["compound"] != "UNKNOWN"]
    if laps.empty:
        return pd.DataFrame()

    # Keep stints with at least 5 clean laps
    keys = ["driver_id", "stint_number"]
    stint_sizes = laps.groupby(keys)[col].transform("size")
    laps = laps[stint_sizes >= 5].copy()

    # Subtract each stint's average so car speed differences do not bias the slope
    laps["y_centered"] = laps[col] - laps.groupby(keys)[col].transform("mean")
    laps["x_centered"] = laps["tyre_age"] - laps.groupby(keys)["tyre_age"].transform("mean")

    rows = []
    for compound, g in laps.groupby("compound"):
        if g["x_centered"].nunique() < 2:
            continue
        reg = stats.linregress(g["x_centered"], g["y_centered"])
        rows.append({
            "compound": compound,
            "n_stints": g.groupby(keys).ngroups,
            "n_laps": len(g),
            "median_lap_sec": float(g[col].median()),
            "max_tyre_age": int(g["tyre_age"].max()),
            "degradation_sec_per_lap": float(reg.slope),
            "r_squared": float(reg.rvalue ** 2),
            "p_value": float(reg.pvalue),
        })
    return pd.DataFrame(rows).sort_values("degradation_sec_per_lap").reset_index(drop=True)


def compute_driver_stint_summary(df_laps, use_fuel_corrected=True):
    """Summarize each driver's stints with lap range, median pace, and linear slope."""
    col = _pick_col(df_laps, use_fuel_corrected)
    all_laps = df_laps.dropna(subset=["stint_number"])
    valid_laps = all_laps[all_laps["is_valid_representative_lap"]].dropna(
        subset=[col, "tyre_age"]
    )

    rows = []
    for (driver_id, stint), g_all in all_laps.groupby(["driver_id", "stint_number"]):
        g = valid_laps[
            (valid_laps["driver_id"] == driver_id)
            & (valid_laps["stint_number"] == stint)
        ]
        slope = np.nan
        if len(g) >= 4 and g["tyre_age"].nunique() > 1:
            slope = float(stats.linregress(g["tyre_age"], g[col]).slope)

        rows.append({
            "driver_id": driver_id,
            "stint_number": int(stint),
            "compound": g_all["compound"].iloc[0],
            "start_lap": int(g_all["lap_number"].min()),
            "end_lap": int(g_all["lap_number"].max()),
            "stint_length_laps": len(g_all),
            "median_pace_sec": float(g[col].median()) if len(g) else np.nan,
            "degradation_sec_per_lap": slope,
        })
    return pd.DataFrame(rows).sort_values(["driver_id", "stint_number"]).reset_index(drop=True)
