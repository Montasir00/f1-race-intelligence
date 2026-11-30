"""Driver pace statistics and teammate comparisons."""

import numpy as np
import pandas as pd
from scipy import stats

from f1_analysis.data.preprocessing import pick_lap_time_column


def compute_driver_pace_metrics(df_laps, use_fuel_corrected=False):
    """Calculate mean, median, std, IQR, and fastest lap for each driver."""
    col = pick_lap_time_column(df_laps, use_fuel_corrected)
    laps = df_laps[df_laps["is_valid_representative_lap"]].dropna(subset=[col])
    if laps.empty:
        return pd.DataFrame()

    grouped = laps.groupby("driver_id")[col]
    summary = pd.DataFrame({
        "total_laps": df_laps.groupby("driver_id").size(),
        "representative_laps": grouped.count(),
        "mean_lap_sec": grouped.mean(),
        "median_lap_sec": grouped.median(),
        "std_lap_sec": grouped.std(ddof=1),
        "iqr_lap_sec": grouped.quantile(0.75) - grouped.quantile(0.25),
        "fastest_lap_sec": grouped.min(),
    }).reset_index()

    summary = summary.sort_values("median_lap_sec").reset_index(drop=True)
    summary["gap_to_fastest_sec"] = (
        summary["median_lap_sec"] - summary["median_lap_sec"].iloc[0]
    )
    return summary


def compare_teammates(df_laps, df_results, use_fuel_corrected=False):
    """Compare teammates in each team using median pace, Welch's t-test, and Mann-Whitney U."""
    col = pick_lap_time_column(df_laps, use_fuel_corrected)
    laps = df_laps[df_laps["is_valid_representative_lap"]]

    rows = []
    for team_name, team in df_results.groupby("constructor_name"):
        drivers = team.sort_values("position")["driver_id"].tolist()
        if len(drivers) < 2:
            continue
        d1, d2 = drivers[0], drivers[1]
        t1 = laps[laps["driver_id"] == d1][col].dropna().to_numpy()
        t2 = laps[laps["driver_id"] == d2][col].dropna().to_numpy()
        if len(t1) < 5 or len(t2) < 5:
            continue

        _, p_t = stats.ttest_ind(t1, t2, equal_var=False)
        _, p_mw = stats.mannwhitneyu(t1, t2, alternative="two-sided")
        delta = float(np.median(t1) - np.median(t2))
        rows.append({
            "constructor_name": team_name,
            "driver_1": d1,
            "driver_2": d2,
            "driver_1_median_sec": float(np.median(t1)),
            "driver_2_median_sec": float(np.median(t2)),
            "delta_sec": delta,
            "faster_driver": d1 if delta < 0 else d2,
            "welch_t_p_value": float(p_t),
            "mannwhitney_p_value": float(p_mw),
        })
    return pd.DataFrame(rows)
