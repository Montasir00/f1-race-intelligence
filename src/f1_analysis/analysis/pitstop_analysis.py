"""Pit stop duration summaries, strategy tables, and undercut calculations."""

import numpy as np
import pandas as pd

from f1_analysis.config import PIT_OUTLIER_FACTOR


def compute_pit_stop_summary(df_pitstops, df_results=None):
    """Summarize pit stop counts and pit-lane times per driver."""
    if df_pitstops.empty:
        return pd.DataFrame()

    df = df_pitstops.copy()
    median_time = df["pit_lane_time_sec"].median()
    df["is_anomalous"] = df["pit_lane_time_sec"] > (PIT_OUTLIER_FACTOR * median_time)
    normal = df[~df["is_anomalous"]]

    summary = df.groupby("driver_id").agg(
        total_stops=("stop_number", "count"),
        pit_laps=("lap", list),
    )
    timing = normal.groupby("driver_id")["pit_lane_time_sec"].agg(
        fastest_pit_lane_sec="min",
        median_pit_lane_sec="median",
        total_pit_lane_sec="sum",
    )
    summary = summary.join(timing).reset_index()

    if df_results is not None and not df_results.empty:
        cols = ["driver_id", "driver_name", "constructor_name", "position"]
        summary = summary.merge(df_results[cols], on="driver_id", how="left")
    return summary.sort_values("median_pit_lane_sec").reset_index(drop=True)


def strategy_vs_result(df_pitstops, df_results, df_laps):
    """Combine grid position, finishing position, stop count, and compound sequence."""
    stops = df_pitstops.groupby("driver_id").size().rename("n_stops")
    cols = ["driver_id", "driver_name", "constructor_name", "grid", "position", "status"]
    out = df_results[cols].merge(stops, left_on="driver_id", right_index=True, how="left")
    out["n_stops"] = out["n_stops"].fillna(0).astype(int)

    if "compound" in df_laps.columns:
        seq = (
            df_laps.dropna(subset=["stint_number"])
            .sort_values("stint_number")
            .groupby(["driver_id", "stint_number"])["compound"]
            .first()
            .groupby("driver_id")
            .agg(lambda s: " -> ".join(s.astype(str)))
            .rename("compound_sequence")
        )
        out = out.merge(seq, left_on="driver_id", right_index=True, how="left")
    return out.sort_values("position").reset_index(drop=True)


def analyze_undercut(df_laps, df_pitstops, attacker, defender, stop_number=1):
    """Compare time gap between two drivers before and after a pit stop cycle."""
    result = {
        "attacker": attacker,
        "defender": defender,
        "attacker_pit_lap": np.nan,
        "defender_pit_lap": np.nan,
        "gap_before_sec": np.nan,
        "gap_after_sec": np.nan,
        "net_gain_sec": np.nan,
        "undercut_worked": None,
    }
    stops = df_pitstops[df_pitstops["stop_number"] == stop_number].set_index("driver_id")["lap"]
    if attacker not in stops or defender not in stops:
        return result

    a_lap, d_lap = int(stops[attacker]), int(stops[defender])
    result["attacker_pit_lap"] = a_lap
    result["defender_pit_lap"] = d_lap
    if a_lap >= d_lap:
        return result

    pair = df_laps[df_laps["driver_id"].isin([attacker, defender])].sort_values("lap_number")
    elapsed = pair.pivot(index="lap_number", columns="driver_id", values="lap_time_sec").cumsum()
    before, after = a_lap - 1, d_lap + 1
    if before not in elapsed.index or after not in elapsed.index:
        return result

    gap_before = float(elapsed.loc[before, attacker] - elapsed.loc[before, defender])
    gap_after = float(elapsed.loc[after, attacker] - elapsed.loc[after, defender])
    result["gap_before_sec"] = gap_before
    result["gap_after_sec"] = gap_after
    result["net_gain_sec"] = gap_before - gap_after
    result["undercut_worked"] = bool(gap_before > 0 and gap_after < 0)
    return result
