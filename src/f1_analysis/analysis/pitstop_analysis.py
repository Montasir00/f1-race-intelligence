"""Pit stop duration summaries, strategy tables, and undercut calculations."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from f1_analysis.config import PIT_OUTLIER_FACTOR
from f1_analysis.utils.validation import require_columns

logger = logging.getLogger(__name__)


def flag_anomalous_stops(
    df_pitstops: pd.DataFrame,
    factor: float = PIT_OUTLIER_FACTOR,
) -> pd.DataFrame:
    """Flag unusually long pit stops (e.g. red flags or damage repairs).

    Args:
        df_pitstops: Pit stop DataFrame with pit_lane_time_sec.
        factor: Multiplier above the race median pit-lane time (default 2.0).

    Returns:
        Copy of df_pitstops with boolean column is_anomalous.
    """
    require_columns(df_pitstops, ["pit_lane_time_sec"], "df_pitstops")
    df = df_pitstops.copy()
    median = df["pit_lane_time_sec"].median()
    df["is_anomalous"] = df["pit_lane_time_sec"].isna() | (
        df["pit_lane_time_sec"] > factor * median
    )
    return df


def compute_pit_stop_summary(
    df_pitstops: pd.DataFrame,
    df_results: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Summarize pit stop count and pit-lane times for each driver.

    Args:
        df_pitstops: Pit stop DataFrame.
        df_results: Optional race results DataFrame to add driver and team names.

    Returns:
        DataFrame sorted by median_pit_lane_sec ascending.
    """
    if df_pitstops.empty:
        return pd.DataFrame()
    df = flag_anomalous_stops(df_pitstops)
    normal = df[~df["is_anomalous"]]

    summary = df.groupby("driver_id").agg(
        total_stops=("stop_number", "count"),
        anomalous_stops=("is_anomalous", "sum"),
        pit_laps=("lap", lambda s: sorted(s.dropna().astype(int).tolist())),
    )
    timing = normal.groupby("driver_id")["pit_lane_time_sec"].agg(
        fastest_pit_lane_sec="min",
        median_pit_lane_sec="median",
        total_pit_lane_sec="sum",
    )
    summary = summary.join(timing).reset_index()

    if df_results is not None and not df_results.empty:
        res_cols = ["driver_id", "driver_name", "constructor_name", "position"]
        summary = summary.merge(df_results[res_cols], on="driver_id", how="left")
    return summary.sort_values("median_pit_lane_sec").reset_index(drop=True)


def strategy_vs_result(
    df_pitstops: pd.DataFrame,
    df_results: pd.DataFrame,
    df_laps_with_stints: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine grid position, finish position, number of stops, and compound sequence.

    Args:
        df_pitstops: Pit stop DataFrame.
        df_results: Race results DataFrame.
        df_laps_with_stints: Optional lap DataFrame with stint and compound columns.

    Returns:
        DataFrame with one row per driver sorted by finishing position.
    """
    require_columns(df_results, ["driver_id", "grid", "position"], "df_results")
    if not df_pitstops.empty:
        stops = df_pitstops.groupby("driver_id").size().rename("n_stops")
    else:
        stops = pd.Series(dtype=int, name="n_stops")

    base_cols = ["driver_id", "driver_name", "constructor_name", "grid", "position", "status"]
    out = df_results[base_cols].merge(stops, left_on="driver_id", right_index=True, how="left")
    out["n_stops"] = out["n_stops"].fillna(0).astype(int)

    if df_laps_with_stints is not None and "compound" in df_laps_with_stints:
        seq = (
            df_laps_with_stints.dropna(subset=["stint_number"])
            .sort_values("stint_number")
            .groupby(["driver_id", "stint_number"])["compound"]
            .first()
            .groupby("driver_id")
            .agg(lambda s: " -> ".join(s.astype(str)))
            .rename("compound_sequence")
        )
        out = out.merge(seq, left_on="driver_id", right_index=True, how="left")
    return out.sort_values("position").reset_index(drop=True)


def analyze_undercut(
    df_laps: pd.DataFrame,
    df_pitstops: pd.DataFrame,
    attacker: str,
    defender: str,
    stop_number: int = 1,
) -> dict[str, Any]:
    """Compare time gap between two drivers before and after a pit stop cycle.

    Args:
        df_laps: Lap DataFrame with driver_id, lap_number, and lap_time_sec.
        df_pitstops: Pit stop DataFrame.
        attacker: driver_id of the car that pitted first.
        defender: driver_id of the car that pitted later.
        stop_number: Pit stop number to compare (1, 2, ...).

    Returns:
        Dictionary with pit laps, gap before, gap after, net gain, and undercut_worked.
    """
    result: dict[str, Any] = {
        "attacker": attacker,
        "defender": defender,
        "stop_number": stop_number,
        "attacker_pit_lap": np.nan,
        "defender_pit_lap": np.nan,
        "gap_before_sec": np.nan,
        "gap_after_sec": np.nan,
        "net_gain_sec": np.nan,
        "undercut_worked": None,
    }
    cycle_stops = df_pitstops[df_pitstops["stop_number"] == stop_number]
    stops = cycle_stops.set_index("driver_id")["lap"]
    if attacker not in stops or defender not in stops:
        return result
    a_lap, d_lap = int(stops[attacker]), int(stops[defender])
    result.update(attacker_pit_lap=a_lap, defender_pit_lap=d_lap)
    if a_lap >= d_lap:
        return result  # attacker must pit earlier than defender

    pair_laps = df_laps[df_laps["driver_id"].isin([attacker, defender])].sort_values("lap_number")
    elapsed = pair_laps.pivot(
        index="lap_number",
        columns="driver_id",
        values="lap_time_sec",
    ).cumsum(skipna=False)
    before, after = a_lap - 1, d_lap + 1
    if before not in elapsed.index or after not in elapsed.index:
        return result

    gap_before = elapsed.loc[before, attacker] - elapsed.loc[before, defender]
    gap_after = elapsed.loc[after, attacker] - elapsed.loc[after, defender]
    if pd.isna(gap_before) or pd.isna(gap_after):
        return result
    result.update(
        gap_before_sec=float(gap_before),
        gap_after_sec=float(gap_after),
        net_gain_sec=float(gap_before - gap_after),
        undercut_worked=bool(gap_before > 0 and gap_after < 0),
    )
    return result
