"""Module D — race dynamics: position progression, leader gaps, and grid changes."""

import logging

import pandas as pd

from f1_analysis.utils.validation import require_columns

logger = logging.getLogger(__name__)


def compute_position_progression(df_laps: pd.DataFrame) -> pd.DataFrame:
    """Create a lap-by-driver pivot table of track positions.

    Args:
        df_laps: Lap DataFrame containing ``['lap_number', 'driver_id', 'position']``.

    Returns:
        DataFrame indexed by ``lap_number`` with one column per ``driver_id`` and
        track position (1–20) as values.
    """
    require_columns(df_laps, ["lap_number", "driver_id", "position"], "df_laps")
    valid = df_laps.dropna(subset=["position"])
    return valid.pivot_table(
        index="lap_number",
        columns="driver_id",
        values="position",
        aggfunc="first",
    )


def compute_net_position_changes(df_results: pd.DataFrame) -> pd.DataFrame:
    """Compute positions gained or lost from the starting grid to final classification.

    Pit-lane starters have ``grid == 0`` in Jolpica; they are preserved, flagged via
    ``pit_lane_start``, and assigned an ``effective_grid`` equal to the starter count.
    Retirements are flagged via ``finished = False``.

    Args:
        df_results: Race classification DataFrame with ``['driver_id', 'grid',
            'position', 'status']``.

    Returns:
        DataFrame sorted by ``positions_gained`` descending.
    """
    require_columns(df_results, ["driver_id", "grid", "position", "status"], "df_results")
    df = df_results.dropna(subset=["position", "grid"]).copy()
    df["pit_lane_start"] = df["grid"] == 0
    df["effective_grid"] = df["grid"].where(~df["pit_lane_start"], len(df))
    status = df["status"].fillna("")
    df["finished"] = status.isin(["Finished", "Lapped"]) | status.str.startswith("+")
    df["positions_gained"] = df["effective_grid"] - df["position"]
    cols = [
        "driver_id",
        "driver_name",
        "constructor_name",
        "grid",
        "pit_lane_start",
        "effective_grid",
        "position",
        "finished",
        "status",
        "positions_gained",
    ]
    out_cols = [c for c in cols if c in df.columns]
    return df[out_cols].sort_values("positions_gained", ascending=False).reset_index(drop=True)


def compute_gap_to_leader(df_laps: pd.DataFrame) -> pd.DataFrame:
    """Compute cumulative elapsed race time and time gap to the race leader on every lap.

    If a driver has a missing lap time, subsequent cumulative times propagate ``NaN``
    (``skipna=False``) rather than understating the driver's elapsed time.

    Args:
        df_laps: Lap DataFrame containing ``['lap_number', 'driver_id', 'lap_time_sec']``.

    Returns:
        Copy of ``df_laps`` sorted by ``['driver_id', 'lap_number']`` with
        ``elapsed_time_sec`` and ``gap_to_leader_sec`` columns added.
    """
    require_columns(df_laps, ["lap_number", "driver_id", "lap_time_sec"], "df_laps")
    df = df_laps.sort_values(["driver_id", "lap_number"]).copy()
    df["elapsed_time_sec"] = df.groupby("driver_id")["lap_time_sec"].transform(
        lambda s: s.cumsum(skipna=False)
    )
    leader = df.groupby("lap_number")["elapsed_time_sec"].transform("min")
    df["gap_to_leader_sec"] = df["elapsed_time_sec"] - leader
    return df
