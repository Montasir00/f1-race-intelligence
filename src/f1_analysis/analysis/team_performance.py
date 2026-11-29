"""Module E — constructor (team) pace and points analytics."""

import logging

import pandas as pd

from f1_analysis.data.data_loader import F1DataLoader
from f1_analysis.utils.validation import pace_column, representative_laps, require_columns

logger = logging.getLogger(__name__)


def compute_constructor_pace_ranking(
    df_laps: pd.DataFrame,
    df_results: pd.DataFrame,
    use_fuel_corrected: bool = True,
) -> pd.DataFrame:
    """Rank constructors by the median representative lap time across both team drivers.

    Args:
        df_laps: Lap DataFrame containing ``['driver_id', 'lap_time_sec']``.
        df_results: Race classification DataFrame with ``['driver_id', 'constructor_id',
            'constructor_name']``.
        use_fuel_corrected: If True, rank teams using ``fuel_corrected_lap_sec``.

    Returns:
        DataFrame sorted by ``median_lap_sec`` ascending with columns
        ``['constructor_id', 'constructor_name', 'representative_laps',
        'median_lap_sec', 'mean_lap_sec', 'std_lap_sec', 'iqr_lap_sec',
        'gap_to_fastest_sec']``.
    """
    require_columns(df_laps, ["driver_id", "lap_time_sec"], "df_laps")
    if df_laps.empty or df_results.empty:
        return pd.DataFrame()
    col = pace_column(df_laps, use_fuel_corrected)
    team_cols = ["driver_id", "constructor_id", "constructor_name"]
    laps = representative_laps(df_laps).merge(df_results[team_cols], on="driver_id", how="inner")
    laps = laps.dropna(subset=[col])
    if laps.empty:
        return pd.DataFrame()

    g = laps.groupby(["constructor_id", "constructor_name"])[col]
    out = (
        pd.DataFrame({
            "representative_laps": g.count(),
            "median_lap_sec": g.median(),
            "mean_lap_sec": g.mean(),
            "std_lap_sec": g.std(ddof=1),
            "iqr_lap_sec": g.quantile(0.75) - g.quantile(0.25),
        })
        .reset_index()
        .sort_values("median_lap_sec")
        .reset_index(drop=True)
    )
    out["gap_to_fastest_sec"] = out["median_lap_sec"] - out["median_lap_sec"].iloc[0]
    return out


def compute_constructor_points_summary(df_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize total points, best finishing position, and top-10 finishes per team.

    Args:
        df_results: Race classification DataFrame with ``['constructor_id',
            'constructor_name', 'points', 'position']``.

    Returns:
        DataFrame sorted by ``total_points`` descending and ``best_finish`` ascending.
    """
    req = ["constructor_id", "constructor_name", "points", "position"]
    require_columns(df_results, req, "df_results")
    if df_results.empty:
        return pd.DataFrame()
    g = df_results.groupby(["constructor_id", "constructor_name"])
    out = pd.DataFrame({
        "total_points": g["points"].sum(),
        "best_finish": g["position"].min(),
        "drivers_in_top10": g["position"].apply(lambda s: int((s <= 10).sum())),
    }).reset_index()
    out["double_top10_finish"] = out["drivers_in_top10"] == 2
    return out.sort_values(
        ["total_points", "best_finish"],
        ascending=[False, True],
    ).reset_index(drop=True)


def compute_season_constructor_points(
    loader: F1DataLoader,
    year: int,
    rounds: list[int],
) -> pd.DataFrame:
    """Compute cumulative constructor points across multiple Grand Prix rounds.

    Note: Sums Sunday Grand Prix classification points (sprint points are excluded).

    Args:
        loader: ``F1DataLoader`` instance used to load each round's race results.
        year: Formula 1 season year.
        rounds: Ordered list of round numbers to aggregate.

    Returns:
        Long-format DataFrame with columns ``['constructor_name', 'points',
        'round', 'cumulative_points']``.
    """
    frames = []
    for rnd in rounds:
        res = loader.load_race_results(year, rnd)
        if res.empty:
            logger.warning("No results for %s round %s - skipped", year, rnd)
            continue
        pts = res.groupby("constructor_name")["points"].sum().reset_index()
        pts["round"] = rnd
        frames.append(pts)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values(["constructor_name", "round"])
    df["cumulative_points"] = df.groupby("constructor_name")["points"].cumsum()
    return df.reset_index(drop=True)
