"""Constructor pace rankings, race points, and multi-round points trends."""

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
    """Rank teams by median lap time across both of their drivers.

    Args:
        df_laps: Lap DataFrame.
        df_results: Race results DataFrame with constructor info.
        use_fuel_corrected: If True, use fuel_corrected_lap_sec.

    Returns:
        DataFrame of team pace statistics sorted from fastest to slowest.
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
    """Summarize total points and top-10 finishes for each team in a race.

    Args:
        df_results: Race results DataFrame.

    Returns:
        DataFrame sorted by total_points descending.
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
    """Calculate cumulative team points across a list of rounds.

    Args:
        loader: F1DataLoader instance.
        year: Season year.
        rounds: List of round numbers to include.

    Returns:
        DataFrame with constructor_name, round, points, and cumulative_points.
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
