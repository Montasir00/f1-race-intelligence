"""Constructor pace rankings, race points, and multi-round points trends."""

import pandas as pd


def compute_constructor_pace_ranking(df_laps, df_results, use_fuel_corrected=True):
    """Rank teams by median lap time across both of their drivers."""
    col = (
        "fuel_corrected_lap_sec"
        if use_fuel_corrected and "fuel_corrected_lap_sec" in df_laps.columns
        else "lap_time_sec"
    )
    team_cols = ["driver_id", "constructor_id", "constructor_name"]
    laps = df_laps[df_laps["is_valid_representative_lap"]].merge(
        df_results[team_cols], on="driver_id", how="inner"
    )
    laps = laps.dropna(subset=[col])
    if laps.empty:
        return pd.DataFrame()

    g = laps.groupby("constructor_name")[col]
    out = pd.DataFrame({
        "representative_laps": g.count(),
        "median_lap_sec": g.median(),
        "mean_lap_sec": g.mean(),
        "std_lap_sec": g.std(ddof=1),
        "iqr_lap_sec": g.quantile(0.75) - g.quantile(0.25),
    }).reset_index()

    out = out.sort_values("median_lap_sec").reset_index(drop=True)
    out["gap_to_fastest_sec"] = out["median_lap_sec"] - out["median_lap_sec"].iloc[0]
    return out


def compute_constructor_points_summary(df_results):
    """Summarize total points and best finishing position for each team in a race."""
    g = df_results.groupby("constructor_name")
    out = pd.DataFrame({
        "total_points": g["points"].sum(),
        "best_finish": g["position"].min(),
        "drivers_in_top10": g["position"].apply(lambda s: int((s <= 10).sum())),
    }).reset_index()
    return out.sort_values(
        ["total_points", "best_finish"], ascending=[False, True]
    ).reset_index(drop=True)


def compute_season_constructor_points(loader, year, rounds):
    """Calculate cumulative team points across a list of rounds."""
    frames = []
    for rnd in rounds:
        res = loader.load_race_results(year, rnd)
        if res.empty:
            continue
        pts = res.groupby("constructor_name")["points"].sum().reset_index()
        pts["round"] = rnd
        frames.append(pts)
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).sort_values(["constructor_name", "round"])
    df["cumulative_points"] = df.groupby("constructor_name")["points"].cumsum()
    return df.reset_index(drop=True)
