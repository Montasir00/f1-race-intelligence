"""Track position progression, gap to race leader, and grid-to-finish changes."""


def compute_position_progression(df_laps):
    """Build a pivot table of driver positions for every lap."""
    return df_laps.pivot_table(
        index="lap_number",
        columns="driver_id",
        values="position",
        aggfunc="first",
    )


def compute_net_position_changes(df_results):
    """Calculate positions gained or lost compared to the starting grid."""
    df = df_results.dropna(subset=["position", "grid"]).copy()
    # In Jolpica, grid == 0 means the driver started from the pit lane
    df["effective_grid"] = df["grid"].replace(0, len(df))
    df["positions_gained"] = df["effective_grid"] - df["position"]
    cols = [
        "driver_id",
        "driver_name",
        "constructor_name",
        "grid",
        "position",
        "status",
        "positions_gained",
    ]
    return df[cols].sort_values("positions_gained", ascending=False).reset_index(drop=True)


def compute_gap_to_leader(df_laps):
    """Calculate cumulative elapsed race time and time gap to the leader on each lap."""
    df = df_laps.sort_values(["driver_id", "lap_number"]).copy()
    df["elapsed_time_sec"] = df.groupby("driver_id")["lap_time_sec"].cumsum()
    leader_time = df.groupby("lap_number")["elapsed_time_sec"].transform("min")
    df["gap_to_leader_sec"] = df["elapsed_time_sec"] - leader_time
    return df
