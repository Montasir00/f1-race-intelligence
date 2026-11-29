"""Charts built with Matplotlib/Seaborn (static) and Plotly (interactive).

Every function returns a Figure and never calls ``plt.show()``, so the same
code works in Jupyter (figures display inline) and in Streamlit (``st.pyplot``).
Outside an IPython/Jupyter kernel, the headless ``Agg`` backend is used so
Matplotlib never opens Tkinter GUI windows inside Streamlit worker threads.
"""

import os
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from f1_analysis.analysis.race_dynamics import compute_gap_to_leader
from f1_analysis.config import COMPOUND_COLORS, CONSTRUCTOR_COLORS
from f1_analysis.utils.validation import pace_column, representative_laps

sns.set_theme(style="whitegrid")


def team_color(constructor_name: str) -> str:
    """Resolve the broadcast hex color for a Jolpica constructor name.

    Args:
        constructor_name: Team name string (e.g. ``'Red Bull'``, ``'Ferrari'``).

    Returns:
        Hex color string (defaults to ``'#888888'`` if unrecognized).
    """
    name = str(constructor_name).lower()
    for key, color in CONSTRUCTOR_COLORS.items():
        if key in name:
            return color
    return "#888888"


def _empty_figure(message: str, figsize: tuple[int, int] = (8, 3)) -> plt.Figure:
    """Return a clean placeholder Matplotlib figure when input data is empty."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.set_axis_off()
    return fig


def _pace_label(col: str) -> str:
    """Return a human-readable y-axis label for the selected lap-time column."""
    if col == "fuel_corrected_lap_sec":
        return "Fuel-corrected lap time (s)"
    return "Lap time (s)"


def plot_driver_pace_distributions(
    df_laps: pd.DataFrame,
    top_n: int = 10,
    use_fuel_corrected: bool = False,
    figsize: tuple[int, int] = (12, 6),
) -> plt.Figure:
    """Plot box plots and jittered individual laps for the fastest ``top_n`` drivers.

    Args:
        df_laps: Lap DataFrame containing ``['driver_id', 'lap_time_sec']``.
        top_n: Number of fastest drivers (by median representative pace) to plot.
        use_fuel_corrected: If True, plot ``fuel_corrected_lap_sec``.
        figsize: Tuple of ``(width, height)`` in inches.

    Returns:
        Matplotlib ``Figure`` containing the boxplot and stripplot overlay.
    """
    col = pace_column(df_laps, use_fuel_corrected)
    laps = representative_laps(df_laps).dropna(subset=[col])
    if laps.empty:
        return _empty_figure("No representative laps available")

    order = laps.groupby("driver_id")[col].median().nsmallest(top_n).index.tolist()
    data = laps[laps["driver_id"].isin(order)]

    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=data,
        x="driver_id",
        y=col,
        order=order,
        hue="driver_id",
        palette="Blues_r",
        legend=False,
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=data,
        x="driver_id",
        y=col,
        order=order,
        color="black",
        alpha=0.3,
        size=3,
        jitter=0.2,
        ax=ax,
    )
    ax.set_title(f"Lap-time distribution, top {len(order)} drivers by median pace")
    ax.set_xlabel("Driver")
    ax.set_ylabel(_pace_label(col))
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig


def plot_tyre_degradation(
    df_laps_with_stints: pd.DataFrame,
    use_fuel_corrected: bool = True,
    figsize: tuple[int, int] = (11, 6),
) -> plt.Figure:
    """Plot lap time against tyre age colored by compound with linear trend overlays.

    Args:
        df_laps_with_stints: Stint-enriched lap DataFrame containing
            ``['compound', 'tyre_age', 'lap_time_sec']``.
        use_fuel_corrected: If True, plot ``fuel_corrected_lap_sec``.
        figsize: Tuple of ``(width, height)`` in inches.

    Returns:
        Matplotlib ``Figure`` showing scatter points and linear trendlines per compound.
    """
    col = pace_column(df_laps_with_stints, use_fuel_corrected)
    laps = representative_laps(df_laps_with_stints)
    if "compound" not in laps:
        return _empty_figure("No tyre data available")
    laps = laps.dropna(subset=[col, "tyre_age", "compound"])
    laps = laps[laps["compound"] != "UNKNOWN"]
    if laps.empty:
        return _empty_figure("No tyre data available")

    fig, ax = plt.subplots(figsize=figsize)
    for compound, g in laps.groupby("compound"):
        color = COMPOUND_COLORS.get(compound, COMPOUND_COLORS["UNKNOWN"])
        ax.scatter(
            g["tyre_age"],
            g[col],
            color=color,
            edgecolors="black",
            linewidths=0.3,
            alpha=0.6,
            s=25,
            label=f"{compound} (n={len(g)})",
        )
        if len(g) >= 5 and g["tyre_age"].nunique() > 1:
            slope, intercept = np.polyfit(g["tyre_age"], g[col], deg=1)
            xs = np.linspace(g["tyre_age"].min(), g["tyre_age"].max(), 50)
            ax.plot(xs, intercept + slope * xs, color="black", linestyle="--", linewidth=1)
            ax.plot(xs, intercept + slope * xs, color=color, linewidth=2.5, alpha=0.8)
    ax.set_title("Lap time vs. tyre age by compound")
    ax.set_xlabel("Tyre age (laps completed on the set)")
    ax.set_ylabel(_pace_label(col))
    ax.legend(title="Compound")
    fig.tight_layout()
    return fig


def plot_position_progression(
    df_laps: pd.DataFrame,
    top_n: int = 10,
    figsize: tuple[int, int] = (13, 7),
) -> plt.Figure:
    """Plot the lap-by-lap track position chart for the top ``top_n`` finishers.

    Args:
        df_laps: Lap DataFrame with ``['lap_number', 'driver_id', 'position']``.
        top_n: Number of top finishers to highlight.
        figsize: Tuple of ``(width, height)`` in inches.

    Returns:
        Matplotlib ``Figure`` with P1 positioned at the top of the y-axis.
    """
    if df_laps.empty or "position" not in df_laps:
        return _empty_figure("No position data available")
    last = df_laps.sort_values("lap_number").groupby("driver_id").tail(1)
    sorted_last = last.sort_values(["lap_number", "position"], ascending=[False, True])
    drivers = sorted_last.head(top_n)["driver_id"]

    fig, ax = plt.subplots(figsize=figsize)
    palette = sns.color_palette("tab20", n_colors=len(drivers))
    for color, driver in zip(palette, drivers):
        d = df_laps[df_laps["driver_id"] == driver].sort_values("lap_number")
        ax.plot(d["lap_number"], d["position"], label=driver, color=color, linewidth=2)
    max_pos = int(df_laps["position"].max())
    ax.set_ylim(max_pos + 0.5, 0.5)
    ax.set_yticks(range(1, max_pos + 1))
    ax.set_title("Position by lap")
    ax.set_xlabel("Lap")
    ax.set_ylabel("Position")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", title="Driver")
    fig.tight_layout()
    return fig


def plot_pit_stop_times(
    pit_summary: pd.DataFrame,
    figsize: tuple[int, int] = (11, 5),
) -> plt.Figure:
    """Plot horizontal bars of median pit-lane transit time per driver, colored by team.

    Args:
        pit_summary: Summary DataFrame returned by ``compute_pit_stop_summary``.
        figsize: Tuple of ``(width, height)`` in inches.

    Returns:
        Matplotlib ``Figure`` comparing driver median pit-lane times.
    """
    if pit_summary.empty or "median_pit_lane_sec" not in pit_summary:
        return _empty_figure("No pit-stop data available")
    data = pit_summary.dropna(subset=["median_pit_lane_sec"]).sort_values("median_pit_lane_sec")
    teams = data.get("constructor_name", pd.Series([""] * len(data)))
    colors = [team_color(c) for c in teams]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(data["driver_id"], data["median_pit_lane_sec"], color=colors, edgecolor="black")
    ax.invert_yaxis()
    min_t = data["median_pit_lane_sec"].min() * 0.95
    max_t = data["median_pit_lane_sec"].max() * 1.02
    ax.set_xlim(min_t, max_t)
    ax.set_title("Median pit-lane time per driver (entry to exit, anomalous stops excluded)")
    ax.set_xlabel("Pit-lane time (s)")
    fig.tight_layout()
    return fig


def plot_constructor_pace(
    team_pace: pd.DataFrame,
    figsize: tuple[int, int] = (11, 5),
) -> plt.Figure:
    """Plot a horizontal bar chart of each constructor's median-lap gap to the fastest team.

    Args:
        team_pace: Constructor pace DataFrame returned by ``compute_constructor_pace_ranking``.
        figsize: Tuple of ``(width, height)`` in inches.

    Returns:
        Matplotlib ``Figure`` ranking constructors by median pace gap.
    """
    if team_pace.empty:
        return _empty_figure("No constructor data available")
    data = team_pace.sort_values("gap_to_fastest_sec")
    fig, ax = plt.subplots(figsize=figsize)
    colors = [team_color(c) for c in data["constructor_name"]]
    ax.barh(data["constructor_name"], data["gap_to_fastest_sec"], color=colors, edgecolor="black")
    ax.invert_yaxis()
    ax.set_title("Constructor race pace: gap to fastest team (median representative lap)")
    ax.set_xlabel("Gap (s)")
    fig.tight_layout()
    return fig


def create_interactive_gap_chart(df_laps: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Create an interactive Plotly line chart of the cumulative time gap to the leader.

    Args:
        df_laps: Lap DataFrame containing ``['lap_number', 'driver_id', 'lap_time_sec']``.
        top_n: Number of top finishers to display.

    Returns:
        Plotly ``Figure`` with unified x-axis hover tooltips.
    """
    gaps = compute_gap_to_leader(df_laps)
    if gaps.empty:
        return go.Figure()
    last_lap = gaps.groupby("driver_id")["lap_number"].max()
    final = gaps[gaps["lap_number"] == gaps["driver_id"].map(last_lap)]
    sorted_final = final.sort_values(["lap_number", "position"], ascending=[False, True])
    drivers = sorted_final.head(top_n)["driver_id"]
    fig = px.line(
        gaps[gaps["driver_id"].isin(drivers)],
        x="lap_number",
        y="gap_to_leader_sec",
        color="driver_id",
        labels={
            "lap_number": "Lap",
            "gap_to_leader_sec": "Gap to leader (s)",
            "driver_id": "Driver",
        },
        title="Gap to race leader",
        template="plotly_white",
    )
    fig.update_layout(hovermode="x unified")
    return fig


def create_season_points_chart(season_points: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly chart of cumulative constructor points across rounds.

    Args:
        season_points: Long DataFrame returned by ``compute_season_constructor_points``.

    Returns:
        Plotly ``Figure`` showing cumulative points curves colored by constructor.
    """
    if season_points.empty:
        return go.Figure()
    teams = season_points["constructor_name"].unique()
    return px.line(
        season_points,
        x="round",
        y="cumulative_points",
        color="constructor_name",
        markers=True,
        color_discrete_map={t: team_color(t) for t in teams},
        labels={
            "round": "Round",
            "cumulative_points": "Cumulative points",
            "constructor_name": "Team",
        },
        title="Constructor points over the season (race results only)",
        template="plotly_white",
    )
