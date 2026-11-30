"""Plotting functions using Matplotlib, Seaborn, and Plotly."""

import os
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib

# Use Agg backend outside Jupyter so Tkinter does not hang inside Streamlit threads
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import seaborn as sns

from f1_analysis.analysis.race_dynamics import compute_gap_to_leader
from f1_analysis.config import COMPOUND_COLORS, CONSTRUCTOR_COLORS

sns.set_theme(style="whitegrid")


def team_color(constructor_name):
    """Return the hex color for a team name (or grey if not found)."""
    name = str(constructor_name).lower()
    for key, color in CONSTRUCTOR_COLORS.items():
        if key in name:
            return color
    return "#888888"


def _pick_col(df, use_fuel_corrected):
    """Pick the fuel-corrected or raw lap time column."""
    if use_fuel_corrected and "fuel_corrected_lap_sec" in df.columns:
        return "fuel_corrected_lap_sec"
    return "lap_time_sec"


def plot_driver_pace_distributions(df_laps, top_n=10, use_fuel_corrected=False):
    """Draw boxplots and individual lap points for the top_n fastest drivers."""
    col = _pick_col(df_laps, use_fuel_corrected)
    laps = df_laps[df_laps["is_valid_representative_lap"]].dropna(subset=[col])
    order = laps.groupby("driver_id")[col].median().nsmallest(top_n).index.tolist()
    data = laps[laps["driver_id"].isin(order)]

    fig, ax = plt.subplots(figsize=(12, 6))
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
    ax.set_title(f"Lap-time distribution (top {len(order)} drivers by median pace)")
    ax.set_xlabel("Driver")
    ax.set_ylabel("Lap time (s)")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig


def plot_tyre_degradation(df_laps, use_fuel_corrected=True):
    """Plot lap time vs. tyre age colored by compound with linear trend lines."""
    col = _pick_col(df_laps, use_fuel_corrected)
    laps = df_laps[df_laps["is_valid_representative_lap"]].dropna(
        subset=[col, "tyre_age", "compound"]
    )
    laps = laps[laps["compound"] != "UNKNOWN"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for compound, g in laps.groupby("compound"):
        color = COMPOUND_COLORS.get(compound, "#808080")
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
    ax.set_xlabel("Tyre age (laps completed on set)")
    ax.set_ylabel("Lap time (s)")
    ax.legend(title="Compound")
    fig.tight_layout()
    return fig


def plot_position_progression(df_laps, top_n=10):
    """Plot lap-by-lap track position for the top_n finishers."""
    last = df_laps.sort_values("lap_number").groupby("driver_id").tail(1)
    drivers = last.sort_values(["lap_number", "position"], ascending=[False, True]).head(top_n)[
        "driver_id"
    ]

    fig, ax = plt.subplots(figsize=(13, 7))
    palette = sns.color_palette("tab20", n_colors=len(drivers))
    for color, driver in zip(palette, drivers):
        d = df_laps[df_laps["driver_id"] == driver].sort_values("lap_number")
        ax.plot(d["lap_number"], d["position"], label=driver, color=color, linewidth=2)

    max_pos = int(df_laps["position"].max())
    ax.set_ylim(max_pos + 0.5, 0.5)  # P1 at the top
    ax.set_yticks(range(1, max_pos + 1))
    ax.set_title("Position by lap")
    ax.set_xlabel("Lap")
    ax.set_ylabel("Position")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", title="Driver")
    fig.tight_layout()
    return fig


def plot_pit_stop_times(pit_summary):
    """Plot horizontal bars of median pit-lane time per driver."""
    data = pit_summary.dropna(subset=["median_pit_lane_sec"]).sort_values("median_pit_lane_sec")
    colors = [team_color(c) for c in data["constructor_name"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(data["driver_id"], data["median_pit_lane_sec"], color=colors, edgecolor="black")
    ax.invert_yaxis()
    ax.set_xlim(
        data["median_pit_lane_sec"].min() * 0.95,
        data["median_pit_lane_sec"].max() * 1.02,
    )
    ax.set_title("Median pit-lane time per driver (entry to exit)")
    ax.set_xlabel("Pit-lane time (s)")
    fig.tight_layout()
    return fig


def plot_constructor_pace(team_pace):
    """Plot each constructor's median lap gap to the fastest team."""
    data = team_pace.sort_values("gap_to_fastest_sec")
    colors = [team_color(c) for c in data["constructor_name"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(data["constructor_name"], data["gap_to_fastest_sec"], color=colors, edgecolor="black")
    ax.invert_yaxis()
    ax.set_title("Constructor race pace: gap to fastest team (median lap)")
    ax.set_xlabel("Gap (s)")
    fig.tight_layout()
    return fig


def create_interactive_gap_chart(df_laps, top_n=8):
    """Create an interactive Plotly chart of time gap to the race leader."""
    gaps = compute_gap_to_leader(df_laps)
    last_lap = gaps.groupby("driver_id")["lap_number"].max()
    final = gaps[gaps["lap_number"] == gaps["driver_id"].map(last_lap)]
    drivers = final.sort_values(["lap_number", "position"], ascending=[False, True]).head(top_n)[
        "driver_id"
    ]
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


def create_season_points_chart(season_points):
    """Create an interactive Plotly line chart of cumulative team points over rounds."""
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
        title="Constructor points over the season",
        template="plotly_white",
    )
