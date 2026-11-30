"""Streamlit dashboard for F1 Race Intelligence.

Run from the project root:
    streamlit run app/dashboard.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from f1_analysis.analysis.driver_performance import (
    compare_teammates,
    compute_driver_pace_metrics,
)
from f1_analysis.analysis.pitstop_analysis import (
    analyze_undercut,
    compute_pit_stop_summary,
    strategy_vs_result,
)
from f1_analysis.analysis.race_dynamics import compute_net_position_changes
from f1_analysis.analysis.team_performance import (
    compute_constructor_pace_ranking,
    compute_constructor_points_summary,
    compute_season_constructor_points,
)
from f1_analysis.analysis.tyre_analysis import (
    compute_compound_degradation,
    compute_driver_stint_summary,
)
from f1_analysis.config import RAW_DATA_DIR
from f1_analysis.data.api_client import DataFetchError
from f1_analysis.data.data_loader import F1DataLoader, load_race_data
from f1_analysis.visualization.charts import (
    create_interactive_gap_chart,
    create_season_points_chart,
    plot_constructor_pace,
    plot_driver_pace_distributions,
    plot_pit_stop_times,
    plot_position_progression,
    plot_tyre_degradation,
)

st.set_page_config(page_title="F1 Race Intelligence | UNIMI", layout="wide")
st.title("F1 Race Intelligence")
st.caption(
    "Box, Box - Formula 1 Race Analytics | Master's in Data Science, University of Milan (UNIMI)"
)


@st.cache_data(show_spinner=False)
def get_calendar(year):
    """Load and cache the season calendar."""
    return F1DataLoader().load_season_calendar(year)


@st.cache_data(show_spinner=False)
def get_race(year, round_num):
    """Load and cache all cleaned tables for one race."""
    return load_race_data(year, round_num)


@st.cache_data(show_spinner=False)
def get_season_points(year, rounds):
    """Calculate and cache cumulative team points across rounds."""
    return compute_season_constructor_points(F1DataLoader(), year, list(rounds))


def cached_rounds_on_disk(year):
    """Find which rounds of a season already have cached results in data/raw."""
    prefix = f"jolpica_{year}_round_"
    suffix = "_results.json"
    rounds = []
    for path in RAW_DATA_DIR.glob(f"{prefix}*{suffix}"):
        num = path.name[len(prefix) : -len(suffix)]
        if num.isdigit():
            rounds.append(int(num))
    return tuple(sorted(rounds))


# Sidebar controls
st.sidebar.header("Grand Prix Selection")
selected_year = st.sidebar.selectbox("Season", [2024, 2023], index=0)

try:
    calendar_df = get_calendar(selected_year)
except DataFetchError:
    calendar_df = pd.DataFrame()

if not calendar_df.empty:
    round_options = calendar_df["round"].tolist()
    labels = {
        int(r["round"]): f"R{int(r['round']):02d} - {r['race_name']}"
        for _, r in calendar_df.iterrows()
    }
    selected_round = st.sidebar.selectbox(
        "Grand Prix",
        options=round_options,
        index=0,
        format_func=lambda r: labels.get(r, f"Round {r}"),
    )
else:
    selected_round = st.sidebar.number_input("Round Number", min_value=1, max_value=24, value=1)

use_fuel_corrected = st.sidebar.checkbox("Apply Fuel-Load Correction", value=True)
top_n = st.sidebar.slider("Drivers shown in plots", min_value=5, max_value=20, value=10)

try:
    info, df_results, df_laps, df_pitstops = get_race(int(selected_year), int(selected_round))
except DataFetchError as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

if df_results.empty or df_laps.empty:
    st.warning("No race data found for the selected round.")
    st.stop()

tab_overview, tab_driver, tab_tyre, tab_pit, tab_dynamics, tab_teams = st.tabs([
    "Race Overview",
    "Driver Pace",
    "Tyre Degradation",
    "Pit Strategy",
    "Race Dynamics",
    "Constructors",
])

with tab_overview:
    st.subheader(f"{selected_year} {info.get('race_name', '')} ({info.get('circuit', '')})")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Race Winner", df_results.iloc[0]["driver_name"])
    col2.metric("Winning Team", df_results.iloc[0]["constructor_name"])
    col3.metric("Race Distance", f"{int(df_laps['lap_number'].max())} laps")
    col4.metric("Representative Laps", f"{df_laps['is_valid_representative_lap'].mean():.1%}")

    res_cols = [
        "position",
        "driver_name",
        "driver_code",
        "constructor_name",
        "grid",
        "laps",
        "status",
        "points",
        "fastest_lap_time_str",
    ]
    st.dataframe(df_results[res_cols], width="stretch", hide_index=True)

with tab_driver:
    st.subheader("Driver Pace Distribution & Consistency")
    fig_pace = plot_driver_pace_distributions(df_laps, top_n, use_fuel_corrected)
    st.pyplot(fig_pace)
    plt.close(fig_pace)

    pace_metrics = compute_driver_pace_metrics(df_laps, use_fuel_corrected)
    st.dataframe(pace_metrics.round(3), width="stretch", hide_index=True)

    st.subheader("Teammate Head-to-Head Comparison")
    teammates = compare_teammates(df_laps, df_results, use_fuel_corrected)
    st.dataframe(teammates.round(4), width="stretch", hide_index=True)

with tab_tyre:
    st.subheader("Within-Stint Tyre Degradation")
    deg_summary = compute_compound_degradation(df_laps, use_fuel_corrected)
    if not deg_summary.empty:
        st.dataframe(deg_summary.round(4), width="stretch", hide_index=True)
        fig_deg = plot_tyre_degradation(df_laps, use_fuel_corrected)
        st.pyplot(fig_deg)
        plt.close(fig_deg)

    st.subheader("Individual Driver Stint Summary")
    stints_df = compute_driver_stint_summary(df_laps, use_fuel_corrected)
    st.dataframe(stints_df.round(3), width="stretch", hide_index=True)

with tab_pit:
    st.subheader("Pit-Lane Time & Strategy Summary")
    if not df_pitstops.empty:
        pit_summary = compute_pit_stop_summary(df_pitstops, df_results)
        fig_pit = plot_pit_stop_times(pit_summary)
        st.pyplot(fig_pit)
        plt.close(fig_pit)
        st.dataframe(pit_summary.round(3), width="stretch", hide_index=True)

        st.subheader("Strategy vs. Finishing Position")
        st.dataframe(
            strategy_vs_result(df_pitstops, df_results, df_laps),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Undercut Evaluation")
        drivers_list = df_results["driver_id"].tolist()
        c1, c2, c3 = st.columns(3)
        attacker = c1.selectbox("Attacker (pitted earlier)", drivers_list, index=1)
        defender = c2.selectbox("Defender (pitted later)", drivers_list, index=0)
        stop_num = c3.number_input("Stop Number", min_value=1, max_value=5, value=1)
        uc = analyze_undercut(df_laps, df_pitstops, attacker, defender, int(stop_num))

        if uc["undercut_worked"] is None:
            st.info("Select an attacker who pitted on an earlier lap than the defender.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pit Laps", f"L{uc['attacker_pit_lap']} vs L{uc['defender_pit_lap']}")
            m2.metric("Gap Before Stop", f"{uc['gap_before_sec']:+.3f} s")
            m3.metric("Gap After Stop", f"{uc['gap_after_sec']:+.3f} s")
            m4.metric("Net Time Gain", f"{uc['net_gain_sec']:+.3f} s")

with tab_dynamics:
    st.subheader("Lap-by-Lap Track Position Chart")
    fig_pos = plot_position_progression(df_laps, top_n=top_n)
    st.pyplot(fig_pos)
    plt.close(fig_pos)

    st.subheader("Interactive Gap to Race Leader")
    st.plotly_chart(create_interactive_gap_chart(df_laps, top_n=min(top_n, 10)), width="stretch")

    st.subheader("Net Positions Gained / Lost vs. Starting Grid")
    st.dataframe(compute_net_position_changes(df_results), width="stretch", hide_index=True)

with tab_teams:
    st.subheader("Constructor Race Pace Ranking")
    team_pace = compute_constructor_pace_ranking(df_laps, df_results, use_fuel_corrected)
    fig_team = plot_constructor_pace(team_pace)
    st.pyplot(fig_team)
    plt.close(fig_team)
    st.dataframe(team_pace.round(3), width="stretch", hide_index=True)

    st.subheader("Race Points Summary by Constructor")
    st.dataframe(compute_constructor_points_summary(df_results), width="stretch", hide_index=True)

    st.subheader("Multi-Round Constructor Points Trend")
    rounds = cached_rounds_on_disk(int(selected_year))
    if len(rounds) >= 2:
        season_pts = get_season_points(int(selected_year), rounds)
        st.plotly_chart(create_season_points_chart(season_pts), width="stretch")
