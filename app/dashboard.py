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
from f1_analysis.data.data_loader import F1DataLoader
from f1_analysis.pipeline import RaceDataset, build_race_dataset
from f1_analysis.visualization.charts import (
    create_interactive_gap_chart,
    create_season_points_chart,
    plot_constructor_pace,
    plot_driver_pace_distributions,
    plot_pit_stop_times,
    plot_position_progression,
    plot_tyre_degradation,
)

st.set_page_config(
    page_title="F1 Race Intelligence | UNIMI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("F1 Race Intelligence")
st.caption(
    "Box, Box - Formula 1 Race Analytics | Master's in Data Science, University of Milan (UNIMI)"
)


@st.cache_data(show_spinner=False)
def cached_calendar(year: int) -> pd.DataFrame:
    """Load and cache the season calendar.

    Args:
        year: Season year.

    Returns:
        DataFrame with race rounds for the season.
    """
    return F1DataLoader().load_season_calendar(year)


@st.cache_data(show_spinner=False)
def cached_race_dataset(year: int, round_num: int) -> RaceDataset:
    """Load and cache all cleaned tables for a single race.

    Args:
        year: Season year.
        round_num: Race round number.

    Returns:
        RaceDataset for the selected race.
    """
    return build_race_dataset(year, round_num)


@st.cache_data(show_spinner=False)
def cached_season_points(year: int, rounds: tuple[int, ...]) -> pd.DataFrame:
    """Calculate and cache cumulative team points across rounds.

    Args:
        year: Season year.
        rounds: Tuple of round numbers.

    Returns:
        DataFrame of cumulative constructor points.
    """
    return compute_season_constructor_points(F1DataLoader(), year, list(rounds))


def available_cached_rounds(year: int) -> tuple[int, ...]:
    """Return sorted round numbers that already have cached race results on disk.

    Args:
        year: Season year.

    Returns:
        Tuple of cached round numbers for the season.
    """
    prefix = f"jolpica_{year}_round_"
    suffix = "_results.json"
    rounds = []
    for path in RAW_DATA_DIR.glob(f"{prefix}*{suffix}"):
        middle = path.name[len(prefix) : -len(suffix)]
        if middle.isdigit():
            rounds.append(int(middle))
    return tuple(sorted(rounds))


# Sidebar controls
st.sidebar.header("Grand Prix Selection")
selected_year = st.sidebar.selectbox("Season", [2024, 2023], index=0)

try:
    calendar_df = cached_calendar(selected_year)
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

use_fuel_corrected = st.sidebar.checkbox(
    "Apply Fuel-Load Correction",
    value=True,
    help=(
        "Adds back an estimated ~0.03 s/kg fuel mass effect across the race distance "
        "so that lap-time trends reflect tyre wear rather than car weight reduction."
    ),
)
top_n = st.sidebar.slider("Drivers shown in plots", min_value=5, max_value=20, value=10)

# Load race data
try:
    with st.spinner("Loading race dataset (using local cache if available)..."):
        ds = cached_race_dataset(int(selected_year), int(selected_round))
except DataFetchError as exc:
    st.error(
        f"Could not load data for Season {selected_year}, Round {selected_round}: {exc}\n\n"
        f"Run `python scripts/download_data.py --year {selected_year} --rounds {selected_round}` "
        "when connected to the internet to cache this race locally."
    )
    st.stop()

df_results = ds.results
df_laps = ds.laps
df_pitstops = ds.pitstops

if df_results.empty or df_laps.empty:
    st.warning(
        f"No race classification or lap timing data found for {selected_year} Round {selected_round}."
    )
    st.stop()

for note in ds.notes:
    st.info(note)

race_title = ds.info.get("race_name", f"Round {selected_round}")
circuit_name = ds.info.get("circuit", "")

tab_overview, tab_driver, tab_tyre, tab_pit, tab_dynamics, tab_teams = st.tabs([
    "Race Overview",
    "Driver Pace",
    "Tyre Degradation",
    "Pit Strategy",
    "Race Dynamics",
    "Constructors",
])

with tab_overview:
    st.subheader(f"{selected_year} {race_title} ({circuit_name})")
    col1, col2, col3, col4 = st.columns(4)
    winner = df_results.iloc[0]["driver_name"]
    winner_team = df_results.iloc[0]["constructor_name"]
    total_laps = int(df_laps["lap_number"].max())
    rep_ratio = df_laps["is_valid_representative_lap"].mean()

    col1.metric("Race Winner", winner)
    col2.metric("Winning Team", winner_team)
    col3.metric("Race Distance", f"{total_laps} laps")
    col4.metric("Representative Laps", f"{rep_ratio:.1%}")

    st.dataframe(
        df_results[
            [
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
        ],
        width="stretch",
        hide_index=True,
    )

    with st.expander("Data Cleaning Breakdown (Excluded Laps by Reason)"):
        reasons = (
            df_laps["exclusion_reason"]
            .fillna("representative")
            .value_counts()
            .rename_axis("category")
            .reset_index(name="lap_count")
        )
        st.dataframe(reasons, width="stretch", hide_index=True)

with tab_driver:
    st.subheader("Driver Pace Distribution & Consistency")
    st.markdown(
        "- **Median & IQR ($Q_{75} - Q_{25}$)** are robust to traffic and single-lap mistakes.\n"
        "- **Standard Deviation ($s$)** measures lap-to-lap variability on representative laps."
    )

    fig_pace = plot_driver_pace_distributions(
        df_laps, top_n=top_n, use_fuel_corrected=use_fuel_corrected
    )
    st.pyplot(fig_pace)
    plt.close(fig_pace)

    pace_metrics = compute_driver_pace_metrics(df_laps, use_fuel_corrected=use_fuel_corrected)
    st.dataframe(pace_metrics.round(3), width="stretch", hide_index=True)

    st.subheader("Teammate Head-to-Head Comparison")
    st.caption(
        "Note: Welch's t-test and Mann-Whitney U test treat laps as independent observations. "
        "Because consecutive laps are autocorrelated and strategies can differ, treat p-values "
        "as descriptive indicators rather than strict causal proof."
    )
    teammates = compare_teammates(df_laps, df_results, use_fuel_corrected=use_fuel_corrected)
    if not teammates.empty:
        teammates_display = teammates.copy()
        num_cols = ["driver_1_median_sec", "driver_2_median_sec", "delta_sec"]
        teammates_display[num_cols] = teammates_display[num_cols].round(3)
        p_cols = ["welch_t_p_value", "mannwhitney_p_value"]
        teammates_display[p_cols] = teammates_display[p_cols].round(4)
        st.dataframe(teammates_display, width="stretch", hide_index=True)
    else:
        st.info("Insufficient representative laps for teammate comparison.")

with tab_tyre:
    st.subheader("Within-Stint Tyre Degradation Modeling")
    st.markdown(
        r"""
        To prevent faster cars on harder tyres from biasing compound comparisons (Simpson's paradox),
        degradation is estimated **within each stint** by demeaning lap time and tyre age per driver-stint:
        $$y_{i} - \bar{y}_{s} = \beta \, (a_{i} - \bar{a}_{s}) + \varepsilon_{i}$$
        where $\beta$ is the average time lost (in seconds) per extra lap of tyre age.
        """
    )

    deg_summary = compute_compound_degradation(df_laps, use_fuel_corrected=use_fuel_corrected)
    if not deg_summary.empty:
        st.dataframe(deg_summary.round(4), width="stretch", hide_index=True)
        fig_deg = plot_tyre_degradation(df_laps, use_fuel_corrected=use_fuel_corrected)
        st.pyplot(fig_deg)
        plt.close(fig_deg)
    else:
        st.info("No tyre compound stint data available for this race.")

    st.subheader("Individual Driver Stint Summary")
    stint_summary = compute_driver_stint_summary(df_laps, use_fuel_corrected=use_fuel_corrected)
    if not stint_summary.empty:
        st.dataframe(stint_summary.round(3), width="stretch", hide_index=True)

with tab_pit:
    st.subheader("Pit-Lane Time & Stint Strategy Summary")
    st.caption(
        "Jolpica reports total pit-lane transit time (pit entry to pit exit), not stationary jack time. "
        "Stops exceeding 2x the race median (e.g. red-flag periods or wing repairs) are flagged as anomalous."
    )
    if not df_pitstops.empty:
        pit_summary = compute_pit_stop_summary(df_pitstops, df_results)
        fig_pit = plot_pit_stop_times(pit_summary)
        st.pyplot(fig_pit)
        plt.close(fig_pit)
        st.dataframe(pit_summary.round(3), width="stretch", hide_index=True)

        st.subheader("Observed Strategy vs. Classification")
        strat_df = strategy_vs_result(df_pitstops, df_results, df_laps)
        st.dataframe(strat_df, width="stretch", hide_index=True)

        st.subheader("Undercut Evaluation (Observed Pit Sequence)")
        drivers_list = df_results["driver_id"].tolist()
        if len(drivers_list) >= 2:
            c1, c2, c3 = st.columns(3)
            attacker = c1.selectbox(
                "Attacker (pitted earlier)",
                drivers_list,
                index=min(1, len(drivers_list) - 1),
            )
            defender = c2.selectbox("Defender (pitted later)", drivers_list, index=0)
            stop_num = c3.number_input("Stop Number", min_value=1, max_value=5, value=1)
            uc = analyze_undercut(df_laps, df_pitstops, attacker, defender, int(stop_num))

            if uc["undercut_worked"] is None:
                a_lap = uc["attacker_pit_lap"]
                d_lap = uc["defender_pit_lap"]
                if pd.notna(a_lap) and pd.notna(d_lap) and a_lap >= d_lap:
                    st.info(
                        f"On stop {int(stop_num)}, {attacker} pitted on lap {int(a_lap)} "
                        f"while {defender} pitted on lap {int(d_lap)}. "
                        "Select an attacker who pitted on an earlier lap than the defender."
                    )
                else:
                    st.info("No valid undercut comparison available for this pair and stop number.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Pit Laps (Attacker / Defender)",
                    f"L{int(uc['attacker_pit_lap'])} vs L{int(uc['defender_pit_lap'])}",
                )
                m2.metric("Gap Before Stop", f"{uc['gap_before_sec']:+.3f} s")
                m3.metric("Gap After Stop", f"{uc['gap_after_sec']:+.3f} s")
                m4.metric(
                    "Net Time Gain",
                    f"{uc['net_gain_sec']:+.3f} s",
                    delta="Position gained" if uc["undercut_worked"] else "No overtake",
                )
    else:
        st.info("No pit-stop records found for this race.")

with tab_dynamics:
    st.subheader("Lap-by-Lap Track Position Chart")
    fig_pos = plot_position_progression(df_laps, top_n=top_n)
    st.pyplot(fig_pos)
    plt.close(fig_pos)

    st.subheader("Interactive Gap to Race Leader")
    fig_gap = create_interactive_gap_chart(df_laps, top_n=min(top_n, 10))
    st.plotly_chart(fig_gap, width="stretch")

    st.subheader("Net Positions Gained / Lost vs. Starting Grid")
    net_pos = compute_net_position_changes(df_results)
    st.dataframe(net_pos, width="stretch", hide_index=True)

with tab_teams:
    st.subheader("Constructor Race Pace Ranking")
    team_pace = compute_constructor_pace_ranking(
        df_laps, df_results, use_fuel_corrected=use_fuel_corrected
    )
    if not team_pace.empty:
        fig_team = plot_constructor_pace(team_pace)
        st.pyplot(fig_team)
        plt.close(fig_team)
        st.dataframe(team_pace.round(3), width="stretch", hide_index=True)

    st.subheader("Race Points Summary by Constructor")
    team_points = compute_constructor_points_summary(df_results)
    st.dataframe(team_points, width="stretch", hide_index=True)

    st.subheader("Multi-Round Constructor Points Trend")
    cached_rounds = available_cached_rounds(int(selected_year))
    if int(selected_round) not in cached_rounds:
        cached_rounds = tuple(sorted((*cached_rounds, int(selected_round))))
    if len(cached_rounds) >= 2:
        try:
            season_pts = cached_season_points(int(selected_year), cached_rounds)
            if not season_pts.empty:
                st.plotly_chart(create_season_points_chart(season_pts), width="stretch")
        except DataFetchError:
            st.info("Could not load multi-round constructor trend.")
    else:
        st.info("Cache at least 2 rounds of this season to view the multi-round points trend.")
