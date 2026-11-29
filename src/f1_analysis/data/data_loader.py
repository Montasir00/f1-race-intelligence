"""Functions and class to turn raw API JSON into pandas DataFrames."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from f1_analysis.data.api_client import F1ApiClient

logger = logging.getLogger(__name__)


def time_to_seconds(time_str: str | None) -> float | None:
    """Convert a lap time string like '1:32.408' or '24.512' into seconds.

    Args:
        time_str: Time string in 'H:MM:SS.mmm', 'M:SS.mmm', or 'SS.mmm' format.

    Returns:
        Time in seconds as a float, or None if invalid.
    """
    if not time_str or not isinstance(time_str, str):
        return None
    try:
        parts = [float(p) for p in time_str.strip().split(":")]
    except ValueError:
        return None
    if len(parts) > 3:
        return None
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60.0 + part
    return seconds


def _to_int(value: Any) -> int | None:
    """Safely convert a value to int, returning None if conversion fails."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_race(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first race dictionary from a Jolpica response, or None."""
    try:
        races = raw["MRData"]["RaceTable"]["Races"]
    except (KeyError, TypeError):
        logger.error("Unexpected Jolpica JSON structure")
        return None
    return races[0] if races else None


class F1DataLoader:
    """Loads Jolpica and OpenF1 data into clean pandas DataFrames."""

    def __init__(self, api_client: F1ApiClient | None = None) -> None:
        """Create the data loader.

        Args:
            api_client: Optional F1ApiClient instance.
        """
        self.client = api_client or F1ApiClient()

    def load_season_calendar(self, year: int) -> pd.DataFrame:
        """Load the list of races for a season.

        Args:
            year: Season year.

        Returns:
            DataFrame with round, race_name, date, and country.
        """
        raw = self.client.get_season_calendar(year)
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        return pd.DataFrame([
            {
                "round": int(r["round"]),
                "race_name": r.get("raceName"),
                "date": pd.to_datetime(r.get("date")),
                "country": r.get("Circuit", {}).get("Location", {}).get("country"),
            }
            for r in races
        ])

    def load_race_info(self, year: int, round_num: int) -> dict[str, Any]:
        """Load basic info (name, date, circuit, country) for one race.

        Args:
            year: Season year.
            round_num: Race round number.

        Returns:
            Dictionary with race details, or empty dict if not found.
        """
        race = _first_race(self.client.get_race_results(year, round_num))
        if race is None:
            return {}
        return {
            "season": year,
            "round": round_num,
            "race_name": race.get("raceName"),
            "date": pd.to_datetime(race.get("date")),
            "circuit": race.get("Circuit", {}).get("circuitName"),
            "country": race.get("Circuit", {}).get("Location", {}).get("country"),
        }

    def load_race_results(self, year: int, round_num: int) -> pd.DataFrame:
        """Load the final classification table for a race.

        Args:
            year: Season year.
            round_num: Race round number.

        Returns:
            DataFrame with one row per driver (position, driver info, team, grid, points).
        """
        race = _first_race(self.client.get_race_results(year, round_num))
        if race is None:
            return pd.DataFrame()

        records = []
        for r in race.get("Results", []):
            driver = r.get("Driver", {})
            constructor = r.get("Constructor", {})
            fl_time = r.get("FastestLap", {}).get("Time", {}).get("time")
            given = driver.get("givenName", "")
            family = driver.get("familyName", "")
            records.append({
                "position": _to_int(r.get("position")),
                "driver_id": driver.get("driverId"),
                "driver_number": _to_int(r.get("number")),  # used to join with OpenF1
                "driver_code": driver.get("code"),
                "driver_name": f"{given} {family}".strip(),
                "constructor_id": constructor.get("constructorId"),
                "constructor_name": constructor.get("name"),
                "grid": _to_int(r.get("grid")),
                "laps": _to_int(r.get("laps")),
                "status": r.get("status"),
                "points": float(r.get("points", 0) or 0),
                "fastest_lap_time_str": fl_time,
                "fastest_lap_sec": time_to_seconds(fl_time),
            })
        return pd.DataFrame(records)

    def load_race_laps(self, year: int, round_num: int) -> pd.DataFrame:
        """Load lap-by-lap times and positions for all drivers in a race.

        Args:
            year: Season year.
            round_num: Race round number.

        Returns:
            DataFrame of all laps sorted by lap_number and position.
        """
        race = _first_race(self.client.get_race_laps(year, round_num))
        if race is None:
            return pd.DataFrame()

        records = [
            {
                "lap_number": int(lap["number"]),
                "driver_id": t.get("driverId"),
                "position": _to_int(t.get("position")),
                "lap_time_str": t.get("time"),
                "lap_time_sec": time_to_seconds(t.get("time")),
            }
            for lap in race.get("Laps", [])
            for t in lap.get("Timings", [])
        ]
        df = pd.DataFrame(records)
        if not df.empty:
            n_missing = int(df["lap_time_sec"].isna().sum())
            if n_missing:
                logger.warning("%d lap times could not be parsed and are NaN", n_missing)
            df = df.sort_values(["lap_number", "position"]).reset_index(drop=True)
        return df

    def load_pit_stops(self, year: int, round_num: int) -> pd.DataFrame:
        """Load pit stop records for a race.

        Args:
            year: Season year.
            round_num: Race round number.

        Returns:
            DataFrame with driver_id, lap, stop_number, and pit_lane_time_sec.
        """
        race = _first_race(self.client.get_pit_stops(year, round_num))
        if race is None:
            return pd.DataFrame()

        records = [
            {
                "driver_id": p.get("driverId"),
                "lap": _to_int(p.get("lap")),
                "stop_number": _to_int(p.get("stop")),
                "time_of_day": p.get("time"),
                "pit_lane_time_str": p.get("duration"),
                "pit_lane_time_sec": time_to_seconds(p.get("duration")),
            }
            for p in race.get("PitStops", [])
        ]
        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values(["lap", "driver_id"]).reset_index(drop=True)
        return df

    def find_openf1_session_key(self, year: int, round_num: int) -> int | None:
        """Match a Jolpica race to its OpenF1 session_key using the race date.

        Args:
            year: Season year (2023+).
            round_num: Race round number.

        Returns:
            Matching OpenF1 session_key as an int, or None if not found.
        """
        info = self.load_race_info(year, round_num)
        if not info or pd.isna(info.get("date")):
            return None
        sessions = self.client.get_openf1_race_sessions(year)
        if not isinstance(sessions, list) or not sessions:
            return None

        df = pd.DataFrame(sessions)
        if "date_start" not in df or "session_key" not in df:
            return None
        # Match by date (allowing 1 day difference for timezones)
        parsed_dates = pd.to_datetime(df["date_start"], utc=True)
        df["date"] = parsed_dates.dt.tz_localize(None).dt.normalize()
        df["diff_days"] = (df["date"] - info["date"]).abs().dt.days
        match = df[df["diff_days"] <= 1].sort_values("diff_days")
        if match.empty:
            logger.warning("No OpenF1 race session found for %s round %s", year, round_num)
            return None
        return int(match.iloc[0]["session_key"])

    def load_openf1_stints(self, session_key: int) -> pd.DataFrame:
        """Load tyre stint records for an OpenF1 session.

        Args:
            session_key: OpenF1 session ID.

        Returns:
            DataFrame with driver_number, stint_number, compound, tyre_age_at_start,
            lap_start, and lap_end.
        """
        raw = self.client.get_openf1_stints(session_key)
        if not isinstance(raw, list) or not raw:
            return pd.DataFrame()
        df = pd.DataFrame(raw)
        compound_col = df.get("compound", pd.Series(dtype=object))
        df["compound"] = compound_col.fillna("UNKNOWN").str.upper()
        cols = [
            "driver_number",
            "stint_number",
            "compound",
            "tyre_age_at_start",
            "lap_start",
            "lap_end",
        ]
        for col in cols:
            if col not in df.columns:
                df[col] = np.nan
        return df[cols]
