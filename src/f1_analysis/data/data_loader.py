"""Convert raw API JSON payloads into tidy Pandas DataFrames.

Each ``load_*`` method returns a DataFrame with a documented, consistent schema.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from f1_analysis.data.api_client import F1ApiClient

logger = logging.getLogger(__name__)


def time_to_seconds(time_str: str | None) -> float | None:
    """Convert an F1 timing string ('H:MM:SS.mmm', 'M:SS.mmm', or 'SS.mmm') to seconds.

    Args:
        time_str: Formatted timing string such as ``'1:32.408'`` or ``'24.512'``.

    Returns:
        Floating-point duration in seconds, or ``None`` if ``time_str`` is empty or invalid.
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
    """Convert a value to int, returning None for missing or malformed inputs."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_race(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Extract MRData.RaceTable.Races[0] from a Jolpica payload, or None if empty."""
    try:
        races = raw["MRData"]["RaceTable"]["Races"]
    except (KeyError, TypeError):
        logger.error("Unexpected Jolpica JSON structure")
        return None
    return races[0] if races else None


class F1DataLoader:
    """Load and normalize Jolpica and OpenF1 JSON responses into Pandas DataFrames.

    Attributes:
        client: ``F1ApiClient`` instance used to retrieve cached or live API data.
    """

    def __init__(self, api_client: F1ApiClient | None = None) -> None:
        """Initialize the loader with an API client.

        Args:
            api_client: Optional custom ``F1ApiClient``; defaults to a new instance.
        """
        self.client = api_client or F1ApiClient()

    def load_season_calendar(self, year: int) -> pd.DataFrame:
        """Load the season Grand Prix calendar as a DataFrame.

        Args:
            year: Formula 1 season year.

        Returns:
            DataFrame with columns ``['round', 'race_name', 'date', 'country']``.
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
        """Load high-level metadata (name, date, circuit, country) for one Grand Prix.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number.

        Returns:
            Dictionary with keys ``season``, ``round``, ``race_name``, ``date``,
            ``circuit``, and ``country`` (empty dictionary if race data is unavailable).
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
        """Load the final race classification table for one Grand Prix.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number.

        Returns:
            DataFrame with columns ``['position', 'driver_id', 'driver_number',
            'driver_code', 'driver_name', 'constructor_id', 'constructor_name',
            'grid', 'laps', 'status', 'points', 'fastest_lap_time_str',
            'fastest_lap_sec']``.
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
                "driver_number": _to_int(r.get("number")),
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
        """Load lap-by-lap timing records for all drivers in a Grand Prix.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number.

        Returns:
            DataFrame sorted by ``['lap_number', 'position']`` with columns
            ``['lap_number', 'driver_id', 'position', 'lap_time_str', 'lap_time_sec']``.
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
        """Load pit-stop records for one Grand Prix.

        Note: Jolpica's ``duration`` measures total pit-lane transit time
        (pit-entry loop to pit-exit loop), not stationary tyre-change time.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number.

        Returns:
            DataFrame with columns ``['driver_id', 'lap', 'stop_number',
            'time_of_day', 'pit_lane_time_str', 'pit_lane_time_sec']``.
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
        """Find the OpenF1 race ``session_key`` matching a Jolpica round by date.

        Matching by date (within 1 day to tolerate timezone offsets) avoids
        relying on country strings, which differ between APIs (e.g. 'UK' vs 'United Kingdom').

        Args:
            year: Formula 1 season year (2023+).
            round_num: Championship round number.

        Returns:
            Matching OpenF1 integer ``session_key``, or ``None`` if not found.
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
        parsed_dates = pd.to_datetime(df["date_start"], utc=True)
        df["date"] = parsed_dates.dt.tz_localize(None).dt.normalize()
        df["diff_days"] = (df["date"] - info["date"]).abs().dt.days
        match = df[df["diff_days"] <= 1].sort_values("diff_days")
        if match.empty:
            logger.warning("No OpenF1 race session found for %s round %s", year, round_num)
            return None
        return int(match.iloc[0]["session_key"])

    def load_openf1_stints(self, session_key: int) -> pd.DataFrame:
        """Load tyre stint records for an OpenF1 session key.

        Args:
            session_key: Unique OpenF1 session identifier.

        Returns:
            DataFrame with columns ``['driver_number', 'stint_number', 'compound',
            'tyre_age_at_start', 'lap_start', 'lap_end']``.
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
