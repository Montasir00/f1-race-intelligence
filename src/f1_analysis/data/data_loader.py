"""Turn raw API JSON into pandas DataFrames and load a full race dataset."""

import numpy as np
import pandas as pd

from f1_analysis.data.api_client import DataFetchError, F1ApiClient
from f1_analysis.data.preprocessing import (
    apply_fuel_correction,
    clean_lap_times,
    flag_pit_laps,
    merge_laps_with_stints,
)


def time_to_seconds(time_str):
    """Convert a time string like '1:32.408' or '24.512' into float seconds."""
    if not time_str or not isinstance(time_str, str):
        return None
    try:
        parts = [float(p) for p in time_str.strip().split(":")]
    except ValueError:
        return None

    seconds = 0.0
    for part in parts:
        seconds = seconds * 60.0 + part
    return seconds


class F1DataLoader:
    """Loads Jolpica and OpenF1 JSON responses into pandas DataFrames."""

    def __init__(self, api_client=None):
        """Create the loader with an F1ApiClient."""
        self.client = api_client or F1ApiClient()

    def load_season_calendar(self, year):
        """Return a DataFrame of all races in a season."""
        raw = self.client.get_season_calendar(year)
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        rows = []
        for r in races:
            rows.append({
                "round": int(r["round"]),
                "race_name": r.get("raceName"),
                "date": pd.to_datetime(r.get("date")),
                "country": r.get("Circuit", {}).get("Location", {}).get("country"),
            })
        return pd.DataFrame(rows)

    def load_race_info(self, year, round_num):
        """Return a dictionary with race name, date, and circuit."""
        raw = self.client.get_race_results(year, round_num)
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return {}
        race = races[0]
        return {
            "season": year,
            "round": round_num,
            "race_name": race.get("raceName"),
            "date": pd.to_datetime(race.get("date")),
            "circuit": race.get("Circuit", {}).get("circuitName"),
        }

    def load_race_results(self, year, round_num):
        """Return the final race classification as a DataFrame."""
        raw = self.client.get_race_results(year, round_num)
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return pd.DataFrame()

        rows = []
        for r in races[0].get("Results", []):
            driver = r.get("Driver", {})
            team = r.get("Constructor", {})
            fl_time = r.get("FastestLap", {}).get("Time", {}).get("time")
            name = f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()
            rows.append({
                "position": int(r["position"]) if r.get("position") else None,
                "driver_id": driver.get("driverId"),
                "driver_number": int(r["number"]) if r.get("number") else None,
                "driver_code": driver.get("code"),
                "driver_name": name,
                "constructor_id": team.get("constructorId"),
                "constructor_name": team.get("name"),
                "grid": int(r["grid"]) if r.get("grid") else 0,
                "laps": int(r["laps"]) if r.get("laps") else 0,
                "status": r.get("status"),
                "points": float(r.get("points", 0.0)),
                "fastest_lap_time_str": fl_time,
                "fastest_lap_sec": time_to_seconds(fl_time),
            })
        return pd.DataFrame(rows)

    def load_race_laps(self, year, round_num):
        """Return lap-by-lap timing records for all drivers in a race."""
        raw = self.client.get_race_laps(year, round_num)
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return pd.DataFrame()

        rows = []
        for lap in races[0].get("Laps", []):
            lap_num = int(lap["number"])
            for t in lap.get("Timings", []):
                rows.append({
                    "lap_number": lap_num,
                    "driver_id": t.get("driverId"),
                    "position": int(t["position"]) if t.get("position") else None,
                    "lap_time_str": t.get("time"),
                    "lap_time_sec": time_to_seconds(t.get("time")),
                })
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(["lap_number", "position"]).reset_index(drop=True)
        return df

    def load_pit_stops(self, year, round_num):
        """Return pit stop records for a race."""
        raw = self.client.get_pit_stops(year, round_num)
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return pd.DataFrame()

        rows = []
        for p in races[0].get("PitStops", []):
            rows.append({
                "driver_id": p.get("driverId"),
                "lap": int(p["lap"]),
                "stop_number": int(p["stop"]),
                "time_of_day": p.get("time"),
                "pit_lane_time_str": p.get("duration"),
                "pit_lane_time_sec": time_to_seconds(p.get("duration")),
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(["lap", "driver_id"]).reset_index(drop=True)
        return df

    def find_openf1_session_key(self, year, round_num):
        """Match a Jolpica race to its OpenF1 session_key by comparing race dates."""
        info = self.load_race_info(year, round_num)
        if not info or pd.isna(info.get("date")):
            return None
        sessions = self.client.get_openf1_race_sessions(year)
        if not sessions:
            return None

        df = pd.DataFrame(sessions)
        df["date"] = pd.to_datetime(df["date_start"], utc=True).dt.tz_localize(None).dt.normalize()
        df["diff_days"] = (df["date"] - info["date"]).abs().dt.days
        match = df[df["diff_days"] <= 1].sort_values("diff_days")
        if match.empty:
            return None
        return int(match.iloc[0]["session_key"])

    def load_openf1_stints(self, session_key):
        """Return tyre stints for an OpenF1 session."""
        raw = self.client.get_openf1_stints(session_key)
        if not raw:
            return pd.DataFrame()
        df = pd.DataFrame(raw)
        df["compound"] = df["compound"].fillna("UNKNOWN").str.upper()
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


def load_race_data(year, round_num):
    """Load and clean all tables for one race: (info, results, laps, pitstops)."""
    loader = F1DataLoader()
    info = loader.load_race_info(year, round_num)
    results = loader.load_race_results(year, round_num)
    laps = loader.load_race_laps(year, round_num)
    pitstops = loader.load_pit_stops(year, round_num)

    stints = pd.DataFrame()
    if year >= 2023:
        try:
            session_key = loader.find_openf1_session_key(year, round_num)
            if session_key is not None:
                stints = loader.load_openf1_stints(session_key)
        except DataFetchError:
            stints = pd.DataFrame()

    if not laps.empty:
        laps = flag_pit_laps(laps, pitstops)
        laps = clean_lap_times(laps)
        laps = apply_fuel_correction(laps)
        laps = merge_laps_with_stints(laps, stints, results)

    return info, results, laps, pitstops
