"""API client for Jolpica and OpenF1 with local JSON caching."""

import json
import time

import requests

from f1_analysis.config import (
    DEFAULT_TIMEOUT,
    JOLPICA_BASE_URL,
    JOLPICA_PAGE_LIMIT,
    OPENF1_BASE_URL,
    RAW_DATA_DIR,
)


class DataFetchError(Exception):
    """Raised when an API request fails and no cached file is available."""


class F1ApiClient:
    """Downloads F1 data from Jolpica and OpenF1 and saves JSON files in data/raw."""

    def __init__(self, cache_dir=None, timeout=DEFAULT_TIMEOUT):
        """Set up the cache folder and request timeout."""
        self.cache_dir = cache_dir or RAW_DATA_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    def _get_json(self, url, params=None):
        """Send one HTTP GET request and return the parsed JSON."""
        try:
            response = requests.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise DataFetchError(f"Request to {url} failed: {exc}") from exc

    def _fetch_with_cache(self, url, filename, params=None):
        """Load JSON from data/raw if it exists, otherwise download and save it."""
        path = self.cache_dir / filename
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        data = self._get_json(url, params=params)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return data

    def _fetch_jolpica_paginated(self, endpoint, list_key, filename):
        """Download all pages (100 rows per page) of a Jolpica race endpoint."""
        path = self.cache_dir / filename
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        url = f"{JOLPICA_BASE_URL}/{endpoint}.json"
        offset = 0
        total = None
        first_page = None
        items = []

        while total is None or offset < total:
            params = {"limit": JOLPICA_PAGE_LIMIT, "offset": offset}
            page = self._get_json(url, params=params)
            mr = page["MRData"]
            total = int(mr["total"])
            if first_page is None:
                first_page = page

            races = mr["RaceTable"]["Races"]
            if races:
                items.extend(races[0].get(list_key, []))

            offset += JOLPICA_PAGE_LIMIT
            if offset < total:
                time.sleep(0.3)

        # If a lap was split across two pages, group all timings by lap number
        if list_key == "Laps":
            by_lap = {}
            for lap in items:
                num = int(lap["number"])
                if num not in by_lap:
                    by_lap[num] = {"number": lap["number"], "Timings": []}
                by_lap[num]["Timings"].extend(lap.get("Timings", []))
            items = [by_lap[n] for n in sorted(by_lap)]

        races = first_page["MRData"]["RaceTable"]["Races"]
        if races:
            races[0][list_key] = items

        with open(path, "w", encoding="utf-8") as f:
            json.dump(first_page, f, indent=2)
        return first_page

    def get_season_calendar(self, year):
        """Return the race schedule for a season."""
        return self._fetch_with_cache(
            f"{JOLPICA_BASE_URL}/{year}.json",
            f"jolpica_{year}_calendar.json",
            params={"limit": JOLPICA_PAGE_LIMIT},
        )

    def get_race_results(self, year, round_num):
        """Return the final classification for one race."""
        return self._fetch_with_cache(
            f"{JOLPICA_BASE_URL}/{year}/{round_num}/results.json",
            f"jolpica_{year}_round_{round_num}_results.json",
            params={"limit": JOLPICA_PAGE_LIMIT},
        )

    def get_race_laps(self, year, round_num):
        """Return all lap times for one race across all pages."""
        return self._fetch_jolpica_paginated(
            f"{year}/{round_num}/laps",
            "Laps",
            f"jolpica_{year}_round_{round_num}_laps.json",
        )

    def get_pit_stops(self, year, round_num):
        """Return all pit stops for one race."""
        return self._fetch_jolpica_paginated(
            f"{year}/{round_num}/pitstops",
            "PitStops",
            f"jolpica_{year}_round_{round_num}_pitstops.json",
        )

    def get_openf1_race_sessions(self, year):
        """Return all Race sessions for a season from OpenF1."""
        return self._fetch_with_cache(
            f"{OPENF1_BASE_URL}/sessions",
            f"openf1_{year}_race_sessions.json",
            params={"year": year, "session_name": "Race"},
        )

    def get_openf1_stints(self, session_key):
        """Return tyre stints for an OpenF1 session."""
        return self._fetch_with_cache(
            f"{OPENF1_BASE_URL}/stints",
            f"openf1_session_{session_key}_stints.json",
            params={"session_key": session_key},
        )
