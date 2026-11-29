"""HTTP client for the Jolpica (Ergast-compatible) and OpenF1 APIs with a local JSON cache.

Every response is saved under ``data/raw/`` so that analyses are reproducible
offline once the data has been downloaded.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from f1_analysis.config import (
    DEFAULT_TIMEOUT,
    JOLPICA_BASE_URL,
    JOLPICA_PAGE_DELAY,
    JOLPICA_PAGE_LIMIT,
    OPENF1_BASE_URL,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)


class DataFetchError(RuntimeError):
    """Raised when data cannot be downloaded and no valid local cache exists."""


class F1ApiClient:
    """Client for Jolpica and OpenF1 APIs with transparent on-disk JSON caching.

    Attributes:
        cache_dir: Directory where cached JSON responses are stored.
        timeout: HTTP request timeout in seconds.
        session: Underlying ``requests.Session`` configured with retry logic.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        """Initialize the API client and ensure the cache directory exists.

        Args:
            cache_dir: Folder for cached JSON files (defaults to ``data/raw``).
            timeout: Request timeout in seconds.
            max_retries: Maximum retries for transient HTTP errors (429 and 5xx).
            session: Optional custom ``requests.Session`` (used by unit tests).
        """
        self.cache_dir = Path(cache_dir) if cache_dir else RAW_DATA_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

        if session is None:
            session = requests.Session()
            retry = Retry(
                total=max_retries,
                backoff_factor=1.0,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET"],
            )
            session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session = session

    def _read_cache(self, path: Path) -> Any | None:
        """Return parsed JSON from a cache file, or None if missing/corrupted."""
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Ignoring unreadable cache file %s (%s)", path.name, exc)
            return None

    def _write_cache(self, path: Path, data: Any) -> None:
        """Write JSON atomically via a temporary file so interrupted writes never corrupt cache."""
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        tmp.replace(path)

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        """Execute one HTTP GET request and decode JSON, raising DataFetchError on failure."""
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise DataFetchError(f"Request to {url} failed: {exc}") from exc

    def _fetch_with_cache(
        self,
        url: str,
        cache_filename: str,
        params: dict[str, Any] | None = None,
        force_refresh: bool = False,
    ) -> Any:
        """Return cached JSON if available, otherwise fetch from the API and cache it."""
        path = self.cache_dir / cache_filename
        if not force_refresh:
            cached = self._read_cache(path)
            if cached is not None:
                return cached
        logger.info("Downloading %s", url)
        data = self._get_json(url, params)
        self._write_cache(path, data)
        return data

    def _fetch_jolpica_paginated(
        self,
        path: str,
        list_key: str,
        cache_filename: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Download every page of a Jolpica race endpoint and merge them into one payload.

        Jolpica caps responses at 100 rows per request. ``MRData.total`` reports
        the total number of rows, so pages are fetched with increasing ``offset``.
        Cached files whose row count does not match ``MRData.total`` are re-fetched.
        """
        cache_path = self.cache_dir / cache_filename
        if not force_refresh:
            cached = self._read_cache(cache_path)
            if cached is not None and self._jolpica_is_complete(cached, list_key):
                return cached

        url = f"{JOLPICA_BASE_URL}/{path}.json"
        offset = 0
        total: int | None = None
        first_page: dict[str, Any] | None = None
        items: list[dict[str, Any]] = []

        while total is None or offset < total:
            page = self._get_json(url, {"limit": JOLPICA_PAGE_LIMIT, "offset": offset})
            mr = page["MRData"]
            total = int(mr["total"])
            if first_page is None:
                first_page = page
            races = mr["RaceTable"]["Races"]
            if races:
                items.extend(races[0].get(list_key, []))
            offset += JOLPICA_PAGE_LIMIT
            if offset < total:
                time.sleep(JOLPICA_PAGE_DELAY)

        assert first_page is not None
        if list_key == "Laps":
            items = self._merge_lap_pages(items)

        races = first_page["MRData"]["RaceTable"]["Races"]
        if races:
            races[0][list_key] = items
        first_page["MRData"]["limit"] = str(total)
        first_page["MRData"]["offset"] = "0"

        if self._jolpica_is_complete(first_page, list_key):
            self._write_cache(cache_path, first_page)
        else:
            logger.warning("Downloaded %s is incomplete; not caching it.", cache_filename)
        return first_page

    @staticmethod
    def _merge_lap_pages(laps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge lap objects split across page boundaries by lap number."""
        merged: dict[int, dict[str, Any]] = {}
        for lap in laps:
            n = int(lap["number"])
            if n not in merged:
                merged[n] = {"number": lap["number"], "Timings": []}
            merged[n]["Timings"].extend(lap.get("Timings", []))
        return [merged[n] for n in sorted(merged)]

    @staticmethod
    def _jolpica_is_complete(data: dict[str, Any], list_key: str) -> bool:
        """Verify that the total number of timing/pit records matches MRData.total."""
        try:
            mr = data["MRData"]
            total = int(mr["total"])
            races = mr["RaceTable"]["Races"]
        except (KeyError, TypeError, ValueError):
            return False
        if total == 0:
            return True
        if not races:
            return False
        rows = races[0].get(list_key, [])
        if list_key == "Laps":
            count = sum(len(lap.get("Timings", [])) for lap in rows)
        else:
            count = len(rows)
        return count == total

    def get_season_calendar(self, year: int, force_refresh: bool = False) -> dict[str, Any]:
        """Fetch the season race schedule from Jolpica.

        Args:
            year: Formula 1 season year (e.g. 2024).
            force_refresh: If True, bypass local cache and re-download.

        Returns:
            Parsed Jolpica JSON dictionary containing ``MRData.RaceTable.Races``.
        """
        return self._fetch_with_cache(
            f"{JOLPICA_BASE_URL}/{year}.json",
            f"jolpica_{year}_calendar.json",
            params={"limit": JOLPICA_PAGE_LIMIT},
            force_refresh=force_refresh,
        )

    def get_race_results(
        self,
        year: int,
        round_num: int,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch the final race classification for one Grand Prix from Jolpica.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number (1-indexed).
            force_refresh: If True, bypass local cache and re-download.

        Returns:
            Parsed Jolpica JSON dictionary containing race results.
        """
        return self._fetch_with_cache(
            f"{JOLPICA_BASE_URL}/{year}/{round_num}/results.json",
            f"jolpica_{year}_round_{round_num}_results.json",
            params={"limit": JOLPICA_PAGE_LIMIT},
            force_refresh=force_refresh,
        )

    def get_race_laps(
        self,
        year: int,
        round_num: int,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch all lap-by-lap timings for a Grand Prix across all paginated pages.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number.
            force_refresh: If True, bypass local cache and re-download.

        Returns:
            Consolidated Jolpica JSON dictionary containing all lap timings.
        """
        return self._fetch_jolpica_paginated(
            f"{year}/{round_num}/laps",
            "Laps",
            f"jolpica_{year}_round_{round_num}_laps.json",
            force_refresh,
        )

    def get_pit_stops(
        self,
        year: int,
        round_num: int,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch all pit-stop records for a Grand Prix across all paginated pages.

        Args:
            year: Formula 1 season year.
            round_num: Championship round number.
            force_refresh: If True, bypass local cache and re-download.

        Returns:
            Consolidated Jolpica JSON dictionary containing all pit stops.
        """
        return self._fetch_jolpica_paginated(
            f"{year}/{round_num}/pitstops",
            "PitStops",
            f"jolpica_{year}_round_{round_num}_pitstops.json",
            force_refresh,
        )

    def get_openf1_race_sessions(
        self,
        year: int,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch all Grand Prix race sessions for a season from OpenF1.

        Args:
            year: Formula 1 season year (2023 or later).
            force_refresh: If True, bypass local cache and re-download.

        Returns:
            List of OpenF1 session dictionaries where ``session_name == 'Race'``.
        """
        return self._fetch_with_cache(
            f"{OPENF1_BASE_URL}/sessions",
            f"openf1_{year}_race_sessions.json",
            params={"year": year, "session_name": "Race"},
            force_refresh=force_refresh,
        )

    def get_openf1_stints(
        self,
        session_key: int,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch tyre stint records for a specific OpenF1 session key.

        Args:
            session_key: Unique OpenF1 integer identifier for the session.
            force_refresh: If True, bypass local cache and re-download.

        Returns:
            List of stint dictionaries with compound, lap range, and starting tyre age.
        """
        return self._fetch_with_cache(
            f"{OPENF1_BASE_URL}/stints",
            f"openf1_session_{session_key}_stints.json",
            params={"session_key": session_key},
            force_refresh=force_refresh,
        )
