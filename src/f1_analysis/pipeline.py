"""End-to-end loading and preprocessing pipeline for a single Grand Prix.

Shared by the Jupyter notebook, CLI downloader, and Streamlit dashboard so that
data preparation exists in a single module.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from f1_analysis.config import PROCESSED_DATA_DIR
from f1_analysis.data.data_loader import F1DataLoader
from f1_analysis.data.preprocessing import (
    apply_fuel_correction,
    clean_lap_times,
    flag_pit_laps,
    merge_laps_with_stints,
)

logger = logging.getLogger(__name__)


@dataclass
class RaceDataset:
    """Container holding all normalized and cleaned tables for one Grand Prix.

    Attributes:
        info: Dictionary of race metadata (season, round, race_name, date, circuit).
        results: Final classification DataFrame.
        laps: Cleaned, fuel-corrected, and stint-enriched lap-level DataFrame.
        pitstops: Pit-stop records DataFrame.
        stints: Raw OpenF1 tyre stints DataFrame.
        openf1_session_key: Matched OpenF1 session key, or None if unavailable.
        notes: Diagnostic messages describing any missing optional data.
    """

    info: dict[str, Any]
    results: pd.DataFrame
    laps: pd.DataFrame
    pitstops: pd.DataFrame
    stints: pd.DataFrame
    openf1_session_key: int | None
    notes: list[str] = field(default_factory=list)


def build_race_dataset(
    year: int,
    round_num: int,
    loader: F1DataLoader | None = None,
) -> RaceDataset:
    """Load Jolpica and OpenF1 data for one race and execute the cleaning pipeline.

    Args:
        year: Formula 1 season year.
        round_num: Championship round number.
        loader: Optional ``F1DataLoader`` instance.

    Returns:
        Populated ``RaceDataset`` containing results, cleaned laps, pit stops, and stints.
    """
    loader = loader or F1DataLoader()
    notes: list[str] = []
    info = loader.load_race_info(year, round_num)
    results = loader.load_race_results(year, round_num)
    laps_raw = loader.load_race_laps(year, round_num)
    pitstops = loader.load_pit_stops(year, round_num)

    session_key: int | None = None
    stints = pd.DataFrame()
    if year < 2023:
        notes.append("OpenF1 has no data before 2023: tyre analysis unavailable.")
    else:
        try:
            session_key = loader.find_openf1_session_key(year, round_num)
            if session_key is not None:
                stints = loader.load_openf1_stints(session_key)
            else:
                notes.append("No matching OpenF1 race session found: tyre analysis unavailable.")
        except Exception as exc:
            logger.warning("OpenF1 unavailable: %s", exc)
            notes.append(f"OpenF1 request failed ({exc}): tyre analysis unavailable.")

    if laps_raw.empty:
        notes.append("No lap data available for this race.")
        laps = laps_raw
    else:
        laps = flag_pit_laps(laps_raw, pitstops)
        laps = clean_lap_times(laps)
        laps = apply_fuel_correction(laps)
        laps = merge_laps_with_stints(laps, stints, results)

    return RaceDataset(info, results, laps, pitstops, stints, session_key, notes)


def save_processed(dataset: RaceDataset) -> dict[str, str]:
    """Export the processed tables of a RaceDataset to ``data/processed/`` as CSV files.

    Args:
        dataset: Completed ``RaceDataset`` to persist.

    Returns:
        Dictionary mapping table name (``'results'``, ``'laps'``, ``'pitstops'``,
        ``'stints'``) to its written file path string.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset.info.get('season')}_round_{dataset.info.get('round')}"
    paths: dict[str, str] = {}
    for name in ("results", "laps", "pitstops", "stints"):
        df = getattr(dataset, name)
        if not df.empty:
            path = PROCESSED_DATA_DIR / f"{tag}_{name}.csv"
            df.to_csv(path, index=False)
            paths[name] = str(path)
    return paths
