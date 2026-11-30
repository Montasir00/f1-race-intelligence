# Data Directory

This folder stores cached API responses:

- `raw/`: Cached JSON files downloaded from the **Jolpica F1 API** (`https://api.jolpi.ca/ergast/f1`) and **OpenF1 API** (`https://api.openf1.org/v1`). Excluded from Git via `.gitignore` (except `.gitkeep`).
- `processed/`: Optional processed CSV outputs.

When you call `load_race_data(year, round_num)` from `f1_analysis.data.data_loader` (in the notebook or Streamlit dashboard), it automatically downloads any missing JSON files into `data/raw/` and reuses them offline on subsequent runs.
