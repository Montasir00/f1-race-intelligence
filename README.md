# F1 Race Intelligence: Driver Performance, Tyre Degradation, and Pit-Stop Strategy Analytics

Formula 1 analytics project developed for the **Master's Degree in Data Science** (*Coding for Data Science and Data Management*, Python Module) at the **University of Milan (UNIMI)**, following the **"Box, Box"** project track.

---

## 1. Project Overview

This project analyzes lap-by-lap timing, pit stops, and tyre stint data from real Formula 1 races using the **Jolpica F1 API** and **OpenF1 API** (without depending on `FastF1`).

### Core Modules
- **Driver Performance (`driver_performance.py`):** Mean, median, standard deviation (`ddof=1`), interquartile range (IQR), and teammate comparisons using Welch's $t$-test and the Mann-Whitney $U$ test.
- **Tyre Degradation (`tyre_analysis.py`):** Within-stint linear regression (`scipy.stats.linregress`) estimating seconds lost per lap of tyre age for each compound after fuel-load correction.
- **Pit-Stop Strategy (`pitstop_analysis.py`):** Pit-lane duration summaries, anomalous stop filtering, compound stint sequences, and undercut time-gain analysis.
- **Race Dynamics (`race_dynamics.py`):** Lap-by-lap position matrices, cumulative elapsed-time gaps to the race leader, and grid-to-finish position changes.
- **Constructor Performance (`team_performance.py`):** Team pace rankings, points summaries, and multi-round cumulative points progression.

---

## 2. Project Structure

```text
f1-race-intelligence/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                        # Cached API JSON files (git-ignored)
│   ├── processed/                  # Processed tables (git-ignored)
│   └── README.md
├── notebooks/
│   └── exploratory_analysis.ipynb  # Step-by-step analysis notebook
├── app/
│   └── dashboard.py                # Interactive Streamlit web application
└── src/
    └── f1_analysis/
        ├── __init__.py
        ├── config.py               # Paths, API URLs, constants, color palettes
        ├── data/
        │   ├── __init__.py
        │   ├── api_client.py       # Jolpica & OpenF1 HTTP client with local caching
        │   ├── data_loader.py      # JSON-to-DataFrame loader & load_race_data()
        │   └── preprocessing.py    # Pit-lap flags, outlier cleaning, fuel correction, stint merge
        ├── analysis/
        │   ├── __init__.py
        │   ├── driver_performance.py
        │   ├── tyre_analysis.py
        │   ├── pitstop_analysis.py
        │   ├── race_dynamics.py
        │   └── team_performance.py
        └── visualization/
            ├── __init__.py
            └── charts.py           # Matplotlib, Seaborn, and Plotly charts
```

---

## 3. Setup and Usage

```bash
git clone https://github.com/Montasir00/f1-race-intelligence.git
cd f1-race-intelligence
pip install -r requirements.txt
```

- **Run the Jupyter Notebook:**
  Open `notebooks/exploratory_analysis.ipynb` in Jupyter Notebook or VS Code.
- **Run the Streamlit Dashboard:**
  ```bash
  streamlit run app/dashboard.py
  ```
