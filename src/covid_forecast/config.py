"""Project-wide settings: paths, data sources, study period and model constants."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"

# ---------------------------------------------------------------- data sources
_JHU = ("https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/")
SOURCES = {
    "confirmed_US.csv": _JHU + "time_series_covid19_confirmed_US.csv",
    "deaths_US.csv": _JHU + "time_series_covid19_deaths_US.csv",
    # CORD-19 metadata (titles + abstracts), 2020-04-10 release, ~77 MB
    "cord19_metadata.csv": "https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2020-04-10/metadata.csv",
}

# ---------------------------------------------------------------- study design
START, END = "2020-03-15", "2022-12-31"
N_URBAN = 40                       # number of most-populous regions treated as "urban areas"
NYC_BOROUGHS = ["New York", "Kings", "Queens", "Bronx", "Richmond"]

FOCUS = {
    "New York City, New York": "New York City",
    "Los Angeles, California": "Los Angeles",
    "Cook, Illinois": "Chicago (Cook Co.)",
    "Harris, Texas": "Houston (Harris Co.)",
}

# ---------------------------------------------------------------- forecasting
H = 28                             # forecast horizon (days)
TRAIN_HORIZONS = [1, 3, 7, 10, 14, 21, 28]
BACKTEST_START, BACKTEST_END, BACKTEST_FREQ = "2021-01-04", "2022-11-28", "14D"
SEED = 42

# fallbacks if literature mining finds too few values
DEFAULT_INCUBATION, DEFAULT_SERIAL, DEFAULT_R0 = 5.2, 5.0, 2.5
INFECTIOUS_PERIOD = 7.0

MODEL_ORDER = ["Naive", "ARIMA", "SEIR", "GBM (pooled)", "Ensemble"]
# Fixed colour per model (validated categorical order; baseline in neutral grey)
COLORS = {"GBM (pooled)": "#257de0", "ARIMA": "#f47230", "SEIR": "#00b894",
          "Ensemble": "#f2a600", "Naive": "#8a8a8a", "Actual": "#191919"}
CITY_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
