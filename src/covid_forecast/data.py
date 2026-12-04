"""Download, load and preprocess the JHU CSSE case data."""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


def download_data(force: bool = False) -> None:
    """Download any missing raw files into data/raw/."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in config.SOURCES.items():
        path = config.RAW_DIR / fname
        if force or not path.exists():
            print(f"downloading {fname} ...")
            pd.read_csv(url).to_csv(path, index=False)


def _add_region(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["region"] = df["Admin2"] + ", " + df["Province_State"]
    nyc = (df["Province_State"] == "New York") & df["Admin2"].isin(config.NYC_BOROUGHS)
    df.loc[nyc, "region"] = "New York City, New York"     # merge the 5 boroughs
    return df


@dataclass
class CaseData:
    daily: pd.DataFrame       # raw daily new cases (clipped >= 0)
    cases: pd.DataFrame       # 7-day average new cases, study period
    rate: pd.DataFrame        # 7-day average per 100k residents
    population: pd.Series
    urban: pd.Index
    n_clipped: int            # negative daily values removed


def load_case_data() -> CaseData:
    confirmed = _add_region(pd.read_csv(config.RAW_DIR / "confirmed_US.csv"))
    deaths = _add_region(pd.read_csv(config.RAW_DIR / "deaths_US.csv"))

    date_cols = [c for c in confirmed.columns if re.match(r"\d+/\d+/\d+", c)]
    population = deaths.groupby("region")["Population"].sum()

    cumulative = confirmed.groupby("region")[date_cols].sum().T
    cumulative.index = pd.to_datetime(cumulative.index, format="%m/%d/%y")

    urban = population.sort_values(ascending=False).head(config.N_URBAN).index
    raw_daily = cumulative[urban].diff()
    daily = raw_daily.clip(lower=0)

    cases = daily.rolling(7).mean()[config.START:config.END]
    rate = cases.div(population[urban], axis=1) * 1e5
    return CaseData(daily, cases, rate, population, urban, int((raw_daily < 0).sum().sum()))


def growth_rate(rate: pd.DataFrame) -> pd.DataFrame:
    """Daily exponential growth rate r, estimated over 7 days."""
    return np.log(rate.clip(lower=.1)).diff(7) / 7
