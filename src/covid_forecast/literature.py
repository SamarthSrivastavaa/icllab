"""Mine transmission parameters from CORD-19 abstracts with regular expressions."""
import re

import numpy as np
import pandas as pd

from . import config

COVID_PATTERN = r"covid|sars-cov-2|2019-ncov|novel coronavirus"
_NUM = r"(?:about|approximately|~|around)?\s*(\d{1,2}(?:\.\d+)?)"
_DAYS = r"\s*(?:days|d\b|\(|,|\s*-|\s*to)"
_LINK = r"[^.]{0,60}?(?:was|of|is|:|=|\()\s*"

PATTERNS = {
    "Incubation period (days)": (r"incubation period" + _LINK + _NUM + _DAYS, 1, 14),
    "Serial interval (days)": (r"serial interval" + _LINK + _NUM + _DAYS, 1, 14),
    "R0": (r"(?:basic reproduction number|basic reproductive number|\bR0\b|\bR_0\b)"
           r"[^.]{0,40}?(?:was|of|is|:|=|\(|at)\s*" + _NUM, .5, 10),
}

TOPICS = {"transmission": r"transmi", "asymptomatic": r"asymptomatic",
          "urban / city": r"urban|\bcit(y|ies)\b", "social distancing": r"social distanc",
          "lockdown / quarantine": r"lockdown|quarantin", "masks": r"\bmasks?\b",
          "mobility / travel": r"mobility|travel", "forecast / model": r"forecast|predict|model"}


def load_covid_abstracts() -> pd.DataFrame:
    meta = pd.read_csv(config.RAW_DIR / "cord19_metadata.csv",
                       usecols=["title", "abstract", "publish_time", "journal"])
    meta["publish_time"] = pd.to_datetime(meta["publish_time"], errors="coerce")
    mask = (meta["abstract"].str.contains(COVID_PATTERN, case=False, na=False)
            & (meta["publish_time"] >= "2019-12-01"))
    return meta[mask].copy()


def extract_values(abstracts: pd.Series, pattern: str, lo: float, hi: float) -> np.ndarray:
    rx = re.compile(pattern, re.I)
    vals = [float(m.group(1)) for a in abstracts for m in rx.finditer(a)]
    return np.array([v for v in vals if lo <= v <= hi])


def topic_counts(abstracts: pd.Series) -> pd.Series:
    return pd.Series({k: abstracts.str.contains(v, case=False).sum() for k, v in TOPICS.items()}).sort_values()


def mine_parameters(abstracts: pd.Series):
    """Return (dict of raw extracted values, summary table, chosen parameters)."""
    values = {name: extract_values(abstracts, *spec) for name, spec in PATTERNS.items()}
    summary = pd.DataFrame({n: {"papers (values)": len(v), "median": np.median(v),
                                "IQR low": np.percentile(v, 25), "IQR high": np.percentile(v, 75)}
                            for n, v in values.items() if len(v)}).T

    def pick(name, default):
        v = values[name]
        return float(np.median(v)) if len(v) >= 5 else default

    params = {"incubation": pick("Incubation period (days)", config.DEFAULT_INCUBATION),
              "serial": pick("Serial interval (days)", config.DEFAULT_SERIAL),
              "r0": pick("R0", config.DEFAULT_R0)}
    return values, summary, params
