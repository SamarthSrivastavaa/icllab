"""Rolling-origin backtest and error metrics."""
import time

import numpy as np
import pandas as pd

from . import config
from .models import HORIZONS, SEIR, fit_gbm, forecast_all, forecast_gbm


def rolling_backtest(cases, rate, population, seir: SEIR, focus=None, origins=None, verbose=True):
    """Refit every model at each origin using only past data; forecast 1..H days ahead.

    Returns (point-forecast results, GBM 80% interval results).
    """
    focus = list(focus or config.FOCUS)
    if origins is None:
        origins = pd.date_range(config.BACKTEST_START, config.BACKTEST_END, freq=config.BACKTEST_FREQ)
    H = config.H
    rows, intervals = [], []
    t0 = time.time()
    for i, origin in enumerate(origins, 1):
        log_rate = np.log1p(rate[:origin])
        gbm = fit_gbm(log_rate)
        q10, q90 = fit_gbm(log_rate, quantile=.10), fit_gbm(log_rate, quantile=.90)
        for region in focus:
            actual = cases[region][origin + pd.Timedelta(days=1):].values[:H]
            for name, p in forecast_all(origin, region, gbm, seir, cases, rate, population).items():
                rows += [(origin, region, name, h, p[h - 1], actual[h - 1]) for h in HORIZONS]
            lo = forecast_gbm(q10, np.log1p(rate[region][:origin]), population[region])
            hi = forecast_gbm(q90, np.log1p(rate[region][:origin]), population[region])
            intervals += [(origin, region, h, lo[h - 1], hi[h - 1], actual[h - 1]) for h in HORIZONS]
        if verbose:
            print(f"\r  origin {i}/{len(origins)} ({origin.date()})  {time.time() - t0:.0f}s", end="")
    if verbose:
        print()

    res = pd.DataFrame(rows, columns=["origin", "region", "model", "h", "pred", "actual"])
    res["pop"] = population[res["region"]].values
    res["mae_100k"] = (res["pred"] - res["actual"]).abs() / res["pop"] * 1e5
    res["log_err"] = (np.log1p(res["pred"]) - np.log1p(res["actual"])).abs()

    iv = pd.DataFrame(intervals, columns=["origin", "region", "h", "lo", "hi", "actual"])
    iv["covered"] = (iv["actual"] >= iv["lo"]) & (iv["actual"] <= iv["hi"])
    return res, iv


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    s = res.groupby("model").agg(MAE_per_100k=("mae_100k", "mean"),
                                 median_MAE_per_100k=("mae_100k", "median"),
                                 mean_log_err=("log_err", "mean"),
                                 median_log_err=("log_err", "median")).loc[config.MODEL_ORDER]
    s["skill_vs_naive"] = 1 - s["mean_log_err"] / s.loc["Naive", "mean_log_err"]
    return s


def error_by_horizon(res: pd.DataFrame) -> pd.DataFrame:
    return res.groupby(["model", "h"])["log_err"].mean().unstack(0)[config.MODEL_ORDER]


def error_by_city(res: pd.DataFrame) -> pd.DataFrame:
    return (res.pivot_table(index="model", columns="region", values="log_err", aggfunc="mean")
            .loc[config.MODEL_ORDER].rename(columns=config.FOCUS))
