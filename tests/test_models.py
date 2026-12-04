import numpy as np
import pandas as pd

from covid_forecast.config import H
from covid_forecast.models import SEIR, forecast_arima, forecast_gbm, forecast_naive, fit_gbm


def test_naive_repeats_last_value():
    y = np.array([1.0, 2.0, 3.0])
    assert np.all(forecast_naive(y) == 3.0) and len(forecast_naive(y)) == H


def test_arima_returns_non_negative_horizon():
    y = 100 * np.exp(0.02 * np.arange(200))
    p = forecast_arima(y)
    assert len(p) == H and np.all(p >= 0)


def test_seir_follows_growth_direction():
    model = SEIR(incubation=6.0, r0_prior=2.4)
    growing = 50 * np.exp(0.04 * np.arange(60))
    shrinking = 5000 * np.exp(-0.04 * np.arange(60))
    assert model.forecast(growing, N=5e6)[-1] > growing[-1]
    assert model.forecast(shrinking, N=5e6)[-1] < shrinking[-1]


def test_gbm_trains_and_forecasts_in_case_units():
    days = pd.date_range("2021-01-01", periods=200)
    rng = np.random.default_rng(1)
    rate = pd.DataFrame({f"r{i}": 10 * np.exp(np.sin(np.arange(200) / 20 + i) + rng.normal(0, .05, 200))
                         for i in range(5)}, index=days)
    model = fit_gbm(np.log1p(rate))
    p = forecast_gbm(model, np.log1p(rate["r0"]), population=1e6)
    assert len(p) == H and np.all(np.isfinite(p)) and np.all(p >= 0)
