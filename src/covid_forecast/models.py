"""Forecasting models. Each returns an H-day forecast of 7-day-average new cases."""
import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA

from .config import H, INFECTIOUS_PERIOD, SEED
from .features import build_training_set, make_features

HORIZONS = np.arange(1, H + 1)


# ---------------------------------------------------------------- baseline
def forecast_naive(y: np.ndarray) -> np.ndarray:
    """Persistence: cases stay at today's level."""
    return np.repeat(y[-1], H)


# ---------------------------------------------------------------- ARIMA
def forecast_arima(y: np.ndarray, window: int = 180) -> np.ndarray:
    """ARIMA(1,1,1) on log-cases, fitted on the last `window` days."""
    model = ARIMA(np.log1p(y[-window:]), order=(1, 1, 1)).fit()
    return np.expm1(model.forecast(H)).clip(min=0)


# ---------------------------------------------------------------- SEIR
class SEIR:
    """SEIR model; sigma from CORD-19 incubation period, beta fitted to recent data."""

    def __init__(self, incubation: float, r0_prior: float, fit_days: int = 42):
        self.sigma = 1 / incubation
        self.gamma = 1 / INFECTIOUS_PERIOD
        self.r0_prior = r0_prior
        self.fit_days = fit_days

    def incidence(self, beta, i0, N, n_days):
        sigma, gamma = self.sigma, self.gamma
        e0 = i0 * gamma / sigma

        def rhs(s, _):
            S, E, I, R = s
            return [-beta * S * I / N, beta * S * I / N - sigma * E, sigma * E - gamma * I, gamma * I]

        sol = odeint(rhs, [N - i0 - e0, e0, i0, 0], np.arange(n_days + 1))
        return sigma * sol[1:, 1]

    def forecast(self, y: np.ndarray, N: float) -> np.ndarray:
        n = self.fit_days
        y_fit = y[-n:]

        def loss(p):
            return np.mean((np.log1p(self.incidence(*np.exp(p), N, n)) - np.log1p(y_fit)) ** 2)

        starts = [self.gamma * self.r0_prior * 0.5, self.gamma * self.r0_prior]
        best = min((minimize(loss, [np.log(b), np.log(max(y_fit[0], 1) * 7)], method="Nelder-Mead")
                    for b in starts), key=lambda r: r.fun)
        return self.incidence(*np.exp(best.x), N, n + H)[n:]


# ---------------------------------------------------------------- Gradient boosting (pooled)
def fit_gbm(log_rate: pd.DataFrame, quantile: float | None = None) -> HistGradientBoostingRegressor:
    """Train one GBM on all regions. quantile=None -> mean model, else quantile regression."""
    X, y = build_training_set(log_rate)
    kw = {"loss": "quantile", "quantile": quantile} if quantile else {"loss": "squared_error"}
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_depth=4,
                                          random_state=SEED, **kw)
    return model.fit(X, y)


def forecast_gbm(model, log_rate_series: pd.Series, population: float) -> np.ndarray:
    ly = log_rate_series.values
    X = np.array([make_features(ly, len(ly) - 1) + [h] for h in HORIZONS])
    return np.expm1(ly[-1] + model.predict(X)).clip(min=0) * population / 1e5


# ---------------------------------------------------------------- all together
def forecast_all(origin, region, gbm, seir: SEIR, cases: pd.DataFrame, rate: pd.DataFrame,
                 population: pd.Series) -> dict:
    y = cases[region][:origin].values
    preds = {"Naive": forecast_naive(y),
             "ARIMA": forecast_arima(y),
             "SEIR": seir.forecast(y, population[region]),
             "GBM (pooled)": forecast_gbm(gbm, np.log1p(rate[region][:origin]), population[region])}
    preds["Ensemble"] = np.expm1(np.mean([np.log1p(preds[k]) for k in ("Naive", "ARIMA", "GBM (pooled)")],
                                         axis=0))
    return preds
