"""Feature engineering for direct multi-horizon forecasting.

Target for origin t and horizon h:  log(1+y[t+h]) - log(1+y[t]),  y = cases per 100k.
"""
import numpy as np
import pandas as pd

from .config import H, TRAIN_HORIZONS

FEATURES = ["level", "g1", "g7", "g14", "g28", "accel", "h"]


def make_features(ly: np.ndarray, t: int) -> list:
    """Features at origin index t of a log-incidence array."""
    return [ly[t],                                   # level
            ly[t] - ly[t - 1],                       # g1
            ly[t] - ly[t - 7],                       # g7
            ly[t] - ly[t - 14],                      # g14
            ly[t] - ly[t - 28],                      # g28
            (ly[t] - ly[t - 7]) - (ly[t - 7] - ly[t - 14])]   # accel


def build_training_set(log_rate: pd.DataFrame, step: int = 2):
    """Stack (features + horizon, target) rows for every region and origin."""
    X, y = [], []
    for region in log_rate.columns:
        ly = log_rate[region].values
        for t in range(28, len(ly) - H, step):
            f = make_features(ly, t)
            for h in TRAIN_HORIZONS:
                X.append(f + [h])
                y.append(ly[t + h] - ly[t])
    return np.array(X), np.array(y)
