import numpy as np
import pandas as pd

from covid_forecast.config import H, TRAIN_HORIZONS
from covid_forecast.features import FEATURES, build_training_set, make_features


def test_make_features_on_exponential_growth():
    r = 0.05
    ly = r * np.arange(60)                        # log-incidence growing at 5% per day
    f = make_features(ly, 59)
    level, g1, g7, g14, g28, accel = f
    assert np.isclose(level, ly[59])
    assert np.isclose(g1, r)
    assert np.isclose(g7, 7 * r)
    assert np.isclose(g14, 14 * r)
    assert np.isclose(g28, 28 * r)
    assert np.isclose(accel, 0)                   # constant growth means no acceleration


def test_training_set_shape_and_targets():
    n = 120
    log_rate = pd.DataFrame({"a": np.linspace(0, 3, n), "b": np.linspace(3, 0, n)})
    X, y = build_training_set(log_rate, step=1)
    origins_per_region = len(range(28, n - H))
    assert X.shape == (2 * origins_per_region * len(TRAIN_HORIZONS), len(FEATURES))
    # target for region "a", first origin, horizon 1 equals the one-day change
    assert np.isclose(y[0], log_rate["a"][29] - log_rate["a"][28])


def test_no_future_leakage_in_features():
    ly = np.random.default_rng(0).normal(size=80)
    f_before = make_features(ly, 50)
    ly_changed = ly.copy()
    ly_changed[51:] = 999                          # change only the future
    assert make_features(ly_changed, 50) == f_before
