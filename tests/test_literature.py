import pandas as pd

from covid_forecast.literature import PATTERNS, extract_values


def _run(name, text):
    pattern, lo, hi = PATTERNS[name]
    return list(extract_values(pd.Series([text]), pattern, lo, hi))


def test_incubation_period_extraction():
    assert _run("Incubation period (days)", "The mean incubation period was 5.2 days (95% CI 4.1-7.0).") == [5.2]


def test_out_of_range_values_are_dropped():
    assert _run("Incubation period (days)", "The incubation period was 40 days in one outlier.") == []


def test_r0_extraction():
    assert _run("R0", "We estimate the basic reproduction number R0 was 2.2 in Wuhan.") == [2.2]


def test_serial_interval_extraction():
    assert _run("Serial interval (days)", "The serial interval was 4.4 days on average.") == [4.4]
