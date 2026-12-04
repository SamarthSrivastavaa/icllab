"""Plotting helpers. Every function returns the matplotlib Figure."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .3, "font.size": 10})

VARIANTS = [("Alpha", "2021-03-15", "2021-06-20", "#fde0dd"),
            ("Delta", "2021-06-20", "2021-12-15", "#e5f5e0"),
            ("Omicron BA.1", "2021-12-15", "2022-03-15", "#deebf7"),
            ("Omicron BA.2/BA.5", "2022-03-15", "2022-10-30", "#fff7bc")]


def plot_waves(rate: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13, 5))
    for name, a, b, col in VARIANTS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.axvspan(a, b, color=col, alpha=.6, lw=0)
        ax.text(a + (b - a) / 2, .97, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    for (reg, label), col in zip(config.FOCUS.items(), config.CITY_COLORS):
        ax.plot(rate[reg], label=label, lw=1.4, color=col)
    ax.set_yscale("log"); ax.set_ylim(1, 1000)
    ax.set_ylabel("New cases / 100k / day (7-day avg, log)")
    ax.set_title("COVID-19 waves in four large US cities")
    ax.legend(loc="lower right"); fig.tight_layout()
    return fig


def plot_parameters(values: dict):
    fig, axes = plt.subplots(1, len(values), figsize=(13, 3.4))
    for ax, (name, v), col in zip(axes, values.items(), config.CITY_COLORS):
        ax.hist(v, bins=12, color=col, alpha=.8)
        ax.axvline(np.median(v), color="k", ls="--", label=f"median = {np.median(v):.2g}")
        ax.set_title(name); ax.legend()
    fig.suptitle("Parameter estimates extracted from CORD-19 abstracts", y=1.03); fig.tight_layout()
    return fig


def plot_error_by_horizon(by_h: pd.DataFrame):
    skill = 1 - by_h.div(by_h["Naive"], axis=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.3))
    for m in by_h.columns:
        a1.plot(by_h.index, by_h[m], color=config.COLORS[m], lw=2, label=m)
        if m != "Naive":
            a2.plot(skill.index, skill[m] * 100, color=config.COLORS[m], lw=2, label=m)
    a1.set(xlabel="forecast horizon (days)", ylabel="mean log error", title="Error grows with horizon")
    a2.axhline(0, color="k", lw=.8)
    a2.set(xlabel="forecast horizon (days)", ylabel="% improvement over naive", title="Skill vs naive baseline")
    a1.legend(); fig.tight_layout()
    return fig


def plot_coverage(iv: pd.DataFrame):
    cov = iv.groupby("h")["covered"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov.index, cov * 100, color=config.COLORS["GBM (pooled)"], lw=2)
    ax.axhline(80, color="k", ls="--", label="nominal 80%")
    ax.set(ylim=(0, 100), xlabel="horizon (days)", ylabel="coverage %", title="80% interval calibration")
    ax.legend(); fig.tight_layout()
    return fig
