"""Run the full pipeline end to end and save results and figures to reports/.

Usage (from the project root):
    python scripts/run_pipeline.py            # full backtest, about 10-15 min
    python scripts/run_pipeline.py --quick    # 6 origins only, about 2 min (for testing)
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import matplotlib
matplotlib.use("Agg")
import pandas as pd

from covid_forecast import config, data, evaluation, literature, visualize
from covid_forecast.models import SEIR

warnings.filterwarnings("ignore")   # after imports: statsmodels resets filters on import


def main(quick: bool = False):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4  Loading data")
    data.download_data()
    cd = data.load_case_data()
    print(f"     {len(cd.urban)} urban regions, {len(cd.cases)} days")
    visualize.plot_waves(cd.rate).savefig(config.FIGURES_DIR / "waves.png", dpi=150)

    print("2/4  Mining CORD-19 abstracts")
    abstracts = literature.load_covid_abstracts()["abstract"]
    values, lit_summary, params = literature.mine_parameters(abstracts)
    print(f"     {len(abstracts):,} COVID-19 abstracts -> {params}")
    lit_summary.to_csv(config.RESULTS_DIR / "cord19_parameters.csv")
    pd.Series(params).to_csv(config.RESULTS_DIR / "chosen_parameters.csv", header=["value"])
    visualize.plot_parameters(values).savefig(config.FIGURES_DIR / "cord19_parameters.png", dpi=150)

    print("3/4  Rolling-origin backtest")
    origins = pd.date_range(config.BACKTEST_START, config.BACKTEST_END, freq=config.BACKTEST_FREQ)
    if quick:
        origins = origins[::8]
    seir = SEIR(incubation=params["incubation"], r0_prior=params["r0"])
    res, iv = evaluation.rolling_backtest(cd.cases, cd.rate, cd.population, seir, origins=origins)
    res.to_csv(config.RESULTS_DIR / "backtest_forecasts.csv", index=False)
    iv.to_csv(config.RESULTS_DIR / "backtest_intervals.csv", index=False)

    print("4/4  Summarising")
    summary = evaluation.summarize(res)
    summary.to_csv(config.RESULTS_DIR / "model_summary.csv")
    evaluation.error_by_city(res).to_csv(config.RESULTS_DIR / "error_by_city.csv")
    visualize.plot_error_by_horizon(evaluation.error_by_horizon(res)).savefig(
        config.FIGURES_DIR / "error_by_horizon.png", dpi=150)
    visualize.plot_coverage(iv).savefig(config.FIGURES_DIR / "interval_coverage.png", dpi=150)

    print("\n" + summary.round(3).to_string())
    print(f"\n80% interval coverage: {iv['covered'].mean():.1%}")
    print(f"Outputs written to {config.RESULTS_DIR.parent}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use fewer forecast origins")
    main(**vars(ap.parse_args()))
