# Forecasting the Spread of COVID-19 in Urban Areas

Machine Learning Lab Assignment

This project forecasts daily COVID-19 cases up to 28 days ahead for large US cities, so that public health teams can plan testing, staffing and hospital capacity. Transmission parameters are extracted from the CORD-19 research corpus and used alongside statistical and machine learning models trained on real case data.


## Contents

1. Objective
2. Datasets
3. Method
4. Results
5. Project structure
6. Setup
7. How to run
8. Web app
9. Tests
10. Limitations and future work
11. References


## 1. Objective

- Forecast the 7-day average of new COVID-19 cases, 1 to 28 days ahead, for urban regions.
- Use the CORD-19 literature to obtain epidemiological parameters (incubation period, serial interval, R0).
- Compare classical, mechanistic and machine learning models with a fair, time-respecting evaluation.
- Translate the results into practical guidance for public health planning.


## 2. Datasets

| Dataset | Source | Used for |
|---|---|---|
| CORD-19 (COVID-19 Open Research Dataset) | Allen Institute for AI, also on Kaggle | Abstracts of research papers, mined for incubation period, serial interval and R0 |
| JHU CSSE COVID-19 time series (US) | Johns Hopkins University | Daily confirmed cases and population for every US county |

Only `metadata.csv` from the 2020-04-10 CORD-19 release is used (51,078 papers, 77 MB). The full Kaggle dataset is about 80 GB of full-text JSON, which is not needed for this analysis.

All raw files are downloaded automatically into `data/raw/` the first time the code runs.


## 3. Method

### 3.1 Preprocessing

- New York City's five boroughs are merged into one region.
- The 40 most populous regions are treated as urban areas (92.5 million residents).
- Cumulative counts are converted to daily new cases. Negative corrections are clipped to zero.
- Cases are smoothed with a 7-day average to remove the weekday reporting pattern.
- Cases are scaled per 100,000 residents so cities of different size can share one model.
- Study period: 15 March 2020 to 31 December 2022.

### 3.2 Literature mining (CORD-19)

Regular expressions scan the 2,333 COVID-19 abstracts for numeric estimates. The medians are used as model parameters.

| Parameter | Values found | Median |
|---|---|---|
| Incubation period | 26 | 6.0 days |
| Serial interval | 12 | 4.8 days |
| Basic reproduction number R0 | 53 | 2.4 |

These values set the SEIR model, convert growth rates into an effective reproduction number, and justify the 7, 14 and 28 day lag features.

### 3.3 Features

For a forecast date t and horizon h, the target is the change in log-incidence, `log(1 + y[t+h]) - log(1 + y[t])`. Predicting change rather than level lets one model learn growth dynamics that transfer between cities and waves.

| Feature | Meaning |
|---|---|
| level | current log-incidence |
| g1, g7, g14, g28 | change over 1, 7, 14 and 28 days |
| accel | this week's growth minus last week's growth |
| h | forecast horizon in days |

### 3.4 Models

| Model | Description |
|---|---|
| Naive | Assumes cases stay at today's level. This is the baseline. |
| ARIMA(1,1,1) | Classical time series model on log-cases, refitted on the last 180 days. |
| SEIR | Compartmental epidemic model. Incubation period from CORD-19; transmission rate fitted to the last 6 weeks. |
| Gradient boosting | `HistGradientBoostingRegressor` trained on all 40 cities together. Quantile versions give an 80% prediction interval. |
| Ensemble | Geometric mean of Naive, ARIMA and gradient boosting. |

### 3.5 Evaluation

A rolling-origin backtest is used instead of a single train/test split:

- Forecast dates every 14 days from 4 January 2021 to 28 November 2022 (50 dates).
- At each date every model is retrained using only data available on that date.
- Each model forecasts 1 to 28 days ahead for New York City, Los Angeles, Chicago and Houston.
- This gives 200 forecasts per model and 28,000 forecast points in total.

Metrics:

- Log error, `|log(1 + forecast) - log(1 + observed)|`, roughly the relative error. This is the main metric.
- Mean absolute error per 100,000 residents.
- Skill versus the naive baseline, `1 - error(model) / error(naive)`.


## 4. Results

### 4.1 Overall

| Model | Mean log error | Median log error | MAE per 100k | Skill vs baseline |
|---|---|---|---|---|
| Naive | 0.468 | 0.322 | 18.4 | 0% |
| ARIMA | 0.451 | 0.290 | 26.9 | +4% |
| SEIR | 0.659 | 0.435 | 51.5 | -41% |
| **Gradient boosting** | **0.386** | **0.256** | **14.5** | **+17%** |
| Ensemble | 0.414 | 0.274 | 16.6 | +12% |

### 4.2 By horizon (skill vs baseline)

| Days ahead | ARIMA | SEIR | Gradient boosting | Ensemble |
|---|---|---|---|---|
| 1 | +7% | -202% | -22% | +7% |
| 7 | +7% | -40% | +9% | +10% |
| 14 | +7% | -38% | +14% | +11% |
| 28 | +1% | -38% | +23% | +12% |

### 4.3 By city (mean log error)

| Model | New York City | Los Angeles | Chicago | Houston |
|---|---|---|---|---|
| Naive | 0.445 | 0.452 | 0.420 | 0.557 |
| ARIMA | 0.441 | 0.405 | 0.395 | 0.562 |
| SEIR | 0.619 | 0.662 | 0.618 | 0.739 |
| **Gradient boosting** | **0.357** | **0.332** | **0.343** | **0.514** |
| Ensemble | 0.396 | 0.364 | 0.366 | 0.530 |

### 4.4 Key findings

1. Gradient boosting trained on all 40 cities is the most accurate model overall and in every focus city. Its advantage grows with the horizon, reaching 23% at four weeks.
2. One day ahead, repeating today's value is hard to beat. At one week the ensemble is slightly ahead; from two weeks on, gradient boosting is clearly best.
3. ARIMA on a single city is only slightly better than the baseline, and a few forecasts diverge during the Omicron surge, which raises its absolute error.
4. The SEIR model with constant transmission extends the current trend too far. It is more useful for what-if scenarios than for point forecasts.
5. The 80% prediction intervals contain the observed value 69% of the time, so they are too narrow. Sudden changes such as new variants are the main cause.

### 4.5 Recommendations for public health planning

- Use 1 to 2 week forecasts for operational decisions such as testing sites and staff rosters.
- Treat 3 to 4 week forecasts as scenarios and plan capacity to the upper end of the interval during growth phases.
- When genomic surveillance detects a new variant, treat data-driven forecasts as a lower bound.
- Use the SEIR model to test interventions, for example the effect of a 20% reduction in contacts.


## 5. Project structure

```
covid_forecast/
|-- README.md
|-- requirements.txt
|-- pyproject.toml              pytest configuration
|-- .streamlit/config.toml      web app theme
|
|-- app/
|   `-- streamlit_app.py        interactive web app (5 pages)
|
|-- data/
|   |-- raw/                    downloaded automatically, not in git
|   `-- processed/
|
|-- notebooks/
|   `-- covid_forecast.ipynb    full analysis with explanations and outputs
|
|-- src/covid_forecast/
|   |-- config.py               paths, data sources, settings
|   |-- data.py                 download and preprocessing
|   |-- literature.py           CORD-19 parameter extraction
|   |-- features.py             feature engineering
|   |-- models.py               Naive, ARIMA, SEIR, gradient boosting, ensemble
|   |-- evaluation.py           rolling-origin backtest and metrics
|   `-- visualize.py            static charts for the report
|
|-- scripts/
|   `-- run_pipeline.py         runs the full analysis and writes to reports/
|
|-- reports/
|   |-- covid_forecast.html     notebook exported for reading in a browser
|   |-- figures/                charts from the pipeline
|   `-- results/                CSV tables from the pipeline
|
`-- tests/                      unit tests for features, models and extraction
```


## 6. Setup

Requires Python 3.10 or later. From the `covid_forecast` folder:

```
python -m pip install -r requirements.txt
```


## 7. How to run

All commands are run from the `covid_forecast` folder.

| Task | Command | Time |
|---|---|---|
| Web app | `streamlit run app/streamlit_app.py` | starts in a few seconds |
| Full pipeline | `python scripts/run_pipeline.py` | about 10 to 15 minutes |
| Quick pipeline check | `python scripts/run_pipeline.py --quick` | about 1 minute |
| Notebook | open `notebooks/covid_forecast.ipynb` and run all cells | about 15 minutes |
| Tests | `python -m pytest` | under 10 seconds |

The notebook is saved with all outputs, so it can be read without running it. The same content is in `reports/covid_forecast.html`.

The pipeline writes:

| File | Contents |
|---|---|
| `reports/results/model_summary.csv` | overall metrics per model |
| `reports/results/error_by_city.csv` | log error per model and city |
| `reports/results/backtest_forecasts.csv` | every forecast point with the observed value |
| `reports/results/backtest_intervals.csv` | 80% interval bounds and coverage |
| `reports/results/cord19_parameters.csv` | extracted parameter summary |
| `reports/results/chosen_parameters.csv` | parameters passed to the SEIR model |
| `reports/figures/*.png` | waves, parameter histograms, error by horizon, interval coverage |


## 8. Web app

Start it with `streamlit run app/streamlit_app.py`. It opens in the browser at `http://localhost:8501`.

| Page | What it shows |
|---|---|
| Overview | Project summary, key numbers, epidemic waves in the four focus cities |
| Case data | Compare any of the 40 regions, per 100k or total, with estimated Rt; download the selection as CSV |
| CORD-19 literature | Extracted parameters, their distributions, topic counts and the source sentences behind each value |
| Forecast | Choose a region and date; all models are trained on data up to that date and compared with what happened next |
| Evaluation | Backtest results by model, horizon and city, and interval calibration |

The Evaluation page reads the files in `reports/results/`. If they are missing, run the full pipeline first.


## 9. Tests

`tests/` contains 11 unit tests:

- `test_features.py` checks feature values on a known growth curve and that features never use future data.
- `test_models.py` checks output length and sign for every model and that SEIR follows the direction of growth.
- `test_literature.py` checks parameter extraction on example sentences and that out-of-range values are ignored.


## 10. Limitations and future work

Limitations:

- Reported cases depend on testing volume and policy. Home testing reduced reporting from 2022.
- County data hides differences between neighbourhoods inside a city.
- Regex extraction from abstracts is approximate and ignores study design.
- Only case counts are used, with no mobility, vaccination or weather data.

Future work:

- Add mobility, vaccination and wastewater surveillance data as features.
- Forecast hospital admissions directly.
- Calibrate prediction intervals with conformal prediction.
- Try sequence models such as LSTM or Temporal Fusion Transformer.


## 11. References

1. Wang, L. L. et al. (2020). CORD-19: The COVID-19 Open Research Dataset. Proceedings of the ACL NLP-COVID Workshop.
2. Dong, E., Du, H. and Gardner, L. (2020). An interactive web-based dashboard to track COVID-19 in real time. The Lancet Infectious Diseases, 20(5).
3. Lauer, S. A. et al. (2020). The incubation period of coronavirus disease 2019 from publicly reported confirmed cases. Annals of Internal Medicine, 172(9).
4. Cramer, E. Y. et al. (2022). Evaluation of individual and ensemble probabilistic forecasts of COVID-19 mortality in the United States. PNAS, 119(15).
5. Hyndman, R. J. and Athanasopoulos, G. Forecasting: Principles and Practice, 3rd edition. OTexts.
