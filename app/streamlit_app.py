"""Interactive dashboard for the COVID-19 urban forecasting project.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import os
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from covid_forecast import config, data, literature
from covid_forecast.models import HORIZONS, SEIR, fit_gbm, forecast_all, forecast_gbm

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Urban COVID-19 Forecasting", layout="wide")

# ---------------------------------------------------------------- styling
INK, INK_2, RULE = "#191919", "#666666", "#e4e4e2"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px; }}
  h1 {{ font-weight: 600; letter-spacing: -0.01em; }}
  h2, h3 {{ font-weight: 600; }}
  [data-testid="stMetric"] {{ border: 1px solid {RULE}; border-radius: 6px; padding: 14px 16px; background: #fff; }}
  [data-testid="stMetricLabel"] p {{ color: {INK_2}; font-size: 0.85rem; }}
  .lede {{ color: {INK_2}; font-size: 1.02rem; max-width: 760px; margin-top: -0.4rem; }}
  .note {{ color: {INK_2}; font-size: 0.88rem; }}
  .step {{ border-left: 2px solid {RULE}; padding: 2px 0 2px 14px; margin-bottom: 14px; }}
  .step b {{ display: block; margin-bottom: 2px; }}
  footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


def _field(name: str) -> str:
    """Escape characters Vega treats as field-path syntax."""
    return name.replace(".", "\\.").replace("[", "\\[").replace("]", "\\]")


def multi_line(df, domain, colors, y_title, x="date", x_type="T", log=False, fmt=",.0f",
               height=340, x_title=None, dashed=(), axis_fmt="%b %Y"):
    """Line chart with a hover crosshair that lists every series at the hovered x."""
    present = [s for s in domain if s in set(df["series"])]
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False, clear="pointerout")
    x_enc = alt.X(f"{x}:{x_type}", title=x_title,
                  axis=alt.Axis(format=axis_fmt, grid=False, labelOverlap=True) if x_type == "T" else alt.Axis(grid=False))
    y_enc = alt.Y("value:Q", title=y_title, scale=alt.Scale(type="log" if log else "linear", zero=not log))
    color = alt.Color("series:N", scale=alt.Scale(domain=present, range=[colors[domain.index(s)] for s in present]),
                      legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=3, labelFontSize=12)
                      if len(present) > 1 else None)
    dash = alt.condition(alt.FieldOneOfPredicate(field="series", oneOf=list(dashed)),
                         alt.value([5, 4]), alt.value([1, 0])) if dashed else alt.value([1, 0])

    base = alt.Chart(df).encode(x=x_enc)
    lines = base.mark_line(strokeWidth=2).encode(y=y_enc, color=color, strokeDash=dash)
    points = base.mark_point(filled=True, size=60, stroke="white", strokeWidth=2).encode(
        y=y_enc, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    tip_x = alt.Tooltip(f"{x}:{x_type}", title="Date" if x_type == "T" else x_title,
                        format="%d %b %Y" if x_type == "T" else "d")
    rule = base.transform_pivot("series", value="value", groupby=[x]).mark_rule(color="#a8a8a8").encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[tip_x] + [alt.Tooltip(f"{_field(s)}:Q", title=s, format=fmt) for s in present]
    ).add_params(hover)
    return (lines + points + rule).properties(height=height)


def long(frame: pd.DataFrame, index_name="date") -> pd.DataFrame:
    out = frame.copy()
    out.index.name = index_name
    return out.reset_index().melt(id_vars=index_name, var_name="series", value_name="value")


# ---------------------------------------------------------------- cached data
@st.cache_data(show_spinner="Loading case data")
def load_cases():
    data.download_data()
    cd = data.load_case_data()
    return cd.cases, cd.rate, cd.population, list(cd.urban)


@st.cache_data(show_spinner="Reading CORD-19 abstracts")
def load_literature():
    covid = literature.load_covid_abstracts()
    values, summary, params = literature.mine_parameters(covid["abstract"])
    topics = literature.topic_counts(covid["abstract"])
    examples = {}
    for name, (pattern, lo, hi) in literature.PATTERNS.items():
        rx, rows = re.compile(pattern, re.I), []
        for title, abstract in zip(covid["title"], covid["abstract"]):
            for m in rx.finditer(abstract):
                if lo <= float(m.group(1)) <= hi:
                    s, e = max(m.start() - 60, 0), min(m.end() + 60, len(abstract))
                    rows.append({"Extracted value": float(m.group(1)),
                                 "Context": ("..." if s else "") + abstract[s:e].strip() + "...",
                                 "Paper": title})
        examples[name] = pd.DataFrame(rows)
    n_all = len(pd.read_csv(config.RAW_DIR / "cord19_metadata.csv", usecols=["cord_uid"]))
    return values, summary, params, topics, examples, len(covid), n_all


@st.cache_resource(show_spinner=False)
def gbm_for_origin(origin: str):
    """Mean and 10/90% quantile models trained on all regions before `origin`."""
    _, rate, _, _ = load_cases()
    log_rate = np.log1p(rate[:origin])
    return fit_gbm(log_rate), fit_gbm(log_rate, quantile=.10), fit_gbm(log_rate, quantile=.90)


def load_results():
    d = config.RESULTS_DIR
    needed = ["backtest_forecasts.csv", "backtest_intervals.csv"]
    if not all((d / f).exists() for f in needed):
        return None, None
    res = pd.read_csv(d / "backtest_forecasts.csv", parse_dates=["origin"])
    iv = pd.read_csv(d / "backtest_intervals.csv", parse_dates=["origin"])
    return res, iv


cases, rate, population, URBAN = load_cases()
CITY_LABEL = {r: config.FOCUS.get(r, r) for r in URBAN}


def city_options():
    focus = list(config.FOCUS)
    return focus + sorted(r for r in URBAN if r not in focus)


# ================================================================ pages
def page_overview():
    st.title("Forecasting COVID-19 in urban areas")
    st.markdown('<p class="lede">Short-term forecasts of daily COVID-19 cases for large US cities, '
                'built to support public-health planning. Transmission parameters are taken from the '
                'CORD-19 research corpus; forecasts are evaluated on two years of real outbreaks.</p>',
                unsafe_allow_html=True)

    res, iv = load_results()
    c = st.columns(4)
    c[0].metric("Urban regions", f"{len(URBAN)}", f"{population[URBAN].sum() / 1e6:.0f} M residents",
                delta_color="off")
    c[1].metric("Study period", "Mar 2020 to Dec 2022", f"{len(cases)} days", delta_color="off")
    if res is not None:
        err = res.groupby("model")["log_err"].mean()
        skill = 1 - err["GBM (pooled)"] / err["Naive"]
        c[2].metric("Best model", "Gradient boosting", f"{skill:.0%} lower error than baseline", delta_color="off")
        c[3].metric("Forecasts evaluated", f"{res.groupby(['origin', 'region', 'model']).ngroups:,}",
                    "rolling backtest", delta_color="off")
    else:
        c[2].metric("Forecast horizon", f"{config.H} days")
        c[3].metric("Models compared", "5")

    st.subheader("Epidemic waves in the four focus cities")
    df = long(rate[list(config.FOCUS)].rename(columns=config.FOCUS).clip(lower=.1))
    labels = list(config.FOCUS.values())
    st.altair_chart(multi_line(df, labels, config.CITY_COLORS, "New cases per 100k per day (log scale)",
                               log=True, fmt=",.1f", height=360), width="stretch")
    st.markdown('<p class="note">7-day average of reported cases. Vertical axis is logarithmic, so a straight '
                'line means exponential growth or decline. Hover to compare cities on a given day.</p>',
                unsafe_allow_html=True)

    st.subheader("How the project works")
    steps = [
        ("1. Literature mining", "Regular expressions scan 2,333 COVID-19 abstracts in CORD-19 for incubation "
                                 "period, serial interval and R0."),
        ("2. Case data", "Johns Hopkins daily confirmed cases for the 40 most populous US regions, smoothed to "
                         "7-day averages and scaled per 100k residents."),
        ("3. Models", "Naive baseline, ARIMA, an SEIR epidemic model using the mined parameters, gradient "
                      "boosting trained on all 40 cities together, and an ensemble."),
        ("4. Evaluation", "Every 14 days from Jan 2021 to Nov 2022 each model is retrained on past data only "
                          "and forecasts 1 to 28 days ahead."),
    ]
    cols = st.columns(4)
    for col, (title, body) in zip(cols, steps):
        col.markdown(f'<div class="step"><b>{title}</b><span class="note">{body}</span></div>',
                     unsafe_allow_html=True)


def page_data():
    st.title("Explore the case data")
    st.markdown('<p class="lede">Compare any of the 40 urban regions used to train the model.</p>',
                unsafe_allow_html=True)

    f1, f2, f3 = st.columns([3, 1.2, 1.2])
    chosen = f1.multiselect("Regions", city_options(), default=list(config.FOCUS), max_selections=6,
                            format_func=lambda r: CITY_LABEL[r])
    measure = f2.radio("Measure", ["Per 100k residents", "Total cases"], horizontal=False)
    scale = f3.radio("Scale", ["Logarithmic", "Linear"])
    lo, hi = st.slider("Date range", min_value=cases.index.min().date(), max_value=cases.index.max().date(),
                       value=(cases.index.min().date(), cases.index.max().date()), format="MMM YYYY")
    if not chosen:
        st.info("Select at least one region.")
        return

    src = rate if measure.startswith("Per") else cases
    frame = src.loc[str(lo):str(hi), chosen].rename(columns=CITY_LABEL)
    labels = [CITY_LABEL[r] for r in chosen]
    log = scale == "Logarithmic"
    df = long(frame.clip(lower=.1) if log else frame)
    st.altair_chart(multi_line(df, labels, PALETTE, ("New cases per 100k" if measure.startswith("Per")
                                                     else "New cases") + " per day, 7-day average",
                               log=log, fmt=",.1f" if measure.startswith("Per") else ",.0f"),
                    width="stretch")

    st.subheader("Effective reproduction number")
    _, _, params, *_ = load_literature()
    growth = data.growth_rate(rate[chosen]).rolling(7).mean()
    rt_start = max(pd.Timestamp(lo), pd.Timestamp("2020-06-01"))   # very early growth rates are noise
    rt = np.exp(growth * params["serial"]).loc[rt_start:str(hi)].rename(columns=CITY_LABEL).clip(.3, 3.5)
    chart = multi_line(long(rt), labels, PALETTE, "Estimated Rt", fmt=".2f", height=280)
    one = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color=INK, strokeDash=[2, 2]).encode(y="y:Q")
    st.altair_chart(chart + one, width="stretch")
    st.markdown(f'<p class="note">Rt is estimated as exp(r x T), where r is the 7-day growth rate and '
                f'T = {params["serial"]:.1f} days is the serial interval mined from CORD-19. Above 1 the '
                f'epidemic is growing.</p>', unsafe_allow_html=True)

    with st.expander("Show data table"):
        table = frame.round(2)
        st.dataframe(table, width="stretch", height=300)
        st.download_button("Download CSV", table.to_csv().encode(), "cases_selection.csv", "text/csv")


def page_literature():
    st.title("CORD-19 literature mining")
    st.markdown('<p class="lede">CORD-19 contains research papers rather than case counts, so it is used as a '
                'knowledge source. Numeric estimates are extracted from abstracts and the medians become the '
                'parameters of the SEIR model.</p>', unsafe_allow_html=True)
    values, summary, params, topics, examples, n_covid, n_all = load_literature()

    c = st.columns(5)
    c[0].metric("Papers in release", f"{n_all:,}")
    c[1].metric("COVID-19 abstracts", f"{n_covid:,}")
    c[2].metric("Incubation period", f"{params['incubation']:.1f} days")
    c[3].metric("Serial interval", f"{params['serial']:.1f} days")
    c[4].metric("Basic reproduction number", f"{params['r0']:.2f}")

    st.subheader("Distribution of extracted values")
    cols = st.columns(3)
    for col, (name, v) in zip(cols, values.items()):
        dfv = pd.DataFrame({"value": v})
        bars = alt.Chart(dfv).mark_bar(color=PALETTE[0], cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=12), title=name),
            y=alt.Y("count():Q", title="Values found"),
            tooltip=[alt.Tooltip("value:Q", bin=True, title="Range"), alt.Tooltip("count():Q", title="Values")])
        med = alt.Chart(pd.DataFrame({"m": [np.median(v)]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(x="m:Q")
        col.altair_chart((bars + med).properties(height=220), width="stretch")
        col.markdown(f'<p class="note">{len(v)} values, median {np.median(v):.2f} (dashed line)</p>',
                     unsafe_allow_html=True)

    st.subheader("Topics covered by the COVID-19 abstracts")
    tdf = topics.rename("papers").reset_index().rename(columns={"index": "topic"})
    st.altair_chart(alt.Chart(tdf).mark_bar(color=PALETTE[0], cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                    .encode(y=alt.Y("topic:N", sort="-x", title=None), x=alt.X("papers:Q", title="Abstracts"),
                            tooltip=["topic", "papers"]).properties(height=260), width="stretch")

    st.subheader("Where the numbers come from")
    which = st.selectbox("Parameter", list(examples))
    st.dataframe(examples[which].head(25), width="stretch", hide_index=True,
                 column_config={"Context": st.column_config.TextColumn(width="large")})


def page_forecast():
    st.title("Forecast")
    st.markdown('<p class="lede">Pick a region and a forecast date. All models are trained only on data '
                'available on that date, then forecast the next 28 days. The observed values after the date '
                'are shown for comparison.</p>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns([2.2, 1.3, 2.5])
    region = f1.selectbox("Region", city_options(), format_func=lambda r: CITY_LABEL[r])
    max_origin = (cases.index.max() - pd.Timedelta(days=config.H)).date()
    origin = pd.Timestamp(f2.date_input("Forecast date", value=pd.Timestamp("2022-05-09").date(),
                                        min_value=pd.Timestamp("2020-06-15").date(), max_value=max_origin))
    models = f3.multiselect("Models", config.MODEL_ORDER, default=["Naive", "ARIMA", "SEIR", "GBM (pooled)"])
    show_band = st.toggle("Show 80% prediction interval (gradient boosting)", value=True)

    _, _, params, *_ = load_literature()
    with st.spinner("Training models on data up to the forecast date"):
        gbm, q10, q90 = gbm_for_origin(str(origin.date()))
        seir = SEIR(incubation=params["incubation"], r0_prior=params["r0"])
        preds = forecast_all(origin, region, gbm, seir, cases, rate, population)
        lo = forecast_gbm(q10, np.log1p(rate[region][:origin]), population[region])
        hi = forecast_gbm(q90, np.log1p(rate[region][:origin]), population[region])

    fdates = pd.date_range(origin + pd.Timedelta(days=1), periods=config.H)
    observed = cases[region][origin - pd.Timedelta(days=84):origin + pd.Timedelta(days=config.H)]
    actual = cases[region].reindex(fdates).values

    frame = pd.DataFrame({"Observed": observed})
    for m in models:
        frame.loc[origin, m] = observed.loc[origin]          # join forecasts to the last observation
        frame = frame.combine_first(pd.DataFrame({m: preds[m]}, index=fdates))
    domain = ["Observed"] + models
    colors = [INK] + [config.COLORS[m] for m in models]
    chart = multi_line(long(frame).dropna(), domain, colors, "New cases per day, 7-day average", height=400, axis_fmt="%d %b",
                       dashed=[m for m in models if m in ("Naive",)])
    layers = []
    if show_band:
        band = pd.DataFrame({"date": fdates, "lo": lo, "hi": hi})
        layers.append(alt.Chart(band).mark_area(color=config.COLORS["GBM (pooled)"], opacity=.13)
                      .encode(x="date:T", y="lo:Q", y2="hi:Q"))
    origin_rule = alt.Chart(pd.DataFrame({"date": [origin]})).mark_rule(color="#a8a8a8", strokeDash=[3, 3]) \
        .encode(x="date:T")
    st.altair_chart(alt.layer(*layers, chart, origin_rule), width="stretch")

    st.subheader("Forecast summary")
    pick = {7: "1 week", 14: "2 weeks", 28: "4 weeks"}
    c = st.columns(3)
    for col, (h, label) in zip(c, pick.items()):
        g = preds["GBM (pooled)"][h - 1]
        col.metric(f"Gradient boosting, {label} ahead", f"{g:,.0f} cases/day",
                   f"observed {actual[h - 1]:,.0f}" if not np.isnan(actual[h - 1]) else None, delta_color="off")
        if show_band:
            col.markdown(f'<p class="note">80% interval {lo[h - 1]:,.0f} to {hi[h - 1]:,.0f}</p>',
                         unsafe_allow_html=True)

    rows = []
    for m in config.MODEL_ORDER:
        p = preds[m]
        rows.append({"Model": m, "Day 7": p[6], "Day 14": p[13], "Day 28": p[27],
                     "Mean abs. error": np.nanmean(np.abs(p - actual)),
                     "Mean log error": np.nanmean(np.abs(np.log1p(p) - np.log1p(actual)))})
    tbl = pd.DataFrame(rows).set_index("Model")
    st.dataframe(tbl.style.format("{:,.0f}", subset=["Day 7", "Day 14", "Day 28", "Mean abs. error"])
                 .format("{:.3f}", subset=["Mean log error"]), width="stretch")
    st.markdown('<p class="note">Errors compare each 28-day forecast with what was later reported. '
                'A single window can favour any model; see the Evaluation page for results over 200 '
                'forecasts.</p>', unsafe_allow_html=True)


def page_evaluation():
    st.title("Model evaluation")
    st.markdown('<p class="lede">Rolling-origin backtest: every 14 days from January 2021 to November 2022, '
                'each model is retrained using only past data and forecasts 1 to 28 days ahead for New York '
                'City, Los Angeles, Chicago and Houston.</p>', unsafe_allow_html=True)
    res, iv = load_results()
    if res is None:
        st.info("No backtest results found. Run `python scripts/run_pipeline.py` from the project root, "
                "then reload this page.")
        return

    err = res.groupby("model").agg(mae=("mae_100k", "mean"), log=("log_err", "mean"),
                                   med=("log_err", "median")).loc[config.MODEL_ORDER]
    err["skill"] = 1 - err["log"] / err.loc["Naive", "log"]
    best = err["log"].idxmin()

    c = st.columns(4)
    c[0].metric("Most accurate model", {"GBM (pooled)": "Gradient boosting"}.get(best, best))
    c[1].metric("Improvement over baseline", f"{err.loc[best, 'skill']:.0%}", "mean log error", delta_color="off")
    by_h = res.groupby(["model", "h"])["log_err"].mean().unstack(0)
    c[2].metric("Improvement at 28 days", f"{1 - by_h.loc[28, best] / by_h.loc[28, 'Naive']:.0%}")
    c[3].metric("80% interval coverage", f"{iv['covered'].mean():.0%}", "target 80%", delta_color="off")

    st.subheader("Overall error by model")
    table = err.rename(columns={"mae": "MAE per 100k", "log": "Mean log error", "med": "Median log error",
                                "skill": "Skill vs baseline"})
    st.dataframe(table.style.format({"MAE per 100k": "{:.1f}", "Mean log error": "{:.3f}",
                                     "Median log error": "{:.3f}", "Skill vs baseline": "{:+.0%}"}),
                 width="stretch")
    st.markdown('<p class="note">Log error is |log(1 + forecast) - log(1 + observed)|, roughly the relative '
                'error. It keeps the very large Omicron peak from dominating the comparison. Skill is the '
                'reduction in mean log error compared with the naive baseline.</p>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Error by forecast horizon")
        df = long(by_h[config.MODEL_ORDER], index_name="h")
        order = ["GBM (pooled)", "ARIMA", "SEIR", "Ensemble", "Naive"]
        st.altair_chart(multi_line(df, order, [config.COLORS[m] for m in order], "Mean log error", x="h",
                                   x_type="Q", x_title="Days ahead", fmt=".3f", height=300, dashed=["Naive"]),
                        width="stretch")
    with right:
        st.subheader("Interval calibration")
        cov = iv.groupby("h")["covered"].mean().mul(100).rename("Coverage").to_frame()
        cdf = long(cov, index_name="h")
        line = multi_line(cdf, ["Coverage"], [config.COLORS["GBM (pooled)"]], "Observed inside 80% interval (%)",
                          x="h", x_type="Q", x_title="Days ahead", fmt=".0f", height=300)
        target = alt.Chart(pd.DataFrame({"y": [80]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(y="y:Q")
        st.altair_chart(line + target, width="stretch")

    st.subheader("Error by city")
    city = res.pivot_table(index="model", columns="region", values="log_err").loc[config.MODEL_ORDER]
    city = city.rename(columns=config.FOCUS)
    st.dataframe(city.style.format("{:.3f}").highlight_min(axis=0, props="font-weight: 700;"),
                 width="stretch")

    st.subheader("Findings")
    st.markdown(f"""
- Gradient boosting trained on all 40 cities is the most accurate model overall and in every focus city.
  Its advantage grows with the horizon, which is where planning needs it most.
- One day ahead, simply repeating today's value is hard to beat. At one week the ensemble is slightly ahead;
  from about two weeks on, gradient boosting is clearly the best.
- ARIMA fitted to a single city is only slightly better than the baseline. The SEIR model with constant
  transmission extrapolates the current trend too far and is better suited to what-if scenarios.
- The 80% intervals contain the observed value {iv['covered'].mean():.0%} of the time, so they are too narrow.
  Sudden changes such as the Omicron wave are the main cause.
""")


pages = [st.Page(page_overview, title="Overview", url_path="overview", default=True),
         st.Page(page_data, title="Case data", url_path="data"),
         st.Page(page_literature, title="CORD-19 literature", url_path="literature"),
         st.Page(page_forecast, title="Forecast", url_path="forecast"),
         st.Page(page_evaluation, title="Evaluation", url_path="evaluation")]
st.navigation(pages).run()
